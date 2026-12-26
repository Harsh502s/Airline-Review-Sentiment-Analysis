# Airline Review Intelligence

Ingests airline passenger reviews, predicts sentiment and six aspect ratings, forecasts the
share of positive reviews per airline, and answers questions with cited reviews.

## Architecture

```mermaid
flowchart LR
  A[airline_df.csv] --> P
  B[airlineratings.com scraper] --> P[ingest, data contracts, dedupe, split]
  P --> C[(clean parquet)]
  C --> D[dbt marts in DuckDB]
  C --> M[sentiment and aspect models]
  C --> N[forecast, drivers, topics, change points]
  C --> Q[(Qdrant: BM25 search)]
  M --> S[serving bundle: numpy models, aggregates, SQL table without text]
  C --> S
  S --> API[FastAPI]
  Q --> API
  N --> API
  API --> UI[dashboard]
  API --> G[LangGraph agent: review search, read-only SQL, refuse]
  G --> L[3 Groq models, then 5 Gemini models]
  W[weekly GitHub Action] --> B
  W --> X[contract and drift check]
```

## Results

Every number here comes from a file in [`reports/`](reports).

**Data** (`eda_stats.json`)

| source | reviews | labelled | airlines | dates |
|---|---|---|---|---|
| A, `airline_df.csv` | 102,228 | 102,228 | 77 | 2002-05 to 2023-10 |
| B, airlineratings.com | 12,530 | 2,481 | 250 | 2013-02 to 2026-09 |

Source B reviews are labelled only from 2019-02-09: no earlier rating is above 7, so it is a different
scale. Of the labelled B reviews 34.3% are positive; in the A test slice 17.9% are.

**Sentiment**, macro-F1 with 95% bootstrap interval (`sentiment_baselines.json`). The test set is
the newest slice of source A; source B was never used for training.

| model | A test (n=15,345) | B labelled (n=2,481) |
|---|---|---|
| TF-IDF + linear SVM (served) | 0.940 (0.935 to 0.944) | 0.920 (0.909 to 0.931) |
| TF-IDF + logistic regression | 0.938 (0.933 to 0.943) | 0.928 (0.918 to 0.940) |

The served model was chosen on the A validation slice. Logistic regression scores higher on B.

**Aspect ratings**, mean absolute error on a 1 to 5 scale, A test (`aspect_baseline.json`)

| aspect | TF-IDF + ridge | always predicting the validation median |
|---|---|---|
| Seat comfort | 0.78 | 1.12 |
| Cabin staff | 0.88 | 1.32 |
| Food | 0.77 | 1.17 |
| Entertainment | 0.84 | 1.22 |
| Ground service | 0.62 | 0.91 |
| Value for money | 0.59 | 0.87 |

**Forecasting** monthly positive share, 3 months ahead, 9 airlines, 12 rolling folds (`forecast.json`)

| model | mean absolute error |
|---|---|
| mean of last 12 months (served) | 0.062 |
| ARIMA(0,1,1) | 0.063 |
| last month repeated | 0.084 |
| Prophet | 0.089 |

What beats "last month repeated" here is a plain 12-month mean, by 0.022 (95% interval 0.011 to
0.033). ARIMA adds nothing over that average, and Prophet does not beat the last month. Source A ends
in October 2023, so the forecasts cover November 2023 to January 2024.

**What goes with a recommendation** (`drivers.json`, association and not cause): value for money
has the largest mean absolute SHAP value (2.62), then cabin staff (0.80) and ground service (0.74).

**Complaint topics** (`topics.json`): BERTopic on a sample of 8,000 English negative reviews found 21
topics; 58.7% of the sample fell in none. The largest are about:

| topic | reviews in sample |
|---|---|
| paying for carry-on and checked bags | 334 |
| lost luggage | 302 |
| delays | 298 |
| refunds and cancellations | 282 |
| seats and paid seat selection | 246 |

## Retrieval: why BM25

Five methods over the full corpus, 50 hand-written queries, top 10 results
(`retrieval_comparison.json`). 44 queries are scored: 5 are meant to have no answer and one more had
nothing relevant in its pool. nDCG@10 has a 95% bootstrap interval.

| method | nDCG@10 | recall@10 | MRR | precision@10 | p50 latency | peak memory, query path |
|---|---|---|---|---|---|---|
| **BM25 (default)** | 0.640 (0.555 to 0.720) | 0.479 | 0.711 | 0.493 | 176 ms | 178 MB |
| dense (bge-small) | 0.500 (0.415 to 0.588) | 0.333 | 0.613 | 0.370 | 193 ms | 331 MB |
| hybrid (RRF) | 0.602 (0.523 to 0.679) | 0.442 | 0.668 | 0.457 | 195 ms | 330 MB |
| hybrid + rerank | 0.717 (0.638 to 0.789) | 0.535 | 0.826 | 0.559 | 830 ms | 606 MB |
| BM25 + rerank (`RAG_RERANK=1`) | 0.730 (0.647 to 0.804) | 0.561 | 0.864 | 0.570 | 741 ms | 489 MB |

**Decision.** Search with BM25 and do not load the dense model.

- BM25 beats dense: nDCG@10 +0.139 (0.050 to 0.229).
- Against hybrid the lead is small and not clearly real: +0.038, interval 0.000 to 0.075. BM25 wins
  the tie because it needs less memory.
- Reranking BM25 adds 0.090 (0.053 to 0.130), but it is off by default for memory and speed. On one
  thread with the memory arena off, it took 3,133 ms at p50 (`retrieval_lean_memory.json`), and the
  API reached 490 MB of Render's 512 MB (`api_memory.json`).
- Non-English questions fail on keywords (nDCG@10 0.165 over 5 queries, 0.790 with English
  translations), so the `/ask` planner writes the search query in English. `/search` does not
  translate.

**Limits of this comparison**

- Relevance was graded by one LLM (`gemini-3.5-flash-lite`) on 1,243 pooled pairs. No human graded
  them. A second LLM check of 20 pairs agreed on relevant or not in 85% (kappa 0.71,
  `retrieval_spotcheck.json`).
- Recall is relative to the pool: relevant reviews that no method found are not counted.
- The queries were written by the project itself, not taken from real users.
- 44 scored queries is a small sample, and the per-type groups are smaller.

The stages that produced it are in `evals/compare.py` (needs `.[serve,eval]`).

## Run it

Python 3.12 or newer.

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[serve,train]" pytest httpx ruff
cp .env.example .env                              # add GEMINI_API_KEY and/or GROQ_API_KEY

python -m airline_reviews.scrape_reviews          # source B
python -m airline_reviews.pipeline                # data/clean/reviews.parquet
python -m airline_reviews.models.baselines        # sentiment model
python -m airline_reviews.models.aspects          # aspect model
python -m airline_reviews.api.bundle build        # data/serving/
python -m airline_reviews.api                     # http://127.0.0.1:8000
```

Leave `QDRANT_URL` empty to search the local index that `bundle build` writes. To use Qdrant Cloud,
set it, index with `python -m dotenv run -- python -m airline_reviews.rag.index`, and name the
collection in `QDRANT_COLLECTION` (`rag.index` writes `reviews`; the deployed service reads
`reviews_eval`, the full corpus).

Checks: `ruff check src tests evals` and `pytest`.

## API

| endpoint | what it does |
|---|---|
| `GET /health` | which parts of the bundle and keys are present |
| `POST /predict` | sentiment and aspect ratings for up to 16 reviews |
| `GET /search` | BM25 keyword search with airline, cabin and date filters |
| `POST /ask` | routed question: cited answer from reviews, a read-only SQL result, or a refusal |
| `GET /trends` | per-airline aggregates, monthly share and yearly aspects |
| `GET /forecast` | three-month forecast where there is enough history |

Interactive docs are at `/docs`. Requests are rate limited, `/ask` more tightly and with a daily cap,
to stay inside the free language model quota. There is no authentication.

## Limits

- The two sources define the label differently, so their shares are not directly comparable.
- Source B shares cover only reviews from 2019-02-09 on.
- Only source B reviews have a source link, so only they show an excerpt. The local index holds only
  recent ones; the Cloud collection `reviews_eval` holds the full corpus.
- Search matches words. `/search` queries should be in English.
- Reviews are self-selected, so shares describe reviewers and not all passengers.
- Answer faithfulness has no published numbers yet.
- The served models are the TF-IDF baselines; the transformer below is trained but not deployed. No small-LLM fine-tune yet.

Deployment steps: [docs/DEPLOY.md](docs/DEPLOY.md).

## Multilingual transformer

`notebooks/colab/train_transformer.py` fine-tunes DistilBERT (multilingual) for sentiment and the six aspects. Full results: `reports/transformer.json`.

| Sentiment macro-F1 | n | Linear SVM | Transformer | Transformer int8 |
|---|---|---|---|---|
| A test | 15,345 | 0.940 | 0.942 | 0.942 |
| B external | 2,481 | 0.920 | 0.931 | 0.924 |

| Aspect MAE on A test | TF-IDF | Transformer int8 |
|---|---|---|
| value | 0.59 | 0.51 |
| ground_service | 0.62 | 0.49 |
| seat_comfort | 0.78 | 0.79 |
| food | 0.77 | 0.71 |

The service keeps the TF-IDF models: the sentiment gain is too small to justify a 135 MB model on a 512 MB host.
