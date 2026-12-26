# Deploy

One Render free web service (512 MB) serves the API and the dashboard. Nothing here has been run
against Render, Hugging Face or GitHub yet, and the Docker image has not been built (no Docker on the
development machine; the CI `image` job builds it).

## How the service gets data and models

`data/` is git-ignored. `python -m airline_reviews.api.bundle build` writes `data/serving/`:

| file | content |
|---|---|
| `sentiment.npz`, `aspects.npz` | the trained models as numpy arrays, checked against the originals |
| `reviews.parquet` | the table the SQL route queries; no review text or titles |
| `stats.json` | per-airline aggregates |
| `qdrant/` | local index of recent source B reviews, used only when `QDRANT_URL` is empty |

You upload that folder once to a **private Hugging Face dataset**. At start the container runs
`python -m airline_reviews.api --fetch`, which downloads it with `SERVING_REPO` and `HF_TOKEN` when the
folder is empty. A free Render instance loses its disk when it sleeps, so each cold start downloads again.
The BM25 model is already inside the image. The reranker, if switched on, downloads at first use.

## Steps

1. **Build the bundle** (after the pipeline and model training):
   `python -m airline_reviews.api.bundle build --index-limit 0`
   `--index-limit 0` leaves the local index out, because search uses Qdrant Cloud.
2. **Qdrant Cloud.** The service reads the collection `reviews_eval` (full corpus), set by
   `QDRANT_COLLECTION` in `render.yaml`. It already exists: do not delete or re-upload it. It has
   payload indexes on `airline`, `cabin` and `review_date`; sources are looked up by point id.
   To rebuild it on an empty cluster: `python -m evals.compare embed`, then
   `python -m evals.compare index` (needs `.[serve,eval]` and `QDRANT_URL`, `QDRANT_API_KEY` in `.env`).
3. **Upload the bundle** (needs a token with write access):
   ```bash
   hf auth login
   hf repo create <user>/airline-serving --repo-type dataset --private
   hf upload <user>/airline-serving data/serving . --repo-type dataset
   ```
4. **Push the branch** to GitHub, open a pull request, wait for CI (tests and image build), merge.
   `reports/forecast.json` must be committed: the image copies it.
5. **Render**: New > Blueprint > choose the repository (`render.yaml`). Enter:
   `GEMINI_API_KEY`, `GROQ_API_KEY`, `SERVING_REPO=<user>/airline-serving`, `HF_TOKEN` (a **read**
   token), `QDRANT_URL`, `QDRANT_API_KEY`, and optionally `GEMINI_MODELS`, `GROQ_MODELS` and the three
   `LANGFUSE_*` variables. `QDRANT_COLLECTION` is already set.
6. **Check** `https://<service>.onrender.com/health` returns `"status": "ok"`, then open the site and
   ask one question. Watch the memory graph in Render during that first question.

## Weekly check

`.github/workflows/weekly.yml` scrapes source B, rebuilds the clean table under the data contracts and
compares the last 90 days with earlier reviews. Drift shows as a warning on the run; a failed scrape,
a contract failure or more than 5% rejected rows fails it. It runs only from the default branch, and
the scraper has not yet been tried from a GitHub runner. It does not update the deployed bundle:
to refresh, repeat steps 1 to 3 and restart the service.

## Roll back

Render: redeploy an earlier deploy. Data: set `SERVING_REVISION` to an earlier commit of the dataset.

## Search settings

Search is BM25 only; the dense model is never loaded (the collection still stores dense vectors, which
`evals/compare.py` uses). `RAG_RERANK=1` adds a cross-encoder rerank. It is off by default: see Memory.

## Memory

API process peak working set on Windows, one user, Qdrant Cloud `reviews_eval`, Langfuse on
(`reports/api_memory.json`):

| step | hybrid (before) | BM25 (default) | BM25 + rerank |
|---|---|---|---|
| start | 184 MB | 183 MB | 183 MB |
| after `/predict` | 196 MB | 195 MB | 195 MB |
| after `/search` | 400 MB | 250 MB | 430 MB |
| after `/ask` | 433 MB | 312 MB | 490 MB |

Linux will differ and concurrent requests add to it. Keep rerank off on the 512 MB instance.
