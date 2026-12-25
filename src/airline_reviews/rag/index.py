"""Index the clean table: python -m airline_reviews.rag.index [--limit N]."""
import argparse

import pandas as pd

from airline_reviews.rag.embed import FastEmbedder
from airline_reviews.rag.store import Store, client_from_env


def main() -> None:
    """Load the parquet file and upsert it into Qdrant."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--input", default="data/clean/reviews.parquet")
    parser.add_argument("--limit", type=int, help="index only the newest N reviews")
    args = parser.parse_args()
    df = pd.read_parquet(args.input)
    if args.limit:
        df = df.sort_values("review_date", ascending=False).head(args.limit)
    store = Store(client_from_env(), FastEmbedder())
    print(f"indexed {store.index(df)} chunks from {len(df)} reviews")


if __name__ == "__main__":
    main()
