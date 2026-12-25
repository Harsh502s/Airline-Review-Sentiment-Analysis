"""Run the API: python -m airline_reviews.api [--fetch].

Reads .env for local runs; real environment variables win. --fetch first downloads
the serving bundle from the Hugging Face repo in SERVING_REPO if it is missing.
"""
import argparse
import os

import uvicorn
from dotenv import find_dotenv, load_dotenv


def main() -> None:
    """Load .env, optionally fetch the bundle, then serve."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    load_dotenv(find_dotenv(usecwd=True))
    if args.fetch:
        from airline_reviews.api.bundle import fetch

        fetch()
    # One worker: the local Qdrant store allows a single process, and memory is tight.
    uvicorn.run("airline_reviews.api.app:create_app", factory=True,
                host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "8000")))


if __name__ == "__main__":
    main()
