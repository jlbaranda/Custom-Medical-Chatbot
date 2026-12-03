"""Build native PubMedBERT embeddings from existing corpus chunks."""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from retrieval.pubmedbert import build_index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=int(os.environ.get("MEDICAL_EMBED_BATCH_SIZE", "8")))
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    try:
        build_index(batch_size=args.batch_size, device=args.device)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"Native index build stopped: {exc}\n")


if __name__ == "__main__":
    main()
