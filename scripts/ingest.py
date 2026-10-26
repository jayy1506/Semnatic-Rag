"""CLI script to ingest raw documents into FAISS and SQLite."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from tqdm import tqdm

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import config
from src.indexer import indexer
from src.db import db


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest documents into FAISS index and SQLite.")
    parser.add_argument(
        "--input-dir",
        type=str,
        default=str(config.raw_docs_dir),
        help="Directory containing documents to ingest",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=config.chunk_size,
        help="Chunk size in characters (default 500)",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=config.chunk_overlap,
        help="Chunk overlap in characters (default 100)",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Clear existing index and database before ingestion",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)

    if not input_dir.exists():
        print(f"[-] Error: Input directory does not exist: {input_dir}")
        sys.exit(1)

    if args.reset:
        print("[*] Resetting existing index and SQLite database...")
        indexer.reset()

    # Discover candidate files
    valid_extensions = {".txt", ".text", ".md", ".markdown", ".pdf"}
    files = [f for f in input_dir.iterdir() if f.is_file() and f.suffix.lower() in valid_extensions]
    files.sort(key=lambda x: x.name)

    print(f"[*] Found {len(files)} documents in {input_dir}")
    print(f"[*] Configuration: chunk_size={args.chunk_size}, chunk_overlap={args.chunk_overlap}")

    start_time = time.time()
    processed_docs = 0
    total_chunks_added = 0
    skipped_docs = 0

    for file_path in tqdm(files, desc="Ingesting Documents"):
        # Incremental check: skip if source already in database
        existing = db.get_document_by_source(file_path.name)
        if existing and not args.reset:
            skipped_docs += 1
            continue

        try:
            chunks_count = indexer.add_document(
                file_path=file_path,
                chunk_size=args.chunk_size,
                chunk_overlap=args.chunk_overlap,
            )
            processed_docs += 1
            total_chunks_added += chunks_count
        except Exception as e:
            print(f"\n[!] Failed to ingest {file_path.name}: {e}")

    elapsed = time.time() - start_time
    stats = db.get_stats()

    print("\n" + "=" * 60)
    print("[+] Ingestion Pipeline Complete!")
    print(f"    - Documents processed: {processed_docs} (Skipped: {skipped_docs})")
    print(f"    - Chunks added: {total_chunks_added}")
    print(f"    - Total documents in DB: {stats['document_count']}")
    print(f"    - Total chunks in DB: {stats['chunk_count']}")
    print(f"    - Total FAISS vectors: {indexer.total_vectors}")
    print(f"    - Ingestion wall time: {elapsed:.2f}s")
    print("=" * 60)


if __name__ == "__main__":
    main()
