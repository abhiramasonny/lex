# Caselaw Access Project Ingestion

Lex can pull public reporter archives from the Caselaw Access Project static
data site at `https://static.case.law/`.

The downloader is intentionally bounded by default. Use `--limit`,
`--start-volume`, or `--end-volume` while testing. A full reporter download
requires `--yes`.

## Commands

List available reporter slugs:

```bash
.venv/bin/python -m lex.ingest.cap list-reporters --with-metadata
```

List the first five U.S. Reports volumes:

```bash
.venv/bin/python -m lex.ingest.cap list-volumes us --limit 5
```

Estimate the first ten U.S. Reports archives:

```bash
.venv/bin/python -m lex.ingest.cap estimate us --limit 10 --verbose
```

Download one U.S. Reports volume:

```bash
.venv/bin/python -m lex.ingest.cap download us --limit 1 --hash
```

Download a bounded range:

```bash
.venv/bin/python -m lex.ingest.cap download us --start-volume 1 --end-volume 10 --hash
```

Download every volume for a reporter:

```bash
.venv/bin/python -m lex.ingest.cap download us --yes --hash
```

Archives are stored under `data/raw/cap/<reporter>/` and are ignored by git.
Each run writes a `manifest.json` with downloaded volume paths, source URLs,
byte counts, and optional SHA-256 hashes.

## Build the Local Search Index

Build or rebuild the local CAP index from downloaded archives:

```bash
.venv/bin/python -m lex.indexes.cap_vector build --rebuild --workers 8
```

For a small smoke test:

```bash
.venv/bin/python -m lex.indexes.cap_vector build --rebuild --limit-archives 1 --workers 4
```

Check index stats:

```bash
.venv/bin/python -m lex.indexes.cap_vector stats
```

Search the index directly:

```bash
.venv/bin/python -m lex.indexes.cap_vector search "statute of frauds Pennsylvania"
```

The Flask app uses the same index through the `cap_local` search target. The
index path is controlled by `CAP_INDEX_DB_PATH` in `.env`.

Use `--workers 1` for the old single-process path. Parallel builds use multiple
processes for unzip, JSON parsing, chunking, and vector preparation while keeping
SQLite writes single-process.
