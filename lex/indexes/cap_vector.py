import argparse
import json
import math
import os
import re
import sqlite3
import sys
import time
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import blake2b
from pathlib import Path

CAP_STATIC_BASE_URL = "https://static.case.law"
DEFAULT_SOURCE_DIR = Path("data/raw/cap")
DEFAULT_DB_PATH = Path("data/indexes/cap/cap.sqlite3")
DEFAULT_CHUNK_CHARS = 5000
DEFAULT_VECTOR_DIMS = 2048
DEFAULT_MAX_RESULTS = 5
DEFAULT_FTS_CANDIDATES = 80
DEFAULT_INDEX_WORKERS = max(1, min(8, (os.cpu_count() or 2) - 1))

TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9']+|\d+")
FIELD_RE = re.compile(r"\b(?:caseName|court|dateFiled)\s*:\s*\(?\"?([^\"\)]*)\"?\)?")

STOPWORDS = {
    "a",
    "about",
    "after",
    "all",
    "also",
    "an",
    "and",
    "any",
    "are",
    "as",
    "at",
    "be",
    "because",
    "been",
    "before",
    "between",
    "but",
    "by",
    "can",
    "case",
    "cases",
    "court",
    "courts",
    "did",
    "do",
    "does",
    "explain",
    "for",
    "from",
    "had",
    "has",
    "have",
    "how",
    "in",
    "into",
    "is",
    "it",
    "its",
    "law",
    "legal",
    "local",
    "of",
    "on",
    "or",
    "over",
    "precedent",
    "precedents",
    "should",
    "that",
    "the",
    "their",
    "there",
    "this",
    "tell",
    "to",
    "under",
    "use",
    "using",
    "v",
    "vs",
    "was",
    "were",
    "what",
    "when",
    "where",
    "whether",
    "which",
    "who",
    "why",
    "with",
}


class CapIndexError(Exception):
    """
    Raised when the local CAP index is missing or cannot be queried.
    """


def connect(db_path: Path | str) -> sqlite3.Connection:
    connection = sqlite3.connect(str(db_path))
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute("PRAGMA temp_store=MEMORY")
    connection.execute("PRAGMA cache_size=-200000")
    connection.execute("PRAGMA mmap_size=1073741824")
    return connection


def initialize_schema(connection: sqlite3.Connection, rebuild: bool = False) -> None:
    if rebuild:
        connection.executescript("""
            DROP TABLE IF EXISTS chunk_fts;
            DROP TABLE IF EXISTS chunks;
            DROP TABLE IF EXISTS cases;
            DROP TABLE IF EXISTS index_metadata;
            """)

    connection.executescript("""
        CREATE TABLE IF NOT EXISTS index_metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS cases (
            id INTEGER PRIMARY KEY,
            cap_id TEXT,
            cap_path TEXT NOT NULL UNIQUE,
            reporter TEXT NOT NULL,
            volume TEXT NOT NULL,
            file_name TEXT NOT NULL,
            case_name TEXT NOT NULL,
            citation TEXT,
            court TEXT,
            jurisdiction TEXT,
            decision_date TEXT,
            source_url TEXT NOT NULL,
            word_count INTEGER DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY,
            case_id INTEGER NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
            chunk_index INTEGER NOT NULL,
            text TEXT NOT NULL,
            vector TEXT NOT NULL,
            token_count INTEGER NOT NULL,
            UNIQUE(case_id, chunk_index)
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(
            text,
            case_name,
            court,
            citation
        );

        CREATE INDEX IF NOT EXISTS idx_cases_reporter ON cases(reporter);
        CREATE INDEX IF NOT EXISTS idx_cases_name ON cases(case_name);
        CREATE INDEX IF NOT EXISTS idx_chunks_case ON chunks(case_id);
        """)
    connection.commit()


def tokenize(text: str) -> list[str]:
    tokens = []
    for match in TOKEN_RE.finditer(text.lower()):
        token = match.group(0).strip("'")
        if len(token) < 2 or token in STOPWORDS:
            continue
        tokens.append(token)
    return tokens


def stable_hash(term: str, dims: int) -> int:
    digest = blake2b(term.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % dims


def vectorize(text: str, dims: int = DEFAULT_VECTOR_DIMS) -> dict[int, float]:
    tokens = tokenize(text)
    terms = tokens[:]
    terms.extend(f"{left}_{right}" for left, right in zip(tokens, tokens[1:]))
    counts = Counter(stable_hash(term, dims) for term in terms)

    weighted = {index: 1.0 + math.log(count) for index, count in counts.items()}
    norm = math.sqrt(sum(weight * weight for weight in weighted.values()))
    if norm == 0:
        return {}

    return {index: weight / norm for index, weight in weighted.items()}


def serialize_vector(vector: dict[int, float]) -> str:
    return " ".join(f"{index}:{weight:.6f}" for index, weight in sorted(vector.items()))


def deserialize_vector(raw_vector: str) -> dict[int, float]:
    vector = {}
    if not raw_vector:
        return vector

    for pair in raw_vector.split():
        index, weight = pair.split(":", 1)
        vector[int(index)] = float(weight)

    return vector


def cosine_similarity(left: dict[int, float], right: dict[int, float]) -> float:
    if len(left) > len(right):
        left, right = right, left
    return sum(weight * right.get(index, 0.0) for index, weight in left.items())


def citation_for(case: dict) -> str:
    citations = case.get("citations") or []
    for citation in citations:
        if citation.get("type") == "official" and citation.get("cite"):
            return citation["cite"]
    for citation in citations:
        if citation.get("cite"):
            return citation["cite"]
    return ""


def case_text(case: dict) -> str:
    body = case.get("casebody") or {}
    parts = []

    if body.get("head_matter"):
        parts.append(body["head_matter"])

    for opinion in body.get("opinions") or []:
        label_parts = []
        if opinion.get("type"):
            label_parts.append(opinion["type"])
        if opinion.get("author"):
            label_parts.append(str(opinion["author"]))
        label = " ".join(label_parts).strip()
        text = opinion.get("text") or ""

        if label and text:
            parts.append(f"Opinion ({label}):\n{text}")
        elif text:
            parts.append(text)

    return "\n\n".join(part.strip() for part in parts if part and part.strip())


def chunk_text(text: str, max_chars: int = DEFAULT_CHUNK_CHARS) -> list[str]:
    text = re.sub(r"\n{3,}", "\n\n", text.strip())
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    chunks = []
    current = ""
    paragraphs = [paragraph.strip() for paragraph in re.split(r"\n{2,}", text)]

    for paragraph in paragraphs:
        if len(paragraph) > max_chars:
            words = paragraph.split()
            segment = ""
            for word in words:
                candidate = f"{segment} {word}".strip()
                if len(candidate) > max_chars and segment:
                    chunks.append(segment)
                    segment = word
                else:
                    segment = candidate
            if segment:
                paragraph_chunks = [segment]
            else:
                paragraph_chunks = []
        else:
            paragraph_chunks = [paragraph]

        for paragraph_chunk in paragraph_chunks:
            candidate = f"{current}\n\n{paragraph_chunk}".strip()
            if len(candidate) > max_chars and current:
                chunks.append(current)
                current = paragraph_chunk
            else:
                current = candidate

    if current:
        chunks.append(current)

    return chunks


def archive_records(zip_path: Path):
    reporter = zip_path.parent.name
    volume = zip_path.stem

    with zipfile.ZipFile(zip_path) as archive:
        for member in sorted(archive.namelist()):
            if not member.startswith("json/") or not member.endswith(".json"):
                continue

            with archive.open(member) as handle:
                case = json.loads(handle.read().decode("utf-8"))

            file_name = case.get("file_name") or Path(member).stem
            source_url = f"{CAP_STATIC_BASE_URL}/{reporter}/{volume}/cases/{file_name}.json"
            text = case_text(case)

            if not text:
                continue

            yield {
                "cap_id": str(case.get("id") or ""),
                "cap_path": f"{reporter}/{volume}/{file_name}",
                "reporter": reporter,
                "volume": volume,
                "file_name": file_name,
                "case_name": case.get("name_abbreviation") or case.get("name") or "Unknown",
                "citation": citation_for(case),
                "court": (case.get("court") or {}).get("name") or "",
                "jurisdiction": (case.get("jurisdiction") or {}).get("name_long") or "",
                "decision_date": case.get("decision_date") or "",
                "source_url": source_url,
                "word_count": (case.get("analysis") or {}).get("word_count") or 0,
                "text": text,
            }


def prepare_case(
    record: dict,
    chunk_chars: int,
    vector_dims: int,
) -> dict:
    chunks = []

    for index, text in enumerate(chunk_text(record["text"], max_chars=chunk_chars)):
        vector = vectorize(
            " ".join(
                [
                    record["case_name"],
                    record["citation"],
                    record["court"],
                    record["jurisdiction"],
                    text,
                ]
            ),
            dims=vector_dims,
        )
        if not vector:
            continue

        chunks.append(
            {
                "chunk_index": index,
                "text": text,
                "vector": serialize_vector(vector),
                "token_count": len(tokenize(text)),
            }
        )

    return {
        "case": {
            "cap_id": record["cap_id"],
            "cap_path": record["cap_path"],
            "reporter": record["reporter"],
            "volume": record["volume"],
            "file_name": record["file_name"],
            "case_name": record["case_name"],
            "citation": record["citation"],
            "court": record["court"],
            "jurisdiction": record["jurisdiction"],
            "decision_date": record["decision_date"],
            "source_url": record["source_url"],
            "word_count": record["word_count"],
        },
        "chunks": chunks,
    }


def prepare_archive(
    zip_path: str,
    chunk_chars: int,
    vector_dims: int,
) -> tuple[str, list[dict]]:
    archive_path = Path(zip_path)
    prepared_cases = [
        prepare_case(record, chunk_chars=chunk_chars, vector_dims=vector_dims)
        for record in archive_records(archive_path)
    ]
    return (zip_path, prepared_cases)


def insert_prepared_case(connection: sqlite3.Connection, prepared: dict) -> tuple[int, int]:
    case = prepared["case"]
    cursor = connection.execute(
        """
        INSERT OR IGNORE INTO cases (
            cap_id,
            cap_path,
            reporter,
            volume,
            file_name,
            case_name,
            citation,
            court,
            jurisdiction,
            decision_date,
            source_url,
            word_count
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            case["cap_id"],
            case["cap_path"],
            case["reporter"],
            case["volume"],
            case["file_name"],
            case["case_name"],
            case["citation"],
            case["court"],
            case["jurisdiction"],
            case["decision_date"],
            case["source_url"],
            case["word_count"],
        ),
    )

    if cursor.rowcount == 0:
        return (0, 0)

    case_id = cursor.lastrowid
    chunk_count = 0

    for chunk in prepared["chunks"]:
        chunk_cursor = connection.execute(
            """
            INSERT INTO chunks (case_id, chunk_index, text, vector, token_count)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                case_id,
                chunk["chunk_index"],
                chunk["text"],
                chunk["vector"],
                chunk["token_count"],
            ),
        )
        chunk_id = chunk_cursor.lastrowid
        connection.execute(
            """
            INSERT INTO chunk_fts (rowid, text, case_name, court, citation)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                chunk_id,
                chunk["text"],
                case["case_name"],
                case["court"],
                case["citation"],
            ),
        )
        chunk_count += 1

    return (1, chunk_count)


def insert_case(
    connection: sqlite3.Connection,
    record: dict,
    chunk_chars: int,
    vector_dims: int,
) -> tuple[int, int]:
    prepared = prepare_case(record, chunk_chars=chunk_chars, vector_dims=vector_dims)
    return insert_prepared_case(connection, prepared)


def build_index(
    source_dir: Path,
    db_path: Path,
    rebuild: bool = False,
    limit_archives: int | None = None,
    chunk_chars: int = DEFAULT_CHUNK_CHARS,
    vector_dims: int = DEFAULT_VECTOR_DIMS,
    workers: int = 1,
) -> dict:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    source_dir = source_dir.expanduser()
    archives = sorted(source_dir.glob("*/*.zip"))

    if limit_archives is not None:
        archives = archives[:limit_archives]

    if not archives:
        raise CapIndexError(f"No CAP .zip archives found under {source_dir}.")

    connection = connect(db_path)
    initialize_schema(connection, rebuild=rebuild)

    indexed_cases = 0
    indexed_chunks = 0
    started_at = time.time()

    try:
        if workers <= 1:
            for archive_index, archive_path in enumerate(archives, start=1):
                archive_cases = 0
                archive_chunks = 0

                for record in archive_records(archive_path):
                    case_count, chunk_count = insert_case(
                        connection,
                        record,
                        chunk_chars=chunk_chars,
                        vector_dims=vector_dims,
                    )
                    archive_cases += case_count
                    archive_chunks += chunk_count

                connection.commit()
                indexed_cases += archive_cases
                indexed_chunks += archive_chunks
                print(
                    f"[{archive_index}/{len(archives)}] {archive_path}: "
                    f"{archive_cases} cases, {archive_chunks} chunks"
                )
        else:
            print(f"Preparing archives with {workers} worker processes")
            with ProcessPoolExecutor(max_workers=workers) as executor:
                futures = {
                    executor.submit(
                        prepare_archive,
                        str(archive_path),
                        chunk_chars,
                        vector_dims,
                    ): archive_path
                    for archive_path in archives
                }

                for archive_index, future in enumerate(as_completed(futures), start=1):
                    archive_path = futures[future]
                    _, prepared_cases = future.result()
                    archive_cases = 0
                    archive_chunks = 0

                    for prepared in prepared_cases:
                        case_count, chunk_count = insert_prepared_case(connection, prepared)
                        archive_cases += case_count
                        archive_chunks += chunk_count

                    connection.commit()
                    indexed_cases += archive_cases
                    indexed_chunks += archive_chunks
                    print(
                        f"[{archive_index}/{len(archives)}] {archive_path}: "
                        f"{archive_cases} cases, {archive_chunks} chunks"
                    )

        connection.execute(
            """
            INSERT OR REPLACE INTO index_metadata (key, value)
            VALUES ('vector_dims', ?), ('chunk_chars', ?), ('updated_at', ?)
            """,
            (str(vector_dims), str(chunk_chars), str(int(time.time()))),
        )
        connection.commit()
    finally:
        connection.close()

    return {
        "archives": len(archives),
        "cases": indexed_cases,
        "chunks": indexed_chunks,
        "workers": workers,
        "seconds": round(time.time() - started_at, 2),
    }


def metadata_value(connection: sqlite3.Connection, key: str, default: str) -> str:
    try:
        row = connection.execute(
            "SELECT value FROM index_metadata WHERE key = ?",
            (key,),
        ).fetchone()
    except sqlite3.OperationalError:
        return default
    return row["value"] if row else default


def fts_query_for(search_statement: str) -> str:
    expanded = FIELD_RE.sub(lambda match: f" {match.group(1)} ", search_statement)
    tokens = []
    for token in tokenize(expanded):
        if token in {"and", "or", "not", "to"}:
            continue
        if token not in tokens:
            tokens.append(token)
        if len(tokens) >= 16:
            break

    return " ".join(tokens)


def fallback_fts_query_for(search_statement: str) -> str:
    query = fts_query_for(search_statement)
    if not query:
        return ""

    return " OR ".join(query.split())


def search_index(
    search_statement: str,
    db_path: Path | str = DEFAULT_DB_PATH,
    max_results: int = DEFAULT_MAX_RESULTS,
    fts_candidates: int = DEFAULT_FTS_CANDIDATES,
) -> list[dict]:
    db_path = Path(db_path).expanduser()

    if not db_path.exists():
        raise CapIndexError(
            f"CAP index does not exist at {db_path}. "
            "Run: python -m lex.indexes.cap_vector build --rebuild"
        )

    connection = connect(db_path)
    vector_dims = int(metadata_value(connection, "vector_dims", str(DEFAULT_VECTOR_DIMS)))
    query_vector = vectorize(search_statement, dims=vector_dims)
    fts_query = fts_query_for(search_statement)

    if not query_vector or not fts_query:
        connection.close()
        return []

    rows = candidate_rows(connection, fts_query, fts_candidates)

    if not rows:
        fallback_query = fallback_fts_query_for(search_statement)
        if fallback_query and fallback_query != fts_query:
            rows = candidate_rows(connection, fallback_query, fts_candidates)

    best_by_case = {}
    for row in rows:
        vector = deserialize_vector(row["vector"])
        score = cosine_similarity(query_vector, vector)
        case_id = row["case_id"]

        if case_id not in best_by_case or score > best_by_case[case_id]["score"]:
            best_by_case[case_id] = {"row": row, "score": score}

    ranked = sorted(best_by_case.values(), key=lambda item: item["score"], reverse=True)
    ranked = hydrate_result_text(connection, ranked[:max_results])
    connection.close()
    return [
        format_result(index + 1, item["row"], item["score"]) for index, item in enumerate(ranked)
    ]


def candidate_rows(
    connection: sqlite3.Connection,
    fts_query: str,
    fts_candidates: int,
) -> list[dict]:
    try:
        rows = connection.execute(
            """
            WITH candidates AS (
                SELECT rowid
                FROM chunk_fts
                WHERE chunk_fts MATCH ?
                ORDER BY bm25(chunk_fts)
                LIMIT ?
            )
            SELECT
                chunks.id AS chunk_id,
                chunks.vector,
                chunks.token_count,
                cases.id AS case_id,
                cases.case_name,
                cases.citation,
                cases.court,
                cases.jurisdiction,
                cases.decision_date,
                cases.source_url
            FROM candidates
            JOIN chunks ON chunks.id = candidates.rowid
            JOIN cases ON cases.id = chunks.case_id
            """,
            (fts_query, fts_candidates),
        ).fetchall()
    except sqlite3.OperationalError:
        return []

    return [dict(row) for row in rows]


def hydrate_result_text(connection: sqlite3.Connection, ranked: list[dict]) -> list[dict]:
    if not ranked:
        return ranked

    chunk_ids = [item["row"]["chunk_id"] for item in ranked]
    placeholders = ",".join("?" for _ in chunk_ids)
    rows = connection.execute(
        f"SELECT id, text FROM chunks WHERE id IN ({placeholders})",
        chunk_ids,
    ).fetchall()
    text_by_id = {row["id"]: row["text"] for row in rows}

    for item in ranked:
        item["row"]["text"] = text_by_id.get(item["row"]["chunk_id"], "")

    return ranked


def format_result(index: int, row: sqlite3.Row, score: float) -> dict:
    year = row["decision_date"][:4] if row["decision_date"] else "n.d."
    citation = f", {row['citation']}" if row["citation"] else ""
    court = row["court"] or row["jurisdiction"] or "Unknown court"
    case_name = row["case_name"] or "Unknown"

    return {
        "id": row["chunk_id"],
        "case_name": case_name,
        "court": court,
        "absolute_url": row["source_url"],
        "status": f"local CAP score {score:.3f}",
        "score": score,
        "date_filed": row["decision_date"] or "",
        "text": row["text"],
        "prompt_text": (
            f"[{index}] {case_name} ({year}) {court}{citation}, "
            f"as sourced from {row['source_url']}:"
        ),
        "ui_text": f"[{index}] {case_name} ({year}){citation}, {court}",
        "ui_url": row["source_url"],
    }


def index_stats(db_path: Path | str = DEFAULT_DB_PATH) -> dict:
    db_path = Path(db_path).expanduser()
    if not db_path.exists():
        raise CapIndexError(f"CAP index does not exist at {db_path}.")

    connection = connect(db_path)
    initialize_schema(connection, rebuild=False)
    stats = {
        "db_path": str(db_path),
        "cases": connection.execute("SELECT COUNT(*) FROM cases").fetchone()[0],
        "chunks": connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0],
        "reporters": connection.execute("SELECT COUNT(DISTINCT reporter) FROM cases").fetchone()[0],
        "updated_at": metadata_value(connection, "updated_at", ""),
        "vector_dims": metadata_value(connection, "vector_dims", str(DEFAULT_VECTOR_DIMS)),
        "chunk_chars": metadata_value(connection, "chunk_chars", str(DEFAULT_CHUNK_CHARS)),
    }
    connection.close()
    return stats


def command_build(args) -> int:
    summary = build_index(
        source_dir=Path(args.source),
        db_path=Path(args.db),
        rebuild=args.rebuild,
        limit_archives=args.limit_archives,
        chunk_chars=args.chunk_chars,
        vector_dims=args.vector_dims,
        workers=args.workers,
    )
    print(json.dumps(summary, indent=2))
    return 0


def command_search(args) -> int:
    results = search_index(
        args.query,
        db_path=Path(args.db),
        max_results=args.max_results,
        fts_candidates=args.fts_candidates,
    )
    print(json.dumps(results, indent=2))
    return 0


def command_stats(args) -> int:
    print(json.dumps(index_stats(Path(args.db)), indent=2))
    return 0


def env_default_path(name: str, fallback: Path) -> str:
    return os.environ.get(name, str(fallback))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m lex.indexes.cap_vector",
        description="Build and query the local CAP vector index.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    build = subparsers.add_parser("build", help="Index downloaded CAP zip archives.")
    build.add_argument(
        "--source",
        default=env_default_path("CAP_INDEX_SOURCE_DIR", DEFAULT_SOURCE_DIR),
    )
    build.add_argument("--db", default=env_default_path("CAP_INDEX_DB_PATH", DEFAULT_DB_PATH))
    build.add_argument("--rebuild", action="store_true", help="Drop and rebuild the index first.")
    build.add_argument("--limit-archives", type=int, help="Only index the first N archives.")
    build.add_argument("--chunk-chars", type=int, default=DEFAULT_CHUNK_CHARS)
    build.add_argument("--vector-dims", type=int, default=DEFAULT_VECTOR_DIMS)
    build.add_argument(
        "--workers",
        type=int,
        default=int(os.environ.get("CAP_INDEX_WORKERS", str(DEFAULT_INDEX_WORKERS))),
        help="Worker processes for unzip, JSON parsing, chunking, and vector prep.",
    )
    build.set_defaults(func=command_build)

    search = subparsers.add_parser("search", help="Search the local CAP vector index.")
    search.add_argument("query")
    search.add_argument("--db", default=env_default_path("CAP_INDEX_DB_PATH", DEFAULT_DB_PATH))
    search.add_argument("--max-results", type=int, default=DEFAULT_MAX_RESULTS)
    search.add_argument("--fts-candidates", type=int, default=DEFAULT_FTS_CANDIDATES)
    search.set_defaults(func=command_search)

    stats = subparsers.add_parser("stats", help="Show local CAP index stats.")
    stats.add_argument("--db", default=env_default_path("CAP_INDEX_DB_PATH", DEFAULT_DB_PATH))
    stats.set_defaults(func=command_stats)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        return args.func(args)
    except CapIndexError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
