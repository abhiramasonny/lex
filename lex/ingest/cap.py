import argparse
import hashlib
import json
import re
import shutil
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen

CAP_BASE_URL = "https://static.case.law/"
DEFAULT_OUTPUT_DIR = Path("data/raw/cap")
USER_AGENT = "lex-cap-ingest/0.1"


class CapError(Exception):
    """
    Raised when CAP metadata or downloads cannot be fetched safely.
    """


def fetch_bytes(url: str, timeout: int = 30) -> bytes:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=timeout) as response:
        return response.read()


def fetch_text(url: str, timeout: int = 30) -> str:
    return fetch_bytes(url, timeout=timeout).decode("utf-8", errors="replace")


def fetch_json(url: str, timeout: int = 30):
    return json.loads(fetch_text(url, timeout=timeout))


def iter_links(html: str) -> list[str]:
    return re.findall(r"""href=["']([^"']+)["']""", html)


def reporter_url(reporter: str) -> str:
    return urljoin(CAP_BASE_URL, f"{reporter.strip('/')}/")


def format_url(reporter: str, volume: str, archive_format: str) -> str:
    suffix = f".{archive_format}"
    return urljoin(reporter_url(reporter), f"{volume}{suffix}")


def safe_reporter_slug(value: str) -> str:
    slug = value.strip().strip("/")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", slug):
        raise CapError(f"Invalid reporter slug: {value}")
    return slug


def list_reporter_slugs() -> list[str]:
    html = fetch_text(CAP_BASE_URL)
    reporters = []

    for link in iter_links(html):
        if not link.endswith("/"):
            continue
        parsed = urlparse(link)
        slug = parsed.path.strip("/") if parsed.scheme else link.strip("/")
        if slug in {"..", "."}:
            continue
        if re.fullmatch(r"[A-Za-z0-9_.-]+", slug):
            reporters.append(slug)

    return sorted(set(reporters))


def load_reporters_metadata() -> dict:
    raw_metadata = fetch_json(urljoin(CAP_BASE_URL, "ReportersMetadata.json"))

    if isinstance(raw_metadata, list):
        return {
            reporter["slug"]: reporter
            for reporter in raw_metadata
            if isinstance(reporter, dict) and reporter.get("slug")
        }

    return raw_metadata


def list_volumes(reporter: str, archive_format: str = "zip") -> list[str]:
    reporter = safe_reporter_slug(reporter)
    html = fetch_text(reporter_url(reporter))
    suffix = f".{archive_format}"
    volumes = []

    for link in iter_links(html):
        if not link.endswith(suffix):
            continue
        filename = link.rsplit("/", 1)[-1]
        volume = filename[: -len(suffix)]
        if re.fullmatch(r"[A-Za-z0-9_.-]+", volume):
            volumes.append(volume)

    def volume_key(value: str):
        return (0, int(value)) if value.isdigit() else (1, value)

    return sorted(set(volumes), key=volume_key)


def selected_volumes(
    volumes: list[str],
    start_volume: str | None,
    end_volume: str | None,
    limit: int | None,
) -> list[str]:
    selected = volumes

    if start_volume is not None:
        if start_volume not in selected:
            raise CapError(f"Start volume {start_volume!r} is not available.")
        selected = selected[selected.index(start_volume) :]

    if end_volume is not None:
        if end_volume not in selected:
            raise CapError(f"End volume {end_volume!r} is not available.")
        selected = selected[: selected.index(end_volume) + 1]

    if limit is not None:
        selected = selected[:limit]

    return selected


def remote_size(url: str, timeout: int = 30) -> int | None:
    request = Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    try:
        with urlopen(request, timeout=timeout) as response:
            length = response.headers.get("Content-Length")
            return int(length) if length else None
    except (HTTPError, URLError, TimeoutError):
        return None


def human_size(num_bytes: int | None) -> str:
    if num_bytes is None:
        return "unknown"

    units = ["B", "KB", "MB", "GB", "TB"]
    size = float(num_bytes)

    for unit in units:
        if size < 1024 or unit == units[-1]:
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024

    return f"{num_bytes} B"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, destination: Path, overwrite: bool = False) -> tuple[str, int]:
    if destination.exists() and destination.stat().st_size > 0 and not overwrite:
        return ("skipped", destination.stat().st_size)

    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_destination = destination.with_suffix(destination.suffix + ".part")

    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=60) as response:
        with temp_destination.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)

    temp_destination.replace(destination)
    return ("downloaded", destination.stat().st_size)


def write_manifest(
    output_dir: Path,
    reporter: str,
    archive_format: str,
    entries: list[dict],
) -> Path:
    manifest_path = output_dir / reporter / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source": CAP_BASE_URL,
        "reporter": reporter,
        "format": archive_format,
        "generated_at": int(time.time()),
        "entries": entries,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def require_bounded_download(args, volume_count: int) -> None:
    bounded = args.limit is not None or args.start_volume is not None or args.end_volume is not None
    if not bounded and not args.yes:
        raise CapError(
            f"{args.reporter} has {volume_count} {args.format} volumes. "
            "Pass --limit/--start-volume/--end-volume, or pass --yes for the full reporter."
        )


def command_list_reporters(args) -> int:
    slugs = list_reporter_slugs()
    metadata = {}

    if args.with_metadata:
        metadata = load_reporters_metadata()

    for slug in slugs:
        if metadata.get(slug):
            report = metadata[slug]
            full_name = report.get("full_name") or report.get("name") or ""
            years = report.get("start_year"), report.get("end_year")
            print(f"{slug}\t{full_name}\t{years[0] or '?'}-{years[1] or '?'}")
        else:
            print(slug)

    return 0


def command_list_volumes(args) -> int:
    volumes = selected_volumes(
        list_volumes(args.reporter, args.format),
        args.start_volume,
        args.end_volume,
        args.limit,
    )

    for volume in volumes:
        print(volume)

    return 0


def command_estimate(args) -> int:
    reporter = safe_reporter_slug(args.reporter)
    volumes = list_volumes(reporter, args.format)
    selected = selected_volumes(volumes, args.start_volume, args.end_volume, args.limit)
    total = 0
    unknown_count = 0

    print(f"Reporter: {reporter}")
    print(f"Volumes: {len(selected)} selected of {len(volumes)} available")

    for volume in selected:
        url = format_url(reporter, volume, args.format)
        size = remote_size(url)
        if size is None:
            unknown_count += 1
        else:
            total += size
        if args.verbose:
            print(f"{volume}\t{human_size(size)}\t{url}")

    print(f"Estimated download size: {human_size(total)}")
    if unknown_count:
        print(f"Volumes with unknown size: {unknown_count}")

    return 0


def command_download(args) -> int:
    reporter = safe_reporter_slug(args.reporter)
    volumes = list_volumes(reporter, args.format)
    require_bounded_download(args, len(volumes))

    selected = selected_volumes(volumes, args.start_volume, args.end_volume, args.limit)
    output_dir = Path(args.output).expanduser()
    entries = []

    print(f"Reporter: {reporter}")
    print(f"Downloading {len(selected)} of {len(volumes)} available {args.format} volumes")
    print(f"Output: {output_dir.resolve()}")

    for index, volume in enumerate(selected, start=1):
        url = format_url(reporter, volume, args.format)
        destination = output_dir / reporter / f"{volume}.{args.format}"
        status, size = download_file(url, destination, overwrite=args.overwrite)
        digest = sha256_file(destination) if args.hash else None
        entry = {
            "volume": volume,
            "url": url,
            "path": str(destination),
            "status": status,
            "bytes": size,
        }
        if digest:
            entry["sha256"] = digest
        entries.append(entry)
        print(f"[{index}/{len(selected)}] {status}: {volume}.{args.format} ({human_size(size)})")

    manifest_path = write_manifest(output_dir, reporter, args.format, entries)
    print(f"Manifest: {manifest_path}")

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m lex.ingest.cap",
        description="Download public Caselaw Access Project reporter archives.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    reporters = subparsers.add_parser("list-reporters", help="List available CAP reporter slugs.")
    reporters.add_argument("--with-metadata", action="store_true", help="Include names and years.")
    reporters.set_defaults(func=command_list_reporters)

    def add_volume_selection_arguments(command):
        command.add_argument(
            "reporter",
            help="CAP reporter slug, for example: us, f2d, cal-app-3d.",
        )
        command.add_argument(
            "--format",
            choices=["zip", "tar"],
            default="zip",
            help="Archive format to use.",
        )
        command.add_argument("--start-volume", help="Start at this volume identifier.")
        command.add_argument("--end-volume", help="Stop at this volume identifier.")
        command.add_argument("--limit", type=int, help="Limit the number of volumes.")

    volumes = subparsers.add_parser("list-volumes", help="List archive volumes for a reporter.")
    add_volume_selection_arguments(volumes)
    volumes.set_defaults(func=command_list_volumes)

    estimate = subparsers.add_parser("estimate", help="Estimate selected archive download size.")
    add_volume_selection_arguments(estimate)
    estimate.add_argument("--verbose", action="store_true", help="Print per-volume sizes.")
    estimate.set_defaults(func=command_estimate)

    download = subparsers.add_parser("download", help="Download selected reporter archives.")
    add_volume_selection_arguments(download)
    download.add_argument("--output", default=str(DEFAULT_OUTPUT_DIR), help="Output directory.")
    download.add_argument("--overwrite", action="store_true", help="Replace existing archives.")
    download.add_argument("--hash", action="store_true", help="Record local sha256 hashes.")
    download.add_argument(
        "--yes",
        action="store_true",
        help="Allow an unbounded full-reporter download.",
    )
    download.set_defaults(func=command_download)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        return args.func(args)
    except CapError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
