import argparse
from pathlib import Path

from . import config


def prepare_nested_archives(dataset_root: Path | None = None) -> list[Path]:
    try:
        import py7zr
    except ImportError as exc:
        raise RuntimeError("py7zr is required to inspect nested 7z datasets. Install requirements.txt first.") from exc

    dataset_root = dataset_root or config.DATASET_DIR
    cache_root = config.DATA_CACHE_DIR
    cache_root.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    for archive_path in sorted(dataset_root.rglob("*.7z")):
        safe_stem = "".join(character if character.isalnum() or character in "-_" else "_" for character in archive_path.stem)
        target_dir = cache_root / safe_stem
        target_dir.mkdir(parents=True, exist_ok=True)
        with py7zr.SevenZipFile(archive_path, mode="r") as archive:
            names = archive.getnames()
            zip_members = [name for name in names if ".zip" in Path(name).name.lower() and not name.endswith("/")]
            if not zip_members:
                continue
            for member in zip_members:
                member_path = Path(member.replace("\\", "/"))
                if member_path.is_absolute() or ".." in member_path.parts:
                    raise ValueError(f"Unsafe archive member path: {member}")
                destination = target_dir / member_path
                if destination.exists() and destination.stat().st_size > 0:
                    extracted.append(destination)
                    continue
                cached_matches = [
                    path
                    for path in cache_root.rglob(member_path.name)
                    if path.is_file() and path.stat().st_size > 0
                ]
                if cached_matches:
                    destination = sorted(cached_matches, key=lambda path: len(path.parts))[0]
                    extracted.append(destination)
                    print(f"Reusing cached archive: {destination}", flush=True)
                    continue
                print(f"Extracting nested ZIP from {archive_path.name}; this may take several minutes...", flush=True)
                archive.extract(path=target_dir, targets=[member])
                extracted.append(destination)
                print(f"Extracted {destination} ({destination.stat().st_size / (1024 ** 3):.2f} GB)", flush=True)
    return extracted


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract only nested ZIP payloads from 7z dataset archives into data_cache.")
    parser.add_argument("--dataset-root", type=Path, default=config.DATASET_DIR)
    args = parser.parse_args()
    files = prepare_nested_archives(args.dataset_root)
    if not files:
        print("No nested ZIP payloads required extraction.")
    for path in files:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
