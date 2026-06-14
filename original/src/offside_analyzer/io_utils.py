from __future__ import annotations

from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
MEDIA_EXTENSIONS = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def collect_media_files(source: Path) -> list[Path]:
    if source.is_file() and source.suffix.lower() in MEDIA_EXTENSIONS:
        return [source]
    if source.is_dir():
        files = [
            item
            for item in source.rglob("*")
            if item.is_file() and item.suffix.lower() in MEDIA_EXTENSIONS
        ]
        return sorted(files)
    return []


def safe_stem(path: Path) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in path.stem)
    return cleaned[:80] if cleaned else "media"
