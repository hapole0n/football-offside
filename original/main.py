from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from offside_analyzer.config import load_config, merge_cli_overrides
from offside_analyzer.io_utils import collect_media_files, ensure_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="YOLO11n football offside-risk analyzer for images and videos."
    )
    parser.add_argument(
        "--source",
        default="data/input",
        help="Path to image, video, or folder with media files.",
    )
    parser.add_argument(
        "--output",
        default="runs/offside_analysis",
        help="Folder where annotated results and summaries will be saved.",
    )
    parser.add_argument(
        "--config",
        default="config/default.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="YOLO model path/name, for example yolo11n.pt or models/yolo11n.pt.",
    )
    parser.add_argument(
        "--direction",
        choices=["left", "right"],
        default=None,
        help="Direction of attack in the image/video.",
    )
    parser.add_argument(
        "--attacking-team",
        choices=["auto", "team_a", "team_b"],
        default=None,
        help="Team treated as attacking side. Use auto first, then correct if needed.",
    )
    parser.add_argument(
        "--attacker-index",
        default=None,
        help="Player detection id used as potential receiver. Use auto or a number from annotated image.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=None,
        help="YOLO confidence threshold.",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=None,
        help="YOLO IoU threshold.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Device for inference, for example cpu, 0, cuda:0. Empty means Ultralytics default.",
    )
    parser.add_argument(
        "--frame-step",
        type=int,
        default=None,
        help="For videos: analyze every N-th frame.",
    )
    return parser


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    source = Path(args.source)
    if not source.is_absolute():
        source = PROJECT_ROOT / source

    media_files = collect_media_files(source)
    if not media_files:
        print(f"No images or videos found in: {source}")
        print("Put files into data/input or pass --source path/to/file_or_folder.")
        return 1

    config_path = (PROJECT_ROOT / args.config).resolve() if not Path(args.config).is_absolute() else Path(args.config)
    try:
        config = load_config(config_path)
    except RuntimeError as exc:
        print(str(exc))
        return 1
    config = merge_cli_overrides(config, args)

    output_dir = Path(args.output)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    ensure_dir(output_dir)

    try:
        from offside_analyzer.detector import YOLODetector
        from offside_analyzer.processor import process_image, process_video
    except ModuleNotFoundError as exc:
        print(f"Missing dependency: {exc.name}")
        print("Install project dependencies first: pip install -r requirements.txt")
        return 1

    model_path = str(config["model"]["path"])
    model_candidate = Path(model_path)
    if not model_candidate.is_absolute():
        local_model = PROJECT_ROOT / model_candidate
        if local_model.exists():
            model_path = str(local_model)

    try:
        detector = YOLODetector(
            model_path=model_path,
            confidence=float(config["model"]["confidence"]),
            iou=float(config["model"]["iou"]),
            device=config["model"].get("device"),
        )
    except RuntimeError as exc:
        print(str(exc))
        return 1

    all_rows: list[dict[str, Any]] = []
    print(f"Found {len(media_files)} media file(s). Results will be saved to: {output_dir}")

    for media_path in media_files:
        suffix = media_path.suffix.lower()
        if suffix in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            rows = process_image(media_path, output_dir, detector, config)
        else:
            rows = process_video(media_path, output_dir, detector, config)
        all_rows.extend(rows)

    write_csv(all_rows, output_dir / "summary.csv")
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(all_rows, handle, ensure_ascii=False, indent=2)

    print(f"Done. Summary: {output_dir / 'summary.csv'}")
    print(f"JSON summary: {output_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
