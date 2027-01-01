"""Command line: check a picture, make simulated pictures, repeat the measurements."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from . import __version__, pitch
from .calibration import CalibrationError
from .check import check
from .detect import ColourDetector, Detector, FileDetector, OnnxDetector, UltralyticsDetector


def read(path: str) -> np.ndarray:
    im = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR) if Path(path).is_file() else None
    if im is None:
        raise SystemExit(f"offside: cannot read the picture {path}")
    return im[..., ::-1].copy()


def write(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".png", rgb[..., ::-1])
    if not ok:
        raise SystemExit(f"offside: cannot write {path}")
    path.write_bytes(buf.tobytes())


def parse_points(items: list[str]) -> dict[str, tuple[float, float]]:
    """name=u,v"""
    out = {}
    for item in items:
        try:
            name, uv = item.split("=")
            u, v = uv.split(",")
            out[name.strip()] = (float(u), float(v))
        except ValueError as e:
            raise SystemExit(f"offside: a point looks like corner-far=812,340, not {item!r}") from e
    return out


def _detector(a: argparse.Namespace) -> Detector:
    if a.boxes:
        return FileDetector(a.boxes)
    if a.model:
        return OnnxDetector(a.model) if a.model.endswith(".onnx") else UltralyticsDetector(a.model)
    return ColourDetector()


def cmd_check(a: argparse.Namespace) -> int:
    rgb = read(a.picture)
    try:
        r = check(
            rgb,
            points=parse_points(a.points) if a.points else None,
            detector=_detector(a),
            attack=a.attack,
            team=a.team,
            player=a.player,
            unseen=a.unseen,
            sigma_px=a.sigma,
        )
    except (CalibrationError, ValueError) as e:
        print(f"cannot tell: {e}")
        return 2
    d = r.as_dict()
    if a.json:
        print(json.dumps(d, indent=1))
    else:
        print(f"{d['decision']}: {d['reason']}")
        if d["margin_cm"] is not None:
            side = "ahead of" if d["margin_cm"] > 0 else "behind"
            print(f"{abs(d['margin_cm']):.0f} cm {side} the {d['line']}, error {d['error_95_cm']:.0f} cm (95 %)")
        if d["line_to_goal_m"] is not None:
            print(f"offside line {d['line_to_goal_m']:.1f} m from the goal line")
        c = d["calibration"]
        ball = "found" if d["ball_found"] else "not found"
        print(
            f"pitch from {c['source']}, {c['rms_px']:.1f} px off on average, {len(d['players'])} players, ball {ball}"
        )
    if a.out:
        write(Path(a.out), r.picture(rgb))
        print(f"picture: {a.out}", file=sys.stderr)
    return 0


def cmd_points(a: argparse.Namespace) -> int:
    print("far and near are seen from the camera. Metres to the goal line and from the near touchline.")
    for k, (x, y) in pitch.POINTS.items():
        print(f"{k:16}{pitch.LENGTH - x:7.2f}{y:7.2f}")
    return 0


def cmd_simulate(a: argparse.Namespace) -> int:
    from .draw import frame
    from .scene import random_scene
    from .study import view

    rng = np.random.default_rng(a.seed)
    for i in range(a.count):
        s = random_scene(rng, float(rng.uniform(-1.5, 1.5)))
        cam = view(s, float(rng.uniform(-30, 30)) if a.angle is None else a.angle, rng, size=(1280, 720))
        out = Path(a.out) / f"scene_{i:02d}.png"
        write(out, frame(s, cam))
        t = s.truth
        out.with_suffix(".json").write_text(
            json.dumps({"decision": t.verdict.value, "margin_cm": round(100 * t.margin.metres, 1), "line": t.line})
        )
        print(f"{out}: truth {t.verdict.value}, {100 * t.margin.metres:+.0f} cm")
    return 0


def cmd_study(a: argparse.Namespace) -> int:
    from .study import full

    out = Path(a.out)
    d = json.loads(out.read_text()) if a.only and out.exists() else {"seconds": {}}
    new = full(Path(a.root), a.scale, a.only)
    d = {**d, **new, "seconds": {**d["seconds"], **new["seconds"]}}
    out.write_text(json.dumps(d, indent=1) + "\n")
    if "decisions" not in d:
        return 0
    q = d["decisions"]
    v = q["this_version"]
    print(f"{q['situations']} situations: right {v['right']:.1%}, open {v['open']:.1%}, wrong {v['wrong']:.2%}")
    print(f"error of the lead: median {q['error']['median_cm']} cm, 95 % below {q['error']['p95_cm']} cm")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="offside", description="Offside line in perspective, with an error margin.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(required=True)

    c = sub.add_parser("check", help="judge one picture taken in the moment of the pass")
    c.add_argument("picture")
    c.add_argument(
        "--points",
        nargs="+",
        metavar="NAME=U,V",
        help="pixels of at least four named points, instead of the search for lines",
    )
    c.add_argument(
        "--attack", choices=["right", "left"], default="right", help="side of the picture with the attacked goal"
    )
    c.add_argument(
        "--team", help="attacking team, 1 (more players in the picture) or 2; without it the team at the ball"
    )
    c.add_argument(
        "--player", type=int, help="number of the attacker from --json; without it the one closest to the goal line"
    )
    c.add_argument(
        "--unseen",
        type=int,
        help="opponents closer to the goal line than the attacker that are outside the picture or were not found",
    )
    c.add_argument("--model", help="YOLO model, .onnx or .pt; without it the detector for drawn pictures")
    c.add_argument("--boxes", help="JSON file with boxes instead of a detector")
    c.add_argument("--sigma", type=float, default=1.5, help="how exact boxes and clicks are, in pixels")
    c.add_argument("--out", help="write the picture with the line here")
    c.add_argument("--json", action="store_true")
    c.set_defaults(run=cmd_check)

    sub.add_parser("points", help="names of the points for --points").set_defaults(run=cmd_points)

    s = sub.add_parser("simulate", help="draw situations with a known answer")
    s.add_argument("--out", default="runs/sim")
    s.add_argument("--count", type=int, default=3)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--angle", type=float, help="angle between the view and the offside line in degrees")
    s.set_defaults(run=cmd_simulate)

    m = sub.add_parser("study", help="repeat all measurements of results.json")
    m.add_argument("--out", default="results.json")
    m.add_argument("--scale", type=float, default=1.0, help="0.02 is a quick look")
    m.add_argument("--root", default=".", help="folder of the repository, for the comparison with original/")
    parts = ["body", "decisions", "angle", "zoom", "pictures"]
    m.add_argument("--only", nargs="+", choices=parts, help="measure only these parts and keep the others in the file")
    m.set_defaults(run=cmd_study)

    a = p.parse_args(argv)
    return a.run(a)


if __name__ == "__main__":
    raise SystemExit(main())
