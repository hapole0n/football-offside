"""How exact it is: thousands of simulated situations with known truth, measured with the code that judges pictures."""

from __future__ import annotations

import importlib.util
import sys
import time
from collections import Counter
from dataclasses import replace
from math import comb
from pathlib import Path

import numpy as np

from . import measure, pitch
from .calibration import CalibrationError, from_points
from .camera import Camera, stand_camera
from .check import check, decide
from .draw import frame
from .rule import Verdict
from .scene import BALL_R, Box, Scene, add_referee, ball_box, box_of, random_scene

SIZE = (1920, 1080)
MARKS = [
    "corner-far",
    "box-goal-far",
    "box-goal-near",
    "box-front-far",
    "box-front-near",
    "area-goal-far",
    "area-front-far",
    "area-front-near",
    "arc-far",
    "arc-near",
    "halfway-far",
    "circle-far",
    "circle-near",
]


def clicked(cam: Camera, rng: np.random.Generator, click_px: float, limit: int = 6):
    """Homography from the marks inside the picture, clicked with an error. None: fewer than 4."""
    w = np.array([pitch.POINTS[k] for k in MARKS])
    uv = cam.project(np.column_stack([w, np.zeros(len(w))]))
    ok = (cam.depth(np.column_stack([w, np.zeros(len(w))])) > 1) & (uv > 0).all(1) & (uv < np.array(cam.size)).all(1)
    pick = np.flatnonzero(ok)[:limit]
    if len(pick) < 4:
        return None
    try:
        cal = from_points(w[pick], uv[pick] + rng.normal(0, click_px, (len(pick), 2)), cam.size, max(click_px, 0.05))
    except CalibrationError:
        return None
    return cal


def detected(scene: Scene, cam: Camera, rng: np.random.Generator, box_px: float) -> list[Box]:
    """Exact boxes with an error on every edge. The ball is the last one."""
    out = []
    for b in [*(box_of(f, cam) for f in scene.players), ball_box(scene.ball, cam)]:
        x1, y1, x2, y2 = b.array + rng.normal(0, box_px, 4)
        out.append(replace(b, x1=x1, y1=y1, x2=x2, y2=y2))
    return out


def view(
    scene: Scene, angle: float, rng: np.random.Generator, view_m: float | None = None, size: tuple[int, int] = SIZE
) -> Camera:
    return stand_camera(
        scene.line,
        angle,
        setback=float(rng.uniform(22, 42)),
        height=float(rng.uniform(10, 24)),
        size=size,
        view_m=view_m or float(rng.uniform(34, 50)),
        ahead=float(rng.uniform(0, 6)),
    )


def fit_body(n: int = 4000, seed: int = 100) -> dict:
    """Bias and spread between the corner of the box and the true foremost point, as a function of the angle of view."""
    rng = np.random.default_rng(seed)
    T, E = [], []
    while len(T) < n:
        s = random_scene(rng, float(rng.uniform(-1.5, 1.5)))
        cam = view(s, float(rng.uniform(-50, 50)), rng)
        cal = clicked(cam, rng, 0.0)
        if cal is None:
            continue
        uv = measure.front_corner([box_of(f, cam) for f in s.players])
        T += list(measure.slant(cal, uv))
        E += list(np.array([f.foremost for f in s.players]) - cal.to_pitch(uv)[:, 0])
    t, e = measure.terms(np.array(T)), np.array(E)
    bias = np.linalg.lstsq(t, e, rcond=None)[0]
    spread = np.linalg.lstsq(t, np.abs(e - t @ bias) * np.sqrt(np.pi / 2), rcond=None)[0]
    return {
        "bias": [round(float(v), 4) for v in bias],
        "spread": [round(float(v), 4) for v in spread],
        "players": len(T),
        "seed": seed,
    }


def trial(
    rng: np.random.Generator, margin: float, angle: float, box_px: float, click_px: float, view_m: float | None = None
):
    """One situation: true and measured lead, sigma, verdict, true verdict, scene, boxes. None: too few points."""
    s = random_scene(rng, margin)
    cam = view(s, angle, rng, view_m)
    cal = clicked(cam, rng, click_px)
    if cal is None:
        return None
    boxes = detected(s, cam, rng, box_px)
    r = decide(None, cal, boxes, team="gold", player=0, unseen=0, sigma_px=max(box_px, 0.05))
    lead = r.positions.lead(0, len(s.attackers))
    a = s.attackers[0].foremost
    return a - s.defenders[0].foremost, lead.metres, lead.sigma, r.ruling.verdict, s.truth.verdict, s, boxes


def _errors(rows: list) -> dict:
    e = np.array([m - t for t, m, *_ in rows]) * 100
    sig = np.array([r[2] for r in rows]) * 100
    return {
        "n": len(rows),
        "median_cm": round(float(np.median(np.abs(e))), 1),
        "p95_cm": round(float(np.percentile(np.abs(e), 95)), 1),
        "bias_cm": round(float(e.mean()), 1),
        "covered_by_95_percent_band": round(float((np.abs(e) <= 1.96 * sig).mean()), 3),
    }


def sweep(n: int, seed: int, angles: list[float], box: list[float], click_px: float = 1.5) -> list[dict]:
    """Error of the lead for every angle of the camera and every noise of the detector."""
    out = []
    for b in box:
        for a in angles:
            rng = np.random.default_rng([seed, int(10 * b), int(a + 90)])
            rows = []
            while len(rows) < n:
                r = trial(rng, float(rng.uniform(-1, 1)), a, b, click_px)
                if r:
                    rows.append(r)
            out.append({"angle_deg": a, "box_px": b, "click_px": click_px, **_errors(rows)})
    return out


def zoom(n: int, seed: int, views: list[float], box_px: float = 2.0) -> list[dict]:
    """Error as a function of how much of the pitch the picture shows."""
    out = []
    for v in views:
        rng = np.random.default_rng([seed, int(v)])
        rows: list = []
        while len(rows) < n:
            r = trial(rng, float(rng.uniform(-1, 1)), float(rng.uniform(-20, 20)), box_px, 1.5, v)
            if r:
                rows.append(r)
        out.append({"view_m": v, "pixels_per_metre": round(SIZE[0] / v, 1), **_errors(rows)})
    return out


def old_rule(root: Path):
    """The decision of the first version (June 2026) from `original/`. It compares middles of boxes in pixels."""
    src = root / "original" / "src"
    spec = importlib.util.find_spec("offside_analyzer")
    if spec is None:
        sys.path.insert(0, str(src))
    from offside_analyzer.detector import ObjectDetection  # type: ignore[import-not-found]
    from offside_analyzer.offside import analyze_offside_risk  # type: ignore[import-not-found]

    def run(boxes: list[Box], attackers: int, scale: float) -> str:
        """scale: the first version was written for pictures about 1280 px wide, its limits are in pixels."""
        d = [ObjectDetection(i, 0, b.label, 1.0, tuple(round(v * scale) for v in b.array)) for i, b in enumerate(boxes)]
        teams = {i: "team_a" if i < attackers else "team_b" for i in range(len(boxes) - 1)}
        r = analyze_offside_risk(d[:-1], d[-1:], teams, "right", "team_a", 0, 25, 55)
        return {"high_risk_offside": "offside", "borderline": "close", "onside": "onside"}.get(r.status, "cannot tell")

    return run


def decisions(n: int, seed: int, root: Path | None = None, box_px: float = 2.0, click_px: float = 1.5) -> dict:
    """Right, wrong and open decisions on random situations, for this version and the first one on the same boxes."""
    rng = np.random.default_rng(seed)
    old = old_rule(root) if root and (root / "original").exists() else None
    new_c, old_c, bins, rows = Counter(), Counter(), {}, []
    while len(rows) < n:
        r = trial(rng, float(rng.uniform(-1.5, 1.5)), float(rng.uniform(-35, 35)), box_px, click_px)
        if r is None:
            continue
        rows.append(r)
        truth, _, _, v, t, s, boxes = r
        k = _kind(v.value, t.value)
        new_c[k] += 1
        b = bins.setdefault(int(np.floor(abs(truth) * 100 / 10)) * 10, Counter())
        b[k] += 1
        if old:
            q = _kind(old(boxes, len(s.attackers), 1280 / SIZE[0]), t.value)
            old_c[q] += 1
            b["old_" + q] += 1
    part = lambda c, m: {k: round(c[k] / m, 4) for k in ("right", "open", "wrong")}  # noqa: E731
    return {
        "situations": n,
        "seed": seed,
        "box_px": box_px,
        "click_px": click_px,
        "margin_m": 1.5,
        "angle_deg": 35,
        "error": _errors(rows),
        "this_version": part(new_c, n),
        "counts": dict(new_c),
        **({"first_version": part(old_c, n), "first_version_counts": dict(old_c)} if old else {}),
        "by_margin_cm": [
            {
                "from": k,
                "to": k + 10,
                "n": (m := sum(b[x] for x in ("right", "open", "wrong"))),
                **part(b, m),
                **({"first_" + x: round(b["old_" + x] / m, 4) for x in ("right", "open", "wrong")} if old else {}),
            }
            for k, b in sorted(bins.items())
        ],
    }


def _kind(said: str, truth: str) -> str:
    return "right" if said == truth else "wrong" if said in ("offside", "onside") else "open"


def picture(i: int, seed: int, size: tuple[int, int] = (1280, 720), view_m: tuple[float, float] = (30, 50)):
    """Picture number i of a measurement: the situation with a referee, and the camera."""
    rng = np.random.default_rng([seed, i])
    s = random_scene(rng, float(rng.uniform(-1.5, 1.5)))
    wide = float(rng.uniform(*view_m))
    cam = view(s, float(rng.uniform(-30, 30)), rng, wide, size)
    return add_referee(s, np.random.default_rng([seed, i, 1])), cam, wide


def judged(i: int, seed: int) -> dict:
    """The whole way for one drawn picture: lines, players, teams, decision. A clear answer also gets its lead, the
    error of it and the true lead of the attacker closest to the goal line, all in centimetres."""
    s, cam, wide = picture(i, seed)
    out = {"picture": i, "view_m": round(wide, 1), "truth": s.truth.verdict.value}
    im = frame(s, cam)
    try:
        r = check(im)
    except CalibrationError:
        return {**out, "kind": "open", "why": "lines not found", "shift_cm": None}
    on = np.array([[s.line, y] for y in np.linspace(14, 54, 5)])
    e = np.abs(r.calibration.to_pitch(cam.project(np.column_stack([on, np.zeros(5)])))[:, 0] - s.line).max()
    v = r.ruling.verdict
    why = "too close" if v is Verdict.CLOSE else r.ruling.reason
    out |= {"kind": _kind(v.value, out["truth"]), "why": why, "shift_cm": round(100 * float(e), 2)}
    m = r.ruling.margin
    if v in (Verdict.OFFSIDE, Verdict.ONSIDE) and m is not None:
        true = replace(s, receiver=int(np.argmax([f.foremost for f in s.attackers]))).truth.margin.metres
        out |= {"lead_cm": round(100 * m.metres, 1), "error_cm": round(196 * m.sigma, 1)}
        out["true_cm"] = round(100 * true, 1)
    return out


def upper_limit(wrong: int, n: int, level: float = 0.95) -> float:
    """Clopper-Pearson: the largest true share that still gives so few wrong ones among n, one-sided."""
    if wrong >= n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        p = (lo + hi) / 2
        few = sum(comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(wrong + 1))
        lo, hi = (p, hi) if few > 1 - level else (lo, p)
    return hi


def summary(rows: list[dict], seed: int) -> dict:
    """The counts for results.json from the rows of `judged`."""
    c = Counter(r["kind"] for r in rows)
    shift = [r["shift_cm"] for r in rows if r["shift_cm"] is not None]
    clear = c["right"] + c["wrong"]
    narrow = [r for r in rows if r["view_m"] < 36]
    return {
        "pictures": len(rows),
        "seed": seed,
        "size": [1280, 720],
        "view_m": [30, 50],
        "referee": True,
        "lines": {
            "found": sum(e < 50 for e in shift),
            "wrong": sum(e >= 50 for e in shift),
            "refused": len(rows) - len(shift),
        },
        "line_shift_median_cm": round(float(np.median(shift)), 1),
        "line_shift_p95_cm": round(float(np.percentile(shift, 95)), 1),
        "decisions": {k: c[k] for k in ("right", "wrong", "open")},
        "open_share": round(c["open"] / len(rows), 3),
        "clear": clear,
        "wrong_share_at_most": round(upper_limit(c["wrong"], clear), 4),
        "two_sided_at_most": round(upper_limit(c["wrong"], clear, 0.975), 4),
        "leads_within_their_error": sum(
            abs(r["lead_cm"] - r["true_cm"]) <= r["error_cm"] for r in rows if r.get("lead_cm") is not None
        ),
        "narrower_than_36_m": {k: sum(r["kind"] == k for r in narrow) for k in ("right", "wrong", "open")},
        "open_because": dict(Counter(r["why"] for r in rows if r["kind"] == "open").most_common()),
        "wrong_pictures": [r["picture"] for r in rows if r["kind"] == "wrong"],
    }


def pictures(n: int, seed: int) -> dict:
    """The whole way from drawn pictures with a referee, a third of them with a narrow view."""
    return summary([judged(i, seed) for i in range(n)], seed)


def full(root: Path | None = None, scale: float = 1.0, only: list[str] | None = None, report=print) -> dict:
    """Everything that is in results.json. scale 0.02 is a quick look with fewer situations.
    only: names of the parts to measure, without it all of them."""

    def k(n: int) -> int:
        return max(20, round(n * scale))

    steps = {
        "body": lambda: fit_body(k(4000)),
        "decisions": lambda: decisions(k(10000), 1, root),
        "angle": lambda: sweep(k(800), 2, [-50, -40, -30, -20, -10, 0, 10, 20, 30, 40, 50], [0.0, 2.0, 4.0]),
        "zoom": lambda: zoom(k(800), 3, [25, 35, 45, 60, 80]),
        "pictures": lambda: pictures(k(600), 61),
    }
    out: dict = {"seconds": {}}
    for name, run in steps.items():
        if only and name not in only:
            continue
        t = time.perf_counter()
        out[name] = run()
        out["seconds"][name] = round(time.perf_counter() - t)
        report(f"{name}: {out['seconds'][name]} s")
    return out


__all__ = ["BALL_R", "decisions", "fit_body", "full", "pictures", "summary", "sweep", "upper_limit", "zoom"]
