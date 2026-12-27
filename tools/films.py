"""Draws the moving pictures of the README and their full versions for the release.

python tools/films.py banner attack seats lines [--release DIR]
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "style")]

import okna as o  # noqa: E402
from match import FPS, Attack, Shot, play  # noqa: E402
from okna import BLACK, NAVY, WHITE, Box  # noqa: E402
from ostre import Ostry, zapisz  # noqa: E402

from offside import draw, finder, study  # noqa: E402
from offside.camera import stand_camera  # noqa: E402
from offside.check import decide  # noqa: E402

ASSETS = HERE.parent / "docs" / "assets"
RELEASE: Path | None = None
COLOR = draw.VERDICT_COLOR
DARK = {"offside": (200, 20, 20), "close": (170, 105, 0), "onside": (0, 120, 50), "cannot tell": (90, 90, 90)}


def save(frames: list[np.ndarray], name: str, ms: int | list[int], quality: int = 78) -> None:
    size = zapisz(frames, ASSETS / f"{name}.webp", ms, quality)
    print(name, len(frames), "frames", f"{size / 1e6:.2f} MB")
    if RELEASE:
        RELEASE.mkdir(parents=True, exist_ok=True)
        times = [ms] * len(frames) if isinstance(ms, int) else ms
        h, w = frames[0].shape[:2]
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            "20",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-map_metadata",
            "-1",
            "-movflags",
            "+faststart",
            str(RELEASE / f"offside_{name}.mp4"),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as p:
            for f, t in zip(frames, times, strict=True):
                for _ in range(max(1, round(t / 50))):
                    p.stdin.write(f.tobytes())


def said(shot: Shot) -> tuple[str, str]:
    """Decision and a line with numbers, exactly as measured."""
    r = shot.report.ruling
    if r.margin is None:
        return r.verdict.value, ""
    m = r.margin
    return r.verdict.value, f"{100 * m.metres:+.0f} cm, error {196 * m.sigma:.0f} cm"


def plan(shot: Shot, w: int, h: int, x0: float = 66.0) -> Image.Image:
    """The pitch from above with the positions that the program measured, 2w x 2h pixels, goal on top."""
    k = min(2 * w / 72.0, 2 * h / (108.5 - x0))
    im = np.full((2 * h, 2 * w, 3), draw.GRASS[1], np.uint8)
    ox, oy = w - k * 34, 2 * h - k * (108.5 - x0)
    H = np.array([[0, -k, ox + 68 * k], [-k, 0, oy + 108.5 * k], [0, 0, 1.0]])
    for i in range(24):
        if i % 2 == 0:
            a, b = draw.ground(H, np.array([[i * 5.25, 0], [(i + 1) * 5.25, 68]]))
            cv2.rectangle(im, (int(min(a[0], b[0])), int(b[1])), (int(max(a[0], b[0])), int(a[1])), draw.GRASS[0], -1)
    draw.markings(im, H, width=2.2 / k)
    r = shot.report
    c = COLOR[r.ruling.verdict.value]
    if r.line_x is not None:
        s = max(1.96 * r.ruling.margin.sigma, 0.15)
        band = im.copy()
        a, b = draw.ground(H, np.array([[r.line_x - s, 0], [r.line_x + s, 68]]))
        cv2.rectangle(band, (int(b[0]), round(b[1])), (int(a[0]), round(a[1])), c, -1)
        im = cv2.addWeighted(band, 0.45, im, 0.55, 0)
        cv2.line(im, (int(b[0]), round((a[1] + b[1]) / 2)), (int(a[0]), round((a[1] + b[1]) / 2)), c, 2)
    for i, b in enumerate(r.boxes):
        if b.label == "unclear":
            continue
        u, v = draw.ground(H, np.array([[r.positions.x[i], r.positions.y[i]]]))[0]
        if b.label == "ball":
            cv2.circle(im, (round(u), round(v)), 4, WHITE, -1, cv2.LINE_AA)
            continue
        # gray: nobody was found at the ball, so the teams are not known, or a colour that belongs to no team
        if b.team == "keeper":
            shirt = draw.KITS["keeper"]["shirt"]
        elif b.team is None or not r.attackers:
            shirt = (150, 150, 150)
        else:
            shirt = draw.KITS["gold" if i in r.attackers else "blue"]["shirt"]
        cv2.circle(
            im,
            (round(u), round(v)),
            8 if i == r.receiver else 7,
            WHITE if i in (r.receiver, r.second_last) else BLACK,
            -1,
            cv2.LINE_AA,
        )
        cv2.circle(im, (round(u), round(v)), 5, shirt, -1, cv2.LINE_AA)
    return Image.fromarray(im)


def verdict_box(s, b: Box, shot: Shot, live: bool) -> None:
    v, n = said(shot)
    s.sunken(b, COLOR[v] if live else WHITE)
    ink = WHITE if live and v == "offside" else BLACK if live else DARK[v]
    s.text(b.x + 8, b.y + 5, v.upper(), "h2", ink)
    s.text(b.x + 9, b.y + 32, n, "uib", ink)


def picture(shot: Shot, w: int, h: int) -> Image.Image:
    im = Image.fromarray(shot.report.picture(shot.rgb))
    return im if im.size == (2 * w, 2 * h) else im.resize((2 * w, 2 * h), Image.LANCZOS)


def banner() -> None:
    pw, ph = 296, 212
    a = Attack(4.6, 85.5, -1.9, 0.72, size=(4 * pw, 4 * ph), angle=8, view_m=33, ahead=1.0, height=17)
    shots = play(a)
    frames, ms = [], []
    base = Ostry(840, 280)
    c = base.window(
        8, 8, 262, 240, "football-offside", "ball", menu=["File", "View", "Help"], status=["Law 11", "simulation"]
    )
    base.text(c.x + 10, c.y + 2, "Offside line", "h1s", NAVY)
    base.lines(
        c.x + 11,
        c.y + 46,
        ["Drawn in perspective,", "with the error of the", "measurement around it."],
        "lead",
        step=19,
    )
    for i, (ic, t) in enumerate(
        [
            ("camera", "finds the pitch by itself"),
            ("chart", "error in centimetres"),
            ("warning", "says when it cannot tell"),
        ]
    ):
        base.icon(ic, c.x + 11, c.y + 114 + i * 20, 16)
        base.text(c.x + 34, c.y + 116 + i * 20, t, "ui")
    for i, sh in enumerate(shots):
        last = i == len(shots) - 1
        s = base.copy()
        c = s.window(264, 14, pw + 10, ph + 26, "attack.avi", "camera")
        s.foto(Box(c.x + 1, c.y + 1, pw, ph), picture(sh, pw, ph))
        c = s.window(574, 8, 260, 240, "from_above.exe", "ball", active=False)
        s.foto(Box(c.x + 1, c.y + 1, c.w - 2, 156), plan(sh, c.w - 2, 156))
        verdict_box(s, Box(c.x + 1, c.y + 160, c.w - 2, c.h - 161), sh, True)
        s.taskbar(
            [("ball", "football-offside"), ("camera", "attack.avi"), ("ball", "from_above.exe")],
            f"63:{12 + int(sh.t):02d}",
            active=1,
        )
        frames.append(s.gotowa())
        ms.append(1900 if last else 1000 // FPS)
    save(frames, "banner", ms)


def lead_chart(s, b: Box, shots: list[Shot], n: int, lo: float = -3.6, hi: float = 2.7, total: int = 50) -> None:
    """Measured lead with its band, the true one as points."""
    s.sunken(b, WHITE)
    g = b.pad(3)

    def at(i: int, m: float) -> tuple[int, int]:
        return g.x + 26 + round(i * (g.w - 30) / total), g.b - 2 - round(
            (np.clip(m, lo, hi) - lo) / (hi - lo) * (g.h - 4)
        )

    for m in (-3, -2, -1, 0, 1, 2):
        y = at(0, m)[1]
        s.d.line([(g.x + 26, y), (g.r - 2, y)], fill=BLACK if m == 0 else o.LIGHT)
        s.text(g.x + 21, y - 6, str(m), "small", anchor="ra")
    for i, sh in enumerate(shots[: n + 1]):
        m = sh.report.ruling.margin
        if (
            m is None
            or sh.report.ruling.line != "second last opponent"
            or sh.report.ruling.verdict.value == "cannot tell"
        ):
            continue
        x, y0 = at(i, m.metres - 1.96 * m.sigma)
        c = COLOR[sh.report.ruling.verdict.value]
        s.d.rectangle([x, at(i, m.metres + 1.96 * m.sigma)[1], x + 3, y0], fill=c)
    for i, sh in enumerate(shots[: n + 1]):
        x, y = at(i, sh.truth)
        s.d.rectangle([x + 1, y - 1, x + 2, y], fill=BLACK)


def attack() -> None:
    pw, ph = 580, 350
    frames, ms = [], []
    for k, a in enumerate(
        (Attack(4.6, 86, -3.4, 0.50, angle=14, ahead=1.0), Attack(4.6, 84.5, -1.9, 0.75, angle=-14, ahead=1.0))
    ):
        shots = play(a)
        for i, sh in enumerate(shots):
            last = i == len(shots) - 1
            s = Ostry(840, 396)
            c = s.window(6, 6, pw + 10, ph + 26, f"attack_{k + 1}.avi", "camera")
            s.foto(Box(c.x + 1, c.y + 1, pw, ph), picture(sh, pw, ph))
            c = s.window(600, 6, 234, 178, "from_above.exe", "ball", active=False)
            s.foto(Box(c.x + 1, c.y + 1, c.w - 2, c.h - 2), plan(sh, c.w - 2, c.h - 2, 70.0))
            c = s.window(600, 188, 234, 194, "lead over the line, m", "chart", active=False)
            lead_chart(s, Box(c.x + 1, c.y + 1, c.w - 2, 108), shots, i)
            verdict_box(s, Box(c.x + 1, c.y + 112, c.w - 2, c.h - 113), sh, last)
            frames.append(s.gotowa())
            ms.append(2200 if last else 1000 // FPS)
    save(frames, "attack", ms, 80)


def seats() -> None:
    """One moment, 0.40 m offside, from different seats on the stand."""
    pw, ph = 580, 330
    s0 = Attack(1, 86, 0.40, 0.0).scene(0.0)
    rng = np.random.default_rng(5)
    angles = 46 * np.sin(np.linspace(0, 2 * np.pi, 60, endpoint=False))
    frames, trace = [], []
    for n, ang in enumerate(angles):
        cam = stand_camera(86, float(ang), size=(2 * pw, 2 * ph), view_m=38, setback=30, height=16, ahead=1)
        rgb = draw.frame(s0, cam)
        cal = study.clicked(cam, rng, 0.0)
        cal = type(cal)(cal.h, study.clicked(cam, rng, 1.5).cov, cal.size, 0.0, "points")
        r = decide(None, cal, study.detected(s0, cam, rng, 0.0), team="gold", player=0, unseen=0, sigma_px=2.0)
        sh = Shot(0, s0, rgb, r)
        trace.append((ang, 196 * r.ruling.margin.sigma, r.ruling.verdict.value))
        s = Ostry(840, 376)
        c = s.window(6, 6, pw + 10, ph + 26, "one_moment.bmp", "camera_photo")
        s.foto(Box(c.x + 1, c.y + 1, pw, ph), picture(sh, pw, ph))
        c = s.window(600, 6, 234, 356, "error.exe", "chart", active=False)
        verdict_box(s, Box(c.x + 1, c.y + 1, c.w - 2, 56), sh, True)
        s.lines(c.x + 4, c.y + 64, [f"angle of the camera {ang:+.0f} deg", "true lead 40 cm"], "ui", step=16)
        b = Box(c.x + 1, c.y + 102, c.w - 2, c.h - 104)
        s.sunken(b, WHITE)
        g = Box(b.x + 30, b.y + 22, b.w - 40, b.h - 46)
        s.text(b.x + 5, b.y + 4, "error in cm (95 %)", "small")
        for v in (0, 20, 40, 60, 80, 100):
            y = g.b - round(v / 100 * g.h)
            s.d.line([(g.x, y), (g.r, y)], fill=RED if v == 40 else o.LIGHT if v else BLACK)
            s.text(g.x - 4, y - 6, str(v), "small", anchor="ra")
        for v in (-45, 0, 45):
            s.text(g.x + g.w // 2 + round(v / 50 * g.w / 2), g.b + 5, str(v), "small", anchor="ma")
        for a, e, v in trace:
            x, y = g.x + g.w // 2 + round(a / 50 * g.w / 2), g.b - round(min(e, 100) / 100 * g.h)
            now = a is trace[-1][0]
            s.d.rectangle([x - 1 - 2 * now, y - 1 - 2 * now, x + 1 + 2 * now, y + 1 + 2 * now], fill=DARK[v])
        frames.append(s.gotowa())
        if n % 20 == 0:
            print("seats", n)
    save(frames, "seats", 130, 62)


RED = (208, 32, 32)


def lines() -> None:
    """How the program finds the pitch."""
    pw, ph = 580, 350
    a = Attack(1, 85, -1.2, 0.0, angle=17, ahead=2.0, view_m=44)
    shot = play(a, 10)[-1]
    rgb = shot.rgb
    on = finder.field(rgb)
    mask = finder.white_lines(rgb, on)
    found = finder.straight_lines(mask)
    cal, _ = finder.find(rgb)
    gray = cv2.cvtColor(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB) // 3
    steps: list[tuple[np.ndarray, str, str, int]] = [(rgb, "picture", "nothing else is given", 1000)]
    im = gray.copy()
    im[on] = (rgb[on] * 0.75).astype(np.uint8)
    steps.append((im, "1. grass", f"{100 * on.mean():.0f} % of the picture", 1000))
    im = gray.copy()
    im[mask] = WHITE
    steps.append((im, "2. thin and white", f"{mask.sum()} pixels", 1200))
    palette = [
        (242, 178, 51),
        (46, 230, 110),
        (90, 170, 255),
        (255, 110, 110),
        (230, 120, 255),
        (120, 240, 240),
        (255, 160, 60),
        (200, 255, 90),
    ]
    im = im.copy()
    for n, (_, pix) in enumerate(found):
        for u, v in pix.astype(int):
            cv2.circle(im, (int(u), int(v)), 2, palette[n % 8], -1)
        steps.append((im.copy(), "3. straight lines", f"{n + 1} found", 260))
    hyp = finder._hypotheses([l for l, _ in found], *cal.size)
    with np.errstate(all="ignore"):
        hyp = hyp[np.isfinite(hyp).all((1, 2))]
        real = hyp[finder._possible(hyp, *cal.size)]
    back = np.array([[1, 0, cal.size[0] / 2], [0, 1, cal.size[1] / 2], [0, 0, 1.0]])
    pick = np.random.default_rng(3).choice(len(real), min(12, len(real)), replace=False)
    for n, i in enumerate(pick):
        t = im // 2
        draw.markings(t, back @ real[i], (255, 120, 90), 0.2)
        steps.append((t, "4. which line is which", f"{len(hyp)} trials, {len(real)} possible", 170 if n < 11 else 400))
    good = rgb.copy()
    draw.markings(good, cal.H, (46, 230, 110), 0.22)
    steps.append((good, "5. the best one, fitted", f"{cal.rms_px:.1f} px off on average", 1500))
    steps.append((shot.report.picture(rgb), "then the line", said(shot)[0] + ", " + said(shot)[1], 2200))
    frames = []
    names = [
        "picture",
        "1. grass",
        "2. thin and white",
        "3. straight lines",
        "4. which line is which",
        "5. the best one, fitted",
        "then the line",
    ]
    for im, title, note, _ in steps:
        s = Ostry(840, 396)
        c = s.window(6, 6, pw + 10, ph + 26, "find_the_pitch.exe", "camera")
        s.foto(Box(c.x + 1, c.y + 1, pw, ph), Image.fromarray(im))
        c = s.window(600, 6, 234, 376, "steps.txt", "notepad", active=False)
        b = Box(c.x + 1, c.y + 1, c.w - 2, c.h - 2)
        s.sunken(b, WHITE)
        for k, t in enumerate(names):
            y = b.y + 12 + k * 26
            if t == title:
                s.rect(Box(b.x + 4, y - 4, b.w - 8, 22), NAVY)
            s.text(
                b.x + 12,
                y,
                t,
                "uib" if t == title else "ui",
                WHITE if t == title else BLACK if k < names.index(title) else o.SHADOW,
            )
        s.lines(b.x + 12, b.y + 214, [q.strip() for q in note.split(",")], "leadb", NAVY, step=22)
        frames.append(s.gotowa())
    save(frames, "find_lines", [m for *_, m in steps], 80)


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--release" in args:
        k = args.index("--release")
        RELEASE = Path(args[k + 1])
        del args[k : k + 2]
    for name in args or ["banner", "attack", "seats", "lines"]:
        {"banner": banner, "attack": attack, "seats": seats, "lines": lines}[name]()
