"""Finds the lines of the pitch in a picture and works out the homography from them, without any clicks.

1. White, thin things on the green become straight lines (Hough transform, then a fit to the pixels).
2. Every pair of flat lines and every pair of steep lines is tried as every pair of pitch lines. A trial gives four
   crossings and so a homography.
3. Trials that would need an impossible camera are dropped, the rest is scored: how much of the drawn pitch lies on
   white, how much white is explained.
4. The best one is fitted to all the white pixels it explains.

It needs two lines along the pitch and two across it. A picture without them is refused, it does not guess.
"""

from __future__ import annotations

from itertools import combinations

import cv2
import numpy as np

from . import pitch
from .calibration import Calibration, CalibrationError, apply, from_lines, params


def grass(rgb: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return (hsv[..., 0] > 30) & (hsv[..., 0] < 90) & (hsv[..., 1] > 60) & (hsv[..., 2] > 40)


def field(rgb: np.ndarray) -> np.ndarray:
    """The green area without holes: grass, lines and players on it."""
    g = grass(rgb).astype(np.uint8)
    k = max(3, rgb.shape[1] // 200) | 1
    g = cv2.morphologyEx(g, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(
        cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((2 * k + 1, 2 * k + 1), np.uint8))
    )
    if n < 2:
        return np.zeros(g.shape, bool)
    big = (st[lab, 4] > 0.01 * g.size) & (lab > 0)
    cs, _ = cv2.findContours(big.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return cv2.drawContours(np.zeros(g.shape, np.uint8), cs, -1, 1, -1).astype(bool)


def white_lines(rgb: np.ndarray, on: np.ndarray) -> np.ndarray:
    """Mask of thin white things on the pitch."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    white = ((hsv[..., 1] < 70) & (hsv[..., 2] > 150) & on).astype(np.uint8)
    k = max(7, rgb.shape[1] // 110) | 1
    thick = cv2.morphologyEx(white, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    return (white & ~cv2.dilate(thick, np.ones((3, 3), np.uint8))).astype(bool)


def _fit(p: np.ndarray) -> np.ndarray:
    """Line a u + b v + c = 0 through pixels, a2 + b2 = 1."""
    m = p.mean(0)
    n = np.linalg.svd(p - m, full_matrices=False)[2][1]
    return np.array([*n, -n @ m])


def straight_lines(mask: np.ndarray, limit: int = 12) -> list[tuple[np.ndarray, np.ndarray]]:
    """Lines as (a, b, c) with the pixels that lie on them, the longest first."""
    w = mask.shape[1]
    left, out = mask.astype(np.uint8).copy(), []
    cv2.setRNGSeed(1)
    segs = cv2.HoughLinesP(left * 255, 1, np.pi / 720, max(30, w // 25), minLineLength=w // 14, maxLineGap=w // 60)
    if segs is None:
        return []
    segs = segs.reshape(-1, 4).astype(float)
    segs = segs[np.argsort(-np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1]))]
    vv, uu = np.nonzero(mask)
    pix = np.stack([uu, vv], 1).astype(float)
    free = np.ones(len(pix), bool)
    for x1, y1, x2, y2 in segs:
        d = np.array([x2 - x1, y2 - y1])
        n = np.array([-d[1], d[0]]) / np.hypot(*d)
        line = np.array([*n, -n @ [x1, y1]])
        for tol in (4.0, 3.0, 2.5):
            near = free & (np.abs(pix @ line[:2] + line[2]) < tol)
            if near.sum() < w / 25:
                break
            line = _fit(pix[near])
        else:
            near = free & (np.abs(pix @ line[:2] + line[2]) < 3.0)
            on = pix[near]
            t = np.sort(on @ np.array([-line[1], line[0]]))
            solid = np.minimum(np.diff(t), 2).sum()  # length without the holes
            if solid > w / 16 and solid > 0.35 * (t[-1] - t[0]):
                out.append((line, on))
                free &= ~near
        if len(out) == limit:
            break
    return out


def _possible(H: np.ndarray, w: int, h: int) -> np.ndarray:
    """Which homographies (n, 3, 3), pitch to picture with the origin in its middle, belong to a real camera."""
    a, b, t = H[..., 0], H[..., 1], H[..., 2]
    d1, d2 = a[:, 2] * b[:, 2], b[:, 2] ** 2 - a[:, 2] ** 2
    n1 = -(a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1])
    n2 = a[:, 0] ** 2 + a[:, 1] ** 2 - b[:, 0] ** 2 - b[:, 1] ** 2
    with np.errstate(all="ignore"):
        f2 = np.where(np.abs(d2) > np.abs(d1), n2 / d2, n1 / d1)
        ok = (f2 > (0.4 * w) ** 2) & (f2 < (12 * w) ** 2)
        k = np.stack([1 / np.sqrt(f2), 1 / np.sqrt(f2), np.ones_like(f2)], -1)
        r1, r2, tt = a * k, b * k, t * k
        s1, s2 = np.linalg.norm(r1, axis=-1), np.linalg.norm(r2, axis=-1)
        ok &= (np.abs(s1 / s2 - 1) < 0.12) & (np.abs((r1 * r2).sum(-1)) / (s1 * s2) < 0.12)
        s = (s1 + s2) / 2 * np.sign(tt[:, 2] + r1[:, 2] * 85 + r2[:, 2] * 34)  # the pitch is in front of the camera
        r1, r2, tt = r1 / s[:, None], r2 / s[:, None], tt / s[:, None]
        r3 = np.cross(r1, r2)
        c = -np.stack([(r1 * tt).sum(-1), (r2 * tt).sum(-1), (r3 * tt).sum(-1)], -1)
        ok &= (c[:, 2] > 2) & (c[:, 2] < 70) & (c[:, 1] < 5) & (c[:, 1] > -120) & (np.abs(r3[:, 0]) < 0.10)
    return ok


def _hypotheses(lines: list[np.ndarray], w: int, h: int) -> np.ndarray:
    """All homographies pitch -> picture (origin in the middle) from two flat and two steep lines."""
    mid = np.array([w / 2, h / 2])
    ls = [np.array([a, b, c + a * mid[0] + b * mid[1]]) for a, b, c in lines]
    slope = [np.degrees(np.arctan2(abs(a), abs(b))) for a, b, _ in ls]
    flat = [l for l, s in zip(ls, slope, strict=True) if s < 32][:7]
    steep = [l for l, s in zip(ls, slope, strict=True) if s > 7][:7]
    along, across = np.array(list(combinations(pitch.ALONG, 2))), np.array(list(combinations(pitch.ACROSS, 2)))
    world = np.array([[(x, y) for y in ya for x in xa] for ya in along for xa in across])  # (m, 4, 2)
    out = []
    for p in combinations(flat, 2):
        p = sorted(p, key=lambda l: -l[2] / l[1])  # higher in the picture = farther away
        for q in combinations(steep, 2):
            if any(l is m for l in p for m in q):
                continue
            img = np.array([np.cross(l, m) for l in p for m in q])
            if np.abs(img[:, 2]).min() < 1e-6:
                continue
            uv = img[:, :2] / img[:, 2:]
            if np.abs(uv).max() > 20 * w:
                continue
            for order in ((0, 1, 2, 3), (1, 0, 3, 2)):
                e = uv[list(order)]
                if e[0, 0] < e[1, 0] and e[2, 0] < e[3, 0]:
                    out.append(_solve(world, e / w))
    if not out:
        return np.empty((0, 3, 3))
    H = np.concatenate(out)
    H[:, :2] *= w
    return H


def _solve(world: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Exact homographies for many quadruples of points at once."""
    m = len(world)
    x, y = (world[..., 0] - 85) / 30, (world[..., 1] - 34) / 30
    u, v = np.broadcast_to(uv[:, 0], x.shape), np.broadcast_to(uv[:, 1], x.shape)
    o, z = np.ones_like(x), np.zeros_like(x)
    A = np.concatenate(
        [np.stack([x, y, o, z, z, z, -u * x, -u * y], -1), np.stack([z, z, z, x, y, o, -v * x, -v * y], -1)], 1
    )
    det = np.abs(np.linalg.det(A))
    good = det > 1e-12
    h = np.full((m, 8), np.nan)
    h[good] = np.linalg.solve(A[good], np.concatenate([u, v], 1)[good][..., None])[..., 0]
    H = np.concatenate([h, np.ones((m, 1))], 1).reshape(m, 3, 3)
    T = np.array([[1 / 30, 0, -85 / 30], [0, 1 / 30, -34 / 30], [0, 0, 1]])
    return H @ T


def line_distance(xy: np.ndarray) -> np.ndarray:
    """Distance in metres of points of the pitch from the nearest painted line."""
    d = np.full(xy.shape[:-1], np.inf)
    for a, b in pitch.SEGMENTS:
        a, b = np.array(a), np.array(b)
        t = np.clip(((xy - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
        d = np.minimum(d, np.linalg.norm(xy - a - t[..., None] * (b - a), axis=-1))
    for cx, side in ((pitch.HALFWAY, 0), (pitch.LENGTH - pitch.SPOT, -1), (pitch.SPOT, 1)):
        r = np.abs(np.linalg.norm(xy - [cx, pitch.MID], axis=-1) - pitch.RADIUS)
        ok = (
            True
            if side == 0
            else (xy[..., 0] < pitch.LENGTH - pitch.BOX_DEPTH + 0.2 if side < 0 else xy[..., 0] > pitch.BOX_DEPTH - 0.2)
        )
        d = np.where(ok, np.minimum(d, r), d)
    return d


def _score(
    H: np.ndarray, dist: np.ndarray, on: np.ndarray, white: np.ndarray, tol: float
) -> tuple[np.ndarray, np.ndarray]:
    """For each homography: share of the visible model that lies on white, share of white that lies on the model."""
    h, w = on.shape
    m = pitch.samples(1.0)
    q = np.einsum("nij,kj->nki", H, np.column_stack([m, np.ones(len(m))]))
    with np.errstate(all="ignore"):
        u, v = q[..., 0] / q[..., 2] + w / 2, q[..., 1] / q[..., 2] + h / 2
    seen = (q[..., 2] > 0) & (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
    ui, vi = np.where(seen, u, 0).astype(int), np.where(seen, v, 0).astype(int)
    seen &= on[vi, ui]
    hit = (seen & (dist[vi, ui] < tol)).sum(1) / np.maximum(seen.sum(1), 25)
    G = np.linalg.inv(H)
    c = np.column_stack([white - [w / 2, h / 2], np.ones(len(white))])
    g = np.einsum("nij,kj->nki", G, c)
    xy = g[..., :2] / g[..., 2:]
    e = np.einsum("nij,kj->nki", G, c + [0, tol, 0])
    pixel = np.maximum(np.linalg.norm(e[..., :2] / e[..., 2:] - xy, axis=-1), 0.12)
    return hit, (line_distance(xy) < pixel).mean(1)


def find(rgb: np.ndarray) -> tuple[Calibration, list[np.ndarray]]:
    """Homography from the picture (attack to the right) and the pixels of the straight lines that were used."""
    h, w = rgb.shape[:2]
    on = field(rgb)
    mask = white_lines(rgb, on)
    lines = straight_lines(mask)
    if len(lines) < 4:
        raise CalibrationError(f"only {len(lines)} straight lines of the pitch found, give --points")
    H = _hypotheses([l for l, _ in lines], w, h)
    with np.errstate(all="ignore"):
        H = H[np.isfinite(H).all((1, 2))]
        H = H[_possible(H, w, h)]
    if not len(H):
        raise CalibrationError("the lines do not fit any view of a pitch, give --points")
    dist = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
    rng = np.random.default_rng(0)
    allw = np.stack(np.nonzero(mask)[::-1], 1).astype(float)
    some = allw[rng.choice(len(allw), min(300, len(allw)), replace=False)]
    tol = max(3.0, w / 250)
    hits = np.concatenate([_score(H[i : i + 400], dist, on, some[:80], tol)[0] for i in range(0, len(H), 400)])
    H = H[np.argsort(-hits)[:150]]
    hit, white = _score(H, dist, on, some, tol)
    best = None
    for i in np.argsort(-2 * hit * white / (hit + white + 1e-9))[:4]:
        try:
            cal, used = _polish(H[i], lines, (w, h))
        except CalibrationError:
            continue
        a, b = _score((np.array([[1, 0, -w / 2], [0, 1, -h / 2], [0, 0, 1.0]]) @ cal.H)[None], dist, on, some, 3.0)
        s = float(2 * a[0] * b[0] / (a[0] + b[0] + 1e-9))
        if best is None or s > best[0]:
            best = (s, cal, used)
    if best is None or best[0] < 0.75:
        raise CalibrationError("the lines of the pitch were not recognised with certainty, give --points")
    return best[1], best[2]


def _polish(
    H: np.ndarray, lines: list[tuple[np.ndarray, np.ndarray]], size: tuple[int, int]
) -> tuple[Calibration, list[np.ndarray]]:
    w, h = size
    cal = None
    Hp = np.array([[1, 0, w / 2], [0, 1, h / 2], [0, 0, 1.0]]) @ H
    model = [np.array([0, 1, -y]) for y in pitch.ALONG] + [np.array([1, 0, -x]) for x in pitch.ACROSS]
    for tol in (12.0, 6.0, 4.0):
        L, P, used, kinds = [], [], [], set()
        for _, pix in lines:
            errs = []
            for m in model:
                q = m @ np.linalg.inv(Hp)
                errs.append(np.abs(pix @ q[:2] + q[2]).mean() / np.hypot(q[0], q[1]))
            k = int(np.argmin(errs))
            if errs[k] > tol or not _inside(k, apply(np.linalg.inv(Hp), pix)):
                continue
            step = max(1, len(pix) // 60)
            P.append(pix[::step])
            L.append(np.repeat(model[k][None], len(P[-1]), 0))
            used.append(pix)
            kinds.add(k)
        if sum(k < 6 for k in kinds) < 2 or sum(k >= 6 for k in kinds) < 2:
            raise CalibrationError("two lines along the pitch and two across it are needed, give --points")
        cal = from_lines(params(Hp, size), np.concatenate(L), np.concatenate(P), size)
        Hp = cal.H
    return cal, used


def _inside(k: int, xy: np.ndarray) -> bool:
    """The pixels lie on the painted part of the line, not only on its extension."""
    reach = [
        (0, 105),
        (88.5, 105),
        (99.5, 105),
        (99.5, 105),
        (88.5, 105),
        (0, 105),
        (0, 68),
        (13.84, 54.16),
        (24.84, 43.16),
        (0, 68),
    ][k]
    c = np.median(xy[:, 0 if k < 6 else 1])
    return reach[0] - 1 < c < reach[1] + 1
