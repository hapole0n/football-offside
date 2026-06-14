from __future__ import annotations

import cv2
import numpy as np

from offside_analyzer.detector import ObjectDetection
from offside_analyzer.offside import OffsideResult


TEAM_DRAW_COLORS = {
    "team_a": (0, 220, 255),
    "team_b": (255, 120, 0),
}
BALL_COLOR = (0, 165, 255)
ATTACKER_COLOR = (0, 0, 255)
LINE_COLOR = (255, 255, 255)


def draw_analysis(
    frame_bgr: np.ndarray,
    players: list[ObjectDetection],
    balls: list[ObjectDetection],
    team_by_id: dict[int, str],
    cluster_by_id: dict[int, int],
    result: OffsideResult,
    direction: str,
) -> np.ndarray:
    image = frame_bgr.copy()

    if result.defender_line_x is not None:
        _draw_offside_line(image, int(result.defender_line_x), direction, result.status)

    for player in players:
        team = team_by_id.get(player.id, "unknown")
        cluster = cluster_by_id.get(player.id, -1)
        cluster_label = "noise" if cluster < 0 else f"C{cluster}"
        color = TEAM_DRAW_COLORS.get(team, (180, 180, 180))
        thickness = 2
        if result.attacker is not None and player.id == result.attacker.id:
            color = ATTACKER_COLOR
            thickness = 3
        _draw_box(image, player, color, f"P{player.id} {team} {cluster_label} {player.confidence:.2f}", thickness)

    for ball in balls:
        _draw_box(image, ball, BALL_COLOR, f"BALL {ball.confidence:.2f}", 2)

    _draw_status_panel(image, result, direction)
    return image


def _draw_box(
    image: np.ndarray,
    detection: ObjectDetection,
    color: tuple[int, int, int],
    label: str,
    thickness: int,
) -> None:
    x1, y1, x2, y2 = detection.bbox
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
    _put_label(image, label, x1, max(0, y1 - 6), color)


def _draw_offside_line(image: np.ndarray, line_x: int, direction: str, status: str) -> None:
    height, width = image.shape[:2]
    line_x = max(0, min(width - 1, line_x))
    overlay = image.copy()

    if status in {"high_risk_offside", "borderline"}:
        shade_color = (0, 0, 180)
    else:
        shade_color = (0, 120, 0)

    if direction == "right":
        cv2.rectangle(overlay, (line_x, 0), (width - 1, height - 1), shade_color, -1)
    else:
        cv2.rectangle(overlay, (0, 0), (line_x, height - 1), shade_color, -1)
    cv2.addWeighted(overlay, 0.12, image, 0.88, 0, dst=image)

    cv2.line(image, (line_x, 0), (line_x, height - 1), LINE_COLOR, 2)
    _put_label(image, "second-last defender line", line_x + 6, 22, LINE_COLOR)


def _draw_status_panel(image: np.ndarray, result: OffsideResult, direction: str) -> None:
    lines = [
        f"status: {result.status}",
        f"attack direction: {direction}",
        f"attacking team: {result.attacking_team or 'unknown'}",
        f"margin px: {_format_float(result.margin_px)}",
        f"ahead of ball: {_format_bool(result.ahead_of_ball)}",
    ]
    panel_width = 390
    panel_height = 24 + 24 * len(lines)
    overlay = image.copy()
    cv2.rectangle(overlay, (10, 10), (panel_width, panel_height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, image, 0.45, 0, dst=image)

    y = 38
    for line in lines:
        cv2.putText(image, line, (22, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
        y += 24


def _put_label(
    image: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: tuple[int, int, int],
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.48
    thickness = 1
    (text_w, text_h), baseline = cv2.getTextSize(text, font, scale, thickness)
    x = max(0, min(image.shape[1] - text_w - 4, x))
    y = max(text_h + 4, y)
    cv2.rectangle(image, (x, y - text_h - 5), (x + text_w + 4, y + baseline), color, -1)
    cv2.putText(image, text, (x + 2, y - 3), font, scale, (0, 0, 0), thickness, cv2.LINE_AA)


def _format_float(value: float | None) -> str:
    return "unknown" if value is None else f"{value:.1f}"


def _format_bool(value: bool | None) -> str:
    if value is None:
        return "unknown"
    return "yes" if value else "no"
