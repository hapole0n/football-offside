from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from offside_analyzer.detector import ObjectDetection


@dataclass
class TeamClassification:
    team_by_id: dict[int, str]
    team_colors_bgr: dict[str, tuple[int, int, int]]
    confidence_note: str


def classify_teams(frame_bgr: np.ndarray, players: list[ObjectDetection]) -> TeamClassification:
    if not players:
        return TeamClassification({}, {}, "No players detected.")

    features: list[np.ndarray] = []
    valid_players: list[ObjectDetection] = []
    colors_bgr: list[tuple[int, int, int]] = []

    for player in players:
        color_bgr = _extract_jersey_color(frame_bgr, player.bbox)
        if color_bgr is None:
            continue
        colors_bgr.append(color_bgr)
        features.append(_bgr_to_lab_feature(color_bgr))
        valid_players.append(player)

    if len(valid_players) == 0:
        return TeamClassification({}, {}, "Could not extract jersey colors.")
    if len(valid_players) == 1:
        return TeamClassification(
            {valid_players[0].id: "team_a"},
            {"team_a": colors_bgr[0]},
            "Only one player found, team split is not reliable.",
        )

    labels, centers = _kmeans_two_clusters(np.vstack(features))
    order = np.argsort(centers[:, 0])
    label_to_team = {int(order[0]): "team_a", int(order[1]): "team_b"}

    team_by_id: dict[int, str] = {}
    team_pixels: dict[str, list[np.ndarray]] = {"team_a": [], "team_b": []}

    for player, label, color in zip(valid_players, labels, colors_bgr):
        team = label_to_team[int(label)]
        team_by_id[player.id] = team
        team_pixels[team].append(np.array(color, dtype=np.float32))

    team_colors_bgr = {}
    for team, values in team_pixels.items():
        if values:
            mean_color = np.mean(values, axis=0).round().astype(int)
            team_colors_bgr[team] = tuple(int(v) for v in mean_color.tolist())

    return TeamClassification(team_by_id, team_colors_bgr, "Teams estimated from upper-body colors.")


def _extract_jersey_color(frame_bgr: np.ndarray, bbox: tuple[int, int, int, int]) -> tuple[int, int, int] | None:
    x1, y1, x2, y2 = bbox
    width = x2 - x1
    height = y2 - y1
    if width < 8 or height < 16:
        return None

    crop_x1 = x1 + int(width * 0.25)
    crop_x2 = x2 - int(width * 0.25)
    crop_y1 = y1 + int(height * 0.18)
    crop_y2 = y1 + int(height * 0.58)
    roi = frame_bgr[crop_y1:crop_y2, crop_x1:crop_x2]
    if roi.size == 0:
        return None

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    pixels = roi.reshape(-1, 3)
    hsv_pixels = hsv.reshape(-1, 3)

    saturation = hsv_pixels[:, 1]
    value = hsv_pixels[:, 2]
    mask = (value > 35) & (value < 245) & (saturation > 20)
    if mask.sum() < 10:
        mask = value > 25
    if mask.sum() < 10:
        return tuple(int(v) for v in np.median(pixels, axis=0).round().tolist())

    selected = pixels[mask]
    color = np.median(selected, axis=0).round().astype(int)
    return tuple(int(v) for v in color.tolist())


def _bgr_to_lab_feature(color_bgr: tuple[int, int, int]) -> np.ndarray:
    pixel = np.uint8([[list(color_bgr)]])
    lab = cv2.cvtColor(pixel, cv2.COLOR_BGR2LAB).reshape(3).astype(np.float32)
    return lab


def _kmeans_two_clusters(features: np.ndarray, max_iter: int = 30) -> tuple[np.ndarray, np.ndarray]:
    if len(features) < 2:
        return np.zeros(len(features), dtype=int), features.copy()

    distances = np.linalg.norm(features[:, None, :] - features[None, :, :], axis=2)
    first = int(np.argmin(features[:, 0]))
    second = int(np.argmax(distances[first]))
    centers = np.vstack([features[first], features[second]]).astype(np.float32)

    labels = np.zeros(len(features), dtype=int)
    for _ in range(max_iter):
        new_labels = np.argmin(
            np.linalg.norm(features[:, None, :] - centers[None, :, :], axis=2),
            axis=1,
        )
        if np.array_equal(labels, new_labels):
            break
        labels = new_labels
        for cluster_id in (0, 1):
            cluster = features[labels == cluster_id]
            if len(cluster) > 0:
                centers[cluster_id] = cluster.mean(axis=0)

    return labels, centers
