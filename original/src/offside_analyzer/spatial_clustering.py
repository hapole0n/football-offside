from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from offside_analyzer.detector import ObjectDetection


NOISE = -1
UNVISITED = -99


@dataclass
class SpatialClustering:
    cluster_by_id: dict[int, int]
    clusters_count: int
    noise_count: int


def cluster_player_positions(
    players: list[ObjectDetection],
    eps_px: float,
    min_samples: int,
) -> SpatialClustering:
    if not players:
        return SpatialClustering({}, 0, 0)

    points = np.array([player.center for player in players], dtype=np.float32)
    labels = _dbscan(points, eps=eps_px, min_samples=min_samples)
    cluster_by_id = {player.id: int(label) for player, label in zip(players, labels)}
    clusters = {int(label) for label in labels if int(label) >= 0}
    noise_count = int(np.sum(labels == NOISE))
    return SpatialClustering(cluster_by_id, len(clusters), noise_count)


def _dbscan(points: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    labels = np.full(len(points), UNVISITED, dtype=int)
    cluster_id = 0

    for point_idx in range(len(points)):
        if labels[point_idx] != UNVISITED:
            continue

        neighbors = _region_query(points, point_idx, eps)
        if len(neighbors) < min_samples:
            labels[point_idx] = NOISE
            continue

        _expand_cluster(points, labels, point_idx, neighbors, cluster_id, eps, min_samples)
        cluster_id += 1

    return labels


def _expand_cluster(
    points: np.ndarray,
    labels: np.ndarray,
    point_idx: int,
    neighbors: list[int],
    cluster_id: int,
    eps: float,
    min_samples: int,
) -> None:
    labels[point_idx] = cluster_id
    queue = list(neighbors)
    cursor = 0

    while cursor < len(queue):
        neighbor_idx = queue[cursor]
        if labels[neighbor_idx] == NOISE:
            labels[neighbor_idx] = cluster_id
        if labels[neighbor_idx] != UNVISITED:
            cursor += 1
            continue

        labels[neighbor_idx] = cluster_id
        neighbor_neighbors = _region_query(points, neighbor_idx, eps)
        if len(neighbor_neighbors) >= min_samples:
            for candidate in neighbor_neighbors:
                if candidate not in queue:
                    queue.append(candidate)
        cursor += 1


def _region_query(points: np.ndarray, point_idx: int, eps: float) -> list[int]:
    distances = np.linalg.norm(points - points[point_idx], axis=1)
    return np.where(distances <= eps)[0].astype(int).tolist()
