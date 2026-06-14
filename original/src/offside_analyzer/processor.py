from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2

from offside_analyzer.detector import ObjectDetection, YOLODetector
from offside_analyzer.io_utils import ensure_dir, safe_stem
from offside_analyzer.offside import OffsideResult, analyze_offside_risk
from offside_analyzer.spatial_clustering import SpatialClustering, cluster_player_positions
from offside_analyzer.team_classifier import classify_teams
from offside_analyzer.visualization import draw_analysis


def process_image(
    image_path: Path,
    output_dir: Path,
    detector: YOLODetector,
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    frame = cv2.imread(str(image_path))
    if frame is None:
        return [{"file": str(image_path), "media_type": "image", "status": "read_error"}]

    detections = detector.detect(frame)
    players, balls = _split_detections(detections)
    team_info = classify_teams(frame, players)
    spatial_info = cluster_player_positions(
        players,
        eps_px=float(config["clustering"]["spatial_eps_px"]),
        min_samples=int(config["clustering"]["min_samples"]),
    )
    result = analyze_offside_risk(
        players=players,
        balls=balls,
        team_by_id=team_info.team_by_id,
        direction=config["analysis"]["direction"],
        attacking_team=config["analysis"]["attacking_team"],
        attacker_index=config["analysis"]["attacker_index"],
        borderline_px=float(config["analysis"]["borderline_px"]),
        high_risk_px=float(config["analysis"]["high_risk_px"]),
    )

    annotated = draw_analysis(
        frame,
        players,
        balls,
        team_info.team_by_id,
        spatial_info.cluster_by_id,
        result,
        config["analysis"]["direction"],
    )
    output_image = output_dir / f"{safe_stem(image_path)}_annotated.jpg"
    cv2.imwrite(str(output_image), annotated)

    return [
        _summary_row(
            media_path=image_path,
            media_type="image",
            frame_index=None,
            output_path=output_image,
            players=players,
            balls=balls,
            spatial=spatial_info,
            team_note=team_info.confidence_note,
            result=result,
        )
    ]


def process_video(
    video_path: Path,
    output_dir: Path,
    detector: YOLODetector,
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        return [{"file": str(video_path), "media_type": "video", "status": "read_error"}]

    frame_step = max(1, int(config["analysis"]["frame_step"]))
    frames_dir = ensure_dir(output_dir / f"{safe_stem(video_path)}_frames")
    rows: list[dict[str, Any]] = []
    frame_index = 0

    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if frame_index % frame_step != 0:
            frame_index += 1
            continue

        detections = detector.detect(frame)
        players, balls = _split_detections(detections)
        team_info = classify_teams(frame, players)
        spatial_info = cluster_player_positions(
            players,
            eps_px=float(config["clustering"]["spatial_eps_px"]),
            min_samples=int(config["clustering"]["min_samples"]),
        )
        result = analyze_offside_risk(
            players=players,
            balls=balls,
            team_by_id=team_info.team_by_id,
            direction=config["analysis"]["direction"],
            attacking_team=config["analysis"]["attacking_team"],
            attacker_index=config["analysis"]["attacker_index"],
            borderline_px=float(config["analysis"]["borderline_px"]),
            high_risk_px=float(config["analysis"]["high_risk_px"]),
        )
        annotated = draw_analysis(
            frame,
            players,
            balls,
            team_info.team_by_id,
            spatial_info.cluster_by_id,
            result,
            config["analysis"]["direction"],
        )
        output_frame = frames_dir / f"frame_{frame_index:06d}.jpg"
        cv2.imwrite(str(output_frame), annotated)
        rows.append(
            _summary_row(
                media_path=video_path,
                media_type="video",
                frame_index=frame_index,
                output_path=output_frame,
                players=players,
                balls=balls,
                spatial=spatial_info,
                team_note=team_info.confidence_note,
                result=result,
            )
        )
        frame_index += 1

    capture.release()
    return rows


def _split_detections(detections: list[ObjectDetection]) -> tuple[list[ObjectDetection], list[ObjectDetection]]:
    players = [item for item in detections if item.class_name == "person"]
    balls = [item for item in detections if item.class_name == "sports ball"]
    return players, balls


def _summary_row(
    media_path: Path,
    media_type: str,
    frame_index: int | None,
    output_path: Path,
    players: list[ObjectDetection],
    balls: list[ObjectDetection],
    spatial: SpatialClustering,
    team_note: str,
    result: OffsideResult,
) -> dict[str, Any]:
    return {
        "file": str(media_path),
        "media_type": media_type,
        "frame": frame_index if frame_index is not None else "",
        "status": result.status,
        "message": result.message,
        "players_count": len(players),
        "balls_count": len(balls),
        "spatial_clusters_count": spatial.clusters_count,
        "spatial_noise_count": spatial.noise_count,
        "attacking_team": result.attacking_team or "",
        "defending_team": result.defending_team or "",
        "attacker_id": result.attacker.id if result.attacker else "",
        "second_last_defender_id": result.second_last_defender.id if result.second_last_defender else "",
        "ball_id": result.ball.id if result.ball else "",
        "defender_line_x": _round_or_blank(result.defender_line_x),
        "margin_px": _round_or_blank(result.margin_px),
        "ahead_of_ball": "" if result.ahead_of_ball is None else result.ahead_of_ball,
        "team_note": team_note,
        "output": str(output_path),
    }


def _round_or_blank(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:.2f}"
