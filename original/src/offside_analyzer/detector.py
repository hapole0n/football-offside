from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class ObjectDetection:
    id: int
    class_id: int
    class_name: str
    confidence: float
    bbox: tuple[int, int, int, int]

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0

    @property
    def width(self) -> int:
        x1, _, x2, _ = self.bbox
        return max(0, x2 - x1)

    @property
    def height(self) -> int:
        _, y1, _, y2 = self.bbox
        return max(0, y2 - y1)

    @property
    def area(self) -> int:
        return self.width * self.height


class YOLODetector:
    """Thin wrapper around Ultralytics YOLO.

    The project uses a COCO-pretrained YOLO11n model. For this task we keep
    only the classes that are useful for offside reasoning: person and sports ball.
    """

    allowed_classes = {"person", "sports ball"}

    def __init__(
        self,
        model_path: str,
        confidence: float = 0.25,
        iou: float = 0.45,
        device: str | None = None,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "Ultralytics is not installed. Run: pip install -r requirements.txt"
            ) from exc

        self.model_path = model_path
        self.confidence = confidence
        self.iou = iou
        self.device = device
        self.model = YOLO(model_path)

    def detect(self, frame_bgr: np.ndarray) -> list[ObjectDetection]:
        kwargs = {
            "source": frame_bgr,
            "conf": self.confidence,
            "iou": self.iou,
            "verbose": False,
        }
        if self.device:
            kwargs["device"] = self.device

        result = self.model.predict(**kwargs)[0]
        detections: list[ObjectDetection] = []
        names = result.names

        for raw_idx, box in enumerate(result.boxes):
            class_id = int(box.cls.item())
            class_name = str(names[class_id])
            if class_name not in self.allowed_classes:
                continue

            xyxy = box.xyxy[0].detach().cpu().numpy().round().astype(int)
            x1, y1, x2, y2 = self._clip_box(xyxy, frame_bgr.shape)
            if x2 <= x1 or y2 <= y1:
                continue
            confidence = float(box.conf.item())
            detections.append(
                ObjectDetection(
                    id=len(detections),
                    class_id=class_id,
                    class_name=class_name,
                    confidence=confidence,
                    bbox=(x1, y1, x2, y2),
                )
            )

        return detections

    @staticmethod
    def _clip_box(xyxy: Iterable[int], shape: tuple[int, int, int]) -> tuple[int, int, int, int]:
        height, width = shape[:2]
        x1, y1, x2, y2 = [int(v) for v in xyxy]
        x1 = max(0, min(width - 1, x1))
        x2 = max(0, min(width - 1, x2))
        y1 = max(0, min(height - 1, y1))
        y2 = max(0, min(height - 1, y2))
        return x1, y1, x2, y2
