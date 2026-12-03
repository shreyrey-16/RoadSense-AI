from dataclasses import dataclass
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation


@dataclass
class Config:
    confidence: float = 0.35
    alpha: float = 0.45
    canny_low: int = 70
    canny_high: int = 160
    semantic: bool = True
    high_confidence_threshold: float = 0.75


class RoadSensePipeline:
    """Pretrained YOLO instance segmentation + Cityscapes SegFormer + Canny."""
    YOLO_WEIGHTS = "yolov8n-seg.pt"
    SEG_WEIGHTS = "nvidia/segformer-b0-finetuned-cityscapes-1024-1024"

    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.yolo = YOLO(self.YOLO_WEIGHTS)
        self.processor = None
        self.segmenter = None
        self.labels = None

    def _load_segmenter(self):
        if self.segmenter is None:
            self.processor = AutoImageProcessor.from_pretrained(self.SEG_WEIGHTS)
            self.segmenter = SegformerForSemanticSegmentation.from_pretrained(
                self.SEG_WEIGHTS
            ).to(self.device).eval()
            self.labels = self.segmenter.config.id2label

    @staticmethod
    def _color(seed):
        rng = np.random.default_rng(seed + 211)
        return tuple(int(v) for v in rng.integers(45, 235, 3))

    def process(self, rgb, cfg: Config):
        rgb = np.asarray(rgb, dtype=np.uint8)
        h, w = rgb.shape[:2]
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        pred = self.yolo.predict(
            rgb, conf=cfg.confidence, imgsz=640, device=self.device, verbose=False
        )[0]

        vis = bgr.copy()
        objects = []
        if pred.masks is not None:
            masks = pred.masks.data.cpu().numpy()
            for i, mask in enumerate(masks):
                m = cv2.resize(
                    mask.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST
                ) > 0.5
                color = self._color(i)
                vis[m] = (
                    vis[m].astype(np.float32) * (1 - cfg.alpha)
                    + np.array(color) * cfg.alpha
                ).astype(np.uint8)

        if pred.boxes is not None:
            for i in range(len(pred.boxes)):
                box = pred.boxes.xyxy[i].cpu().numpy().astype(int)
                cls = int(pred.boxes.cls[i])
                score = float(pred.boxes.conf[i])
                name = self.yolo.names.get(cls, str(cls))
                x1, y1, x2, y2 = box.tolist()
                cv2.rectangle(vis, (x1, y1), (x2, y2), (30, 220, 245), 2)
                cv2.putText(
                    vis, f"{name} {score:.2f}", (x1, max(20, y1 - 7)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 220, 245), 2, cv2.LINE_AA
                )
                objects.append({
                    "class": name,
                    "confidence": round(score, 4),
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                })

        # These are prediction-confidence statistics, not correctness/accuracy.
        confidences = [float(obj["confidence"]) for obj in objects]
        avg_confidence = float(np.mean(confidences)) if confidences else 0.0
        high_confidence_count = sum(
            score >= cfg.high_confidence_threshold for score in confidences
        )

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        lo = min(cfg.canny_low, cfg.canny_high - 1)
        hi = max(cfg.canny_high, lo + 1)
        edges = cv2.Canny(gray, lo, hi)
        edge_vis = vis.copy()
        edge_vis[edges > 0] = (0, 220, 255)

        semantic = None
        road_share = None
        if cfg.semantic:
            self._load_segmenter()
            inputs = self.processor(images=rgb, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.inference_mode():
                logits = self.segmenter(**inputs).logits
                logits = torch.nn.functional.interpolate(
                    logits, size=(h, w), mode="bilinear", align_corners=False
                )
                ids = logits.argmax(1)[0].cpu().numpy()
            color_map = np.zeros((h, w, 3), dtype=np.uint8)
            for label in np.unique(ids):
                color_map[ids == label] = self._color(int(label) + 100)
            sem = cv2.addWeighted(bgr, 1 - cfg.alpha, color_map, cfg.alpha, 0)
            semantic = cv2.cvtColor(sem, cv2.COLOR_BGR2RGB)
            road_ids = [
                int(k) for k, v in self.labels.items() if str(v).lower() == "road"
            ]
            if road_ids:
                road_share = float(np.isin(ids, road_ids).mean() * 100)

        return {
            "detected": cv2.cvtColor(vis, cv2.COLOR_BGR2RGB),
            "objects": objects,
            "edges": edges,
            "edge_overlay": cv2.cvtColor(edge_vis, cv2.COLOR_BGR2RGB),
            "semantic": semantic,
            "road_share": road_share,
            "object_count": len(objects),
            "avg_confidence": avg_confidence,
            "high_confidence_count": high_confidence_count,
            "high_confidence_threshold": cfg.high_confidence_threshold,
        }
