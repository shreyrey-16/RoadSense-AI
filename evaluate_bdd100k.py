"""Evaluate YOLOv8n-seg detections against BDD100K legacy per-image labels.

This computes box-based precision/recall at a chosen confidence threshold and
VOC-style AP/mAP at IoU=0.50. It does not evaluate segmentation masks.

Example (PowerShell):
python evaluate_bdd100k.py --images "C:\\Users\\hp\\Downloads\\bdd100k_images_100k\\images\\100k\\val" --labels "C:\\Users\\hp\\Downloads\\bdd100k_labels.zip" --limit 555

Omit --limit to evaluate all matching validation images.
"""
from __future__ import annotations

import argparse
import json
import math
import zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image
from ultralytics import YOLO

# Map COCO names emitted by yolov8n-seg.pt to BDD100K label categories.
# These are class-name correspondences, not a claim that datasets are identical.
COCO_TO_BDD = {
    "car": "car",
    "bus": "bus",
    "truck": "truck",
    "bicycle": "bike",
    "motorcycle": "motor",
    "person": "person",
    "traffic light": "traffic light",
    "traffic sign": "traffic sign",
    "train": "train",
}
SUPPORTED_CLASSES = sorted(set(COCO_TO_BDD.values()))
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def box_iou(box, boxes):
    """IoU between one xyxy box and an Nx4 array."""
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.float32)
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    area_a = max(0, box[2] - box[0]) * max(0, box[3] - box[1])
    area_b = np.maximum(0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0, boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area_a + area_b - inter, 1e-9)


def read_annotations(zip_file, label_path):
    try:
        with zip_file.open(label_path) as f:
            data = json.load(f)
    except (KeyError, json.JSONDecodeError):
        return []

    gt = []
    for frame in data.get("frames", []):
        for obj in frame.get("objects", []):
            category = obj.get("category")
            b = obj.get("box2d")
            if category not in SUPPORTED_CLASSES or not isinstance(b, dict):
                continue
            try:
                xyxy = [float(b[k]) for k in ("x1", "y1", "x2", "y2")]
            except (KeyError, TypeError, ValueError):
                continue
            if not all(math.isfinite(v) for v in xyxy) or xyxy[2] <= xyxy[0] or xyxy[3] <= xyxy[1]:
                continue
            gt.append((category, xyxy))
    return gt


def voc_ap(recalls, precisions):
    """Area under the all-points interpolated precision-recall curve."""
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    change = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[change + 1] - mrec[change]) * mpre[change + 1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True, help="Folder containing BDD100K validation images")
    parser.add_argument("--labels", required=True, help="Path to bdd100k_labels.zip")
    parser.add_argument("--weights", default="yolov8n-seg.pt", help="YOLO weights (default: yolov8n-seg.pt)")
    parser.add_argument("--limit", type=int, default=0, help="Optional maximum matched images; 0 means all")
    parser.add_argument("--image-list", default=None, help="Optional text file containing exact image paths to evaluate, one per line")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.001, help="Low score cutoff for AP curve (default 0.001)")
    parser.add_argument("--report-conf", type=float, default=0.25, help="Confidence cutoff for displayed precision/recall")
    parser.add_argument("--iou", type=float, default=0.50, help="IoU threshold (default 0.50)")
    parser.add_argument("--device", default=None, help="Examples: cpu, 0; default auto")
    parser.add_argument("--output", default="roadsense_bdd100k_metrics.csv")
    args = parser.parse_args()

    image_root = Path(args.images).expanduser()
    label_zip_path = Path(args.labels).expanduser()
    if not image_root.is_dir():
        raise SystemExit(f"Image folder not found: {image_root}")
    if not label_zip_path.is_file():
        raise SystemExit(f"Label ZIP not found: {label_zip_path}")

    print("Indexing annotation ZIP...")
    zf = zipfile.ZipFile(label_zip_path)
    label_by_stem = {}
    label_json_paths = []
    for name in zf.namelist():
        if not name.lower().endswith(".json"):
            continue
        parts = tuple(part.lower() for part in PurePosixPath(name).parts)
        # Allow an extra parent directory in different BDD label ZIP layouts.
        if "val" not in parts:
            continue
        label_json_paths.append(name)
        label_by_stem.setdefault(PurePosixPath(name).stem.lower(), name)

    if args.image_list:
        list_path = Path(args.image_list).expanduser()
        if not list_path.is_file():
            raise SystemExit(f"Image list file not found: {list_path}")
        raw_lines = [
            line.strip().strip('"').strip("'")
            for line in list_path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        ]
        listed = [Path(line).expanduser() for line in raw_lines]
        existing = [p for p in listed if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
        # Preserve dashboard order and match image stems case-insensitively.
        images = [p for p in existing if p.stem.lower() in label_by_stem]
        if not images:
            print(f"Image-list entries: {len(listed)}; existing image files: {len(existing)}; val JSON annotations: {len(label_json_paths)}")
            print("Image stem examples:", [p.stem for p in existing[:5]])
            print("Annotation stem examples:", list(label_by_stem.keys())[:5])
            print("Annotation ZIP path examples:", label_json_paths[:3])
    else:
        images = sorted(
            (p for p in image_root.rglob("*") if p.suffix.lower() in IMAGE_EXTS and p.stem.lower() in label_by_stem),
            key=lambda p: str(p).lower()
        )
        if args.limit > 0:
            images = images[:args.limit]
    if not images:
        raise SystemExit("No matching image paths and validation JSON annotations found. See diagnostic counts/stems above; verify the image list and labels ZIP.")

    print(f"Matched validation images: {len(images)}")
    print("Loading YOLO model...")
    model = YOLO(args.weights)

    # Ground truths per image and class; predictions retain score and xyxy.
    ground_truth = defaultdict(lambda: defaultdict(list))
    predictions = defaultdict(list)
    class_gt_counts = defaultdict(int)
    errors = 0

    for index, image_path in enumerate(images, 1):
        label_path = label_by_stem[image_path.stem.lower()]
        gt_items = read_annotations(zf, label_path)
        for category, box in gt_items:
            ground_truth[image_path.stem][category].append(box)
            class_gt_counts[category] += 1

        try:
            result = model.predict(
                source=str(image_path), conf=args.conf, iou=0.7, imgsz=args.imgsz,
                device=args.device, verbose=False
            )[0]
            if result.boxes is not None:
                boxes = result.boxes.xyxy.cpu().numpy()
                scores = result.boxes.conf.cpu().numpy()
                class_ids = result.boxes.cls.cpu().numpy().astype(int)
                for box, score, class_id in zip(boxes, scores, class_ids):
                    coco_name = model.names.get(int(class_id), str(class_id))
                    bdd_name = COCO_TO_BDD.get(coco_name)
                    if bdd_name is None:
                        continue
                    predictions[bdd_name].append({
                        "image": image_path.stem,
                        "box": box.astype(float),
                        "score": float(score),
                    })
        except Exception as exc:
            errors += 1
            print(f"[{index}/{len(images)}] Error on {image_path.name}: {exc}")

        if index % 100 == 0 or index == len(images):
            print(f"Processed {index}/{len(images)}")

    rows = []
    class_aps = []
    all_tp = all_fp = all_fn = 0

    for category in SUPPORTED_CLASSES:
        n_gt = class_gt_counts[category]
        preds = sorted(predictions[category], key=lambda p: p["score"], reverse=True)
        matched_by_image = {
            image_id: np.zeros(len(boxes), dtype=bool)
            for image_id, boxes_by_class in ground_truth.items()
            for boxes in [boxes_by_class.get(category, [])]
        }
        tp_curve = np.zeros(len(preds), dtype=np.float64)
        fp_curve = np.zeros(len(preds), dtype=np.float64)

        for i, pred in enumerate(preds):
            image_id = pred["image"]
            gt_boxes = np.asarray(ground_truth[image_id].get(category, []), dtype=np.float32).reshape(-1, 4)
            if len(gt_boxes) == 0:
                fp_curve[i] = 1
                continue
            ious = box_iou(pred["box"], gt_boxes)
            best = int(np.argmax(ious))
            if ious[best] >= args.iou and not matched_by_image[image_id][best]:
                tp_curve[i] = 1
                matched_by_image[image_id][best] = True
            else:
                fp_curve[i] = 1

        if n_gt > 0 and len(preds):
            cum_tp = np.cumsum(tp_curve)
            cum_fp = np.cumsum(fp_curve)
            recalls = cum_tp / n_gt
            precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)
            ap = voc_ap(recalls, precisions)
        elif n_gt > 0:
            recalls = np.array([])
            precisions = np.array([])
            ap = 0.0
        else:
            recalls = np.array([])
            precisions = np.array([])
            ap = float("nan")

        # Fixed operating point at --report-conf, with one-to-one greedy matching.
        fixed_preds = [p for p in preds if p["score"] >= args.report_conf]
        fixed_tp = fixed_fp = 0
        fixed_matched = {
            image_id: np.zeros(len(boxes_by_class.get(category, [])), dtype=bool)
            for image_id, boxes_by_class in ground_truth.items()
        }
        for pred in fixed_preds:
            image_id = pred["image"]
            gt_boxes = np.asarray(ground_truth[image_id].get(category, []), dtype=np.float32).reshape(-1, 4)
            if len(gt_boxes) == 0:
                fixed_fp += 1
                continue
            ious = box_iou(pred["box"], gt_boxes)
            best = int(np.argmax(ious))
            if ious[best] >= args.iou and not fixed_matched[image_id][best]:
                fixed_tp += 1
                fixed_matched[image_id][best] = True
            else:
                fixed_fp += 1
        fixed_fn = max(0, n_gt - fixed_tp)
        precision = fixed_tp / (fixed_tp + fixed_fp) if fixed_tp + fixed_fp else 0.0
        recall = fixed_tp / n_gt if n_gt else float("nan")
        all_tp += fixed_tp
        all_fp += fixed_fp
        all_fn += fixed_fn
        if n_gt > 0:
            class_aps.append(ap)
        rows.append({
            "class": category, "ground_truth": n_gt, "predictions_at_conf": len(fixed_preds),
            "TP": fixed_tp, "FP": fixed_fp, "FN": fixed_fn,
            "precision_at_conf": precision, "recall_at_conf": recall, "AP50": ap,
        })

    evaluated_classes = len(class_aps)
    mean_ap = float(np.mean(class_aps)) if class_aps else 0.0
    micro_precision = all_tp / (all_tp + all_fp) if all_tp + all_fp else 0.0
    micro_recall = all_tp / (all_tp + all_fn) if all_tp + all_fn else 0.0

    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(args.output, index=False)
    print("\n=== RoadSense AI BDD100K box evaluation ===")
    print(f"Images evaluated: {len(images) - errors} successful / {len(images)} matched")
    print(f"Class mapping: {', '.join(f'{k}→{v}' for k, v in COCO_TO_BDD.items())}")
    print(f"IoU threshold: {args.iou:.2f}; report confidence: {args.report_conf:.3f}")
    print(f"Micro precision @ conf: {micro_precision:.4f}")
    print(f"Micro recall @ conf:    {micro_recall:.4f}")
    print(f"mAP@{args.iou:.2f}:             {mean_ap:.4f} ({evaluated_classes} classes with GT)")
    print(f"CSV report: {Path(args.output).resolve()}")
    print("\nPer-class metrics:")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nNote: box-based evaluation of mapped pretrained COCO classes against BDD100K labels; not official BDD100K benchmark scoring.")
    zf.close()


if __name__ == "__main__":
    main()
