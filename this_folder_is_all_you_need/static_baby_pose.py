#!/usr/bin/env python3
"""Evaluate baby pose predictions using pose_output_labels.json and prediict_results.json."""

import argparse
import csv
import json
import shutil
import tarfile
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay


PRED_POSE_MAP = {
    "NOBODY": "pose_unknown",
    "UNKNOWN": "pose_unknown",
    "SUPINE": "supine",
    "LATERAL": "lateral",
    "PRONE": "prone",
    "MULTI": "multi",
}


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MERGED_LATERAL_SUPINE = "supine_lateral"


def normalize_pose(label: str, merge_lateral_supine: bool) -> str:
    if merge_lateral_supine and label in {"lateral", "supine"}:
        return MERGED_LATERAL_SUPINE
    return label


def imread_unicode(path: Path):
    raw = np.fromfile(str(path), dtype=np.uint8)
    if raw.size == 0:
        return None
    return cv2.imdecode(raw, cv2.IMREAD_COLOR)


def imwrite_unicode(path: Path, image) -> bool:
    ok, encoded = cv2.imencode(path.suffix or ".png", image)
    if not ok:
        return False
    encoded.tofile(str(path))
    return True


def safe_part(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in value)


def find_image_path(image_dir: Path, image_name: str) -> Path | None:
    path = image_dir / image_name
    if path.exists():
        return path
    matches = list(image_dir.rglob(image_name))
    return matches[0] if matches else None


def label_base_names(image_name: str) -> list[str]:
    path = Path(image_name)
    ext = path.suffix.lower().lstrip(".")
    stem = path.stem
    names = []
    if ext:
        names.append(f"{stem}_{ext}_Label")
    names.append(f"{stem}_Label")
    return names


def find_label_source(label_dir: Path, image_name: str) -> Path | None:
    for base in label_base_names(image_name):
        for suffix in (".json", ".tar"):
            candidate = label_dir / f"{base}{suffix}"
            if candidate.exists():
                return candidate
    for base in label_base_names(image_name):
        matches = list(label_dir.rglob(f"{base}.json")) + list(label_dir.rglob(f"{base}.tar"))
        if matches:
            return matches[0]
    return None


def copy_label_json(label_source: Path, dst_dir: Path) -> Path | None:
    if label_source.suffix.lower() == ".json":
        dst = dst_dir / label_source.name
        shutil.copy2(label_source, dst)
        return dst

    if label_source.suffix.lower() != ".tar":
        return None

    with tarfile.open(label_source, "r") as tar:
        json_members = [m for m in tar.getmembers() if m.isfile() and m.name.lower().endswith(".json")]
        if not json_members:
            return None
        member = json_members[0]
        extracted = tar.extractfile(member)
        if extracted is None:
            return None
        dst = dst_dir / Path(member.name).name
        dst.write_bytes(extracted.read())
        return dst


def color_for_class(class_id: int) -> tuple[int, int, int]:
    palette = [
        (0, 255, 255),
        (255, 0, 255),
        (0, 165, 255),
        (255, 255, 0),
        (0, 255, 0),
        (255, 128, 0),
        (128, 0, 255),
        (0, 128, 255),
    ]
    return palette[class_id % len(palette)]


def draw_detection_box(image, det: dict, index: int) -> None:
    coords = det.get("coords") or []
    class_id = int(det.get("class_id", 0))
    color = color_for_class(class_id)
    thickness = max(2, int(round(min(image.shape[:2]) / 450)))

    if len(coords) == 8:
        points = np.array(coords, dtype=np.int32).reshape(4, 2)
        cv2.polylines(image, [points], isClosed=True, color=color, thickness=thickness, lineType=cv2.LINE_AA)
        x, y = points.min(axis=0)
    elif len(coords) >= 4:
        x1, y1, x2, y2 = [int(round(v)) for v in coords[:4]]
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
        x, y = x1, y1
    else:
        return

    label = f"{index}"
    cv2.rectangle(image, (int(x), max(0, int(y) - 24)), (int(x) + 32, max(0, int(y))), color, -1)
    cv2.putText(image, label, (int(x) + 6, max(18, int(y) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)


def draw_side_panel(image, gt: str, pred: str, detections: list[dict]):
    panel_w = max(360, min(520, image.shape[1] // 2))
    canvas = np.full((image.shape[0], image.shape[1] + panel_w, 3), 245, dtype=np.uint8)
    canvas[:, :image.shape[1]] = image

    x0 = image.shape[1]
    cv2.rectangle(canvas, (x0, 0), (x0 + panel_w - 1, image.shape[0] - 1), (245, 245, 245), -1)
    cv2.line(canvas, (x0, 0), (x0, image.shape[0]), (190, 190, 190), 2)

    font = cv2.FONT_HERSHEY_SIMPLEX
    title_scale = 0.78
    text_scale = 0.58
    small_scale = 0.48
    y = 34
    cv2.putText(canvas, "Pose", (x0 + 18, y), font, title_scale, (30, 30, 30), 2, cv2.LINE_AA)
    y += 34
    cv2.putText(canvas, f"GT: {gt}", (x0 + 18, y), font, text_scale, (0, 120, 0), 2, cv2.LINE_AA)
    y += 28
    cv2.putText(canvas, f"Pred: {pred}", (x0 + 18, y), font, text_scale, (0, 0, 200), 2, cv2.LINE_AA)
    y += 44

    cv2.putText(canvas, "Pred boxes", (x0 + 18, y), font, title_scale, (30, 30, 30), 2, cv2.LINE_AA)
    y += 34

    if not detections:
        cv2.putText(canvas, "No detection box data", (x0 + 18, y), font, text_scale, (90, 90, 90), 1, cv2.LINE_AA)
        return canvas

    max_rows = max(1, (image.shape[0] - y - 20) // 48)
    for idx, det in enumerate(detections[:max_rows], 1):
        class_id = int(det.get("class_id", 0))
        class_name = str(det.get("class_name", f"class_{class_id}"))
        conf = float(det.get("conf", 0.0))
        color = color_for_class(class_id)
        cv2.rectangle(canvas, (x0 + 18, y - 18), (x0 + 42, y + 6), color, -1)
        cv2.putText(canvas, str(idx), (x0 + 24, y), font, 0.52, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"{class_name}  {conf:.3f}", (x0 + 52, y), font, text_scale, (35, 35, 35), 1, cv2.LINE_AA)
        coords = det.get("coords") or []
        coord_text = ",".join(str(int(round(float(v)))) for v in coords[:8])
        cv2.putText(canvas, coord_text[:42], (x0 + 52, y + 22), font, small_scale, (95, 95, 95), 1, cv2.LINE_AA)
        y += 48

    if len(detections) > max_rows:
        cv2.putText(canvas, f"... {len(detections) - max_rows} more", (x0 + 18, y), font, text_scale, (90, 90, 90), 1, cv2.LINE_AA)

    return canvas


def draw_wrong_sample(image_path: Path, dst_path: Path, gt: str, pred: str, detections: list[dict]) -> bool:
    image = imread_unicode(image_path)
    if image is None:
        return False

    for idx, det in enumerate(detections, 1):
        draw_detection_box(image, det, idx)

    lines = [f"GT: {gt}", f"Pred: {pred}"]
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.7, min(image.shape[1], image.shape[0]) / 900)
    thickness = max(2, int(round(font_scale * 2)))
    margin = 14
    line_gap = int(14 * font_scale)
    sizes = [cv2.getTextSize(line, font, font_scale, thickness)[0] for line in lines]
    box_w = max(w for w, _ in sizes) + margin * 2
    box_h = sum(h for _, h in sizes) + line_gap * (len(lines) - 1) + margin * 2

    overlay = image.copy()
    cv2.rectangle(overlay, (8, 8), (8 + box_w, 8 + box_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, image, 0.45, 0, image)
    cv2.rectangle(image, (8, 8), (8 + box_w, 8 + box_h), (255, 255, 255), 2)

    y = 8 + margin + sizes[0][1]
    colors = [(0, 255, 0), (0, 0, 255)]
    for idx, line in enumerate(lines):
        cv2.putText(image, line, (8 + margin, y), font, font_scale, colors[idx], thickness, cv2.LINE_AA)
        y += sizes[idx][1] + line_gap

    image = draw_side_panel(image, gt, pred, detections)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    return imwrite_unicode(dst_path, image)


def export_wrong_samples(rows: list[tuple[str, str, str, list[dict]]], image_dir: Path, label_dir: Path, wrong_dir: Path) -> None:
    wrong_dir.mkdir(parents=True, exist_ok=True)
    summary_path = wrong_dir / "wrong_samples.csv"
    exported = 0

    with summary_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "gt_pose", "pred_pose", "pred_box_count", "annotated_image", "json_copied"])

        for image_name, gt, pred, detections in rows:
            if gt == pred:
                continue

            image_path = find_image_path(image_dir, image_name)
            label_source = find_label_source(label_dir, image_name)

            copied_json = ""
            annotated_image = ""

            if image_path is not None:
                image_name_out = f"{image_path.stem}__GT_{safe_part(gt)}__PRED_{safe_part(pred)}{image_path.suffix}"
                image_dst = wrong_dir / image_name_out
                if draw_wrong_sample(image_path, image_dst, gt, pred, detections):
                    annotated_image = image_dst.name

            if label_source is not None:
                copied = copy_label_json(label_source, wrong_dir)
                if copied is not None:
                    copied_json = copied.name

            writer.writerow([image_name, gt, pred, len(detections), annotated_image, copied_json])
            exported += 1

    print(f"wrong samples: {exported}")
    print(f"wrote: {summary_path}")


def report_to_rows(report_dict: dict) -> list[dict]:
    rows = []
    for label, metrics in report_dict.items():
        if label == "accuracy":
            rows.append({
                "label": "accuracy",
                "precision": "",
                "recall": "",
                "f1-score": round(metrics, 4),
                "support": "",
                "row_type": "summary",
            })
            continue
        rows.append({
            "label": label,
            "precision": round(metrics["precision"], 4),
            "recall": round(metrics["recall"], 4),
            "f1-score": round(metrics["f1-score"], 4),
            "support": int(metrics["support"]),
            "row_type": "summary" if label.endswith("avg") else "class",
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate pose predictions only.")
    parser.add_argument(
        "--input-dir",
        default=r"E:\测试数据\内部收集\new_dxw_sleep_data_0506_02",
        help="Folder containing pose_output_labels.json and prediict_results.json.",
    )
    parser.add_argument("--out-dir", default="", help="Output folder. Default: --input-dir")
    parser.add_argument("--image-dir", default="", help="Image folder. Default: --input-dir")
    parser.add_argument("--label-dir", default="", help="Label JSON/TAR folder. Default: --input-dir")
    parser.add_argument("--wrong-dir", default="", help="Wrong sample output folder. Default: out-dir/baby_pose_wrong_samples")
    parser.add_argument("--no-export-wrong", action="store_true", help="Do not copy wrong samples and annotated images.")
    parser.add_argument(
        "--merge-lateral-supine",
        action="store_true",
        help="Evaluate lateral and supine as one merged class.",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    out_dir = Path(args.out_dir) if args.out_dir else input_dir
    image_dir = Path(args.image_dir) if args.image_dir else input_dir
    label_dir = Path(args.label_dir) if args.label_dir else input_dir
    wrong_dir = Path(args.wrong_dir) if args.wrong_dir else out_dir / "baby_pose_wrong_samples"
    out_dir.mkdir(parents=True, exist_ok=True)

    pose_path = input_dir / "pose_output_labels.json"
    pred_path = input_dir / "prediict_results.json"

    pose_labels = {
        item["image"]: item["label_desc"]
        for item in json.loads(pose_path.read_text(encoding="utf-8-sig"))
    }
    pred_json = json.loads(pred_path.read_text(encoding="utf-8-sig"))
    preds = {
        item["file"]: PRED_POSE_MAP.get(item["pose"], item["pose"])
        for item in pred_json["samples"]
    }
    detections_by_image = {
        item["file"]: item.get("detections", [])
        for item in pred_json["samples"]
    }

    images = sorted(set(pose_labels) & set(preds))
    y_true = [normalize_pose(pose_labels[image], args.merge_lateral_supine) for image in images]
    y_pred = [normalize_pose(preds[image], args.merge_lateral_supine) for image in images]

    print(f"valid samples: {len(images)}")
    print(f"gt only     : {len(set(pose_labels) - set(preds))}")
    print(f"pred only   : {len(set(preds) - set(pose_labels))}")

    detail_path = out_dir / "baby_pose_results.csv"
    with detail_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "gt_pose", "pred_pose", "pose_correct"])
        for image, gt, pred in zip(images, y_true, y_pred):
            writer.writerow([image, gt, pred, int(gt == pred)])

    if not args.no_export_wrong:
        export_wrong_samples(
            [(image, gt, pred, detections_by_image.get(image, [])) for image, gt, pred in zip(images, y_true, y_pred)],
            image_dir,
            label_dir,
            wrong_dir,
        )

    labels = sorted(set(y_true + y_pred))
    report_dict = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    report_text = classification_report(y_true, y_pred, labels=labels, zero_division=0)

    metrics_txt = out_dir / "baby_pose_metrics.txt"
    metrics_txt.write_text(report_text, encoding="utf-8")

    metrics_csv = out_dir / "baby_pose_metrics.csv"
    pd.DataFrame(report_to_rows(report_dict)).to_csv(metrics_csv, index=False, encoding="utf-8-sig")

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, cmap="Greens", xticks_rotation=45)
    ax.set_title("Pose Confusion Matrix")
    plt.tight_layout()
    cm_path = out_dir / "baby_pose_confusion_matrix.png"
    fig.savefig(cm_path, dpi=150)

    print(f"wrote: {detail_path}")
    print(f"wrote: {metrics_txt}")
    print(f"wrote: {metrics_csv}")
    print(f"wrote: {cm_path}")


if __name__ == "__main__":
    main()
