#!/usr/bin/env python3
"""Run baby sleep inference and write static_baby_sleep.py input JSONs directly.

Outputs:
  - pose_output_labels.json
  - prediict_results.json

The GT pose is read from manual *_Label.json files. The GT state defaults to
"sleep" only when --include-status is enabled.
"""

import argparse
import csv
import json
import tarfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

CLASS_NAMES = [
    "eye",
    "eye_close",
    "eye_open",
    "mouth",
    "nose",
    "ear",
    "forehead",
    "front_head",
    "side_head",
    "top_head",
    "label11",
    "baby_hand",
    "baby_chin",
    "baby_chest",
    "baby_foot",
    "baby_leg",
    "baby_full_body",
    "baby_covered_full_body",
    "baby_hat",
    "baby_blinder",
    "baby_arm",
    "parents_hand",
    "parents_body",
    "supine",
    "prone",
    "lateral",
]

EYE_ID = 0
EYE_CLOSE_ID = 1
EYE_OPEN_ID = 2

FRONT_HEAD_CLASS = 7
SIDE_HEAD_CLASS = 8
TOP_HEAD_CLASS = 9
HEAD_CLASSES = {FRONT_HEAD_CLASS, SIDE_HEAD_CLASS, TOP_HEAD_CLASS}
FACE_ORGAN_CLASSES = {0, 1, 2, 3, 4, 5, 6}
BABY_CHIN_CLASS = 12

SUPINE_ID = 23
PRONE_ID = 24
LATERAL_ID = 25
MULTI_POSTURE = "MULTI"


def imread_unicode(path: Path):
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path: Path, image) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix or ".jpg", image)
    if not ok:
        return False
    encoded.tofile(str(path))
    return True


def to_gray_bgr(image):
    """Match train_obb_gray.py: convert BGR image to 3-channel grayscale."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def load_rename_maps(root: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for csv_path in root.glob("rename*_map*.csv"):
        try:
            with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    old_name = row.get("old_name")
                    new_name = row.get("new_name")
                    if old_name and new_name:
                        mapping[old_name] = new_name
        except Exception as exc:
            print(f"[WARN] skip rename map {csv_path.name}: {exc}")
    return mapping


def image_name_from_label_json(path: Path, data: dict, images_by_name: set[str], rename_map: dict[str, str]) -> str | None:
    candidates: list[str] = []
    file_info_name = data.get("FileInfo", {}).get("Name")
    if isinstance(file_info_name, str) and file_info_name:
        candidates.append(file_info_name)
        if file_info_name in rename_map:
            candidates.append(rename_map[file_info_name])

    suffix_map = [
        ("_png_Label.json", ".png"),
        ("_jpg_Label.json", ".jpg"),
        ("_jpeg_Label.json", ".jpeg"),
    ]
    for suffix, ext in suffix_map:
        if path.name.endswith(suffix):
            candidates.append(path.name[: -len(suffix)] + ext)

    for candidate in candidates:
        if candidate in images_by_name:
            return candidate
    return None


def frame_label_desc(data: dict) -> str | None:
    color_table = data.get("Models", {}).get("ColorLabelTableModel", []) or []
    id_to_desc = {
        int(item["ID"]): str(item.get("Desc", "")).strip()
        for item in color_table
        if "ID" in item
    }

    frame_model = data.get("Models", {}).get("FrameLabelModel") or {}
    struct_labels = frame_model.get("StructLabel", []) or []
    if not struct_labels:
        return None

    label_id = int(struct_labels[0].get("Label", 0))
    desc = id_to_desc.get(label_id)
    if not desc or desc.lower().startswith("label "):
        return None
    if desc == "unknown":
        return "pose_unknown"
    return desc


def iter_label_json_data(label_dir: Path):
    for label_json in sorted(label_dir.glob("*_Label.json")):
        try:
            yield label_json, json.loads(label_json.read_text(encoding="utf-8-sig"))
        except Exception as exc:
            print(f"[WARN] bad json {label_json.name}: {exc}")

    for label_tar in sorted(label_dir.glob("*_Label.tar")):
        try:
            with tarfile.open(label_tar, "r") as tar:
                members = [m for m in tar.getmembers() if m.isfile() and m.name.endswith("_Label.json")]
                if not members:
                    print(f"[WARN] no label json in tar {label_tar.name}")
                    continue
                member = members[0]
                extracted = tar.extractfile(member)
                if extracted is None:
                    print(f"[WARN] unreadable label json in tar {label_tar.name}")
                    continue
                data = json.loads(extracted.read().decode("utf-8-sig"))
                yield Path(member.name), data
        except Exception as exc:
            print(f"[WARN] bad tar {label_tar.name}: {exc}")


def build_gt_rows(label_dir: Path) -> tuple[list[dict], dict[str, str]]:
    image_files = sorted(p for p in label_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    images_by_name = {p.name for p in image_files}
    rename_map = load_rename_maps(label_dir)

    image_to_pose: dict[str, str] = {}
    missing_image = 0
    missing_pose = 0

    for label_json, data in iter_label_json_data(label_dir):
        image_name = image_name_from_label_json(label_json, data, images_by_name, rename_map)
        if image_name is None:
            missing_image += 1
            continue

        pose = frame_label_desc(data)
        if pose is None:
            missing_pose += 1
            continue

        image_to_pose[image_name] = pose

    pose_rows = [{"image": name, "label_desc": pose} for name, pose in sorted(image_to_pose.items())]

    print(f"[GT] matched={len(image_to_pose)} missing_image={missing_image} missing_pose={missing_pose}")
    return pose_rows, image_to_pose


def get_predictions(results):
    clss: list[int] = []
    confs: list[float] = []
    boxes = []

    for result in results:
        pred = result.obb if result.obb is not None else result.boxes
        if pred is None or len(pred) == 0:
            continue
        for box in pred:
            clss.append(int(box.cls.item()))
            confs.append(float(box.conf.item()))
            boxes.append(box)
    return clss, confs, boxes


def get_box_coords(box):
    if hasattr(box, "xyxyxyxy") and box.xyxyxyxy is not None:
        return box.xyxyxyxy.cpu().numpy().ravel()
    if hasattr(box, "xyxy") and box.xyxy is not None:
        return box.xyxy.cpu().numpy().ravel()
    return None


def detection_rows(clss: list[int], confs: list[float], boxes: list) -> list[dict]:
    rows = []
    for cls, conf, box in zip(clss, confs, boxes):
        coords = get_box_coords(box)
        if coords is None:
            continue
        rows.append({
            "class_id": cls,
            "class_name": CLASS_NAMES[cls] if cls < len(CLASS_NAMES) else f"class_{cls}",
            "conf": round(conf, 6),
            "coords": [round(float(x), 3) for x in coords.tolist()],
            "box_type": "obb" if len(coords) == 8 else "xyxy",
        })
    return rows


def calculate_iou(box1, box2) -> float:
    coords1 = get_box_coords(box1)
    coords2 = get_box_coords(box2)
    if coords1 is None or coords2 is None:
        return 0.0

    if len(coords1) == 8 and len(coords2) == 8:
        poly1 = coords1.reshape(4, 2).astype(np.float32)
        poly2 = coords2.reshape(4, 2).astype(np.float32)
        intersection_area, _ = cv2.intersectConvexConvex(poly1, poly2)
        area1 = cv2.contourArea(poly1)
        area2 = cv2.contourArea(poly2)
    elif len(coords1) == 4 and len(coords2) == 4:
        x1, y1, x2, y2 = map(float, coords1[:4])
        a1, b1, a2, b2 = map(float, coords2[:4])
        inter_w = max(0.0, min(x2, a2) - max(x1, a1))
        inter_h = max(0.0, min(y2, b2) - max(y1, b1))
        intersection_area = inter_w * inter_h
        area1 = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        area2 = max(0.0, a2 - a1) * max(0.0, b2 - b1)
    else:
        return 0.0

    union_area = area1 + area2 - intersection_area
    return float(intersection_area / union_area) if union_area > 0 else 0.0


def box_overlaps_box(box1, box2) -> bool:
    coords1 = get_box_coords(box1)
    coords2 = get_box_coords(box2)
    if coords1 is None or coords2 is None:
        return False

    if len(coords1) == 8 and len(coords2) == 8:
        poly1 = coords1.reshape(4, 2).astype(np.float32)
        poly2 = coords2.reshape(4, 2).astype(np.float32)
        intersection_area, _ = cv2.intersectConvexConvex(poly1, poly2)
        return intersection_area > 0

    if len(coords1) == 4 and len(coords2) == 4:
        x1, y1, x2, y2 = map(float, coords1[:4])
        a1, b1, a2, b2 = map(float, coords2[:4])
        return max(x1, a1) < min(x2, a2) and max(y1, b1) < min(y2, b2)

    return False


def is_multi_by_head(clss, boxes) -> bool:
    head_boxes = [(i, boxes[i]) for i, cls in enumerate(clss) if cls in HEAD_CLASSES]
    if len(head_boxes) < 2:
        return False

    non_overlapping = []
    for idx, box in head_boxes:
        if all(calculate_iou(box, old_box) <= 0.3 for _, old_box in non_overlapping):
            non_overlapping.append((idx, box))

    if len(non_overlapping) < 2:
        return False

    face_boxes = [
        boxes[i]
        for i, cls in enumerate(clss)
        if cls in FACE_ORGAN_CLASSES or cls == BABY_CHIN_CLASS
    ]
    if len(face_boxes) <= 1:
        return False

    for _, head_box in non_overlapping:
        covered = sum(1 for face_box in face_boxes if box_overlaps_box(face_box, head_box))
        if covered >= len(face_boxes):
            return False
    return True


def infer_sleep_state(clss: list[int], confs: list[float]) -> str:
    eye_open = 0.0
    eye_close = 0.0
    eye = 0.0

    for cls, conf in zip(clss, confs):
        if cls == EYE_OPEN_ID:
            eye_open = max(eye_open, conf)
        elif cls == EYE_CLOSE_ID:
            eye_close = max(eye_close, conf)
        elif cls == EYE_ID:
            eye = max(eye, conf)

    if eye_open > 0:
        return "AWAKE"
    if eye_close > 0 or eye > 0:
        return "DEEP"
    return "UNKNOWN"


def infer_posture(clss: list[int], confs: list[float], boxes: list) -> str:
    if is_multi_by_head(clss, boxes):
        return MULTI_POSTURE

    conf_by_pose = {"SUPINE": 0.0, "PRONE": 0.0, "LATERAL": 0.0}
    has_front_head = False
    has_side_head = False
    has_top_head = False
    has_full_body = False
    has_chest = False

    for cls, conf in zip(clss, confs):
        if cls == SUPINE_ID:
            conf_by_pose["SUPINE"] = max(conf_by_pose["SUPINE"], conf)
        elif cls == PRONE_ID:
            conf_by_pose["PRONE"] = max(conf_by_pose["PRONE"], conf)
        elif cls == LATERAL_ID:
            conf_by_pose["LATERAL"] = max(conf_by_pose["LATERAL"], conf)
        elif cls == FRONT_HEAD_CLASS:
            has_front_head = True
        elif cls == SIDE_HEAD_CLASS:
            has_side_head = True
        elif cls == TOP_HEAD_CLASS:
            has_top_head = True
        elif cls == 16:
            has_full_body = True
        elif cls == 13:
            has_chest = True

    best_pose, best_conf = max(conf_by_pose.items(), key=lambda x: x[1])
    if best_conf > 0:
        return best_pose

    if has_full_body and has_chest:
        return "SUPINE"
    if has_front_head:
        return "SUPINE"
    if has_side_head:
        return "LATERAL"
    if has_top_head:
        return "PRONE"
    return "UNKNOWN"


def draw_status_panel(image, sleep_state: str, posture: str):
    im = image.copy()
    lines = ["Baby Sleep Monitor", f"Sleep: {sleep_state}", f"Posture: {posture}"]
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness = 2
    width = max(cv2.getTextSize(line, font, font_scale, thickness)[0][0] for line in lines) + 20
    height = 30 * len(lines) + 15
    x = max(10, im.shape[1] - width - 10)
    y = 10
    overlay = im.copy()
    cv2.rectangle(overlay, (x, y), (x + width, y + height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.4, im, 0.6, 0, im)
    cv2.rectangle(im, (x, y), (x + width, y + height), (255, 255, 255), 2)

    colors = {
        "AWAKE": (0, 165, 255),
        "DEEP": (0, 255, 0),
        "UNKNOWN": (128, 128, 128),
        "SUPINE": (0, 255, 0),
        "PRONE": (0, 0, 255),
        "LATERAL": (255, 165, 0),
        "MULTI": (255, 0, 255),
    }
    for i, line in enumerate(lines):
        color = (255, 255, 255) if i == 0 else colors.get(line.split(": ")[-1], (255, 255, 255))
        cv2.putText(im, line, (x + 10, y + 25 + 30 * i), font, font_scale, color, thickness)
    return im


def run_inference(args, image_names: set[str]) -> list[dict]:
    image_dir = Path(args.image_dir) if args.image_dir else Path(args.label_dir)
    save_dir = Path(args.save_images_dir) if args.save_images_dir else None
    model = YOLO(args.weights)
    samples = []
    sleep_counter: Counter = Counter()
    posture_counter: Counter = Counter()

    image_paths = sorted(
        p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS and p.name in image_names
    )

    print(f"[Infer] images={len(image_paths)} image_dir={image_dir}")
    if args.grayscale:
        print("[Infer] grayscale=True, using BGR -> GRAY -> BGR for every input image")
    for idx, image_path in enumerate(image_paths, 1):
        image = imread_unicode(image_path)
        if image is None:
            print(f"[WARN] unreadable image: {image_path}")
            continue

        if args.grayscale:
            image = to_gray_bgr(image)

        results = model(image, conf=args.conf, iou=args.iou, device=args.device)
        clss, confs, boxes = get_predictions(results)
        state = infer_sleep_state(clss, confs)
        posture = infer_posture(clss, confs, boxes)
        samples.append({
            "file": image_path.name,
            "state": state,
            "pose": posture,
            "detections": detection_rows(clss, confs, boxes),
        })
        sleep_counter[state] += 1
        posture_counter[posture] += 1

        detected_names = [CLASS_NAMES[c] if c < len(CLASS_NAMES) else f"class_{c}" for c in clss]
        print(f"[{idx}/{len(image_paths)}] {image_path.name} | state={state} | pose={posture} | det={detected_names}")

        if save_dir is not None:
            plotted = results[0].plot() if results else image
            plotted = draw_status_panel(plotted, state, posture)
            imwrite_unicode(save_dir / image_path.name, plotted)

    print(f"[Infer] sleep_counts={dict(sleep_counter)}")
    print(f"[Infer] posture_counts={dict(posture_counter)}")
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference and generate static_baby_sleep.py JSON inputs.")
    parser.add_argument("--label-dir", default=r"E:\测试数据\内部收集\new_dxw_sleep_data_0506")
    parser.add_argument("--image-dir", default="", help="Image folder. Default: same as --label-dir")
    parser.add_argument("--out-dir", default="", help="JSON output folder. Default: same as --label-dir")
    parser.add_argument("--weights", default=r"C:\Users\Administrator\Desktop\fsdownload\runs\obb\train40\weights\best.pt")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--device", default=None)
    parser.add_argument("--include-status", action="store_true", help="Also write status_output_labels.json.")
    parser.add_argument("--default-state", default="sleep", help="GT state label when --include-status is used.")
    parser.add_argument("--save-images-dir", default="", help="Optional directory for visualization images.")
    parser.add_argument("--grayscale", action="store_true", help="Convert images to grayscale before inference.")
    args = parser.parse_args()

    label_dir = Path(args.label_dir)
    out_dir = Path(args.out_dir) if args.out_dir else label_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    pose_rows, image_to_pose = build_gt_rows(label_dir)
    samples = run_inference(args, set(image_to_pose))

    pose_path = out_dir / "pose_output_labels.json"
    pred_path = out_dir / "prediict_results.json"

    pose_path.write_text(json.dumps(pose_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.include_status:
        status_rows = [{"image": row["image"], "label_desc": args.default_state} for row in pose_rows]
        status_path = out_dir / "status_output_labels.json"
        status_path.write_text(json.dumps(status_rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[Write] {status_path}")
    pred_path.write_text(json.dumps({"samples": samples}, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[Write] {pose_path}")
    print(f"[Write] {pred_path}")


if __name__ == "__main__":
    main()

#python F:\scripts\baby_sleep_infer_to_static_jsons.py --label-dir "E:\测试数据\内部收集\new_dxw_sleep_data_0506" --weights "F:\ultralytics_yolo11-main-new\this_folder_is_all_you_need\train7\weights\best.pt"
#python F:\scripts\baby_sleep_infer_to_static_jsons.py --label-dir "e:\测试数据\内部收集\new_dxw_sleep_data_0506_02" --weights "F:\ultralytics_yolo11-main-new\this_folder_is_all_you_need\train_obb_gray13\weights\best.pt" --grayscale
