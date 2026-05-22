#!/usr/bin/env python3
"""Run OBB inference with a PyTorch `.pt` model on a directory of images.

Usage example:
    python this_folder_is_all_you_need/infer_obb.py \
        --pt this_folder_is_all_you_need/train_obb_gray15/weights/best.pt \
        --source data/images_2026-3-24 \
        --out runs/infer_obb

The script loads the Ultralytics `YOLO` model, runs prediction per-image,
and writes visualizations with rotated boxes when OBB output is present.
"""
import argparse
import os
from glob import glob
import cv2
import numpy as np


def draw_detections(img, dets):
    """Draw detections on BGR OpenCV image. Dets is a list of dicts with
    keys: x,y,w,h,angle (radians or None), score, class_name
    """
    for d in dets:
        if d['angle'] is None:
            x1 = int(d['x'] - d['w'] / 2)
            y1 = int(d['y'] - d['h'] / 2)
            x2 = int(d['x'] + d['w'] / 2)
            y2 = int(d['y'] + d['h'] / 2)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, f"{d['class_name']} {d['score']:.2f}", (x1, max(10, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        else:
            angle_deg = np.degrees(d['angle'])
            rect = ((d['x'], d['y']), (d['w'], d['h']), angle_deg)
            box = cv2.boxPoints(rect)
            box = np.int0(box)
            cv2.drawContours(img, [box], 0, (0, 128, 255), 2)
            cx = int(d['x']); cy = int(d['y'])
            cv2.putText(img, f"{d['class_name']} {d['score']:.2f}", (cx, max(10, cy - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 128, 255), 1)


def infer_folder(pt_path, src_dir, out_dir, conf=0.25, imgsz=640, device='cpu'):
    try:
        from ultralytics import YOLO
    except Exception as e:
        raise RuntimeError('Ultralytics package required: pip install ultralytics') from e

    model = YOLO(pt_path)

    os.makedirs(out_dir, exist_ok=True)
    patterns = ('*.jpg', '*.jpeg', '*.png')
    files = []
    for p in patterns:
        files.extend(sorted(glob(os.path.join(src_dir, p))))
    if not files:
        raise RuntimeError(f'No images found in {src_dir}')

    for img_path in files:
        print('Processing', img_path)
        results = model.predict(source=img_path, conf=conf, imgsz=imgsz)
        if not results:
            print('  No results')
            continue
        r = results[0]
        names = r.names if hasattr(r, 'names') else None

        dets = []
        # Prefer OBB output if present
        if getattr(r, 'obb', None) is not None:
            obb = r.obb.cpu().numpy() if hasattr(r.obb, 'cpu') else r.obb.numpy()
            data = obb if isinstance(obb, np.ndarray) else obb.data
            for row in data:
                # expected format: x,y,w,h,angle,conf,cls
                score = float(row[-2])
                cid = int(row[-1])
                x, y, w, h, angle = float(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[4])
                cname = names[cid] if names and cid < len(names) else str(cid)
                dets.append({'score': score, 'class_id': cid, 'class_name': cname, 'x': x, 'y': y, 'w': w, 'h': h, 'angle': angle})
        elif getattr(r, 'boxes', None) is not None:
            boxes = r.boxes.cpu().numpy() if hasattr(r.boxes, 'cpu') else r.boxes.numpy()
            data = boxes if isinstance(boxes, np.ndarray) else boxes.data
            for row in data:
                # x1,y1,x2,y2,conf,cls
                x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                score = float(row[4]) if row.shape[0] >= 6 else float(row[-2])
                cid = int(row[-1])
                w = x2 - x1
                h = y2 - y1
                x = x1 + w / 2.0
                y = y1 + h / 2.0
                cname = names[cid] if names and cid < len(names) else str(cid)
                dets.append({'score': score, 'class_id': cid, 'class_name': cname, 'x': x, 'y': y, 'w': w, 'h': h, 'angle': None})

        img = cv2.imread(img_path)
        if img is None:
            print('  Failed to read', img_path)
            continue
        # model returns coords in original image scale already when using predict per-image,
        # but if not, the drawing will still work reasonably.
        draw_detections(img, dets)
        out_path = os.path.join(out_dir, os.path.basename(img_path))
        cv2.imwrite(out_path, img)
        print('  Wrote', out_path)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--pt', default='this_folder_is_all_you_need/train_obb_gray15/weights/best.pt', help='Path to .pt model')
    p.add_argument('--source', default='data/images_2026-3-24', help='Directory of images to run inference on')
    p.add_argument('--out', default='runs/infer_obb', help='Directory to save visualizations')
    p.add_argument('--conf', type=float, default=0.25)
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--device', default='cpu')
    return p.parse_args()


def main():
    args = parse_args()
    infer_folder(args.pt, args.source, args.out, conf=args.conf, imgsz=args.imgsz, device=args.device)


if __name__ == '__main__':
    main()
