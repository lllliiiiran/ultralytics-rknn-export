#!/usr/bin/env python3
"""Run OBB inference and save detections as JSON without importing OpenCV.

This script avoids importing `cv2` to bypass OpenCV / numpy ABI issues
and writes per-image JSON files with detection lists.
"""
import argparse
import os
from glob import glob
import json
import numpy as np


def infer_folder_json(pt_path, src_dir, out_dir, conf=0.25, imgsz=640, device='cpu'):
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

        dets_out = []
        if getattr(r, 'obb', None) is not None:
            obb = r.obb.cpu().numpy() if hasattr(r.obb, 'cpu') else r.obb.numpy()
            data = obb if isinstance(obb, np.ndarray) else obb.data
            for row in data:
                score = float(row[-2])
                cid = int(row[-1])
                x, y, w, h, angle = float(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[4])
                cname = names[cid] if names and cid < len(names) else str(cid)
                dets_out.append({'score': score, 'class_id': cid, 'class_name': cname, 'x': x, 'y': y, 'w': w, 'h': h, 'angle': angle})
        elif getattr(r, 'boxes', None) is not None:
            boxes = r.boxes.cpu().numpy() if hasattr(r.boxes, 'cpu') else r.boxes.numpy()
            data = boxes if isinstance(boxes, np.ndarray) else boxes.data
            for row in data:
                x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                score = float(row[4]) if row.shape[0] >= 6 else float(row[-2])
                cid = int(row[-1])
                w = x2 - x1
                h = y2 - y1
                x = x1 + w / 2.0
                y = y1 + h / 2.0
                cname = names[cid] if names and cid < len(names) else str(cid)
                dets_out.append({'score': score, 'class_id': cid, 'class_name': cname, 'x': x, 'y': y, 'w': w, 'h': h, 'angle': None})

        out_json = os.path.join(out_dir, os.path.splitext(os.path.basename(img_path))[0] + '.json')
        with open(out_json, 'w') as f:
            json.dump({'image': os.path.basename(img_path), 'detections': dets_out}, f, indent=2)
        print('  Wrote', out_json)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--pt', default='this_folder_is_all_you_need/train_obb_gray15/weights/best.pt')
    p.add_argument('--source', default='data/images_2026-3-24')
    p.add_argument('--out', default='runs/infer_obb_json')
    p.add_argument('--conf', type=float, default=0.25)
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--device', default='cpu')
    return p.parse_args()


def main():
    args = parse_args()
    infer_folder_json(args.pt, args.source, args.out, conf=args.conf, imgsz=args.imgsz, device=args.device)


if __name__ == '__main__':
    main()
