#!/usr/bin/env python3
"""Draw OBB detections saved as JSON and write visualizations.

Usage:
  conda activate yolork
  python this_folder_is_all_you_need/visualize_obb_from_json.py \
    --json-dir runs/infer_obb_json --img-dir data/images_2026-3-24 --out runs/infer_obb_vis
"""
import argparse
import os
import json
from glob import glob
import math


def draw_on_image_cv2(img, dets, cv2):
    import numpy as np
    for d in dets:
        if d.get('angle') is None:
            x1 = int(d['x'] - d['w'] / 2)
            y1 = int(d['y'] - d['h'] / 2)
            x2 = int(d['x'] + d['w'] / 2)
            y2 = int(d['y'] + d['h'] / 2)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, f"{d.get('class_name','')} {d.get('score',0):.2f}", (x1, max(10, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
        else:
            angle = d['angle']
            # OpenCV expects degrees
            angle_deg = math.degrees(angle)
            rect = ((d['x'], d['y']), (d['w'], d['h']), angle_deg)
            box = cv2.boxPoints(rect)
            box = box.astype(int)
            cv2.drawContours(img, [box], 0, (0,128,255), 2)
            cx = int(d['x']); cy = int(d['y'])
            cv2.putText(img, f"{d.get('class_name','')} {d.get('score',0):.2f}", (cx, max(10, cy - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,128,255), 1)


def visualize(json_dir, img_dir, out_dir):
    import cv2
    import numpy as np
    os.makedirs(out_dir, exist_ok=True)
    json_files = sorted(glob(os.path.join(json_dir, '*.json')))
    if not json_files:
        raise RuntimeError(f'No json files found in {json_dir}')

    for j in json_files:
        with open(j, 'r') as f:
            data = json.load(f)
        image_name = data.get('image')
        if not image_name:
            # infer from json filename
            image_name = os.path.splitext(os.path.basename(j))[0]
        # try common extensions
        found = None
        for ext in ('.jpg', '.jpeg', '.png'):
            p = os.path.join(img_dir, image_name) if os.path.splitext(image_name)[1] else os.path.join(img_dir, image_name + ext)
            if os.path.exists(p):
                found = p
                break
        if found is None:
            print('Image not found for', image_name)
            continue
        img = cv2.imread(found)
        if img is None:
            print('Failed to read', found)
            continue
        dets = data.get('detections', [])
        # If model predicted coords in model-scale (e.g., 640) but json contains original-scale center coords,
        # we assume coords are already in image pixel space. If not, user should run model.predict with proper scaling.
        draw_on_image_cv2(img, dets, cv2)
        out_path = os.path.join(out_dir, os.path.basename(found))
        cv2.imwrite(out_path, img)
        print('Wrote', out_path)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--json-dir', required=True)
    p.add_argument('--img-dir', required=True)
    p.add_argument('--out', required=True)
    return p.parse_args()


def main():
    args = parse_args()
    visualize(args.json_dir, args.img_dir, args.out)


if __name__ == '__main__':
    main()
