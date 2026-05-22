#!/usr/bin/env python3
"""Compare final PyTorch `YOLO.predict` detections with ONNX-decoded detections.

This prints PT post-processed detections (from `model.predict`) and ONNX
decoded detections (using the same decode logic as `scripts/test_onnx.py`) side
by side for each image in `--source`. The output helps identify whether the
discrepancy is in model export or in the decoding/postprocessing stage.

Usage:
  conda run -n yolork python scripts/compare_detections_pt_onnx.py \
    --pt this_folder_is_all_you_need/train_obb_gray15/weights/best.pt \
    --onnx runs/exports/best.onnx --source data/images_2026-3-24 --imgsz 640 --conf 0.25
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np

try:
    import onnxruntime as ort
except Exception:
    print('Please install onnxruntime: pip install onnxruntime', file=sys.stderr)
    raise


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def preprocess(img_path, size=(640, 640)):
    try:
        import cv2
    except Exception:
        raise RuntimeError('cv2 required for image preprocessing. pip install opencv-python')
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(img_path)
    h0, w0 = img.shape[:2]
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, size)
    img_f = img_resized.astype(np.float32) / 255.0
    img_f = np.transpose(img_f, (2, 0, 1))[None, ...]
    return img_f, (w0, h0)


def infer_and_decode(session, input_name, inp, names, conf_thres=0.25, topk=100, angle_last=False):
    # Copied minimal decode logic from scripts/test_onnx.py
    outs = session.run(None, {input_name: inp})
    tensors = []
    for o in outs:
        a = np.asarray(o)
        if a.ndim == 4 and a.shape[0] == 1:
            a = a.reshape(1, a.shape[1], -1)
        if a.ndim != 3 or a.shape[0] != 1:
            continue
        tensors.append(a)
    if not tensors:
        raise RuntimeError('No suitable output tensors')
    out = np.concatenate(tensors, axis=2)
    attrs = out.shape[1]
    preds = out[0].transpose(1, 0)  # (N, attrs)

    names_count = len(names) if names else 0
    # detect layout variants as in test_onnx.py
    cls_count_A = attrs - 5
    cls_count_A = attrs - 5
    cls_count_B = attrs - 6
    cls_count_C = attrs - 5
    mode = None
    if cls_count_A == names_count:
        mode = 'A'
        cls_count = names_count
    elif cls_count_B == names_count:
        mode = 'B'
        cls_count = names_count
    elif cls_count_C == names_count:
        mode = 'C'
        cls_count = names_count
    else:
        mode = 'A'
        cls_count = max(names_count, cls_count_A)

    # If ambiguous (A and C both match class count), prefer C when last-channel shows higher variance
    if mode == 'A' and cls_count_C == names_count:
        try:
            preds = out[0].transpose(1, 0)  # (N, attrs)
            col5 = preds[:, 4]
            collast = preds[:, -1]
            std5 = float(np.std(col5))
            stdlast = float(np.std(collast))
            if stdlast > max(1e-6, std5 * 5.0):
                mode = 'C'
        except Exception:
            pass
    else:
        if cls_count_A == names_count:
            mode = 'A'
            cls_count = names_count
        elif cls_count_B == names_count:
            mode = 'B'
            cls_count = names_count
        elif cls_count_C == names_count:
            mode = 'C'
            cls_count = names_count
        else:
            mode = 'A'
            cls_count = max(names_count, cls_count_A)

    if mode == 'A':
        coords = preds[:, :5]
        cls_logits = preds[:, 5:5 + cls_count]
        obj_raw = coords[:, 4]
        angle_raw = None
    elif mode == 'B':
        coords = preds[:, :6]
        cls_logits = preds[:, 6:6 + cls_count]
        obj_raw = coords[:, 5]
        angle_raw = coords[:, 4]
    else:
        coords = preds[:, :4]
        cls_logits = preds[:, 4:4 + cls_count]
        angle_raw = preds[:, -1]
        obj_raw = None

    cls_probs = sigmoid(cls_logits) if cls_logits.size else np.zeros((len(coords), 0))
    if cls_probs.size:
        cls_ids = np.argmax(cls_probs, axis=1)
        cls_scores = cls_probs[np.arange(len(cls_probs)), cls_ids]
    else:
        cls_ids = np.zeros(len(coords), dtype=int)
        cls_scores = np.zeros(len(coords), dtype=float)

    if obj_raw is None:
        scores = cls_scores
    else:
        obj = sigmoid(obj_raw)
        scores = obj * cls_scores

    idxs = np.argsort(-scores)[:topk]
    dets = []
    for i in idxs:
        if scores[i] < conf_thres:
            continue
        if mode == 'A':
            x, y, w, h, _ = coords[i]
            angle = None
        else:
            x, y, w, h, angle, _ = coords[i]
        cid = int(cls_ids[i])
        cname = names[cid] if names and cid < len(names) else str(cid)
        dets.append({'score': float(scores[i]), 'class_id': cid, 'class_name': cname,
                     'x': float(x), 'y': float(y), 'w': float(w), 'h': float(h), 'angle': (float(angle) if angle is not None else None)})

    return dets


def extract_pt_detections(result, names=None):
    """Extract PT detections via Results.numpy() using Boxes/OBB API for safety.

    Returns a list of dicts matching the ONNX decode format: keys
    `score, class_id, class_name, x, y, w, h, angle` (angle may be None).
    """
    dets = []
    # convert result to numpy-backed Results for stable access
    try:
        r = result.numpy()
    except Exception:
        try:
            r = result.cpu().numpy()
        except Exception:
            r = result

    # Prefer OBB if present
    if getattr(r, 'obb', None) is not None:
        obb = r.obb
        try:
            xywhr = obb.xywhr  # (N,5)
            conf = obb.conf
            cls = obb.cls
            # ensure numpy
            xywhr = xywhr if isinstance(xywhr, np.ndarray) else np.asarray(xywhr)
            conf = conf if isinstance(conf, np.ndarray) else np.asarray(conf)
            cls = cls if isinstance(cls, np.ndarray) else np.asarray(cls)
            for i in range(len(xywhr)):
                x, y, w, h, angle = xywhr[i]
                score = float(conf[i])
                cid = int(cls[i])
                cname = names[cid] if names and cid < len(names) else str(cid)
                dets.append({'score': score, 'class_id': cid, 'class_name': cname,
                             'x': float(x), 'y': float(y), 'w': float(w), 'h': float(h), 'angle': float(angle)})
            return dets
        except Exception:
            # fallback: try to read raw array
            try:
                arr = obb.data if hasattr(obb, 'data') else np.asarray(obb)
                arr = arr if isinstance(arr, np.ndarray) else np.asarray(arr)
                for row in arr:
                    row = np.asarray(row)
                    if row.size >= 7:
                        x, y, w, h, angle, score, cid = row[:7]
                        dets.append({'score': float(score), 'class_id': int(cid), 'class_name': (names[int(cid)] if names and int(cid) < len(names) else str(int(cid))), 'x': float(x), 'y': float(y), 'w': float(w), 'h': float(h), 'angle': float(angle)})
            except Exception:
                pass

    # Fallback to axis-aligned boxes
    if getattr(r, 'boxes', None) is not None:
        boxes = r.boxes
        try:
            xywh = boxes.xywh  # (N,4): x,y,w,h
            conf = boxes.conf
            cls = boxes.cls
            xywh = xywh if isinstance(xywh, np.ndarray) else np.asarray(xywh)
            conf = conf if isinstance(conf, np.ndarray) else np.asarray(conf)
            cls = cls if isinstance(cls, np.ndarray) else np.asarray(cls)
            for i in range(len(xywh)):
                x, y, w, h = xywh[i]
                score = float(conf[i])
                cid = int(cls[i])
                cname = names[cid] if names and cid < len(names) else str(cid)
                dets.append({'score': score, 'class_id': cid, 'class_name': cname,
                             'x': float(x), 'y': float(y), 'w': float(w), 'h': float(h), 'angle': None})
            return dets
        except Exception:
            # last resort: try reading boxes.data
            try:
                arr = boxes.data if hasattr(boxes, 'data') else np.asarray(boxes)
                arr = arr if isinstance(arr, np.ndarray) else np.asarray(arr)
                for row in arr:
                    row = np.asarray(row)
                    if row.size >= 6:
                        x1, y1, x2, y2, score, cid = row[:6]
                        x = (x1 + x2) / 2.0
                        y = (y1 + y2) / 2.0
                        w = x2 - x1
                        h = y2 - y1
                        dets.append({'score': float(score), 'class_id': int(cid), 'class_name': (names[int(cid)] if names and int(cid) < len(names) else str(int(cid))), 'x': float(x), 'y': float(y), 'w': float(w), 'h': float(h), 'angle': None})
            except Exception:
                pass

    return dets


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pt', required=True)
    p.add_argument('--onnx', required=True)
    p.add_argument('--source', default='data/images_2026-3-24')
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--conf', type=float, default=0.25)
    p.add_argument('--topk', type=int, default=100)
    p.add_argument('--angle-last', action='store_true', help='Force decode: last attribute is angle (layout x,y,w,h + classes + angle)')
    args = p.parse_args()

    # load names if available nearby (same yaml as other scripts)
    names = []
    yaml_candidate = Path('this_folder_is_all_you_need') / 'baby_pose_obb2.yaml'
    try:
        import yaml
        if yaml_candidate.exists():
            with open(yaml_candidate, 'r') as f:
                data = yaml.safe_load(f)
            if 'names' in data:
                items = sorted(data['names'].items(), key=lambda x: int(x[0]))
                names = [v for k, v in items]
    except Exception:
        names = []

    # init models
    session = ort.InferenceSession(args.onnx, providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name

    try:
        from ultralytics import YOLO
    except Exception:
        print('Please run this in an env with ultralytics installed (yolork).', file=sys.stderr)
        raise

    pt_model = YOLO(str(args.pt))

    src = Path(args.source)
    files = []
    # accept a single file or a directory of images
    if src.is_file():
        files = [src]
    else:
        patterns = ('*.jpg', '*.jpeg', '*.png')
        for pat in patterns:
            files.extend(sorted(src.glob(pat)))
    if not files:
        print('No images found in', args.source)
        return

    for img_path in files:
        img_path = str(img_path)
        print('\n===', img_path, '===')
        try:
            inp, orig_size = preprocess(img_path, size=(args.imgsz, args.imgsz))
        except Exception as e:
            print('Failed to preprocess', img_path, e)
            continue

        # ONNX decoded dets
        try:
            onnx_dets = infer_and_decode(session, input_name, inp, names, conf_thres=args.conf, topk=args.topk, angle_last=args.angle_last)
        except Exception as e:
            print('ONNX decode failed:', e)
            onnx_dets = []

        # PT final predictions
        try:
            results = pt_model.predict(source=img_path, conf=args.conf, imgsz=args.imgsz)
            if not results:
                print('PT: no results')
                pt_dets = []
            else:
                r = results[0]
                pt_dets = extract_pt_detections(r, names=names)
        except Exception as e:
            print('PyTorch predict failed:', e)
            pt_dets = []

        print('\nPyTorch final detections (best-effort parsed):')
        if pt_dets:
            for i, d in enumerate(pt_dets[:50]):
                print(f' PT[{i}]', d)
        else:
            print('  (none)')

        print('\nONNX decoded detections:')
        if onnx_dets:
            for i, d in enumerate(onnx_dets[:50]):
                print(f' ONNX[{i}]', d)
        else:
            print('  (none)')

    print('\nDone')


if __name__ == '__main__':
    main()
