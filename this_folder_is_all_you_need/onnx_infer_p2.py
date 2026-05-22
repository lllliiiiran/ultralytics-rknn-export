#!/usr/bin/env python3
"""Simple ONNX inference helper for the provided `best.onnx` that emits a single
flattened output (shape [1, attrs, N]).

This script loads the ONNX model, prepares an input (random or from an image),
runs inference and performs a minimal decode: reshapes output to (N, attrs),
computes objectness * class_score and prints top-k detections.

Note: this is a best-effort decoder. The exported model already flattens
multi-scale outputs into one tensor (so P2 is included). The exact decoding
matched to training (grid anchors/exp for w/h, etc.) may differ; adjust as
needed for production.
"""
import argparse
import sys
import numpy as np

try:
    import onnxruntime as ort
except Exception:
    print('Please install onnxruntime: pip install onnxruntime', file=sys.stderr)
    raise

try:
    import yaml
except Exception:
    print('Please install pyyaml: pip install pyyaml', file=sys.stderr)
    raise


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def load_names(yaml_path):
    with open(yaml_path, 'r') as f:
        data = yaml.safe_load(f)
    # data['names'] expected mapping idx:name
    names = []
    if 'names' in data:
        # ensure sorted by key
        items = sorted(data['names'].items(), key=lambda x: int(x[0]))
        names = [v for k, v in items]
    return names


def preprocess_image_cv2(img_path, size=(640, 640)):
    import cv2

    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, size)
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, 0)
    return img


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--onnx', default='this_folder_is_all_you_need/train_obb_gray15/weights/best.onnx')
    p.add_argument('--pt', help='Path to a PyTorch .pt model to run instead of ONNX')
    p.add_argument('--device', default='cpu', help='Device for PyTorch model: cpu or cuda')
    p.add_argument('--yaml', default='this_folder_is_all_you_need/baby_pose_obb2.yaml')
    p.add_argument('--img', help='Path to image. If omitted use random input.')
    p.add_argument('--conf', type=float, default=0.25)
    p.add_argument('--topk', type=int, default=20)
    p.add_argument('--nms', action='store_true', help='Apply simple class-wise NMS (axis-aligned only)')
    p.add_argument('--obb-nms', action='store_true', help='Apply OBB NMS (requires shapely)')
    p.add_argument('--iou', type=float, default=0.45, help='NMS IoU threshold')
    p.add_argument('--source', default=None, help="Source for visualization: image path, video path, or camera device (e.g. /dev/video18). If omitted runs single inference with random input or --img if provided")
    p.add_argument('--save', help='Save visualization to video file (mp4)')
    p.add_argument('--json', help='Write detections to JSON file')
    args = p.parse_args()

    names = load_names(args.yaml)

    # If a PyTorch model is provided, use Ultralytics YOLO for inference/prediction
    if args.pt:
        try:
            from ultralytics import YOLO
        except Exception as e:
            print('Please ensure ultralytics is available in the environment to load .pt models.', file=sys.stderr)
            raise

        model = YOLO(args.pt)

        def run_pt_on_image(img_path, out_path=None):
            # Use YOLO.predict to get Results
            results = model.predict(source=img_path, conf=args.conf, imgsz=640)
            if not results:
                print('No results from model')
                return
            r = results[0]
            # prefer obb if present
            dets_out = []
            if r.obb is not None:
                obb = r.obb.cpu().numpy() if hasattr(r.obb, 'cpu') else r.obb.numpy()
                # obb.data shape (N, 7 or 8) with xywhr, conf, cls
                data = obb if isinstance(obb, np.ndarray) else obb.data
                for row in data:
                    # xywhr + conf + cls assumed positions: last two columns conf, cls
                    score = float(row[-2])
                    cid = int(row[-1])
                    x, y, w, h, angle = float(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[4])
                    cname = names[cid] if cid < len(names) else str(cid)
                    dets_out.append({'score': score, 'class_id': cid, 'class_name': cname, 'x': x, 'y': y, 'w': w, 'h': h, 'angle': angle})
            elif r.boxes is not None:
                boxes = r.boxes.cpu().numpy() if hasattr(r.boxes, 'cpu') else r.boxes.numpy()
                data = boxes if isinstance(boxes, np.ndarray) else boxes.data
                # Boxes format [x1,y1,x2,y2,conf,cls]
                for row in data:
                    x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                    score = float(row[4]) if row.shape[0] >= 6 else float(row[-2])
                    cid = int(row[-1])
                    w = x2 - x1
                    h = y2 - y1
                    x = x1 + w / 2.0
                    y = y1 + h / 2.0
                    cname = names[cid] if cid < len(names) else str(cid)
                    dets_out.append({'score': score, 'class_id': cid, 'class_name': cname, 'x': x, 'y': y, 'w': w, 'h': h, 'angle': None})

            # Draw and save visualization similar to ONNX path
            import cv2
            img = cv2.imread(img_path)
            if img is None:
                print('Failed to read', img_path)
                return
            for d in dets_out:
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

            if out_path:
                cv2.imwrite(out_path, img)
            else:
                cv2.imshow('pt_result', img)
                cv2.waitKey(0)
                cv2.destroyAllWindows()

        # If batch directory provided via --source starting with 'dir:' treat accordingly
        if args.source and args.source.startswith('dir:'):
            import os
            srcdir = args.source[len('dir:'):]
            outdir = args.save or 'runs/vis'
            os.makedirs(outdir, exist_ok=True)
            from glob import glob
            patterns = ('*.jpg', '*.jpeg', '*.png')
            files = []
            for pat in patterns:
                files.extend(sorted(glob(os.path.join(srcdir, pat))))
            files = sorted(files)
            for f in files:
                outp = os.path.join(outdir, os.path.basename(f))
                run_pt_on_image(f, outp)
            print('Saved PT visualizations to', outdir)
            return

        # Single image mode
        if args.img:
            outp = args.save if args.save else None
            run_pt_on_image(args.img, outp)
            return

        # If no image provided, but directory source exists
        if args.source and (args.source.endswith('.jpg') or args.source.endswith('.png') or args.source.endswith('.jpeg')):
            run_pt_on_image(args.source, args.save if args.save else None)
            return

        # otherwise just return
        print('No image provided for PT inference. Use --img or --source dir:/path')
        return

    # Initialize ONNX session for non-.pt inference
    session = None
    input_name = None
    if not args.pt:
        session = ort.InferenceSession(args.onnx, providers=['CPUExecutionProvider'])
        input_name = session.get_inputs()[0].name
        out_names = [o.name for o in session.get_outputs()]
        print('Model input:', input_name)
        print('Model outputs:', out_names)

    if args.img:
        try:
            inp = preprocess_image_cv2(args.img)
        except Exception as e:
            print('Failed to read image with cv2:', e, file=sys.stderr)
            raise
    else:
        # random input matching typical export size 1x3x640x640
        inp = np.random.rand(1, 3, 640, 640).astype(np.float32)

    outs = session.run(None, {input_name: inp})
    # handle multi-output models (P2/P3/P4) or single flattened output
    tensors = []
    for o in outs:
        a = np.asarray(o)
        # if output is [1, attrs, H, W] reshape to [1, attrs, H*W]
        if a.ndim == 4 and a.shape[0] == 1:
            a = a.reshape(1, a.shape[1], -1)
        if a.ndim != 3 or a.shape[0] != 1:
            print('Skipping unexpected output tensor with shape', a.shape, file=sys.stderr)
            continue
        tensors.append(a)

    if not tensors:
        raise RuntimeError('No suitable output tensors found')

    # concat along N axis
    out = np.concatenate(tensors, axis=2)
    print('Concatenated output shape:', out.shape)

    attrs = out.shape[1]
    N = out.shape[2]
    preds = out[0].transpose(1, 0)  # (N, attrs)

    # infer classes count and OBB vs AABB layout
    names_count = len(names)
    # canonical formats we support:
    # - A: x,y,w,h,obj,cls0..clsK-1  => attrs = 5 + K
    # - B: x,y,w,h,theta,obj,cls0.. => attrs = 6 + K (OBB with angle)
    cls_count_A = attrs - 5
    cls_count_B = attrs - 6
    mode = 'A' if cls_count_A == names_count else ('B' if cls_count_B == names_count else None)
    if mode is None:
        # fallback: assume A
        mode = 'A'
        cls_count = max(names_count, cls_count_A)
    else:
        cls_count = names_count

    if mode == 'A':
        coords = preds[:, :5]
        cls_logits = preds[:, 5:5 + cls_count]
    else:
        coords = preds[:, :6]
        cls_logits = preds[:, 6:6 + cls_count]
    # apply sigmoid to obj and class logits
    obj = sigmoid(coords[:, 4])
    cls_probs = sigmoid(cls_logits)
    cls_ids = np.argmax(cls_probs, axis=1)
    cls_scores = cls_probs[np.arange(len(cls_probs)), cls_ids]
    scores = obj * cls_scores

    # select topk
    idxs = np.argsort(-scores)[: args.topk]

    # Prepare detections list
    dets = []
    for i in idxs:
        if scores[i] < args.conf:
            continue
        if mode == 'A':
            x, y, w, h, _ = coords[i]
            angle = None
        else:
            x, y, w, h, angle, _ = coords[i]
        cid = int(cls_ids[i])
        cname = names[cid] if cid < len(names) else str(cid)
        dets.append({'score': float(scores[i]), 'class_id': cid, 'class_name': cname,
                     'x': float(x), 'y': float(y), 'w': float(w), 'h': float(h), 'angle': (float(angle) if angle is not None else None)})

    # optional NMS (axis-aligned only). If OBB mode, skip NMS unless user requests (not implemented)
    def iou_xywh(a, b):
        # a,b: [x,y,w,h] center format -> convert to x1y1x2y2
        ax1 = a[0] - a[2] / 2
        ay1 = a[1] - a[3] / 2
        ax2 = a[0] + a[2] / 2
        ay2 = a[1] + a[3] / 2
        bx1 = b[0] - b[2] / 2
        by1 = b[1] - b[3] / 2
        bx2 = b[0] + b[2] / 2
        by2 = b[1] + b[3] / 2
        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)
        inter_w = max(0.0, inter_x2 - inter_x1)
        inter_h = max(0.0, inter_y2 - inter_y1)
        inter = inter_w * inter_h
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0

    def nms(detections, iou_thres=0.45):
        keep = []
        dets_sorted = sorted(detections, key=lambda x: x['score'], reverse=True)
        taken = [False] * len(dets_sorted)
        for i, d in enumerate(dets_sorted):
            if taken[i]:
                continue
            keep.append(d)
            for j in range(i + 1, len(dets_sorted)):
                if taken[j]:
                    continue
                if d['class_id'] != dets_sorted[j]['class_id']:
                    continue
                iouv = iou_xywh([d['x'], d['y'], d['w'], d['h']], [dets_sorted[j]['x'], dets_sorted[j]['y'], dets_sorted[j]['w'], dets_sorted[j]['h']])
                if iouv > iou_thres:
                    taken[j] = True
        return keep

    # axis-aligned NMS for AABB
    if args.nms and mode == 'A':
        dets = nms(dets, iou_thres=args.iou)

    # OBB NMS for rotated boxes (mode B)
    def obb_iou(a, b):
        # a,b: dicts with x,y,w,h,angle (angle in radians assumed)
        try:
            from shapely.geometry import box
            from shapely.affinity import rotate
        except Exception:
            raise RuntimeError('shapely is required for OBB IoU. Install with pip install shapely')
        ax, ay, aw, ah, aa = a['x'], a['y'], a['w'], a['h'], (a.get('angle') or 0.0)
        bx, by, bw, bh, ba = b['x'], b['y'], b['w'], b['h'], (b.get('angle') or 0.0)
        # create axis-aligned boxes then rotate about center
        a_box = box(ax - aw / 2.0, ay - ah / 2.0, ax + aw / 2.0, ay + ah / 2.0)
        b_box = box(bx - bw / 2.0, by - bh / 2.0, bx + bw / 2.0, by + bh / 2.0)
        # shapely.rotate expects degrees
        from math import degrees
        a_poly = rotate(a_box, degrees(aa), origin=(ax, ay), use_radians=False)
        b_poly = rotate(b_box, degrees(ba), origin=(bx, by), use_radians=False)
        inter = a_poly.intersection(b_poly).area
        union = a_poly.union(b_poly).area
        return inter / union if union > 0 else 0.0

    def obb_nms(detections, iou_thres=0.45):
        keep = []
        dets_sorted = sorted(detections, key=lambda x: x['score'], reverse=True)
        taken = [False] * len(dets_sorted)
        for i, d in enumerate(dets_sorted):
            if taken[i]:
                continue
            keep.append(d)
            for j in range(i + 1, len(dets_sorted)):
                if taken[j]:
                    continue
                if d['class_id'] != dets_sorted[j]['class_id']:
                    continue
                iouv = obb_iou(d, dets_sorted[j])
                if iouv > iou_thres:
                    taken[j] = True
        return keep

    if args.obb_nms and mode == 'B':
        dets = obb_nms(dets, iou_thres=args.iou)

    # If single-image mode (args.img provided and no --source), draw and optionally save visualization
    if args.img and not args.source:
        try:
            import cv2
            # read original image (keep original size)
            orig = cv2.imread(args.img)
            if orig is None:
                raise FileNotFoundError(args.img)
            orig_h, orig_w = orig.shape[:2]
            # draw detections (map from model 640x640 to orig size)
            sx = orig_w / 640.0
            sy = orig_h / 640.0
            for d in dets:
                if d['angle'] is None:
                    x1 = int(d['x'] * sx - d['w'] * sx / 2)
                    y1 = int(d['y'] * sy - d['h'] * sy / 2)
                    x2 = int(d['x'] * sx + d['w'] * sx / 2)
                    y2 = int(d['y'] * sy + d['h'] * sy / 2)
                    cv2.rectangle(orig, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(orig, f"{d['class_name']} {d['score']:.2f}", (x1, max(10, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                else:
                    angle_deg = np.degrees(d['angle'])
                    rect = ((d['x'] * sx, d['y'] * sy), (d['w'] * sx, d['h'] * sy), angle_deg)
                    box = cv2.boxPoints(rect)
                    box = np.int0(box)
                    cv2.drawContours(orig, [box], 0, (0, 128, 255), 2)
                    cx = int(d['x'] * sx); cy = int(d['y'] * sy)
                    cv2.putText(orig, f"{d['class_name']} {d['score']:.2f}", (cx, max(10, cy - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 128, 255), 1)

            if args.save:
                # if save provided and endswith .mp4 or .avi, treat as video; for image, save as image
                # prefer image output for single image
                out_path = args.save
                # ensure extension is image-like
                if out_path.lower().endswith(('.mp4', '.avi', '.mov')):
                    # write single-frame video
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    writer = cv2.VideoWriter(out_path, fourcc, 1.0, (orig_w, orig_h))
                    writer.write(orig)
                    writer.release()
                else:
                    cv2.imwrite(out_path, orig)
                print('Wrote visualization to', out_path)
            else:
                # show inline window if possible
                try:
                    cv2.imshow('detections', orig)
                    cv2.waitKey(0)
                    cv2.destroyAllWindows()
                except Exception:
                    # headless environment: save to a temp file
                    tmp = 'onnx_infer_p2_out.jpg'
                    cv2.imwrite(tmp, orig)
                    print('Saved visualization to', tmp)
        except Exception as e:
            print('Failed to produce visualization for image:', e, file=sys.stderr)

    print('\nTop detections:')
    for d in dets:
        if d['angle'] is None:
            print(f" - score={d['score']:.4f} class={d['class_id']}({d['class_name']}) x,y,w,h=({d['x']:.2f},{d['y']:.2f},{d['w']:.2f},{d['h']:.2f})")
        else:
            print(f" - score={d['score']:.4f} class={d['class_id']}({d['class_name']}) x,y,w,h,angle=({d['x']:.2f},{d['y']:.2f},{d['w']:.2f},{d['h']:.2f},{d['angle']:.3f})")

    if args.json:
        import json
        with open(args.json, 'w') as f:
            json.dump({'detections': dets}, f, indent=2)
        print('Wrote JSON to', args.json)

    # If a source is provided, run visualization loop
    if args.source:
        import cv2

        src = args.source

        def open_capture(src):
            # Try numeric index and several OpenCV backends to improve compatibility
            backends = [None]
            # include V4L2 if available
            try:
                backends.append(cv2.CAP_V4L2)
            except Exception:
                pass
            backends.append(cv2.CAP_ANY)

            # try numeric index first if source is digits
            if isinstance(src, str) and src.isdigit():
                idx = int(src)
                for b in backends:
                    try:
                        cap = cv2.VideoCapture(idx) if b is None else cv2.VideoCapture(idx, b)
                        if cap.isOpened():
                            return cap
                        else:
                            cap.release()
                    except Exception:
                        continue
            # try path/device string
            for b in backends:
                try:
                    cap = cv2.VideoCapture(src) if b is None else cv2.VideoCapture(src, b)
                    if cap.isOpened():
                        return cap
                    else:
                        cap.release()
                except Exception:
                    continue
            return None

        cap = open_capture(src)
        if cap is None or not cap.isOpened():
            raise RuntimeError(f'Failed to open source {src} - check device path, permissions, or that the device is not in use')

        # prepare writer if requested
        writer = None
        if args.save:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            writer = cv2.VideoWriter(args.save, fourcc, fps, (w, h))

        print('Starting visualization. Press q to quit.')
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            # keep original for drawing
            orig_h, orig_w = frame.shape[:2]
            # resize to model input
            frame_resized = cv2.resize(frame, (640, 640))
            img_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            inp_frame = np.transpose(img_rgb, (2, 0, 1))[None, ...].astype(np.float32)

            outs_frame = session.run(None, {input_name: inp_frame})
            # reuse same concat logic
            tensors_f = []
            for o in outs_frame:
                a = np.asarray(o)
                if a.ndim == 4 and a.shape[0] == 1:
                    a = a.reshape(1, a.shape[1], -1)
                if a.ndim != 3 or a.shape[0] != 1:
                    continue
                tensors_f.append(a)
            outf = np.concatenate(tensors_f, axis=2)
            attrs = outf.shape[1]
            preds_f = outf[0].transpose(1, 0)

            if mode == 'A':
                coords_f = preds_f[:, :5]
                cls_logits_f = preds_f[:, 5:5 + cls_count]
            else:
                coords_f = preds_f[:, :6]
                cls_logits_f = preds_f[:, 6:6 + cls_count]

            obj_f = sigmoid(coords_f[:, 4]) if mode == 'A' else sigmoid(coords_f[:, 5])
            cls_probs_f = sigmoid(cls_logits_f)
            cls_ids_f = np.argmax(cls_probs_f, axis=1)
            cls_scores_f = cls_probs_f[np.arange(len(cls_probs_f)), cls_ids_f]
            scores_f = obj_f * cls_scores_f

            idxs_f = np.argsort(-scores_f)[: args.topk]
            dets_f = []
            for i in idxs_f:
                if scores_f[i] < args.conf:
                    continue
                if mode == 'A':
                    x, y, w, h, _ = coords_f[i]
                    angle = None
                else:
                    x, y, w, h, angle, _ = coords_f[i]
                cid = int(cls_ids_f[i])
                cname = names[cid] if cid < len(names) else str(cid)
                # map from model 640x640 coords to original frame coords
                sx = orig_w / 640.0
                sy = orig_h / 640.0
                cx = float(x) * sx
                cy = float(y) * sy
                ww = float(w) * sx
                hh = float(h) * sy
                a = float(angle) if angle is not None else None
                dets_f.append({'score': float(scores_f[i]), 'class_id': cid, 'class_name': cname,
                               'x': cx, 'y': cy, 'w': ww, 'h': hh, 'angle': a})

            if args.nms and mode == 'A':
                dets_f = nms(dets_f, iou_thres=args.iou)
            if args.obb_nms and mode == 'B':
                dets_f = obb_nms(dets_f, iou_thres=args.iou)

            # draw detections
            for d in dets_f:
                if d['angle'] is None:
                    # draw axis aligned
                    x1 = int(d['x'] - d['w'] / 2)
                    y1 = int(d['y'] - d['h'] / 2)
                    x2 = int(d['x'] + d['w'] / 2)
                    y2 = int(d['y'] + d['h'] / 2)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, f"{d['class_name']} {d['score']:.2f}", (x1, max(10, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                else:
                    # draw rotated rectangle
                    angle_deg = np.degrees(d['angle'])
                    rect = ((d['x'], d['y']), (d['w'], d['h']), angle_deg)
                    box = cv2.boxPoints(rect)
                    box = np.int0(box)
                    cv2.drawContours(frame, [box], 0, (0, 128, 255), 2)
                    cx = int(d['x']); cy = int(d['y'])
                    cv2.putText(frame, f"{d['class_name']} {d['score']:.2f}", (cx, max(10, cy - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 128, 255), 1)

            cv2.imshow('onnx_infer_p2', frame)
            if writer is not None:
                writer.write(frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
