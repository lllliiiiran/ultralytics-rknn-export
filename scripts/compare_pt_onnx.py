#!/usr/bin/env python3
"""Compare raw model outputs between a PyTorch .pt and exported ONNX on one image.

This helps detect channel/order/export mismatches. It runs the same preproc
for both models and prints shapes and L2/Max differences for each output tensor.
"""
import argparse
import sys
from pathlib import Path
import numpy as np

try:
    import onnxruntime as ort
except Exception:
    print('Please install onnxruntime in your env', file=sys.stderr)
    raise


def preprocess_np(img_path, size=(640, 640)):
    import cv2
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(img_path)
    # ultralytics preprocessing used earlier: BGR->RGB, resize, /255, CHW
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, size)
    arr = img.astype(np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))[None, ...]
    return arr


def run_onnx(onnx_path, inp_np):
    sess = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
    name = sess.get_inputs()[0].name
    outs = sess.run(None, {name: inp_np})
    outs_np = [np.asarray(o) for o in outs]
    return outs_np


def run_pt(pt_path, inp_np, device='cpu'):
    import torch
    from ultralytics import YOLO

    model = YOLO(str(pt_path)).model
    model = model.to(device)
    model.eval()
    inp_t = torch.from_numpy(inp_np).to(device)
    with torch.no_grad():
        y = model(inp_t)
    # normalize to list of numpy arrays by recursively extracting tensors/arrays
    def to_numpy_list(x):
        outs = []
        # torch tensor
        try:
            import torch as _torch
        except Exception:
            _torch = None
        if _torch is not None and isinstance(x, _torch.Tensor):
            outs.append(x.cpu().numpy())
            return outs
        # numpy array
        if isinstance(x, np.ndarray):
            outs.append(x)
            return outs
        # list/tuple
        if isinstance(x, (list, tuple)):
            for v in x:
                outs.extend(to_numpy_list(v))
            return outs
        # dict
        if isinstance(x, dict):
            for v in x.values():
                outs.extend(to_numpy_list(v))
            return outs
        # try convert
        try:
            arr = np.asarray(x)
            outs.append(arr)
        except Exception:
            pass
        return outs

    return to_numpy_list(y)


def compare(outs_pt, outs_onnx):
    print('Comparing outputs:')
    n = max(len(outs_pt), len(outs_onnx))
    for i in range(n):
        a = outs_pt[i] if i < len(outs_pt) else None
        b = outs_onnx[i] if i < len(outs_onnx) else None
        print(f'Output index {i}:')
        if a is None:
            print('  PyTorch output missing')
        else:
            print('  PyTorch shape:', a.shape, 'dtype', a.dtype)
        if b is None:
            print('  ONNX output missing')
        else:
            print('  ONNX   shape:', b.shape, 'dtype', b.dtype)
        if a is not None and b is not None:
            # try to align shapes: if a is torch-like [1,C,H,W] and b is [1,C,N] etc, just compare flattened stats
            a_f = a.flatten().astype(np.float64)
            b_f = b.flatten().astype(np.float64)
            mn = min(a_f.size, b_f.size)
            # compare first mn elements and also full stats
            diff = a_f[:mn] - b_f[:mn]
            l2 = np.linalg.norm(diff)
            maxd = np.max(np.abs(diff))
            mean_abs = np.mean(np.abs(diff))
            print(f'  Compared first {mn} elems: L2={l2:.6f} max={maxd:.6f} mean_abs={mean_abs:.6f}')
            # overall stats
            print(f'  PyTorch stats: min={a_f.min():.6f} max={a_f.max():.6f} mean={a_f.mean():.6f}')
            print(f'  ONNX    stats: min={b_f.min():.6f} max={b_f.max():.6f} mean={b_f.mean():.6f}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pt', required=True)
    p.add_argument('--onnx', required=True)
    p.add_argument('--img', required=True)
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--device', default='cpu')
    args = p.parse_args()

    inp = preprocess_np(args.img, size=(args.imgsz, args.imgsz))
    print('Input shape for models:', inp.shape)
    print('Running PyTorch model...')
    outs_pt = run_pt(args.pt, inp, device=args.device)
    print('PyTorch produced', len(outs_pt), 'outputs')
    print('Running ONNX model...')
    outs_onnx = run_onnx(args.onnx, inp)
    print('ONNX produced', len(outs_onnx), 'outputs')
    compare(outs_pt, outs_onnx)


if __name__ == '__main__':
    main()
