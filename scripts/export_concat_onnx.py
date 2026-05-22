#!/usr/bin/env python3
"""Export a YOLO `.pt` to ONNX by concatenating raw model outputs into a single tensor.

This wrapper addresses OBB models that return angle as a separate tensor. It builds a
small `torch.nn.Module` wrapper that forwards to the PyTorch model, gathers all
3D-like outputs of shape (1, C, something) and concatenates them along the
channel axis to form a single output `(1, attrs, N)`.

Usage:
  conda run -n yolork python scripts/export_concat_onnx.py --pt this_folder_is_all_you_need/train_obb_gray15/weights/best.pt --out_dir runs/exports_concat --imgsz 640 --opset 18 --dynamic
"""
import argparse
from pathlib import Path
import torch
import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--pt', required=True)
    p.add_argument('--out_dir', default='runs/exports_concat')
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--opset', type=int, default=18)
    p.add_argument('--dynamic', action='store_true')
    return p.parse_args()


class ConcatWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        # call original model; it may return a tensor or tuple/list of tensors
        outs = self.model(x)
        # normalize to list
        if isinstance(outs, torch.Tensor):
            outs_list = [outs]
        elif isinstance(outs, (list, tuple)):
            outs_list = list(outs)
        elif isinstance(outs, dict):
            outs_list = list(outs.values())
        else:
            # fallback: try to convert
            outs_list = [outs]

        tensors = []
        for o in outs_list:
            if not isinstance(o, torch.Tensor):
                try:
                    o = torch.as_tensor(o)
                except Exception:
                    continue
            # If shape is (1, C, H, W) -> reshape to (1, C, H*W)
            if o.ndim == 4 and o.shape[0] == 1:
                b, c, h, w = o.shape
                t = o.reshape(1, c, h * w)
                tensors.append(t)
            # If shape is (1, C, N) already, accept
            elif o.ndim == 3 and o.shape[0] == 1:
                tensors.append(o)
            # If shape is (1, 1, N) or (1, N) try to make it (1, 1, N)
            elif o.ndim == 2 and o.shape[0] == 1:
                t = o.unsqueeze(1)  # (1,1,N)
                tensors.append(t)
            else:
                # try flattening everything except batch
                if o.ndim >= 2 and o.shape[0] == 1:
                    c = 1
                    n = int(torch.numel(o) / 1)
                    t = o.reshape(1, 1, -1)
                    tensors.append(t)
                else:
                    # skip unexpected shapes
                    continue

        if not tensors:
            raise RuntimeError('No suitable tensors found to concatenate for ONNX export')

        # concatenate along channel axis
        out = torch.cat(tensors, dim=1)
        return out


def main():
    args = parse_args()
    pt = Path(args.pt)
    if not pt.exists():
        raise SystemExit(f'Model not found: {pt}')
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO

    # load model
    model = YOLO(str(pt)).model
    model.eval()
    model.cpu()

    # build wrapper
    wrapper = ConcatWrapper(model).cpu()

    # example input
    im = torch.zeros(1, 3, args.imgsz, args.imgsz)

    f = out_dir / (pt.stem + '_concat.onnx')
    dynamic_axes = None
    if args.dynamic:
        dynamic_axes = {'images': {0: 'batch', 2: 'height', 3: 'width'}, 'output0': {0: 'batch', 2: 'anchors'}}

    print('Exporting to', f)
    torch.onnx.export(
        wrapper,
        im,
        str(f),
        verbose=False,
        opset_version=args.opset,
        do_constant_folding=True,
        input_names=['images'],
        output_names=['output0'],
        dynamic_axes=dynamic_axes,
    )

    # quick sanity: load onnxruntime and run with zeros to see output shape
    try:
        import onnxruntime as ort
        import numpy as np
        sess = ort.InferenceSession(str(f), providers=['CPUExecutionProvider'])
        name = sess.get_inputs()[0].name
        out = sess.run(None, {name: np.zeros((1, 3, args.imgsz, args.imgsz), dtype=np.float32)})
        print('ONNX exported outputs:', [o.shape for o in out])
    except Exception as e:
        print('Exported but runtime check failed:', e)

    print('Done')


if __name__ == '__main__':
    main()
