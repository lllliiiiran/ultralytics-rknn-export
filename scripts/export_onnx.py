#!/usr/bin/env python3
"""Export a PyTorch `.pt` Ultralytics YOLO model to ONNX.

This script is a thin wrapper around `ultralytics.YOLO.export` for convenient
command-line exporting to ONNX. It supports common options like `imgsz`,
`dynamic`, `simplify`, `opset`, `half` and `batch`.

Example:
  python scripts/export_onnx.py --pt this_folder_is_all_you_need/train_obb_gray15/weights/best.pt \
    --imgsz 640 --dynamic --simplify --opset 12 --out_dir runs/exports
"""
import argparse
import os
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--pt', required=True, help='Path to .pt model')
    p.add_argument('--out_dir', default='runs/exports', help='Directory to save exported model')
    p.add_argument('--imgsz', type=int, default=640, help='Image size (square) used for export')
    p.add_argument('--device', default=None, help="Device for export, e.g. 'cpu' or 'cuda:0' (default: None)")
    p.add_argument('--dynamic', action='store_true', help='Export ONNX with dynamic axes')
    p.add_argument('--simplify', action='store_true', help='Run ONNX simplifier after export')
    p.add_argument('--opset', type=int, default=None, help='ONNX opset version (default: autodetect)')
    p.add_argument('--half', action='store_true', help='Export as FP16 (half precision) on GPU')
    p.add_argument('--batch', type=int, default=1, help='Batch size used during export')
    return p.parse_args()


def main():
    args = parse_args()
    try:
        from ultralytics import YOLO
    except Exception as e:
        raise RuntimeError('Ultralytics package required: pip install -e . or pip install ultralytics') from e

    os.makedirs(args.out_dir, exist_ok=True)
    model_path = Path(args.pt)
    if not model_path.exists():
        raise FileNotFoundError(f'Model file not found: {model_path}')

    print(f'Loading model {model_path}...')
    model = YOLO(str(model_path))

    export_kwargs = {
        'format': 'onnx',
        'imgsz': args.imgsz,
        'device': args.device,
        'dynamic': args.dynamic,
        'simplify': args.simplify,
        'opset': args.opset,
        'half': args.half,
        'batch': args.batch,
    }

    print('Export options:')
    for k, v in export_kwargs.items():
        print(f'  {k}: {v}')

    # Call model.export which returns path to exported model
    out = model.export(**{k: v for k, v in export_kwargs.items() if v is not None and v != False})

    print('\nExport finished. Result:')
    print(out)
    # move output into out_dir if not already there
    try:
        out_path = Path(out)
        if out_path.exists():
            dest = Path(args.out_dir) / out_path.name
            if out_path.resolve() != dest.resolve():
                out_path.replace(dest)
                print(f'Moved exported file to {dest}')
            else:
                print(f'Exported file saved at {out_path}')
    except Exception as e:
        print('Warning: failed to relocate exported file:', e)


if __name__ == '__main__':
    main()


# python scripts/export_onnx.py \
#   --pt this_folder_is_all_you_need/train_obb_gray15/weights/best.pt \
#   --imgsz 640 \
#   --dynamic \
#   --simplify \
#   --opset 12 \
#   --out_dir runs/exports