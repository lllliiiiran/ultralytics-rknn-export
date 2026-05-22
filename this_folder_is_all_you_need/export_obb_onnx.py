import os
from pathlib import Path


ROOT = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics_settings"))

from ultralytics import YOLO  # noqa: E402


WEIGHTS = ROOT / "runs" / "obb" / "train_obb_gray15" / "weights" / "best.pt"


def main():
    model = YOLO(str(WEIGHTS))
    onnx_path = model.export(
        format="onnx",
        imgsz=640,
        device=0,
        half=False,
        dynamic=False,
        simplify=True,
        opset=12,
        nms=False,
    )
    print(f"ONNX exported to: {onnx_path}")


if __name__ == "__main__":
    main()
