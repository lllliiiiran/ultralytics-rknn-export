# Baby Pose OBB Model Package

这个目录整理了 Baby Pose OBB 训练、验证和推理相关文件。主要模型结果如下。

## 主要模型

### train_obb_gray5

`train_obb_gray5` 是原始 YOLO11m OBB 结构训练得到的模型。

- 模型结构：原始 `YOLO11m-obb`
- 检测输出层：`P3/P4/P5`
- 输入尺寸：`640`
- 训练数据配置：`baby_pose_obb2.yaml`
- PyTorch 权重：`train_obb_gray5/weights/best.pt`
- 训练日志和图表：`train_obb_gray5/results.csv`、`results.png`、`PR_curve.png`、`confusion_matrix.png` 等

### train_obb_gray15

`train_obb_gray15` 是当前推荐使用的新模型。它基于修改版 YOLO11m OBB P2 结构训练，用于提升小目标检测能力。

- 模型结构：修改版 `YOLO11m-obb-p2`
- 检测输出层：`P2/P3/P4/P5`
- stride：`[4, 8, 16, 32]`
- 输入尺寸：`640`
- 训练数据配置：`e:\all_datasets_5_19\baby_pose_obb2.yaml`
- 训练轮数：`250`
- batch：`8`
- PyTorch 权重：`train_obb_gray15/weights/best.pt`
- ONNX 模型：`train_obb_gray15/weights/best.onnx`
- ONNX 外部权重文件：`train_obb_gray15/weights/best.onnx.data`
- 最终验证指标：Precision `0.87679`，Recall `0.87413`，mAP50 `0.91320`，mAP50-95 `0.71333`
- 训练日志和图表：`train_obb_gray15/results.csv`、`results.png`、`PR_curve.png`、`confusion_matrix.png` 等

注意：`best.onnx` 和 `best.onnx.data` 是一组文件，部署或拷贝 ONNX 模型时需要一起保留在同一目录。

## 快速使用

PyTorch 权重推理示例：

```powershell
yolo predict task=obb model=.\train_obb_gray15\weights\best.pt source=your_image_or_folder imgsz=640
```

ONNX 模型推理示例：

```powershell
yolo predict task=obb model=.\train_obb_gray15\weights\best.onnx source=your_image_or_folder imgsz=640
```

## 文件说明

- `baby_pose_obb2.yaml`：数据集类别和路径配置。
- `train_obb.py`：OBB 训练脚本。
- `baby_sleep_infer_to_static_jsons.py`：推理并转换为静态 JSON 的脚本。
- `static_baby_pose.py`：静态姿态相关处理脚本。
- `train_obb_gray5/`：原始 YOLO11m OBB 灰度训练结果。
- `train_obb_gray15/`：当前推荐使用的新模型训练结果，包含 PyTorch 权重、ONNX 模型和训练图表。
