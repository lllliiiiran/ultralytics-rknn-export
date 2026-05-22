#!/usr/bin/env python3
"""ONNX 模型推理测试脚本 —— 支持 YOLO11-OBB（含 P2 层）

本脚本用于对导出的 ONNX 模型进行批量推理，并输出检测结果和可视化图片。
专为瑞芯微部署场景优化，支持增加 P2 层输出后的自定义输出格式。

模型输出格式（本项目默认 mode C）:
  输出 shape: [1, 31, 34000]  （640 输入时，P2+P3+P4+P5 共 34000 个网格）
  布局: x, y, w, h (4) + 26 类 class logits (26) + angle (1) = 31 维
  - 无 objectness 通道，最终得分 = sigmoid(cls_logit)
  - angle 为弧度制，位于最后一维

支持的三种输出布局:
  mode A: (x, y, w, h, obj) + classes          → attrs = 5 + K  （标准检测，有 objectness）
  mode B: (x, y, w, h, angle, obj) + classes   → attrs = 6 + K  （OBB + objectness）
  mode C: (x, y, w, h) + classes + angle        → attrs = 4 + K + 1（OBB，无 objectness）

输出:
  - 每张图的 JSON 检测结果 → `--out` 目录（默认 runs/onnx_test）
  - 可选可视化图片（--visualize）→ `--out/vis` 目录

用法示例:
  conda run -n yolork python scripts/test_onnx.py \
    --onnx runs/exports/best.onnx \
    --source data/images_2026-3-24 \
    --out runs/onnx_test \
    --conf 0.25 \
    --visualize \
    --obb-nms
"""
import argparse
import os
from glob import glob
from pathlib import Path
import json
import sys
import numpy as np

try:
    import onnxruntime as ort
except Exception:
    print('Please install onnxruntime: pip install onnxruntime', file=sys.stderr)
    raise


def sigmoid(x):
    """Sigmoid 激活函数，用于将 logit 转换为概率值 [0, 1]。"""
    return 1 / (1 + np.exp(-x))


def preprocess(img_path, size=(640, 640)):
    """Letterbox 预处理：保持宽高比缩放，灰边(114)填充，与 YOLO 训练时一致。

    为什么必须用 letterbox 而不是直接 resize？
      - YOLO 训练时默认使用 letterbox（保持宽高比 + 居中灰边填充）
      - 直接 resize 会拉伸图像，导致模型在非等比缩放下产生坐标偏移
      - 例如 960x1280 → 640x640: 直接 resize 的 x/y 缩放比不同 (0.5 vs 0.5)
        实际 letterbox ratio=0.5, pad_x=0, pad_y=160

    Args:
        img_path: 图片路径
        size: 目标尺寸 (W, H)，默认 (640, 640)

    Returns:
        img_f: 预处理后的浮点输入 [1, 3, H, W]
        (w0, h0): 原图宽高
        (ratio, pad_x, pad_y): letterbox 参数，用于后续坐标反算
    """
    try:
        import cv2
    except Exception:
        raise RuntimeError('cv2 required for image preprocessing. pip install opencv-python')
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(img_path)
    h0, w0 = img.shape[:2]
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    # --- letterbox 缩放：取宽高方向较小的缩放比，确保图像完整放入目标尺寸 ---
    ratio = min(size[0] / w0, size[1] / h0)
    new_w, new_h = int(w0 * ratio), int(h0 * ratio)
    img_resized = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    # --- 居中填充偏移量 ---
    pad_x = (size[0] - new_w) / 2.0
    pad_y = (size[1] - new_h) / 2.0
    # --- 创建灰色画布(114)并将缩放后图像粘贴到中心 ---
    canvas = np.full((size[1], size[0], 3), 114, dtype=np.uint8)
    top, left = int(pad_y), int(pad_x)
    canvas[top:top + new_h, left:left + new_w] = img_resized
    # --- 归一化到 [0,1] 并转为 NCHW 格式 ---
    img_f = canvas.astype(np.float32) / 255.0
    img_f = np.transpose(img_f, (2, 0, 1))[None, ...]
    return img_f, (w0, h0), (ratio, pad_x, pad_y)


def infer_and_decode(session, input_name, inp, names, conf_thres=0.25, topk=100, angle_last=False):
    """ONNX 推理 + 输出解码。

    核心流程:
      1. 运行 ONNX 推理，收集所有输出 tensor
      2. 将多尺度输出（P2/P3/P4/P5）拼接为统一 tensor
      3. 自动识别输出布局（mode A/B/C）
      4. 解码坐标、类别、角度，筛选 top-k 检测

    Args:
        session: ONNX Runtime 推理会话
        input_name: 模型输入名称
        inp: 预处理后的输入 tensor [1, 3, H, W]
        names: 类别名称列表
        conf_thres: 置信度阈值
        topk: 保留的最大检测数
        angle_last: 强制使用 mode C（最后一维为角度）

    Returns:
        dets: 检测列表，每项包含 score/class_id/class_name/x/y/w/h/angle
              坐标为 letterbox 空间（需后续调用 model_to_orig 转换到原图）
    """
    # ======================== 第一步：ONNX 推理 ========================
    outs = session.run(None, {input_name: inp})
    # ======================== 第二步：收集 & 拼接多尺度输出 ========================
    tensors = []
    for o in outs:
        a = np.asarray(o)
        # 4D 输出 [1, C, H, W] → 展平为 [1, C, H*W]（多尺度分别输出时需要）
        if a.ndim == 4 and a.shape[0] == 1:
            a = a.reshape(1, a.shape[1], -1)
        if a.ndim != 3 or a.shape[0] != 1:
            continue
        tensors.append(a)
    if not tensors:
        raise RuntimeError('No suitable output tensors')
    # 沿网格维度拼接：[1, attrs, N1] + [1, attrs, N2] + ... → [1, attrs, N_total]
    # 本项目单输出: [1, 31, 34000]
    out = np.concatenate(tensors, axis=2)
    attrs = out.shape[1]  # 属性维度，本项目为 31
    # 转置为 (N, attrs) 方便逐行解码: [1, 31, 34000] → [34000, 31]
    preds = out[0].transpose(1, 0)

    # ======================== 第三步：自动识别输出布局 (mode) ========================
    # 这是最易出错的部分！不同 YOLO 版本/导出方式的输出布局差异很大。
    #
    # mode A（标准检测 + objectness）:
    #   [x, y, w, h, obj, cls_0, ..., cls_K-1]  →  attrs = 5 + K
    #   YOLOv5/v8 标准检测头的默认输出
    #
    # mode B（OBB + objectness）:
    #   [x, y, w, h, angle, obj, cls_0, ..., cls_K-1]  →  attrs = 6 + K
    #   Ultralytics 官方 OBB 模型的输出格式
    #
    # mode C（OBB，无 objectness）:
    #   [x, y, w, h, cls_0, ..., cls_K-1, angle]  →  attrs = 4 + K + 1
    #   本项目定制格式，为瑞芯微部署优化，去掉了 objectness 通道
    #
    # 关键歧义：当 attrs = 4 + K + 1 时，
    #   cls_count_A = attrs - 5 = K    ← mode A 也匹配！
    #   cls_count_C = attrs - 5 = K    ← mode C 也匹配！
    # 本项目 (attrs=31, K=26): 两者都等于 26，必须强制选 C。
    names_count = len(names) if names else 0
    cls_count_A = attrs - 5   # mode A 推断的类别数
    cls_count_B = attrs - 6   # mode B 推断的类别数
    cls_count_C = attrs - 5   # mode C 推断的类别数（与 A 相同！这就是歧义来源）
    mode = None
    if angle_last:
        # 用户显式指定：最后一维是角度 → 强制 mode C
        mode = 'C'
        cls_count = names_count
    else:
        # 自动判定：当 A 和 C 同时匹配类别数时，优先选 C（OBB 布局）
        if cls_count_C == names_count and cls_count_A == names_count:
            # 歧义场景：A/C 都匹配，本项目走这里 → 默认 OBB mode C
            mode = 'C'
            cls_count = names_count
        elif cls_count_A == names_count:
            mode = 'A'
            cls_count = names_count
        elif cls_count_B == names_count:
            mode = 'B'
            cls_count = names_count
        elif cls_count_C == names_count:
            mode = 'C'
            cls_count = names_count
        else:
            # 兜底：默认 mode A
            mode = 'A'
            cls_count = max(names_count, cls_count_A)

    # ======================== 第四步：按 mode 切分坐标/类别/角度 ========================
    # 注意：每种 mode 的 coords 列数不同，解包时必须对应！
    #   mode A: coords 5 列 (x,y,w,h,obj)
    #   mode B: coords 6 列 (x,y,w,h,angle,obj)
    #   mode C: coords 4 列 (x,y,w,h)，angle 在 preds 最后一列
    if mode == 'A':
        coords = preds[:, :5]                    # x, y, w, h, objectness_logit
        cls_logits = preds[:, 5:5 + cls_count]   # K 个类别 logit
        obj_raw = coords[:, 4]                   # objectness 原始 logit
        angle_raw = None                         # mode A 无角度
    elif mode == 'B':
        coords = preds[:, :6]                    # x, y, w, h, angle, objectness_logit
        cls_logits = preds[:, 6:6 + cls_count]   # K 个类别 logit
        obj_raw = coords[:, 5]                   # objectness 原始 logit
        angle_raw = coords[:, 4]                 # 角度（弧度制）
    else:  # mode == 'C'
        coords = preds[:, :4]                    # x, y, w, h（仅 4 列！）
        cls_logits = preds[:, 4:4 + cls_count]   # K 个类别 logit
        angle_raw = preds[:, -1]                 # 角度在最后一列（弧度制）
        obj_raw = None                           # mode C 无 objectness 通道

    # ======================== 第五步：计算最终得分 ========================
    # 类别 logit → 概率（sigmoid，适用于多标签/独立分类场景）
    cls_probs = sigmoid(cls_logits) if cls_logits.size else np.zeros((len(coords), 0))
    if cls_probs.size:
        cls_ids = np.argmax(cls_probs, axis=1)                          # 每个网格的最佳类别
        cls_scores = cls_probs[np.arange(len(cls_probs)), cls_ids]      # 对应的类别得分
    else:
        cls_ids = np.zeros(len(coords), dtype=int)
        cls_scores = np.zeros(len(coords), dtype=float)

    if obj_raw is None:
        # mode C：无 objectness，最终得分 = 类别得分
        scores = cls_scores
    else:
        # mode A/B：最终得分 = sigmoid(objectness) × 类别得分
        obj = sigmoid(obj_raw)
        scores = obj * cls_scores

    # ======================== 第六步：top-k 筛选 + 坐标解包 ========================
    # 注意：不同 mode 的 coords 列数不同，解包方式也不同！
    # 这是之前出现 "not enough values to unpack" 错误的根因。
    idxs = np.argsort(-scores)[:topk]
    dets = []
    for i in idxs:
        if scores[i] < conf_thres:
            continue
        if mode == 'A':
            # coords 5 列: x, y, w, h, obj → 解包 5 个值
            x, y, w, h, _ = coords[i]
            angle = None
        elif mode == 'B':
            # coords 6 列: x, y, w, h, angle, obj → 解包 6 个值
            x, y, w, h, angle, _ = coords[i]
        else:  # mode == 'C'
            # coords 仅 4 列: x, y, w, h → 解包 4 个值
            # 角度从单独的 angle_raw 数组中取！
            x, y, w, h = coords[i]
            angle = float(angle_raw[i]) if angle_raw is not None else None
        cid = int(cls_ids[i])
        cname = names[cid] if names and cid < len(names) else str(cid)
        dets.append({'score': float(scores[i]), 'class_id': cid, 'class_name': cname,
                     'x': float(x), 'y': float(y), 'w': float(w), 'h': float(h), 'angle': (float(angle) if angle is not None else None)})

    return dets


def obb_iou(a, b):
    """计算两个旋转矩形（OBB）的 IoU。

    使用 shapely 几何库：先构建轴对齐矩形，再绕中心点旋转指定角度，
    最后计算多边形交集/并集面积得到 IoU。

    注意：
      - 角度单位为弧度（模型输出），需转为角度传给 shapely
      - 当两个 OBB 角度差异大时，普通 axis-aligned IoU 会严重偏差，
        必须使用旋转 IoU

    Args:
        a, b: 检测字典，包含 x, y, w, h, angle
    Returns:
        IoU 值 [0, 1]
    """
    try:
        from shapely.geometry import box
        from shapely.affinity import rotate
    except Exception:
        raise RuntimeError('shapely required for OBB IoU. pip install shapely')
    ax, ay, aw, ah, aa = a['x'], a['y'], a['w'], a['h'], (a.get('angle') or 0.0)
    bx, by, bw, bh, ba = b['x'], b['y'], b['w'], b['h'], (b.get('angle') or 0.0)
    # 构建以中心点为原点的轴对齐矩形
    a_box = box(ax - aw / 2.0, ay - ah / 2.0, ax + aw / 2.0, ay + ah / 2.0)
    b_box = box(bx - bw / 2.0, by - bh / 2.0, bx + bw / 2.0, by + bh / 2.0)
    from math import degrees
    # shapely.rotate 使用角度制，绕中心点旋转
    a_poly = rotate(a_box, degrees(aa), origin=(ax, ay), use_radians=False)
    b_poly = rotate(b_box, degrees(ba), origin=(bx, by), use_radians=False)
    inter = a_poly.intersection(b_poly).area
    union = a_poly.union(b_poly).area
    return inter / union if union > 0 else 0.0


def obb_nms(detections, iou_thres=0.45):
    """OBB 旋转框 NMS（非极大值抑制）。

    与标准 NMS 的区别：
      - 标准 NMS 使用 axis-aligned IoU，对旋转框会严重低估/高估重叠
      - OBB NMS 使用旋转 IoU（shapely 多边形求交），更准确
      - 复杂度 O(N²)，对大规模检测可考虑 GPU 加速版本

    按同类别分组抑制：不同类别的检测框互不影响。
    """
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


def model_to_orig(dets, lb_info, imgsz=640):
    """将模型坐标（letterbox 空间）反算回原图坐标。

    letterbox 正变换: model_coord = orig_coord * ratio + pad
    letterbox 反变换: orig_coord = (model_coord - pad) / ratio

    注意：w/h 只需除以 ratio，不需要加减 pad（因为 pad 是平移，不影响尺寸）

    Args:
        dets: 检测结果列表（就地修改）
        lb_info: (ratio, pad_x, pad_y) letterbox 参数
        imgsz: 模型输入尺寸（未使用，保留接口）
    Returns:
        dets: 坐标已转换为原图空间的检测结果
    """
    ratio, pad_x, pad_y = lb_info
    for d in dets:
        d['x'] = (d['x'] - pad_x) / ratio
        d['y'] = (d['y'] - pad_y) / ratio
        d['w'] = d['w'] / ratio
        d['h'] = d['h'] / ratio
    return dets


def save_visualization(img_path, dets, out_path):
    """在原图上绘制检测框并保存。

    dets 中的坐标已经是原图坐标（经过 model_to_orig 转换）。
    - 无角度: 绘制绿色轴对齐矩形
    - 有角度: 绘制橙色旋转矩形（cv2.boxPoints + drawContours）
    """
    try:
        import cv2
    except Exception:
        print('cv2 not available, skipping visualization')
        return
    img = cv2.imread(img_path)
    if img is None:
        return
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
            box = box.astype(int)
            cv2.drawContours(img, [box], 0, (0, 128, 255), 2)
            cx = int(d['x']); cy = int(d['y'])
            cv2.putText(img, f"{d['class_name']} {d['score']:.2f}", (cx, max(10, cy - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 128, 255), 1)
    cv2.imwrite(out_path, img)


def main():
    p = argparse.ArgumentParser(description='YOLO11-OBB ONNX 推理测试脚本')
    p.add_argument('--onnx', default='runs/exports/best.onnx', help='ONNX 模型路径')
    p.add_argument('--source', default='data/images_2026-3-24', help='图片目录或单张图片路径')
    p.add_argument('--out', default='runs/onnx_test', help='JSON 结果输出目录')
    p.add_argument('--imgsz', type=int, default=640, help='模型输入尺寸（正方形边长）')
    p.add_argument('--conf', type=float, default=0.25, help='置信度阈值')
    p.add_argument('--topk', type=int, default=100, help='每张图片保留的最大检测数')
    p.add_argument('--debug', default=True, action='store_true', help='打印首张图的原始 ONNX 输出和中间解码信息')
    p.add_argument('--nms', action='store_true', help='启用 axis-aligned NMS（仅 mode A 有效）')
    p.add_argument('--obb-nms', action='store_true', help='启用 OBB 旋转 NMS（需要 shapely）')
    p.add_argument('--angle-last', action='store_true', help='强制 mode C: 最后一维为角度 (x,y,w,h + classes + angle)')
    p.add_argument('--iou', type=float, default=0.45, help='NMS 的 IoU 阈值')
    p.add_argument('--visualize', action='store_true', help='保存可视化图片到 out/vis 目录')
    args = p.parse_args()

    # ======================== 初始化 ONNX 会话 ========================
    session = ort.InferenceSession(args.onnx, providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name
    # ======================== 加载类别名称 ========================
    # 从训练配置 yaml 中读取类别映射 (idx → name)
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

    os.makedirs(args.out, exist_ok=True)
    vis_dir = Path(args.out) / 'vis'
    if args.visualize:
        os.makedirs(vis_dir, exist_ok=True)

    # ======================== 收集图片文件 ========================
    patterns = ('*.jpg', '*.jpeg', '*.png')
    files = []
    src = Path(args.source)
    # 支持传入目录（glob 匹配）或单张图片路径
    if src.is_file():
        files = [str(src)]
    else:
        for pat in patterns:
            files.extend(sorted(glob(os.path.join(args.source, pat))))
    if not files:
        print('No images found in', args.source)
        return

    # ======================== 逐张推理 ========================
    first = True
    for img_path in files:
        try:
            # 预处理：letterbox + 归一化 + NCHW
            inp, orig_size, lb_info = preprocess(img_path, size=(args.imgsz, args.imgsz))
            # -------- debug: 打印首张图的原始输出和中间解码过程 --------
            if args.debug and first:
                outs = session.run(None, {input_name: inp})
                print('DEBUG: raw ONNX outputs:')
                for i, o in enumerate(outs):
                    a = np.asarray(o)
                    print(f'  output[{i}] shape: {a.shape} dtype={a.dtype}')
                    try:
                        print('   sample:', a.flatten()[:20])
                    except Exception:
                        pass
                # Try to reconstruct concatenated tensor and show preds/attrs
                tensors = []
                for o in outs:
                    a = np.asarray(o)
                    if a.ndim == 4 and a.shape[0] == 1:
                        a = a.reshape(1, a.shape[1], -1)
                    if a.ndim != 3 or a.shape[0] != 1:
                        continue
                    tensors.append(a)
                if tensors:
                    out_concat = np.concatenate(tensors, axis=2)
                    attrs = out_concat.shape[1]
                    preds = out_concat[0].transpose(1, 0)  # (N, attrs)
                    print(f'DEBUG: concatenated out shape {out_concat.shape}, attrs={attrs}, N={preds.shape[0]}')
                    names_count = len(names) if names else 0
                    cls_count_A = attrs - 5
                    cls_count_B = attrs - 6
                    cls_count_C = attrs - 5
                    # guess mode: for OBB with P2, prefer mode C (x,y,w,h + classes + angle)
                    if cls_count_A == names_count and cls_count_C == names_count:
                        mode_guess = 'C'  # ambiguous A/C -> prefer C for OBB
                    elif cls_count_A == names_count:
                        mode_guess = 'A'
                    elif cls_count_B == names_count:
                        mode_guess = 'B'
                    elif cls_count_C == names_count:
                        mode_guess = 'C'
                    else:
                        mode_guess = None
                    print(f'DEBUG: names_count={names_count} cls_count_A={cls_count_A} cls_count_B={cls_count_B} mode_guess={mode_guess}')
                    # show a few raw preds rows
                    np.set_printoptions(precision=4, suppress=True)
                    print('DEBUG: preds[0:5,:10] (first 5 rows, first 10 cols):')
                    print(preds[:5, :10])
                    # compute coords and cls logits raw stats depending on guessed layout
                    if mode_guess == 'B':
                        coords_raw = preds[:, :6]
                        cls_raw = preds[:, 6:6 + names_count] if names_count > 0 else preds[:, 6:]
                    elif mode_guess == 'C':
                        coords_raw = preds[:, :4]
                        cls_raw = preds[:, 4:4 + names_count] if names_count > 0 else preds[:, 4:-1]
                        angle_raw_debug = preds[:, -1]
                    else:
                        # default to A
                        coords_raw = preds[:, :5]
                        cls_raw = preds[:, 5:5 + names_count] if names_count > 0 else preds[:, 5:]
                    print('DEBUG: coords_raw stats (min, max, mean) for first 5 rows:')
                    print(' ', coords_raw[:5].min(axis=0), coords_raw[:5].max(axis=0), coords_raw[:5].mean(axis=0))
                    if cls_raw.size:
                        print('DEBUG: cls_raw stats (min, max, mean) first 5 rows:')
                        print(' ', cls_raw[:5].min(axis=0).mean(), cls_raw[:5].max(axis=0).mean(), cls_raw[:5].mean(axis=0).mean())
                    # compute objectness and class probabilities for all preds to inspect distributions
                    try:
                        if mode_guess == 'B':
                            obj_raw = coords_raw[:, 5]
                        elif mode_guess == 'C':
                            # mode C has no objectness channel; use class scores as-is
                            obj_raw = None
                        else:
                            obj_raw = coords_raw[:, 4]
                        obj = sigmoid(obj_raw) if obj_raw is not None else np.ones(len(coords_raw))
                        print(f'DEBUG: obj stats min={obj.min():.4f} max={obj.max():.4f} mean={obj.mean():.4f}')
                        if cls_raw.size:
                            cls_probs = sigmoid(cls_raw)
                            print(f'DEBUG: cls_probs stats min={cls_probs.min():.4f} max={cls_probs.max():.4f} mean={cls_probs.mean():.4f}')
                            # compute combined scores for inspection
                            cls_ids_tmp = np.argmax(cls_probs, axis=1)
                            cls_scores_tmp = cls_probs[np.arange(len(cls_probs)), cls_ids_tmp]
                            scores_tmp = obj * cls_scores_tmp
                            idxs_tmp = np.argsort(-scores_tmp)[:10]
                            print('DEBUG: top 10 score indices and values:')
                            for ii in idxs_tmp:
                                # Format raw_coords depending on mode
                                if mode_guess == 'B':
                                    raw_coords_fmt = coords_raw[ii, :6]
                                elif mode_guess == 'C':
                                    # coords (4) and angle is last
                                    raw_coords_fmt = np.concatenate([coords_raw[ii, :4], angle_raw_debug[ii:ii+1]])
                                else:
                                    raw_coords_fmt = coords_raw[ii, :5]
                                print(f'  idx={ii} score={scores_tmp[ii]:.4f} obj={obj[ii]:.4f} cls_id={int(cls_ids_tmp[ii])} cls_score={cls_scores_tmp[ii]:.4f} raw_coords={raw_coords_fmt}')
                            print('DEBUG: sample preds rows for these indices:')
                            for ii in idxs_tmp:
                                print(preds[ii,:10])
                    except Exception as e:
                        print('DEBUG: failed to compute obj/cls stats:', e)
                else:
                    print('DEBUG: no suitable tensors to concatenate')
            # -------- 正式解码 --------
            dets = infer_and_decode(session, input_name, inp, names, conf_thres=args.conf, topk=args.topk, angle_last=args.angle_last)
            # 坐标从 letterbox 空间反算回原图空间
            dets = model_to_orig(dets, lb_info, imgsz=args.imgsz)
            if args.debug and first:
                print('DEBUG: decoded detections (first 20, orig coords):')
                for d in dets[:20]:
                    print(f"  score={d['score']:.4f} class={d['class_id']} name={d['class_name']} x={d['x']:.2f} y={d['y']:.2f} w={d['w']:.2f} h={d['h']:.2f} angle={d['angle']}")
            if args.obb_nms:
                try:
                    dets = obb_nms(dets, iou_thres=args.iou)
                except RuntimeError as e:
                    print('OBB NMS failed:', e)
            out_json = Path(args.out) / (Path(img_path).stem + '.json')
            with open(out_json, 'w') as f:
                json.dump({'image': Path(img_path).name, 'detections': dets}, f, indent=2)
            if args.visualize:
                out_img = vis_dir / Path(img_path).name
                save_visualization(img_path, dets, str(out_img))
            print('Processed', img_path)
            first = False
        except Exception as e:
            print('Failed', img_path, e)


if __name__ == '__main__':
    main()
# conda run -n yolork python scripts/test_onnx.py \
#   --onnx runs/exports/best.onnx \
#   --source data/images_2026-3-24 \
#   --out runs/onnx_test \
#   --conf 0.25 \
#   --visualize \
#   --obb-nms