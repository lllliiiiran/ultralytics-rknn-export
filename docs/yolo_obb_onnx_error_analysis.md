# YOLO11-OBB ONNX 推理错误分析与网络结构易错点

> 本文档整理了在 YOLO11-OBB 模型导出 ONNX 并进行推理测试过程中遇到的关键错误，
> 以及 YOLO 系列在 OBB（旋转框检测）场景下的网络结构差异和常见坑点。

---

## 一、本项目模型概况

| 参数 | 值 |
|---|---|
| 模型 | YOLO11-OBB（定制版，含 P2 层） |
| 目标平台 | 瑞芯微 (RKNN) |
| 输入尺寸 | 640×640 |
| 输出 shape | `[1, 31, 34000]` |
| 类别数 | 26 |
| 输出布局 | `x, y, w, h` + 26 类 logits + `angle`（弧度） |
| 网格来源 | P2(160²=25600) + P3(80²=6400) + P4(40²=1600) + P5(20²=400) = **34000** |
| 是否有 objectness | **无** |

---

## 二、遇到的三个关键错误及修复

### 错误 1：输出模式（Mode）识别歧义

#### 问题描述

ONNX 输出的 `attrs=31`，26 个类别时：

```
mode A: attrs = 5 + K → K = 31 - 5 = 26 ✓   （x,y,w,h,obj + 26类）
mode C: attrs = 4 + K + 1 → K = 31 - 5 = 26 ✓ （x,y,w,h + 26类 + angle）
```

**两种模式数学上完全等价**，之前的代码先匹配 mode A，然后靠方差启发式判断是否切换到 mode C，导致判断不稳定。

#### 根因

YOLOv8/v11 标准检测头（`Detect`）的输出：

```python
# ultralytics/nn/modules/head.py → Detect._inference()
# 标准输出: [x, y, w, h, cls_0, ..., cls_K-1]  (无 objectness)
# shape: [batch, 4 + nc, num_anchors]
return torch.cat((dbox, cls.sigmoid()), 1)
```

注意：**Ultralytics YOLOv8/v11 的导出模型默认没有 objectness 通道**，这与 YOLOv5 不同。
当增加 angle 维度后，`4 + K + 1` 恰好等于 `5 + K`，造成歧义。

#### 修复方案

```python
# 当 A 和 C 同时匹配类别数时，优先选 C（OBB 布局）
if cls_count_C == names_count and cls_count_A == names_count:
    mode = 'C'  # OBB 优先
```

**关键教训**：不能用纯数学公式区分语义不同的布局，必须结合模型类型先验。

---

### 错误 2：Mode C 坐标解包列数不匹配

#### 问题描述

```
ValueError: not enough values to unpack (expected 6, got 4)
```

#### 根因

原代码中 `else` 分支（处理非 mode A 的情况）写成了：

```python
# 错误写法：else 分支按 mode B 解包 6 列
else:
    x, y, w, h, angle, _ = coords[i]  # mode B: 6列，mode C: 4列 → 崩溃！
```

但 mode C 的 `coords = preds[:, :4]`，只有 4 列（x, y, w, h），角度在单独的 `angle_raw` 中。

#### 三种模式的 coords 列数对比

| Mode | coords 列 | 解包方式 | angle 来源 |
|---|---|---|---|
| A | 5 (x,y,w,h,obj) | `x,y,w,h,_ = coords[i]` | 无 |
| B | 6 (x,y,w,h,angle,obj) | `x,y,w,h,angle,_ = coords[i]` | `coords[:, 4]` |
| C | **4** (x,y,w,h) | `x,y,w,h = coords[i]` | `preds[:, -1]` 单独取 |

#### 修复方案

```python
if mode == 'A':
    x, y, w, h, _ = coords[i]
    angle = None
elif mode == 'B':
    x, y, w, h, angle, _ = coords[i]
else:  # mode == 'C'
    x, y, w, h = coords[i]  # 仅 4 列！
    angle = float(angle_raw[i]) if angle_raw is not None else None
```

---

### 错误 3：预处理 Letterbox vs 直接 Resize 导致坐标偏移

#### 问题描述

框的形状和角度正确，但**位置偏移到目标实际位置之外**。

#### 根因

原代码使用 `cv2.resize` 直接拉伸到 640×640：

```python
# 错误：直接 resize 破坏宽高比
img_resized = cv2.resize(img_rgb, (640, 640))
```

而 YOLO 训练/推理管线中默认使用 **Letterbox**（保持宽高比 + 灰边填充）：

```python
# ultralytics/data/augment.py → LetterBox.__call__
r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])  # 取较小的缩放比
new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]  # 填充量
# 居中填充
dw, dh = dw / 2, dh / 2
```

#### 以 960×1280 图片为例

| 方法 | x 缩放比 | y 缩放比 | pad_x | pad_y | 后果 |
|---|---|---|---|---|---|
| 直接 resize | 640/960=0.667 | 640/1280=0.5 | 0 | 0 | 图像被拉伸，x/y 方向缩放不同 |
| Letterbox | min(0.667, 0.5)=**0.5** | **0.5** | 80 | 0 | 保持宽高比，右侧填充灰色 |

模型输出的坐标是在 letterbox 空间下的，如果用 `w0/640, h0/640` 做简单比例换算：
- x 方向: `model_x * (960/640)` = `model_x * 1.5`（但正确值是 `(model_x - 80) / 0.5` = `(model_x - 80) * 2`）
- 差距巨大！

#### 修复方案

**预处理**：使用 letterbox

```python
ratio = min(size[0] / w0, size[1] / h0)
new_w, new_h = int(w0 * ratio), int(h0 * ratio)
img_resized = cv2.resize(img_rgb, (new_w, new_h))
pad_x = (size[0] - new_w) / 2.0
pad_y = (size[1] - new_h) / 2.0
canvas = np.full((size[1], size[0], 3), 114, dtype=np.uint8)
canvas[int(pad_y):int(pad_y)+new_h, int(pad_x):int(pad_x)+new_w] = img_resized
```

**坐标反算**：

```python
# 正变换: model_coord = orig_coord * ratio + pad
# 反变换: orig_coord = (model_coord - pad) / ratio
orig_x = (model_x - pad_x) / ratio
orig_y = (model_y - pad_y) / ratio
orig_w = model_w / ratio   # w/h 只需除 ratio，pad 是平移不影响尺寸
orig_h = model_h / ratio
```

---

## 三、YOLO 系列检测头输出格式对比

### 3.1 不同 YOLO 版本的检测头差异

| 版本 | 检测头 | 输出维度 | objectness | 特点 |
|---|---|---|---|---|
| **YOLOv5** | Detect | `[batch, 5+nc, anchors]` | **有** (第5维) | 传统 anchor-based，有 obj 通道 |
| **YOLOv8** | Detect (v8Detect) | `[batch, 4+nc, anchors]` | **无** | DFL 回归 + anchor-free，无 obj 通道 |
| **YOLOv8-OBB** | OBB | `[batch, 4+nc+1, anchors]` | **无** | angle 在最后一维 |
| **YOLO11** | Detect (v10Detect) | `[batch, 4+nc, anchors]` | **无** | 同 v8 架构，改进 C3k2/C2PSA |
| **YOLO11-OBB** | OBB | `[batch, 4+nc+1, anchors]` | **无** | 同 v8-OBB + YOLO11 backbone |

### 3.2 Ultralytics Detect 头内部结构

```
                    ┌── cv2 (bbox回归) ──→ [batch, reg_max*4, H, W]
  特征图 x[i] ──┤
                    └── cv3 (分类) ────→ [batch, nc, H, W]
```

- `reg_max = 16`：Distribution Focal Loss (DFL) 的离散化数
- 推理时 DFL 解码：`box = dfl(box_logits)` → `dist2bbox(box, anchors)` → `(x, y, w, h)`
- 最终输出：`torch.cat((dbox, cls.sigmoid()), 1)` → `[batch, 4+nc, N]`

### 3.3 OBB 头的额外处理

```python
# ultralytics/nn/modules/head.py → OBB.forward()
class OBB(Detect):
    def __init__(self, nc=80, ne=1, ch=()):
        super().__init__(nc, ch)
        self.ne = ne  # 额外参数数（角度）
        # cv4: 额外的角度预测分支
        self.cv4 = nn.ModuleList(...)

    def forward(self, x):
        # 1. 预测角度 logits → sigmoid → 映射到 [-π/4, 3π/4]
        angle = (angle.sigmoid() - 0.25) * math.pi

        # 2. 调用父类 Detect 获取 box + cls
        x = Detect.forward(self, x)

        # 3. 拼接: [x, y, w, h, cls_0..cls_K] + [angle] → [4+K+1, N]
        return torch.cat([x, angle], 1)
```

**关键点**：OBB 头在 Detect 头的输出上**追加了 1 维角度**，所以：
- 标准 Detect 输出: `4 + K` 维
- OBB 输出: `4 + K + 1` 维（angle 在末尾）

### 3.4 RKNN 导出模式的特殊处理

```python
# 当 export format == 'rknn' 时:
if self.export and self.format == 'rknn':
    x = Detect.forward(self, x, "Obb")
    return [x, angle.sigmoid()]  # 分开返回！
```

RKNN 导出时 angle **不做** `[-π/4, 3π/4]` 映射，而是直接输出 `sigmoid()` 值（0~1），
需要后处理自行转换：`angle = (raw - 0.25) * π`。

---

## 四、多尺度检测层（P2/P3/P4/P5）与网格数

### 4.1 标准 YOLO 的三层检测（P3/P4/P5）

```
输入 640×640:
  P3 (stride=8):  80×80  = 6400 个网格
  P4 (stride=16): 40×40  = 1600 个网格
  P5 (stride=32): 20×20  = 400  个网格
  总计: 8400 个网格
```

### 4.2 加入 P2 层后的四层检测（P2/P3/P4/P5）

```
输入 640×640:
  P2 (stride=4):  160×160 = 25600 个网格  ← 新增！
  P3 (stride=8):  80×80  = 6400 个网格
  P4 (stride=16): 40×40  = 1600 个网格
  P5 (stride=32): 20×20  = 400  个网格
  总计: 34000 个网格
```

### 4.3 P2 层的意义与代价

| | P3-P5 (标准) | P2-P5 (含 P2) |
|---|---|---|
| 网格总数 | 8,400 | **34,000** (4×) |
| 最小可检测目标 | ~20px (stride 8) | ~8px (stride 4) |
| 推理计算量 | 基准 | **约 4 倍** |
| 适用场景 | 一般目标 | 小目标检测（人脸、手部关键点等） |
| ONNX 后处理复杂度 | 低 | 高（拼接维度大） |

**瑞芯微部署考虑**：P2 层显著增加计算量，但在婴儿姿态检测等近距离小目标场景下是必要的。

---

## 五、OBB（旋转框）推理的易错点清单

### 5.1 角度单位与范围

| 来源 | 角度范围 | 单位 |
|---|---|---|
| Ultralytics 训练/验证 | `[-π/4, 3π/4]` | 弧度 |
| ONNX 导出（标准） | `[-π/4, 3π/4]` | 弧度 |
| ONNX 导出（RKNN） | `[0, 1]` (sigmoid 后) | 需手动映射 |
| OpenCV `boxPoints` | 角度制 | 度 |
| shapely `rotate` | 角度制 | 度 |

**易错点**：
1. RKNN 导出时 angle 未经 `(sigmoid - 0.25) * π` 映射，需后处理补充
2. 可视化时 `cv2.boxPoints` 需要角度制，`np.degrees(angle)` 即可
3. NMS 中 `shapely.rotate` 也需要角度制，别传弧度

### 5.2 角度的周期性

OBB 的角度有 `π` 周期性（旋转 180° 等价），但 Ultralytics 映射到 `[-π/4, 3π/4]` 范围覆盖了一个完整的 π 周期。

**易错点**：
- 两个角度差接近 π 时（如 -0.1 和 3.0），看似差距大实际是同一个方向
- NMS 时如果只用角度差做过滤（而非旋转 IoU），会漏抑制

### 5.3 旋转 NMS vs 轴对齐 NMS

```python
# ❌ 错误：对 OBB 使用 axis-aligned NMS
def standard_nms(dets):
    # 使用 xyxy IoU，忽略角度
    # 当两个 OBB 角度差异大时，axis-aligned IoU 严重偏差
    ...

# ✓ 正确：使用旋转 IoU (shapely)
def obb_nms(dets):
    # 构建旋转多边形，计算精确 IoU
    ...
```

### 5.4 w/h 的定义歧义

在 OBB 中，`w` 和 `h` 的定义可能因框架不同：
- **Ultralytics**: `w` 是沿角度方向的长度，`h` 是垂直方向的长度
- **OpenCV `minAreaRect`**: `w` 和 `h` 取决于角度，可能互换
- **DOTA 格式**: 四个顶点坐标，不直接给 w/h

**易错点**：如果 `w < h` 但模型预测角度是沿长边的，可视化时框会旋转 90°。

### 5.5 坐标空间转换链路

完整的推理坐标转换链路（本项目）：

```
原图 (w0, h0)
    │
    ▼ letterbox: ratio = min(640/w0, 640/h0), pad_x, pad_y
    │
模型输入 (640, 640) [灰边填充]
    │
    ▼ ONNX 推理
    │
模型输出 [1, 31, 34000] (letterbox 空间)
    │
    ▼ 解码: mode C → (x, y, w, h) + angle
    │
检测结果 (letterbox 空间)
    │
    ▼ 反算: orig = (model - pad) / ratio
    │
检测结果 (原图空间) ← 用于可视化和 JSON 输出
```

**每个环节都可能出错**，特别是：
1. 预处理没用 letterbox → 框位置偏移（本次遇到的错误 3）
2. 反算公式写错 → 框整体偏移或缩放不对
3. 忘记反算 → 框在 640×640 坐标系下，与原图不匹配

---

## 六、YOLO 版本间架构差异速查表

### 6.1 Backbone 对比

| 版本 | Backbone | 特点 |
|---|---|---|
| YOLOv5 | CSPDarknet | CSP 结构，成熟稳定 |
| YOLOv8 | C2f-Darknet | C2f 替代 C3，更细粒度特征 |
| YOLO11 | C3k2 + C2PSA | C3k2 动态卷积核 + 位置感知注意力 |

### 6.2 Neck 对比

| 版本 | Neck | 特点 |
|---|---|---|
| YOLOv5 | PAN-FPN | 双向特征融合 |
| YOLOv8 | PAN-FPN (C2f) | 同 v5 结构但用 C2f 模块 |
| YOLO11 | PAN-FPN (C3k2) | 同结构但用 C3k2 模块，更灵活 |

### 6.3 Head 对比

| 版本 | Head | 输出维度 | objectness |
|---|---|---|---|
| YOLOv5 | Coupled | `5 + K` (x,y,w,h,obj,cls) | **有** |
| YOLOv8 | Decoupled | `4 + K` (DFL box + cls) | **无** |
| YOLO11 | Decoupled | `4 + K` (DFL box + cls) | **无** |

### 6.4 OBB 特有差异

| 特性 | 标准 Detect | OBB |
|---|---|---|
| 输出维度 | `4 + K` | `4 + K + 1` (多 1 维角度) |
| 额外分支 | 无 | `cv4` (角度预测) |
| 角度映射 | — | `(sigmoid - 0.25) × π` → `[-π/4, 3π/4]` |
| NMS | axis-aligned IoU | **旋转 IoU** |
| 后处理复杂度 | 低 | 高（旋转框解码 + 旋转 NMS） |

---

## 七、自定义修改注意事项

### 7.1 增加 P2 层的配置修改

标准 YOLO OBB 模型只检测 P3/P4/P5 三层。增加 P2 需要修改模型配置文件：

```yaml
# 在 head 段添加 P2 上采样和融合
head:
  - ...
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]]  # P3 → P2 上采样
  - [[-1, 2], 1, Concat, [1]]                     # 拼接 backbone P2
  - [-1, 3, C2f, [128]]                           # P2 融合
  - [[P2_layer, P3_layer, P4_layer, P5_layer], 1, OBB, [nc, 1]]  # 四层检测
```

### 7.2 导出 ONNX 时输出合并

标准 Ultralytics 导出 OBB ONNX 时，输出已经将所有检测层拼接为一个 tensor。
如果模型是多输出（如 RKNN 模式），需要自行拼接：

```python
# 多输出拼接
tensors = []
for o in outs:
    a = np.asarray(o)
    if a.ndim == 4:
        a = a.reshape(1, a.shape[1], -1)  # [1, C, H*W]
    tensors.append(a)
out = np.concatenate(tensors, axis=2)  # 沿网格维度拼接
```

### 7.3 分数计算差异

| 模型类型 | 得分计算 |
|---|---|
| 有 objectness (YOLOv5) | `score = sigmoid(obj) × sigmoid(cls)` |
| 无 objectness (YOLOv8/11) | `score = sigmoid(cls)` |
| OBB 无 objectness (本项目) | `score = sigmoid(cls)` |

**易错点**：对无 objectness 模型乘以 sigmoid(obj)，实际上会把第 5 维（其实是类别 logit 的第一维）当成 objectness，导致得分异常偏低。

---

## 八、调试 Checklist

在遇到 ONNX 推理结果异常时，按以下顺序排查：

- [ ] **输出 shape 是否正确？** `[1, attrs, N]`，确认 attrs 和 N 的值
- [ ] **Mode 是否正确识别？** 打印前几行的 raw 数据，对照布局格式
- [ ] **坐标列数是否匹配？** mode A/B/C 的 coords 列数分别是 5/6/4
- [ ] **分数计算是否正确？** 有/无 objectness 的模型得分公式不同
- [ ] **预处理是否用 letterbox？** 与训练时一致
- [ ] **坐标反算是否正确？** `(model_coord - pad) / ratio`
- [ ] **角度单位是否正确？** 弧度 vs 角度制，RKNN 导出的需要额外映射
- [ ] **NMS 类型是否匹配？** OBB 必须用旋转 NMS

---

## 九、总结

本次调试的核心经验：

1. **输出格式必须与训练一致**：YOLOv8/v11 的 Detect/OBB 头没有 objectness，不能套 YOLOv5 的解析逻辑
2. **Mode 歧义要用先验消解**：`4+K+1 = 5+K` 是数学等价但语义不同，必须知道你的模型是哪种
3. **预处理必须与训练管线一致**：YOLO 用 Letterbox，推理也必须用 Letterbox
4. **OBB 的每个环节都有角度相关的坑**：单位、范围、周期性、NMS 方式都要注意
