# ImageClsToolkit —— 通用图像分类工具箱

一站式图像分类解决方案：训练、导出、推理、标注，开箱即用。

---

## 目录

- [环境安装](#环境安装)
- [项目结构](#项目结构)
- [数据准备](#数据准备)
- [配置文件说明](#配置文件说明)
- [模型训练](#模型训练)
- [TensorBoard 对照实验](#tensorboard-对照实验)
- [模型导出 (ONNX)](#模型导出-onnx)
- [ONNX 推理](#onnx-推理)
- [标注工具](#标注工具)
- [典型实验示例](#典型实验示例)
- [FAQ](#faq)

---

## 环境安装

```bash
# 建议 Python 3.9+，CUDA 11.8+
pip install -r requirements.txt
```

依赖概览：

| 包 | 用途 |
|---|------|
| torch, torchvision | 深度学习框架 |
| timm | 预训练模型库 (MobileNetV2, ResNet, EfficientNet, ViT 等) |
| albumentations | 图像增强 |
| onnx, onnxruntime-gpu, onnx-slim | ONNX 导出与推理 |
| tensorboard | 训练可视化 |
| PyQt6 | 标注工具 GUI |
| opencv-python | 图像读写 |
| pyyaml | 配置文件解析 |

---

## 项目结构

```
ImageClsToolkit/
├── configs/
│   └── default.yaml           # 默认配置 (所有参数集中管理)
├── core/
│   ├── dataset.py              # 数据集 + Albumentations 增强管道
│   ├── model.py                # timm backbone + Linear / ArcFace 分类头
│   ├── losses.py               # CrossEntropy / FocalLoss (ArcFace 内置于模型头)
│   ├── ema.py                  # 指数滑动平均 (EMA)
│   └── utils.py                # 种子固定、配置加载、输出目录自动创建
├── train.py                    # 训练入口
├── export.py                   # ONNX 导出
├── infer.py                    # ONNX 推理 (单张 / 批量)
├── label_tool.py               # PyQt6 标注工具
├── requirements.txt
└── README.md
```

训练产出目录 (自动创建，递增编号)：

```
runs/
├── exp/                        # 第 1 次实验
│   ├── config.yaml             # 本次实验的配置快照
│   ├── checkpoints/
│   │   ├── best.pth            # 最佳验证精度模型
│   │   └── last.pth            # 最后一个 epoch 模型
│   ├── tensorboard/            # TensorBoard 日志
│   └── exports/                # 导出的 ONNX 模型
│       ├── mobilenetv2_100.onnx
│       ├── mobilenetv2_100_slim.onnx
│       └── class_map.yaml      # 类别索引映射
├── exp_2/                      # 第 2 次实验 (自动递增)
├── exp_3/
└── ...
```

---

## 数据准备

按**子目录名 = 类别名**的方式组织数据，系统会自动扫描发现类别：

```
data/
├── train/
│   ├── cat/
│   │   ├── 001.jpg
│   │   ├── 002.jpg
│   │   └── ...
│   ├── dog/
│   │   ├── 001.jpg
│   │   └── ...
│   └── bird/
│       └── ...
└── val/
    ├── cat/
    ├── dog/
    └── bird/
```

> **注意**：train 和 val 的子目录名必须一致。支持格式：`.jpg` `.jpeg` `.png` `.bmp` `.webp`

---

## 配置文件说明

所有参数集中在一个 YAML 文件中，下面逐块说明 (`configs/default.yaml`)：

### 数据配置

```yaml
data:
  train_dir: "data/train"       # 训练集路径
  val_dir: "data/val"           # 验证集路径
  img_size: 224                 # 输入尺寸 (正方形)
  use_letterbox: false          # true=保持宽高比缩放+灰边填充, false=直接拉伸
  flip_pairs: []                # 水平翻转时交换标签的类别对, 如 [["left","right"]]
```

### 增强配置

```yaml
augmentation:
  enable: true                  # 总开关，false 则只做 resize+normalize
  # 以下每项都可独立开关
  random_affine: true           # 随机仿射 (缩放+旋转)
  perspective: true             # 透视变换
  horizontal_flip: true         # 水平翻转
  motion_blur: true             # 运动模糊
  gaussian_blur: true           # 高斯模糊
  jpeg_compression: true        # JPEG 压缩伪影
  clahe: true                   # 自适应直方图均衡
  color_jitter: true            # 亮度/对比度抖动
  random_gray: true             # 随机灰度化
  coarse_dropout: true          # 随机遮挡
  # ... 每项均有详细子参数，见 default.yaml
```

### 模型配置

```yaml
model:
  name: "mobilenetv2_100"       # timm 模型名
  pretrained: true              # 使用 ImageNet 预训练权重
  drop_rate: 0.2                # Dropout
```

常用模型名速查：

| 模型 | timm 名称 | 参数量 | 适用场景 |
|------|-----------|--------|----------|
| MobileNetV2 | `mobilenetv2_100` | 3.4M | 移动端/嵌入式 |
| ResNet-18 | `resnet18` | 11.7M | 轻量通用 |
| ResNet-50 | `resnet50` | 25.6M | 中等复杂度 |
| EfficientNet-B0 | `efficientnet_b0` | 5.3M | 高效 |
| EfficientNet-B3 | `efficientnet_b3` | 12.2M | 精度优先 |
| ConvNeXt-Tiny | `convnext_tiny` | 28.6M | 现代 CNN |
| ViT-Small | `vit_small_patch16_224` | 22.1M | Transformer |

> 完整列表：`python -c "import timm; print(timm.list_models('*'))"`

### 损失函数配置

```yaml
loss:
  name: "cross_entropy"         # 三选一: cross_entropy | arcface | focal
  label_smoothing: 0.1          # 标签平滑 (三种都生效)

  # ArcFace 参数 (仅 name=arcface 时生效)
  arcface_s: 30.0               # 缩放因子
  arcface_m: 0.5                # 角度 margin

  # Focal Loss 参数 (仅 name=focal 时生效)
  focal_gamma: 2.0              # 聚焦系数 (越大越关注困难样本)
  focal_alpha: null             # 类别权重, null=均匀, 如 [0.25, 0.75] 用于二分类
```

**什么时候用哪个？**

| 损失函数 | 适用场景 |
|----------|---------|
| `cross_entropy` | 通用分类，大多数情况首选 |
| `arcface` | 类内紧凑/类间分离要求高，如人脸、姿态方向 |
| `focal` | 类别极度不均衡，如缺陷检测 (正样本极少) |

### 训练配置

```yaml
training:
  epochs: 100
  batch_size: 64
  num_workers: 4

  optimizer: "adamw"            # adamw | sgd
  lr: 1.0e-3
  weight_decay: 5.0e-4
  momentum: 0.9                 # SGD 专用
  nesterov: true                # SGD 专用

  scheduler: "onecycle"         # onecycle | cosine | step
  warmup_pct: 0.1               # OneCycleLR warm-up 比例

  use_amp: true                 # 混合精度训练 (显著加速)
  use_ema: true                 # EMA (通常能提升 0.5-1% 精度)
  ema_decay: 0.999
  clip_grad: 5.0                # 梯度裁剪
  use_compile: false            # torch.compile (PyTorch 2.0+, 实验性)

  balanced_sampling: true       # 类别均衡采样
  early_stop: 20                # 早停耐心值 (0=禁用)
```

### 输出配置

```yaml
output:
  project_name: "exp"           # 实验名
  base_dir: "runs"              # 输出根目录
  # 实际路径: runs/exp, runs/exp_2, runs/exp_3, ...
```

---

## 模型训练

### 基本用法

```bash
python train.py --config configs/default.yaml
```

### 训练过程输出

```
[INFO] 设备: cuda
[INFO] 发现 3 个类别: {'bird': 0, 'cat': 1, 'dog': 2}
[INFO] 训练集: 3000 张, 验证集: 600 张
  bird: 800 张
  cat: 1200 张
  dog: 1000 张
[INFO] 模型: mobilenetv2_100, 分类头: linear
[INFO] 已启用 EMA
[INFO] 输出目录: runs/exp
[INFO] TensorBoard日志: runs/exp/tensorboard

Epoch 1/100
  Train: 100%|████████| 47/47 loss=1.0234, acc=0.4521
  loss=1.0234, train_acc=0.4521, val_acc=0.6250, val_ema=0.6100, lr=0.000100, time=12.3s
  ★ 最佳模型已保存: runs/exp/checkpoints/best.pth (acc=0.6250)

Epoch 2/100
  ...
```

### 训练保存的文件

| 文件 | 说明 |
|------|------|
| `checkpoints/best.pth` | 验证精度最高的模型 |
| `checkpoints/last.pth` | 最后一个 epoch 的模型 |
| `tensorboard/` | TensorBoard 事件文件 |
| `config.yaml` | 本次实验的完整配置快照 (可复现) |

---

## TensorBoard 对照实验

这是做实验对比的推荐工作流：

### 1. 创建多组实验配置

```bash
# 实验1: MobileNetV2 + CrossEntropy
cp configs/default.yaml configs/exp_mobilenet_ce.yaml
# 修改: model.name=mobilenetv2_100, loss.name=cross_entropy, output.project_name=mobilenet_ce

# 实验2: MobileNetV2 + ArcFace
cp configs/default.yaml configs/exp_mobilenet_arcface.yaml
# 修改: loss.name=arcface, output.project_name=mobilenet_arcface

# 实验3: ResNet50 + FocalLoss
cp configs/default.yaml configs/exp_resnet50_focal.yaml
# 修改: model.name=resnet50, loss.name=focal, output.project_name=resnet50_focal
```

### 2. 分别训练

```bash
python train.py --config configs/exp_mobilenet_ce.yaml
python train.py --config configs/exp_mobilenet_arcface.yaml
python train.py --config configs/exp_resnet50_focal.yaml
```

### 3. TensorBoard 对比

```bash
tensorboard --logdir runs/
# 浏览器打开 http://localhost:6006
```

TensorBoard 中可以看到：

- **Loss/train** — 训练损失曲线
- **Accuracy/train** — 训练精度
- **Accuracy/val** — 验证精度
- **Accuracy/val_ema** — EMA 模型验证精度
- **LR** — 学习率变化

多个实验会以不同颜色显示在同一张图上，方便对比。

---

## 模型导出 (ONNX)

```bash
# 基本用法 (自动输出到 runs/exp/exports/)
python export.py --checkpoint runs/exp/checkpoints/best.pth

# 指定输出目录
python export.py --checkpoint runs/exp/checkpoints/best.pth --output ./my_models/

# 跳过 onnx-slim 优化
python export.py --checkpoint runs/exp/checkpoints/best.pth --no-slim
```

导出说明：
- 如果训练时使用了 ArcFace，导出时会**自动转为 Linear 头**，仅保留 backbone 特征
- 模型末尾自动包装 **Softmax**，输出为概率分布
- 使用 **onnx-slim** 优化后模型更小、推理更快
- 自动保存 `class_map.yaml`，推理时自动加载类别映射

---

## ONNX 推理

### 单张图片

```bash
python infer.py --model runs/exp/exports/mobilenetv2_100_slim.onnx --image test.jpg
```

输出：
```
[INFO] ONNX推理引擎: CUDAExecutionProvider
[INFO] 输入尺寸: 224x224
[INFO] 类别: {'bird': 0, 'cat': 1, 'dog': 2}

结果: cat (置信度: 0.9523, 耗时: 3.2ms)
各类概率:
        bird: 0.0234 █
         cat: 0.9523 ████████████████████████████
         dog: 0.0243 █
```

### 批量推理

```bash
python infer.py --model runs/exp/exports/mobilenetv2_100_slim.onnx --image_dir test_images/
```

### Python API 调用

```python
from infer import OnnxClassifier

clf = OnnxClassifier("runs/exp/exports/mobilenetv2_100_slim.onnx")
idx, name, conf, probs = clf.predict("test.jpg")
print(f"预测: {name}, 置信度: {conf:.4f}")
```

---

## 标注工具

```bash
python label_tool.py
```

### 操作流程

1. **加载图片目录** — 点击「📁 加载图片目录」选择待标注的图片文件夹
2. **加载模型** — 点击「🤖 加载ONNX模型」加载导出的 ONNX 模型 (自动读取 `class_map.yaml`)
3. **设置输出** — 点击「📂 设置输出目录」选择标注结果保存位置
4. **AI 预测** — 点击「⚡ AI预测排序」，后台推理所有图片并按类别+置信度排序
5. **逐张标注** — 使用键盘快捷键快速标注

### 键盘快捷键

| 按键 | 功能 |
|------|------|
| `Space` | 接受 AI 预测结果，自动移动到下一张 |
| `1` ~ `9` | 手动指定为第 N 个类别 |
| `A` | 上一张 |
| `D` | 下一张 (跳过) |
| `Del` | 删除到 `_deleted/` 目录 |

### 输出结果

```
output_dir/
├── cat/
│   ├── img_001.jpg
│   └── img_005.jpg
├── dog/
│   └── img_002.jpg
├── bird/
│   └── img_003.jpg
└── _deleted/
    └── img_004.jpg
```

---

## 典型实验示例

### 示例1：快速入门 (3类水果分类)

```yaml
# configs/fruit.yaml
data:
  train_dir: "data/fruit/train"
  val_dir: "data/fruit/val"
  img_size: 224

model:
  name: "mobilenetv2_100"

loss:
  name: "cross_entropy"
  label_smoothing: 0.1

training:
  epochs: 30
  batch_size: 32
  optimizer: "adamw"
  lr: 1.0e-3
  balanced_sampling: true
  early_stop: 10

output:
  project_name: "fruit"
```

```bash
python train.py --config configs/fruit.yaml
```

### 示例2：方向分类 (带翻转标签交换)

```yaml
# configs/orientation.yaml
data:
  train_dir: "data/orientation/train"
  val_dir: "data/orientation/val"
  img_size: 96
  flip_pairs: [["left", "right"]]

augmentation:
  enable: true
  horizontal_flip: true

model:
  name: "mobilenetv2_100"

loss:
  name: "arcface"
  arcface_s: 30.0
  arcface_m: 0.5

training:
  epochs: 50
  batch_size: 64
  balanced_sampling: true

output:
  project_name: "orientation"
```

### 示例3：缺陷检测 (极度不均衡 + Focal Loss)

```yaml
# configs/defect.yaml
data:
  train_dir: "data/defect/train"
  val_dir: "data/defect/val"
  img_size: 224

model:
  name: "efficientnet_b0"

loss:
  name: "focal"
  focal_gamma: 2.0
  focal_alpha: [0.25, 0.75]    # [正常, 缺陷] 权重

training:
  epochs: 80
  batch_size: 32
  optimizer: "adamw"
  lr: 5.0e-4
  balanced_sampling: true

output:
  project_name: "defect"
```

### 示例4：大模型精调

```yaml
# configs/resnet50_finetune.yaml
model:
  name: "resnet50"
  drop_rate: 0.3

training:
  optimizer: "sgd"
  lr: 0.01
  scheduler: "cosine"
  use_amp: true
  use_ema: true
```

---

## FAQ

**Q: 怎么换模型？**
修改 `model.name` 即可，所有 [timm 支持的模型](https://huggingface.co/timm) 都能直接用。

**Q: 类别是怎么确定的？**
自动扫描 `train_dir` 下的子目录名，按字母排序分配索引。train 和 val 目录结构需保持一致。

**Q: ArcFace 导出后怎么推理？**
导出时自动转为 Linear 头 + Softmax，推理代码无需任何修改。

**Q: 怎么恢复训练？**
当前版本不支持断点续训。如需此功能，可手动加载 `last.pth` 中的权重。

**Q: balanced_sampling 和 focal_alpha 冲突吗？**
不冲突，可以同时使用。前者是采样层面的均衡，后者是损失层面的加权。

**Q: 同一份数据跑多次实验，目录会冲突吗？**
不会。输出目录自动递增：`runs/exp` → `runs/exp_2` → `runs/exp_3`。每次实验的完整配置都会保存到对应目录的 `config.yaml` 中。

**Q: 没有 GPU 能用吗？**
能。设置 `device: "cpu"` 或保持 `device: "auto"`（自动检测）。推理同理，onnxruntime 会自动降级到 CPU。
