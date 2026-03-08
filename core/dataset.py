"""
通用图像分类数据集 + Albumentations 增强
"""
import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def letterbox(img, target_size, fill=(128, 128, 128)):
    """保持宽高比的缩放，填充灰边"""
    h, w = img.shape[:2]
    scale = min(target_size / w, target_size / h)
    nw, nh = int(w * scale), int(h * scale)
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((target_size, target_size, 3), fill, dtype=np.uint8)
    top = (target_size - nh) // 2
    left = (target_size - nw) // 2
    canvas[top:top + nh, left:left + nw] = img
    return canvas


def build_train_transform(cfg):
    """根据配置构建训练增强管道"""
    aug_cfg = cfg['augmentation']
    img_size = cfg['data']['img_size']
    transforms = []

    if not aug_cfg.get('enable', True):
        transforms.append(A.Resize(img_size, img_size))
        transforms.append(A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
        transforms.append(ToTensorV2())
        return A.Compose(transforms)

    # 几何变换
    if aug_cfg.get('random_affine', False):
        s = aug_cfg.get('affine_scale', [0.9, 1.1])
        r = aug_cfg.get('affine_rotate', 15)
        transforms.append(A.Affine(scale=tuple(s), rotate=(-r, r), p=0.5))

    if aug_cfg.get('perspective', False):
        scale = aug_cfg.get('perspective_scale', 0.05)
        transforms.append(A.Perspective(scale=(0.01, scale), p=0.3))

    if aug_cfg.get('padding_crop', False):
        pad = aug_cfg.get('padding_px', 4)
        transforms.append(A.PadIfNeeded(
            min_height=img_size + pad * 2,
            min_width=img_size + pad * 2,
            border_mode=cv2.BORDER_REFLECT_101
        ))
        transforms.append(A.RandomCrop(img_size, img_size))

    # 模糊 & 噪声
    blur_list = []
    if aug_cfg.get('motion_blur', False):
        limit = aug_cfg.get('motion_blur_limit', 5)
        blur_list.append(A.MotionBlur(blur_limit=limit, p=1.0))
    if aug_cfg.get('gaussian_blur', False):
        limit = aug_cfg.get('gaussian_blur_limit', 5)
        blur_list.append(A.GaussianBlur(blur_limit=(3, limit), p=1.0))
    if blur_list:
        transforms.append(A.OneOf(blur_list, p=0.3))

    if aug_cfg.get('jpeg_compression', False):
        q = aug_cfg.get('jpeg_quality', [30, 70])
        transforms.append(A.ImageCompression(quality_lower=q[0], quality_upper=q[1], p=0.3))

    if aug_cfg.get('gauss_noise', False):
        var = aug_cfg.get('gauss_noise_var', [10, 50])
        transforms.append(A.GaussNoise(var_limit=tuple(var), p=0.2))

    # 颜色 & 亮度
    if aug_cfg.get('clahe', False):
        transforms.append(A.CLAHE(clip_limit=2.0, p=0.3))

    if aug_cfg.get('sharpen', False):
        transforms.append(A.Sharpen(alpha=(0.2, 0.5), lightness=(0.5, 1.0), p=0.3))

    if aug_cfg.get('color_jitter', False):
        b = aug_cfg.get('brightness_limit', 0.2)
        c = aug_cfg.get('contrast_limit', 0.2)
        transforms.append(A.RandomBrightnessContrast(
            brightness_limit=b, contrast_limit=c, p=0.5
        ))

    if aug_cfg.get('hue_sat', False):
        transforms.append(A.HueSaturationValue(
            hue_shift_limit=aug_cfg.get('hue_shift', 10),
            sat_shift_limit=aug_cfg.get('sat_shift', 15),
            val_shift_limit=aug_cfg.get('val_shift', 10),
            p=0.3
        ))

    if aug_cfg.get('random_gray', False):
        transforms.append(A.ToGray(p=aug_cfg.get('gray_prob', 0.1)))

    # 遮挡
    if aug_cfg.get('coarse_dropout', False):
        holes = aug_cfg.get('dropout_holes', 2)
        hh = aug_cfg.get('dropout_height', [4, 16])
        ww = aug_cfg.get('dropout_width', [4, 16])
        transforms.append(A.CoarseDropout(
            max_holes=holes,
            min_height=hh[0], max_height=hh[1],
            min_width=ww[0], max_width=ww[1],
            fill_value=0, p=0.3
        ))

    # 最终resize + normalize
    transforms.append(A.Resize(img_size, img_size))
    transforms.append(A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
    transforms.append(ToTensorV2())

    return A.Compose(transforms)


def build_val_transform(cfg):
    """验证集变换：只做resize + normalize"""
    img_size = cfg['data']['img_size']
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


class ClassificationDataset(Dataset):
    """
    通用图像分类数据集。
    目录结构: root/class_name/xxx.jpg
    自动扫描子目录名作为类别。
    """

    def __init__(self, root_dir, class_map, transform=None,
                 use_letterbox=False, img_size=224,
                 flip_pairs=None, enable_flip=False, flip_prob=0.5):
        """
        Args:
            root_dir: 数据根目录
            class_map: dict, 类别名 -> 类别索引, e.g. {"cat": 0, "dog": 1}
            transform: albumentations Compose
            use_letterbox: 是否用letterbox预处理
            img_size: 目标尺寸
            flip_pairs: 翻转时交换的类别对列表, e.g. [("left","right")]
            enable_flip: 是否启用水平翻转(带label交换)
            flip_prob: 翻转概率
        """
        self.root_dir = root_dir
        self.class_map = class_map
        self.transform = transform
        self.use_letterbox = use_letterbox
        self.img_size = img_size
        self.flip_pairs = flip_pairs or []
        self.enable_flip = enable_flip
        self.flip_prob = flip_prob

        # 构建翻转映射表
        self.flip_label_map = {}
        for a, b in self.flip_pairs:
            if a in class_map and b in class_map:
                self.flip_label_map[class_map[a]] = class_map[b]
                self.flip_label_map[class_map[b]] = class_map[a]

        # 扫描图片
        self.samples = []  # [(path, label_idx), ...]
        self.class_counts = {v: 0 for v in class_map.values()}
        exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}

        for class_name, class_idx in class_map.items():
            class_dir = os.path.join(root_dir, class_name)
            if not os.path.isdir(class_dir):
                continue
            for fname in os.listdir(class_dir):
                if os.path.splitext(fname)[1].lower() in exts:
                    self.samples.append((os.path.join(class_dir, fname), class_idx))
                    self.class_counts[class_idx] += 1

        self.labels = [s[1] for s in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            img = cv2.imread(path, cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f"Failed to read: {path}")
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        except Exception:
            # 返回一张黑图 + label
            img = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)

        if self.use_letterbox:
            img = letterbox(img, self.img_size)

        # 水平翻转 + label交换
        flipped = False
        if self.enable_flip and np.random.random() < self.flip_prob:
            img = cv2.flip(img, 1)
            flipped = True
            if label in self.flip_label_map:
                label = self.flip_label_map[label]

        if self.transform:
            transformed = self.transform(image=img)
            img = transformed['image']

        return img, label

    def get_sampler_weights(self):
        """返回用于WeightedRandomSampler的每个样本权重"""
        total = len(self.samples)
        class_weights = {}
        for cls_idx, count in self.class_counts.items():
            class_weights[cls_idx] = total / max(count, 1)
        weights = [class_weights[label] for label in self.labels]
        return weights


def auto_discover_classes(data_dir):
    """自动扫描目录发现类别，返回 class_map: {name: idx}"""
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"数据目录不存在: {data_dir}")
    classes = sorted([
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d)) and not d.startswith('_')
    ])
    if not classes:
        raise ValueError(f"数据目录下没有发现子目录(类别): {data_dir}")
    return {name: idx for idx, name in enumerate(classes)}
