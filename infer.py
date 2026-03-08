"""
ONNX推理脚本
用法:
  单张图片: python infer.py --model runs/exp/exports/model_slim.onnx --image test.jpg
  整个目录: python infer.py --model runs/exp/exports/model_slim.onnx --image_dir test_images/
"""
import argparse
import os
import time

import cv2
import numpy as np
import yaml

try:
    import onnxruntime as ort
except ImportError:
    raise ImportError("请安装onnxruntime: pip install onnxruntime-gpu")

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def letterbox(img, target_size, fill=128):
    """保持宽高比缩放"""
    h, w = img.shape[:2]
    scale = min(target_size / w, target_size / h)
    nw, nh = int(w * scale), int(h * scale)
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((target_size, target_size, 3), fill, dtype=np.uint8)
    top = (target_size - nh) // 2
    left = (target_size - nw) // 2
    canvas[top:top + nh, left:left + nw] = img
    return canvas


def preprocess(img_path, img_size, use_letterbox=False):
    """图像预处理: 读取 -> resize -> normalize -> CHW"""
    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"无法读取图片: {img_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    if use_letterbox:
        img = letterbox(img, img_size)
    else:
        img = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_LINEAR)

    img = img.astype(np.float32) / 255.0
    img = (img - IMAGENET_MEAN) / IMAGENET_STD
    img = np.transpose(img, (2, 0, 1))  # HWC -> CHW
    img = np.expand_dims(img, 0)  # add batch dim
    return img


class OnnxClassifier:
    """ONNX推理封装"""

    def __init__(self, model_path, meta_path=None):
        # 选择provider
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        self.session = ort.InferenceSession(model_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name

        # 从输入shape获取img_size
        input_shape = self.session.get_inputs()[0].shape
        self.img_size = input_shape[2] if isinstance(input_shape[2], int) else 224

        # 加载类别映射
        self.class_map = {}
        self.idx_to_class = {}
        self.use_letterbox = False

        if meta_path and os.path.exists(meta_path):
            with open(meta_path, 'r', encoding='utf-8') as f:
                meta = yaml.safe_load(f)
            self.class_map = meta.get('class_map', {})
            self.idx_to_class = {v: k for k, v in self.class_map.items()}
            self.img_size = meta.get('img_size', self.img_size)
        else:
            # 尝试自动查找meta文件
            meta_auto = os.path.join(os.path.dirname(model_path), 'class_map.yaml')
            if os.path.exists(meta_auto):
                with open(meta_auto, 'r', encoding='utf-8') as f:
                    meta = yaml.safe_load(f)
                self.class_map = meta.get('class_map', {})
                self.idx_to_class = {v: k for k, v in self.class_map.items()}
                self.img_size = meta.get('img_size', self.img_size)

        active_provider = self.session.get_providers()[0]
        print(f"[INFO] ONNX推理引擎: {active_provider}")
        print(f"[INFO] 输入尺寸: {self.img_size}x{self.img_size}")
        if self.class_map:
            print(f"[INFO] 类别: {self.class_map}")

    def predict(self, img_path):
        """预测单张图片, 返回 (class_idx, class_name, confidence, all_probs)"""
        inp = preprocess(img_path, self.img_size, self.use_letterbox)
        probs = self.session.run(None, {self.input_name: inp})[0][0]

        class_idx = int(np.argmax(probs))
        confidence = float(probs[class_idx])
        class_name = self.idx_to_class.get(class_idx, str(class_idx))

        return class_idx, class_name, confidence, probs

    def predict_batch(self, img_paths):
        """批量预测"""
        results = []
        for p in img_paths:
            try:
                results.append(self.predict(p))
            except Exception as e:
                print(f"[WARN] 跳过 {p}: {e}")
                results.append((-1, 'error', 0.0, []))
        return results


def main():
    parser = argparse.ArgumentParser(description='ONNX推理')
    parser.add_argument('--model', type=str, required=True, help='ONNX模型路径')
    parser.add_argument('--meta', type=str, default=None, help='class_map.yaml路径')
    parser.add_argument('--image', type=str, default=None, help='单张图片路径')
    parser.add_argument('--image_dir', type=str, default=None, help='图片目录')
    args = parser.parse_args()

    if not args.image and not args.image_dir:
        parser.error("需要 --image 或 --image_dir")

    classifier = OnnxClassifier(args.model, args.meta)

    if args.image:
        t0 = time.time()
        idx, name, conf, probs = classifier.predict(args.image)
        elapsed = (time.time() - t0) * 1000
        print(f"\n结果: {name} (置信度: {conf:.4f}, 耗时: {elapsed:.1f}ms)")
        if classifier.idx_to_class:
            print("各类概率:")
            for i, p in enumerate(probs):
                cls = classifier.idx_to_class.get(i, str(i))
                bar = '█' * int(p * 30)
                print(f"  {cls:>12s}: {p:.4f} {bar}")

    elif args.image_dir:
        exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
        images = [
            os.path.join(args.image_dir, f)
            for f in sorted(os.listdir(args.image_dir))
            if os.path.splitext(f)[1].lower() in exts
        ]
        print(f"\n共 {len(images)} 张图片")

        t0 = time.time()
        for img_path in images:
            idx, name, conf, probs = classifier.predict(img_path)
            fname = os.path.basename(img_path)
            print(f"  {fname:>30s} -> {name} ({conf:.4f})")

        elapsed = time.time() - t0
        print(f"\n总耗时: {elapsed:.2f}s, 平均: {elapsed / len(images) * 1000:.1f}ms/张")


if __name__ == '__main__':
    main()
