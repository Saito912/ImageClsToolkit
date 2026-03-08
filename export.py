"""
模型导出: PyTorch -> ONNX (+ onnx-slim优化)
用法: python export.py --checkpoint runs/exp/checkpoints/best.pth --output runs/exp/exports/
"""
import argparse
import os

import torch
import torch.nn as nn
import onnx

from core.model import Classifier


def export_onnx(checkpoint_path, output_dir, opset=11, simplify=True):
    """导出ONNX模型"""
    print(f"[INFO] 加载checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

    cfg = ckpt['config']
    class_map = ckpt['class_map']
    num_classes = len(class_map)
    model_name = cfg['model']['name']
    img_size = cfg['data']['img_size']

    # 用ema权重(如有), 否则用原始权重
    use_ema = 'ema_state' in ckpt
    print(f"[INFO] 模型: {model_name}, 类别数: {num_classes}, 使用EMA: {use_ema}")

    # 创建模型 (推理用linear头, 不用arcface)
    model = Classifier(
        model_name=model_name, num_classes=num_classes,
        pretrained=False, head_type='linear', drop_rate=0.0
    )

    # 加载权重 (兼容arcface训练的模型)
    state_dict = ckpt['ema_state'] if use_ema else ckpt['model_state']
    # 过滤掉arcface head的权重, 只保留backbone权重
    model_dict = model.state_dict()
    filtered = {k: v for k, v in state_dict.items() if k in model_dict and v.shape == model_dict[k].shape}
    model_dict.update(filtered)
    model.load_state_dict(model_dict)

    # 包装 softmax
    export_model = nn.Sequential(model, nn.Softmax(dim=1))
    export_model.eval()

    # 导出
    os.makedirs(output_dir, exist_ok=True)
    onnx_path = os.path.join(output_dir, f'{model_name}.onnx')
    dummy = torch.randn(1, 3, img_size, img_size)

    torch.onnx.export(
        export_model, dummy, onnx_path,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}},
        opset_version=opset,
    )
    print(f"[INFO] ONNX已导出: {onnx_path}")

    # onnx-slim 优化
    if simplify:
        try:
            import onnxslim
            slim_path = os.path.join(output_dir, f'{model_name}_slim.onnx')
            slim_model = onnxslim.slim(onnx_path)
            onnx.save(slim_model, slim_path)
            print(f"[INFO] 优化后ONNX: {slim_path}")

            # 文件大小对比
            raw_size = os.path.getsize(onnx_path) / 1024 / 1024
            slim_size = os.path.getsize(slim_path) / 1024 / 1024
            print(f"[INFO] 原始: {raw_size:.2f}MB -> 优化后: {slim_size:.2f}MB")
        except ImportError:
            print("[WARN] onnx-slim未安装, 跳过模型优化. pip install onnx-slim")

    # 保存类别映射
    import yaml
    meta_path = os.path.join(output_dir, 'class_map.yaml')
    with open(meta_path, 'w', encoding='utf-8') as f:
        yaml.dump({
            'class_map': class_map,
            'img_size': img_size,
            'model_name': model_name,
        }, f, allow_unicode=True)
    print(f"[INFO] 类别映射: {meta_path}")

    return onnx_path


def main():
    parser = argparse.ArgumentParser(description='导出ONNX模型')
    parser.add_argument('--checkpoint', type=str, required=True, help='checkpoint路径')
    parser.add_argument('--output', type=str, default=None, help='输出目录 (默认与checkpoint同级的exports/)')
    parser.add_argument('--opset', type=int, default=11, help='ONNX opset版本')
    parser.add_argument('--no-slim', action='store_true', help='跳过onnx-slim优化')
    args = parser.parse_args()

    output_dir = args.output
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(os.path.dirname(args.checkpoint)), 'exports')

    export_onnx(args.checkpoint, output_dir, opset=args.opset, simplify=not args.no_slim)


if __name__ == '__main__':
    main()
