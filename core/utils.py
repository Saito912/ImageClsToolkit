"""
工具函数: 种子设定, 输出目录管理, 配置加载
"""
import os
import random
import yaml
import torch
import numpy as np


def seed_everything(seed=42):
    """固定所有随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(config_path):
    """加载YAML配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    return cfg


def get_output_dir(cfg):
    """
    自动创建输出目录: runs/exp, runs/exp_2, runs/exp_3, ...
    返回目录路径，内部自动创建 checkpoints/, tensorboard/ 子目录
    """
    base_dir = cfg['output']['base_dir']
    project_name = cfg['output']['project_name']

    # 寻找可用的目录名
    out_dir = os.path.join(base_dir, project_name)
    if os.path.exists(out_dir):
        idx = 2
        while os.path.exists(f"{out_dir}_{idx}"):
            idx += 1
        out_dir = f"{out_dir}_{idx}"

    # 创建子目录
    os.makedirs(os.path.join(out_dir, 'checkpoints'), exist_ok=True)
    os.makedirs(os.path.join(out_dir, 'tensorboard'), exist_ok=True)
    os.makedirs(os.path.join(out_dir, 'exports'), exist_ok=True)

    # 保存一份配置到输出目录
    config_save_path = os.path.join(out_dir, 'config.yaml')
    with open(config_save_path, 'w', encoding='utf-8') as f:
        yaml.dump(cfg, f, allow_unicode=True, default_flow_style=False)

    return out_dir


def get_device(cfg):
    """获取训练设备"""
    device_str = cfg.get('device', 'auto')
    if device_str == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(device_str)
