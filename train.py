"""
通用图像分类训练脚本
用法: python train.py --config configs/default.yaml
"""
import argparse
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from core.dataset import (
    ClassificationDataset, auto_discover_classes,
    build_train_transform, build_val_transform
)
from core.model import Classifier
from core.losses import build_loss
from core.ema import ModelEMA
from core.utils import seed_everything, load_config, get_output_dir, get_device


def build_optimizer(cfg, model):
    """创建优化器"""
    tcfg = cfg['training']
    opt_name = tcfg['optimizer'].lower()
    if opt_name == 'sgd':
        return torch.optim.SGD(
            model.parameters(), lr=tcfg['lr'],
            momentum=tcfg.get('momentum', 0.9),
            weight_decay=tcfg.get('weight_decay', 5e-4),
            nesterov=tcfg.get('nesterov', True)
        )
    elif opt_name == 'adamw':
        return torch.optim.AdamW(
            model.parameters(), lr=tcfg['lr'],
            weight_decay=tcfg.get('weight_decay', 5e-4)
        )
    else:
        raise ValueError(f"不支持的优化器: {opt_name}")


def build_scheduler(cfg, optimizer, steps_per_epoch):
    """创建学习率调度器"""
    tcfg = cfg['training']
    name = tcfg.get('scheduler', 'onecycle')
    epochs = tcfg['epochs']

    if name == 'onecycle':
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=tcfg['lr'],
            steps_per_epoch=steps_per_epoch, epochs=epochs,
            pct_start=tcfg.get('warmup_pct', 0.1)
        )
    elif name == 'cosine':
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs
        )
    elif name == 'step':
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=tcfg.get('step_size', 30),
            gamma=tcfg.get('step_gamma', 0.1)
        )
    else:
        raise ValueError(f"不支持的调度器: {name}")


def train_one_epoch(model, loader, criterion, optimizer, scheduler, scaler,
                    device, cfg, use_arcface):
    """训练一个epoch"""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    use_amp = cfg['training'].get('use_amp', True)
    clip_grad = cfg['training'].get('clip_grad', 0.0)
    is_onecycle = cfg['training'].get('scheduler', 'onecycle') == 'onecycle'

    pbar = tqdm(loader, desc='  Train', leave=False)
    for images, labels in pbar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            if use_arcface:
                logits = model(images, labels)
            else:
                logits = model(images)
            loss = criterion(logits, labels)

        if use_amp:
            scaler.scale(loss).backward()
            if clip_grad > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if clip_grad > 0:
                nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            optimizer.step()

        if is_onecycle:
            scheduler.step()

        total_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)

        pbar.set_postfix(loss=f'{loss.item():.4f}', acc=f'{correct / total:.4f}')

    return total_loss / total, correct / total


@torch.no_grad()
def validate(model, loader, device, use_amp=True):
    """验证"""
    model.eval()
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(images)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)

    return correct / total


def main():
    parser = argparse.ArgumentParser(description='通用图像分类训练')
    parser.add_argument('--config', type=str, default='configs/default.yaml', help='配置文件路径')
    args = parser.parse_args()

    # 加载配置
    cfg = load_config(args.config)
    seed_everything(cfg.get('seed', 42))
    device = get_device(cfg)
    print(f"[INFO] 设备: {device}")

    # 自动发现类别
    train_dir = cfg['data']['train_dir']
    val_dir = cfg['data']['val_dir']
    class_map = auto_discover_classes(train_dir)
    num_classes = len(class_map)
    idx_to_class = {v: k for k, v in class_map.items()}
    print(f"[INFO] 发现 {num_classes} 个类别: {class_map}")

    # 判断是否用ArcFace
    use_arcface = cfg['loss']['name'] == 'arcface'
    head_type = 'arcface' if use_arcface else 'linear'

    # 构建数据集
    data_cfg = cfg['data']
    aug_cfg = cfg.get('augmentation', {})
    flip_pairs = data_cfg.get('flip_pairs', [])
    enable_flip = aug_cfg.get('horizontal_flip', False) and len(flip_pairs) > 0

    train_transform = build_train_transform(cfg)
    val_transform = build_val_transform(cfg)

    train_dataset = ClassificationDataset(
        root_dir=train_dir, class_map=class_map, transform=train_transform,
        use_letterbox=data_cfg.get('use_letterbox', False),
        img_size=data_cfg['img_size'],
        flip_pairs=flip_pairs, enable_flip=enable_flip,
        flip_prob=aug_cfg.get('flip_prob', 0.5)
    )
    val_dataset = ClassificationDataset(
        root_dir=val_dir, class_map=class_map, transform=val_transform,
        use_letterbox=data_cfg.get('use_letterbox', False),
        img_size=data_cfg['img_size']
    )

    print(f"[INFO] 训练集: {len(train_dataset)} 张, 验证集: {len(val_dataset)} 张")
    for cls_name, cls_idx in class_map.items():
        cnt = train_dataset.class_counts.get(cls_idx, 0)
        print(f"  {cls_name}: {cnt} 张")

    # 类别均衡采样
    tcfg = cfg['training']
    if tcfg.get('balanced_sampling', False):
        weights = train_dataset.get_sampler_weights()
        sampler = WeightedRandomSampler(weights, len(weights), replacement=True)
        train_loader = DataLoader(
            train_dataset, batch_size=tcfg['batch_size'],
            sampler=sampler, num_workers=tcfg.get('num_workers', 4),
            pin_memory=True, drop_last=True
        )
    else:
        train_loader = DataLoader(
            train_dataset, batch_size=tcfg['batch_size'],
            shuffle=True, num_workers=tcfg.get('num_workers', 4),
            pin_memory=True, drop_last=True
        )

    val_loader = DataLoader(
        val_dataset, batch_size=tcfg['batch_size'] * 2,
        shuffle=False, num_workers=tcfg.get('num_workers', 4),
        pin_memory=True
    )

    # 构建模型
    model_cfg = cfg['model']
    model = Classifier(
        model_name=model_cfg['name'], num_classes=num_classes,
        pretrained=model_cfg.get('pretrained', True),
        head_type=head_type,
        drop_rate=model_cfg.get('drop_rate', 0.0),
        arcface_s=cfg['loss'].get('arcface_s', 30.0),
        arcface_m=cfg['loss'].get('arcface_m', 0.5),
    ).to(device)
    print(f"[INFO] 模型: {model_cfg['name']}, 分类头: {head_type}")

    if tcfg.get('use_compile', False):
        model = torch.compile(model)
        print("[INFO] 已启用 torch.compile")

    # EMA
    ema = None
    if tcfg.get('use_ema', False):
        ema = ModelEMA(model, decay=tcfg.get('ema_decay', 0.999))
        print("[INFO] 已启用 EMA")

    # 损失函数, 优化器, 调度器
    criterion = build_loss(cfg, num_classes)
    optimizer = build_optimizer(cfg, model)
    scheduler = build_scheduler(cfg, optimizer, len(train_loader))
    scaler = torch.GradScaler(device.type, enabled=tcfg.get('use_amp', True))

    # 输出目录
    out_dir = get_output_dir(cfg)
    print(f"[INFO] 输出目录: {out_dir}")

    # TensorBoard
    tb_dir = os.path.join(out_dir, 'tensorboard')
    writer = SummaryWriter(log_dir=tb_dir)
    print(f"[INFO] TensorBoard日志: {tb_dir}")

    # 记录配置和类别映射到TensorBoard
    config_text = "\n".join([f"{k}: {v}" for k, v in class_map.items()])
    writer.add_text("class_map", config_text, 0)

    # 训练循环
    best_acc = 0.0
    best_epoch = 0
    patience_counter = 0
    early_stop_patience = tcfg.get('early_stop', 0)

    for epoch in range(1, tcfg['epochs'] + 1):
        t0 = time.time()
        print(f"\nEpoch {epoch}/{tcfg['epochs']}")

        # 训练
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler,
            scaler, device, cfg, use_arcface
        )

        # EMA更新
        if ema:
            ema.update(model)

        # epoch-level scheduler step
        sched_name = tcfg.get('scheduler', 'onecycle')
        if sched_name in ('cosine', 'step'):
            scheduler.step()

        # 验证
        val_acc = validate(model, val_loader, device, tcfg.get('use_amp', True))
        val_acc_ema = 0.0
        if ema:
            val_acc_ema = validate(ema.shadow, val_loader, device, tcfg.get('use_amp', True))

        current_lr = optimizer.param_groups[0]['lr']
        elapsed = time.time() - t0

        # 取最佳
        best_val = max(val_acc, val_acc_ema) if ema else val_acc

        # TensorBoard记录
        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Accuracy/train', train_acc, epoch)
        writer.add_scalar('Accuracy/val', val_acc, epoch)
        if ema:
            writer.add_scalar('Accuracy/val_ema', val_acc_ema, epoch)
        writer.add_scalar('LR', current_lr, epoch)

        ema_str = f", val_ema={val_acc_ema:.4f}" if ema else ""
        print(f"  loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
              f"val_acc={val_acc:.4f}{ema_str}, lr={current_lr:.6f}, "
              f"time={elapsed:.1f}s")

        # 保存最佳
        if best_val > best_acc:
            best_acc = best_val
            best_epoch = epoch
            patience_counter = 0

            ckpt = {
                'epoch': epoch,
                'model_state': model.state_dict(),
                'class_map': class_map,
                'config': cfg,
                'val_acc': val_acc,
            }
            if ema:
                ckpt['ema_state'] = ema.state_dict()
                ckpt['val_acc_ema'] = val_acc_ema

            ckpt_path = os.path.join(out_dir, 'checkpoints', 'best.pth')
            torch.save(ckpt, ckpt_path)
            print(f"  ★ 最佳模型已保存: {ckpt_path} (acc={best_acc:.4f})")
        else:
            patience_counter += 1

        # 早停
        if early_stop_patience > 0 and patience_counter >= early_stop_patience:
            print(f"\n[INFO] 早停触发, 最佳epoch={best_epoch}, acc={best_acc:.4f}")
            break

    # 保存最终模型
    last_ckpt = {
        'epoch': epoch,
        'model_state': model.state_dict(),
        'class_map': class_map,
        'config': cfg,
    }
    if ema:
        last_ckpt['ema_state'] = ema.state_dict()
    torch.save(last_ckpt, os.path.join(out_dir, 'checkpoints', 'last.pth'))

    writer.close()
    print(f"\n[完成] 最佳验证精度: {best_acc:.4f} (epoch {best_epoch})")
    print(f"[完成] 输出目录: {out_dir}")


if __name__ == '__main__':
    main()
