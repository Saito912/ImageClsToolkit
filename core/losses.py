"""
分类损失函数: CrossEntropy, FocalLoss
(ArcFace loss 内置在模型头中, 训练时仍用 CrossEntropyLoss)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Focal Loss for imbalanced classification.
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    """

    def __init__(self, gamma=2.0, alpha=None, label_smoothing=0.0, reduction='mean'):
        """
        Args:
            gamma: focusing parameter (>=0). 0 = standard CE.
            alpha: per-class weights. None=均匀, list=每类权重.
            label_smoothing: 标签平滑系数
            reduction: 'mean' | 'sum' | 'none'
        """
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.reduction = reduction

        if alpha is not None:
            if isinstance(alpha, (list, tuple)):
                self.alpha = torch.tensor(alpha, dtype=torch.float32)
            else:
                self.alpha = torch.tensor([alpha], dtype=torch.float32)
        else:
            self.alpha = None

    def forward(self, inputs, targets):
        # label smoothing CE
        log_probs = F.log_softmax(inputs, dim=1)
        num_classes = inputs.size(1)

        if self.label_smoothing > 0:
            smooth_targets = torch.full_like(log_probs, self.label_smoothing / (num_classes - 1))
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing)
            ce_loss = -(smooth_targets * log_probs).sum(dim=1)
        else:
            ce_loss = F.nll_loss(log_probs, targets, reduction='none')

        # focal weight
        probs = torch.exp(log_probs)
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        focal_weight = (1 - pt) ** self.gamma

        loss = focal_weight * ce_loss

        # alpha weighting
        if self.alpha is not None:
            alpha = self.alpha.to(inputs.device)
            at = alpha.gather(0, targets)
            loss = at * loss

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss


def build_loss(cfg, num_classes):
    """根据配置创建损失函数"""
    loss_cfg = cfg['loss']
    name = loss_cfg['name']
    label_smoothing = loss_cfg.get('label_smoothing', 0.0)

    if name == 'cross_entropy':
        return nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    elif name == 'focal':
        gamma = loss_cfg.get('focal_gamma', 2.0)
        alpha = loss_cfg.get('focal_alpha', None)
        return FocalLoss(gamma=gamma, alpha=alpha, label_smoothing=label_smoothing)

    elif name == 'arcface':
        # ArcFace head内置margin, 外部仍用CE
        return nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    else:
        raise ValueError(f"不支持的损失函数: {name}")
