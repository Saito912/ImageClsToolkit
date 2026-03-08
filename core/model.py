"""
模型定义: timm backbone + 分类头 / ArcFace头
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class ArcMarginProduct(nn.Module):
    """ArcFace angular margin classification head"""

    def __init__(self, in_features, out_features, s=30.0, m=0.5):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.FloatTensor(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)

        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(self, x, labels=None):
        cosine = F.linear(F.normalize(x), F.normalize(self.weight))
        if labels is None:
            return cosine * self.s  # 推理模式

        sine = torch.sqrt(1.0 - cosine.pow(2).clamp(0, 1))
        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1)
        output = one_hot * phi + (1.0 - one_hot) * cosine
        return output * self.s


class Classifier(nn.Module):
    """
    通用分类器: timm backbone + head
    支持: 普通FC头 / ArcFace头
    """

    def __init__(self, model_name, num_classes, pretrained=True,
                 head_type='linear', drop_rate=0.0,
                 arcface_s=30.0, arcface_m=0.5):
        """
        Args:
            model_name: timm模型名
            num_classes: 类别数
            pretrained: 使用预训练权重
            head_type: 'linear' | 'arcface'
            drop_rate: dropout率
            arcface_s, arcface_m: ArcFace参数
        """
        super().__init__()
        self.head_type = head_type

        self.backbone = timm.create_model(
            model_name, pretrained=pretrained, num_classes=0, drop_rate=drop_rate
        )
        feat_dim = self.backbone.num_features

        if head_type == 'arcface':
            self.head = ArcMarginProduct(feat_dim, num_classes, s=arcface_s, m=arcface_m)
        else:
            self.head = nn.Linear(feat_dim, num_classes)

    def forward(self, x, labels=None):
        features = self.backbone(x)
        if self.head_type == 'arcface':
            return self.head(features, labels)
        return self.head(features)

    def get_features(self, x):
        """提取特征向量"""
        return self.backbone(x)
