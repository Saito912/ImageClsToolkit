"""
Exponential Moving Average (EMA) for model weights.
"""
import copy
import torch


class ModelEMA:
    """维护模型参数的指数滑动平均"""

    def __init__(self, model, decay=0.999):
        self.shadow = copy.deepcopy(model)
        self.shadow.eval()
        self.decay = decay
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for sp, mp in zip(self.shadow.parameters(), model.parameters()):
            sp.data.mul_(self.decay).add_(mp.data, alpha=1.0 - self.decay)

    def state_dict(self):
        return self.shadow.state_dict()

    def load_state_dict(self, state_dict):
        self.shadow.load_state_dict(state_dict)
