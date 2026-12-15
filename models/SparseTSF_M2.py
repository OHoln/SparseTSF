import copy
import torch
from torch import nn
from models.SparseTSF import Model as SparseTSF

class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.periods = [int(w) for w in configs.period_list.split(',')]
        if not self.periods or len(set(self.periods)) != len(self.periods) or any(not 1 <= w <= configs.seq_len for w in self.periods):
            raise ValueError('Invalid period_list')
        self.branches = nn.ModuleList()
        for w in self.periods:
            cfg = copy.deepcopy(configs)
            cfg.period_len = w
            self.branches.append(SparseTSF(cfg))
        self.alpha = nn.Parameter(torch.zeros(len(self.periods)))

    def get_weights(self):
        return self.alpha.softmax(dim=0)

    def entropy(self):
        return -(self.get_weights() * self.alpha.log_softmax(dim=0)).sum()

    def forward(self, x):
        return sum(weight * branch(x) for weight, branch in zip(self.get_weights(), self.branches))
