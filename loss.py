import torch
import torch.nn as nn

class CrossEntropyLoss(nn.Module):
  def __init__(self, weight=None, size_average=True):
    super(CrossEntropyLoss, self).__init__()
    self.criterion = nn.CrossEntropyLoss(weight=weight, size_average=size_average)

  def forward(self, inputs, targets):
    return self.criterion(inputs, targets)

class FocalLoss(nn.Module):
  def __init__(self, alpha=0.25, gamma=2):
    super(FocalLoss, self).__init__()
    self.alpha = alpha
    self.gamma = gamma

  def forward(self, inputs, targets):
    ce_loss = nn.CrossEntropyLoss(reduction='none')(inputs, targets)
    pt = torch.exp(-ce_loss)
    loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
    return loss.mean()