import torch
import torch.nn as nn

class CNNModel(nn.Module):
  def __init__(self, num_classes=2):
    super(CNNModel, self).__init__()
    self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1)
    self.relu1 = nn.ReLU(inplace=True)
    self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)  # Reduces spatial dimensions by half
    self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
    self.relu2 = nn.ReLU(inplace=True)
    self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)  # Reduces spatial dimensions by half
    # Adaptive pooling to ensure output is always 7x7 regardless of input size
    self.adaptive_pool = nn.AdaptiveAvgPool2d((7, 7))
    self.fc1 = nn.Linear(64 * 7 * 7, 128)
    self.relu3 = nn.ReLU(inplace=True)
    self.fc2 = nn.Linear(128, num_classes)
    self.softmax = nn.Softmax(dim=1)

  def forward(self, x):
    x = self.conv1(x)
    x = self.relu1(x)
    x = self.pool1(x)
    x = self.conv2(x)
    x = self.relu2(x)
    x = self.pool2(x)
    x = self.adaptive_pool(x)  # Ensures output is 7x7
    x = x.view(x.size(0), -1)
    x = self.fc1(x)
    x = self.relu3(x)
    x = self.fc2(x)
    x = self.softmax(x)
    return x

def count_parameters(model):
  """Count trainable parameters in the model"""
  return sum(p.numel() for p in model.parameters() if p.requires_grad)