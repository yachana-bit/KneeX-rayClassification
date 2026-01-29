import torch
from CNN_model import CNNModel
from train import train_model
from dataset import create_dataloaders
from CNN_model import count_parameters

# Usage - plot from training dataset
train_loader, val_loader, info = create_dataloaders('data/Knee X-ray Classification/')

# Get the actual number of classes from the dataset
num_classes = info['num_classes']
print(f"Dataset has {num_classes} classes: {info['classes']}")
print(f"Class to index mapping: {info['class_to_idx']}")

device = 'cuda' if torch.cuda.is_available() else 'cpu'
model1 = CNNModel(num_classes=num_classes)
model1.to(device)

print(f"Number of parameters in model1: {count_parameters(model1)}")

history = train_model(
    model1,
    train_loader,
    val_loader,
    num_epochs=10,
    learning_rate=1e-4,
    device=device
)