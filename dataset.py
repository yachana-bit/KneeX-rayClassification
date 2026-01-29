import os
from pathlib import Path
import numpy as np
from typing import Tuple, Optional, Callable, List
import matplotlib.pyplot as plt
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms

class ImageFolderDataset(Dataset):
  """
  Custom Dataset for loading images from a folder structure where
  each subfolder represents a class.

  Args:
      root_dir (str): Path to the root directory containing class subfolders
      transform (callable, optional): Optional transform to be applied on images
      extensions (tuple): Tuple of valid image extensions (default: ('.png',))
  """

  def __init__(
      self,
      root_dir: str,
      transform: Optional[Callable] = None,
      extensions: Tuple[str, ...] = ('.png',)
  ):
      self.root_dir = Path(root_dir)
      self.transform = transform
      self.extensions = extensions

      # Get all class folders
      self.classes = sorted([d.name for d in self.root_dir.iterdir() if d.is_dir()])
      self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.classes)}

      # Load all image paths and their labels
      self.samples = self._load_samples()

      if len(self.samples) == 0:
          raise RuntimeError(f"Found 0 images in subfolders of: {root_dir}")

  def _load_samples(self) -> List[Tuple[Path, int]]:
      """Load all image paths and their corresponding class indices."""
      samples = []

      for class_name in self.classes:
          class_dir = self.root_dir / class_name
          class_idx = self.class_to_idx[class_name]

          # Get all image files in this class folder
          for ext in self.extensions:
              for img_path in class_dir.glob(f'*{ext}'):
                  if img_path.is_file():
                      samples.append((img_path, class_idx))

      return samples

  def __len__(self) -> int:
      """Return the total number of samples."""
      return len(self.samples)

  def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
      """
      Get a sample from the dataset.

      Args:
          idx (int): Index of the sample

      Returns:
          tuple: (image, label) where image is a tensor and label is an integer
      """
      img_path, label = self.samples[idx]

      # Load image
      image = Image.open(img_path).convert('RGB')

      # Apply transforms if any
      if self.transform:
          image = self.transform(image)

      return image, label

  def get_class_counts(self) -> dict:
      """Return the number of samples per class."""
      counts = {cls_name: 0 for cls_name in self.classes}
      for _, label in self.samples:
          class_name = self.classes[label]
          counts[class_name] += 1
      return counts

def get_default_transforms(image_size: int = 224, augment: bool = False) -> transforms.Compose:
  """
  Get default image transforms.

  Args:
      image_size (int): Size to resize images to (default: 224)
      augment (bool): Whether to apply data augmentation (default: False)

  Returns:
      transforms.Compose: Composed transforms
  """
  if augment:
      # Training transforms with augmentation
      transform = transforms.Compose([
          transforms.Resize((image_size, image_size)),
          transforms.RandomHorizontalFlip(p=0.5),
          transforms.RandomRotation(degrees=15),
          transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
          transforms.ToTensor(),
          transforms.Normalize(mean=[0.485, 0.456, 0.406],
                              std=[0.229, 0.224, 0.225])
      ])
  else:
      # Validation/test transforms without augmentation
      transform = transforms.Compose([
          transforms.Resize((image_size, image_size)),
          transforms.ToTensor(),
          transforms.Normalize(mean=[0.485, 0.456, 0.406],
                              std=[0.229, 0.224, 0.225])
      ])

  return transform

def create_dataloaders(
  root_dir: str,
  batch_size: int = 32,
  image_size: int = 224,
  train_split: float = 0.8,
  num_workers: int = 4,
  seed: int = 42
  ) -> Tuple[DataLoader, DataLoader, dict]:
  """
  Create training and validation dataloaders from a folder structure.

  Args:
      root_dir (str): Path to the root directory containing class subfolders
      batch_size (int): Batch size for dataloaders (default: 32)
      image_size (int): Size to resize images to (default: 224)
      train_split (float): Proportion of data to use for training (default: 0.8)
      num_workers (int): Number of worker processes for data loading (default: 4)
      seed (int): Random seed for reproducibility (default: 42)

  Returns:
      tuple: (train_loader, val_loader, info_dict)
          - train_loader: DataLoader for training data
          - val_loader: DataLoader for validation data
          - info_dict: Dictionary containing dataset information
  """
  # Set random seed for reproducibility
  torch.manual_seed(seed)

  # Create full dataset
  full_dataset = ImageFolderDataset(
      root_dir=root_dir,
      transform=None  # Will be set separately for train/val
  )

  # Split into train and validation
  train_size = int(train_split * len(full_dataset))
  val_size = len(full_dataset) - train_size

  train_indices, val_indices = torch.utils.data.random_split(
      range(len(full_dataset)),
      [train_size, val_size],
      generator=torch.Generator().manual_seed(seed)
  )

  # Create train dataset with augmentation
  train_dataset = ImageFolderDataset(
      root_dir=root_dir,
      transform=get_default_transforms(image_size=image_size, augment=True)
  )
  train_subset = torch.utils.data.Subset(train_dataset, train_indices.indices)

  # Create validation dataset without augmentation
  val_dataset = ImageFolderDataset(
      root_dir=root_dir,
      transform=get_default_transforms(image_size=image_size, augment=False)
  )
  val_subset = torch.utils.data.Subset(val_dataset, val_indices.indices)

  # Create dataloaders
  train_loader = DataLoader(
      train_subset,
      batch_size=batch_size,
      shuffle=True,
      num_workers=num_workers,
      pin_memory=True
  )

  val_loader = DataLoader(
      val_subset,
      batch_size=batch_size,
      shuffle=False,
      num_workers=num_workers,
      pin_memory=True
  )

  # Prepare info dictionary
  info = {
      'num_classes': len(full_dataset.classes),
      'classes': full_dataset.classes,
      'class_to_idx': full_dataset.class_to_idx,
      'total_samples': len(full_dataset),
      'train_samples': train_size,
      'val_samples': val_size,
      'class_counts': full_dataset.get_class_counts()
  }

  return train_loader, val_loader, info