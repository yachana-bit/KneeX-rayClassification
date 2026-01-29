import torch
import torch.optim as optim
from tqdm import tqdm
from metrics import calculate_metrics
from loss import CrossEntropyLoss, FocalLoss    

def train_epoch(model, dataloader, criterion, optimizer, device):
  model.train()
  running_loss = 0.0
  all_metrics = {'accuracy':0, 'precision':0, 'recall':0, 'f1':0}

  pbar = tqdm(dataloader, desc='Training')
  for images, labels in pbar:
    images = images.to(device)
    labels = labels.to(device)
    
    # Forward pass
    optimizer.zero_grad()
    outputs = model(images)
    loss = criterion(outputs, labels)

    # Backward pass
    loss.backward()
    optimizer.step()

    # Calculate metrics
    metrics = calculate_metrics(outputs, labels)
    running_loss += loss.item()

    # Update progress bar
    pbar.set_postfix(loss=loss.item(), accuracy=metrics['accuracy'], precision=metrics['precision'], recall=metrics['recall'], f1=metrics['f1'])

  # Average metrics
  num_batches = len(dataloader)
  avg_loss = running_loss / num_batches
  for key in all_metrics:
    all_metrics[key] /= num_batches

  return avg_loss, all_metrics

def validate_epoch(model, dataloader, criterion, device):
  model.eval()
  running_loss = 0.0
  all_metrics = {'accuracy':0, 'precision':0, 'recall':0, 'f1':0}

  with torch.no_grad():
    pbar = tqdm(dataloader, desc='Validation')
    for images, labels in pbar:
      images = images.to(device)
      labels = labels.to(device)
      
      # Forward pass
      outputs = model(images)
      loss = criterion(outputs, labels)

      # Calculate metrics
      metrics = calculate_metrics(outputs, labels)
      running_loss += loss.item()

      # Update progress bar
      pbar.set_postfix(loss=loss.item(), accuracy=metrics['accuracy'], precision=metrics['precision'], recall=metrics['recall'], f1=metrics['f1'])

  # Average metrics
  num_batches = len(dataloader)
  avg_loss = running_loss / num_batches
  for key in all_metrics:
    all_metrics[key] /= num_batches

  return avg_loss, all_metrics

def train_model(model, train_loader, val_loader, num_epochs, device, learning_rate=1e-4):
  """
  Complete training pipeline
  """
  # Loss and optimizer 
  criterion = CrossEntropyLoss()
  optimizer = optim.Adam(model.parameters(), lr=learning_rate)
  scheduler = optim.lr_scheduler.ReduceLROnPlateau(
      optimizer, mode='min', factor=0.5, patience=3
  )

  # Training history
  history = {
      'train_loss': [], 'val_loss': [],
      'train_accuracy': [], 'val_accuracy': [],
      'train_precision': [], 'val_precision': [],
      'train_recall': [], 'val_recall': [],
      'train_f1': [], 'val_f1': []
  }

  best_val_f1 = 0.0

  for epoch in range(num_epochs):
    print(f"\nEpoch [{epoch+1}/{num_epochs}]")
    print("-" * 50)

    # Train
    train_loss, train_metrics = train_epoch(
        model, train_loader, criterion, optimizer, device
    )

    # Validate
    val_loss, val_metrics = validate_epoch(
        model, val_loader, criterion, device
    )

    # Update learning rate
    scheduler.step(val_loss)

    # Save history
    history['train_loss'].append(train_loss)
    history['val_loss'].append(val_loss)
    history['train_accuracy'].append(train_metrics['accuracy'])
    history['val_accuracy'].append(val_metrics['accuracy'])
    history['train_precision'].append(train_metrics['precision'])
    history['val_precision'].append(val_metrics['precision'])
    history['train_recall'].append(train_metrics['recall'])
    history['val_recall'].append(val_metrics['recall'])
    history['train_f1'].append(train_metrics['f1'])
    history['val_f1'].append(val_metrics['f1'])

    # Print epoch summary
    print(f"\nEpoch {epoch+1} Summary:")
    print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}") 
    print(f"Train Accuracy: {train_metrics['accuracy']:.4f} | Val Accuracy: {val_metrics['accuracy']:.4f}")
    print(f"Train Precision: {train_metrics['precision']:.4f} | Val Precision: {val_metrics['precision']:.4f}")
    print(f"Train Recall: {train_metrics['recall']:.4f} | Val Recall: {val_metrics['recall']:.4f}")
    print(f"Train F1: {train_metrics['f1']:.4f} | Val F1: {val_metrics['f1']:.4f}")

    # Save best model
    if val_metrics['f1'] > best_val_f1:
      best_val_f1 = val_metrics['f1']
      torch.save(model.state_dict(), 'best_cnn_model.pth')
      print(f"✓ Saved best model (F1: {best_val_f1:.4f})")

  print("\n" + "="*50) 
  print(f"Training completed! Best Val F1: {best_val_f1:.4f}")

  return history