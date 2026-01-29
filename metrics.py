import torch
from sklearn.metrics import precision_score, recall_score, f1_score

def calculate_metrics(preds, targets):
    """
    Calculate evaluation metrics for multiclass classification

    Args:
        preds: Model predictions (logits)
        targets: Ground truth labels

    Returns:
        dict with metrics: accuracy, precision, recall, f1-score
    """
    preds_softmax = torch.softmax(preds, dim=1)
    preds_classes = torch.argmax(preds_softmax, dim=1)
    targets_classes = targets

    # Convert tensors to numpy for sklearn functions
    preds_np = preds_classes.cpu().numpy()
    targets_np = targets_classes.cpu().numpy()

    accuracy = (preds_classes == targets_classes).float().mean()
    precision = precision_score(targets_np, preds_np, average='macro', zero_division=0.0)
    recall = recall_score(targets_np, preds_np, average='macro', zero_division=0.0)
    f1 = f1_score(targets_np, preds_np, average='macro', zero_division=0.0)
    
    return {
        'accuracy': accuracy.item(),
        'precision': precision,  # Already a float from sklearn
        'recall': recall,  # Already a float from sklearn
        'f1': f1  # Already a float from sklearn
    }