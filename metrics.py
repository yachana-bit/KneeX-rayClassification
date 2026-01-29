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

    accuracy = (preds_classes == targets_classes).float().mean()
    precision = precision_score(targets_classes, preds_classes, average='macro')
    recall = recall_score(targets_classes, preds_classes, average='macro')
    f1 = f1_score(targets_classes, preds_classes, average='macro')
    return {
        'accuracy': accuracy.item(),
        'precision': precision.item(),
        'recall': recall.item(),
        'f1': f1.item()
    }