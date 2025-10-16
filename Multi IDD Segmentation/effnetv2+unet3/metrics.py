import numpy as np
import torch
import warnings
warnings.filterwarnings('ignore')

device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')

import numpy as np

def multiclass_iou(y_true, y_pred, num_classes):
    y_pred = np.argmax(y_pred, axis=1)
    ious = []
    for cls in range(num_classes):
        y_t = (y_true == cls).astype(np.uint8)
        y_p = (y_pred == cls).astype(np.uint8)
        intersection = np.sum(y_t * y_p)
        union = np.sum(y_t) + np.sum(y_p) - intersection
        if union == 0:
            ious.append(1.0)  # Perfect match for absent class
        else:
            ious.append(intersection / union)
    return np.mean(ious)

def multiclass_dice(y_true, y_pred, num_classes):
    y_pred = np.argmax(y_pred, axis=1)
    dices = []
    for cls in range(num_classes):
        y_t = (y_true == cls).astype(np.uint8)
        y_p = (y_pred == cls).astype(np.uint8)
        intersection = np.sum(y_t * y_p)
        denom = np.sum(y_t) + np.sum(y_p)
        if denom == 0:
            dices.append(1.0)  # Perfect match for absent class
        else:
            dices.append(2. * intersection / denom)
    return np.mean(dices)
