import os
from datetime import datetime

import torch
import numpy as np

def saveModel(model, modelName, include_date=True):
    os.makedirs("./out_models/", exist_ok=True)
    if include_date:
        model_path = './out_models/' + modelName + '_{}'.format(datetime.now().strftime('%Y%m%d_%H%M%S'))
    else:
        model_path = './out_models/' + modelName
    torch.save(model.state_dict(), model_path) 


def get_soft_progressive_labels(batch_votes, num_classes):
    """Convert per-example class votes to averaged cumulative ordinal targets."""
    soft_labels = []

    for class_labels in batch_votes:
        # Convert each class label to progressive vector
        prog_labels = []
        for c in class_labels:
            prog = [1 if i < c else 0 for i in range(num_classes-1)]
            prog_labels.append(prog)

        # Average progressive vectors
        arr = np.array(prog_labels)
        soft = arr.mean(axis=0)

        # ensure progressive pattern
        soft = np.minimum.accumulate(soft)
        soft_labels.append(soft)

    return np.array(soft_labels)


def get_soft_labels(batch_votes, num_classes):
    """Convert per-example class votes to normalized class-frequency targets."""
    soft_labels = []
    for label_list in batch_votes:
        counts = np.bincount(label_list, minlength=num_classes)
        soft_label = counts / counts.sum()
        soft_labels.append(soft_label)
    return np.array(soft_labels)