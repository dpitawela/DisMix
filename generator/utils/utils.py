import os 
import torch
import numpy as np


def saveModels(vq_vae, discriminator, nord_head, ord_head, alpha_model, experiment_name, epoch_idx):
    """Save all training model state dicts for the experiment and epoch."""
    def saveModel(model, experiment_name, modelName, epoch):
        EPOCH = epoch+1
        PATH = './models/out_models/{}'.format(experiment_name)
        if not os.path.exists(PATH):
            os.makedirs(PATH)

        if EPOCH % 50 == 0:
            model_path = './models/out_models/{}/{}_{}'.format(experiment_name, modelName, EPOCH)
        else:
            model_path = './models/out_models/{}/{}_last'.format(experiment_name, modelName)            
        
        torch.save(model.state_dict(), model_path)

    saveModel(vq_vae, experiment_name, "vq_vae", epoch=epoch_idx)
    saveModel(discriminator, experiment_name, "discriminator", epoch=epoch_idx)
    saveModel(nord_head, experiment_name, "nord_head", epoch=epoch_idx)
    saveModel(ord_head, experiment_name, "ord_head", epoch=epoch_idx)
    saveModel(alpha_model, experiment_name, "alpha_model", epoch=epoch_idx)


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
