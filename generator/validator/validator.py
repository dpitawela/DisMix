"""
Use this script to evaluate checkpoints and identify the best one based on swap_check and mix_check scores.
"""

import random
import sys
from itertools import permutations

import numpy as np
import torch
import torch.nn.functional as F
import yaml

sys.path.append("../")

from components.disc import MultiTaskPatchDisc
from components.vq_vae import VQ_VAE_COND
from utils.data_loader import load_data
from utils.pretrained_model_loader import load_model
from utils.utils import get_soft_progressive_labels

################################### Inference Config ######################################
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

with open("../../config.yaml", "r") as f:
    config = yaml.safe_load(f)

num_classes = config["num_classes"]
allowed_pairs = config["allowed_pairs"]
experiment_name = config["experiment"]
checkpoint = str(config["checkpoint"]) # update in config to check different checkpoints

################################### Data Loading ######################################

train_loader, _ = load_data(num_classes)

################################### Model Loading ######################################

vq_vae = VQ_VAE_COND(numClasses=num_classes).eval().to(device=device)
disc = MultiTaskPatchDisc(num_classes=num_classes, im_channels=3).eval().to(device=device)

load_model(model=vq_vae, path=f"../models/out_models/{experiment_name}/vq_vae_{checkpoint}")
load_model(model=disc, path=f"../models/out_models/{experiment_name}/discriminator_{checkpoint}")

################################### Inference Methods ######################################

def get_features(x, class_label):
    '''
    pass an image tensor and get nord/ord features
    '''
    with torch.no_grad():
        enc_out = vq_vae.encode(x)
        nord_dec_in, _, _, nord_z = vq_vae.nord_quantizer(enc_out)
        ord_dec_in, _, _, ord_z = vq_vae.ord_quantizer(enc_out, class_label)

        return (nord_dec_in, ord_dec_in), (nord_z, ord_z)
    
def generate(nord_dec_in, ord_dec_in):
    with torch.no_grad():
        dec_out = vq_vae.decode(nord_dec_in + ord_dec_in)
        return dec_out

def discriminator_predict(img):
    with torch.no_grad():
        return disc(img)

################################### Validator Methods ######################################

# from LatentMixupTransform
def check_mixed_img(mixed_img, lbl_modes, alphas):
    l1_mode, l2_mode = lbl_modes
    alpha, inv_alpha = alphas
    min_lbl = np.min([l1_mode, l2_mode])

    # predicting the label of new image
    pred_label = F.sigmoid(discriminator_predict(mixed_img)[1]).round(decimals=3)[0]

    # pseudo label is only created to sanity check the generated image with below conditions
    pseudo_lbl = [[l1_mode] * int(alpha*10) + [l2_mode]* int(inv_alpha*10)]
    pseudo_prog_lbl = get_soft_progressive_labels(pseudo_lbl, num_classes)[0]

    # if up to and including the min class is higher than 0.5 and after the max class is less than 0.4
    cond1 = torch.all(pred_label[:min_lbl] > 0.5) and torch.all(pred_label[min_lbl+1:] < 0.4)

    # if max class is above 0.5 if mixed proportion is above 0.5 else below (but not less than 0.1)
    cond2 = pred_label[min_lbl] >= 0.5 if pseudo_prog_lbl[min_lbl] >= 0.5 else pred_label[min_lbl] < 0.5 and pred_label[min_lbl] > 0.1
    return cond1 and cond2


def mix_check():
    """Validate generated mixes for every direction of each allowed class pair.

    For each direction, sample source images, blend their ordinal features with
    a random proportion, and take non-ordinal features from either source.
    A generated image passes when the discriminator predictions satisfy the
    transition checks in ``check_mixed_img``. Return the mean pass percentage
    across all pair directions.
    """
    percent = []
    pairs = [
        list(permutation)
        for pair in allowed_pairs
        for permutation in permutations(pair)
    ]
    for i, j in pairs:
        result = []
        frm = np.where(train_loader.dataset.label_modes == i)[0]
        to = np.where(train_loader.dataset.label_modes == j)[0]

        for _ in range(max(len(frm), len(to))):
            x, y = np.random.choice(frm), np.random.choice(to)

            img1, lbl1 = train_loader.dataset.__getitem__(x)
            img2, lbl2 = train_loader.dataset.__getitem__(y)

            img1 = img1.unsqueeze(0).to(device=device)
            lbl1 = torch.tensor(lbl1).unsqueeze(0).to(device=device)
            img2 = img2.unsqueeze(0).to(device=device)
            lbl2 = torch.tensor(lbl2).unsqueeze(0).to(device=device)

            (nord_feat1, ord_feat1), _ = get_features(img1, lbl1)
            (nord_feat2, ord_feat2), _ = get_features(img2, lbl2)

            # mixing
            alpha = round(np.random.uniform(0.1, 0.9), 1)
            inv_alpha = round(1.0 - alpha, 1)

            nord_dec_in = nord_feat1 if random.random() < 0.5 else nord_feat2
            ord_dec_in = alpha * ord_feat1 + inv_alpha * ord_feat2
            mixed_img = generate(
                nord_dec_in=nord_dec_in,
                ord_dec_in=ord_dec_in,
            )

            is_good = check_mixed_img(mixed_img, (i, j), (alpha, inv_alpha))
            result = result + [is_good.tolist()]

        percent = percent + [sum(result) / result.__len__() * 100]
    return np.mean(percent)


def swap_check():
    """Measure label-swapped reconstruction for both directions of each allowed pair.

    Sample images from the source class, encode each using the paired target
    class's progressive label, and decode with the image's non-ordinal features.
    Count an image as correct only when all thresholded discriminator outputs
    match that target label. Return the mean correct percentage across pair
    directions.
    """
    percent = []

    for source_class, target_class in [list(pair) for pair in allowed_pairs for pair in permutations(pair)]:
        source_indices = np.where(train_loader.dataset.label_modes == source_class)[0]
        result = []

        for _ in range(len(source_indices)):
            idx = np.random.choice(source_indices)
            img, _ = train_loader.dataset[idx]
            img = img.unsqueeze(0).to(device=device)
            target_label = torch.tensor(
                [[int(class_idx < target_class) for class_idx in range(num_classes - 1)]],
                dtype=img.dtype,
                device=device,
            )

            (nord_feat, switched_ord_feat), _ = get_features(img, target_label)
            generated_img = generate(nord_dec_in=nord_feat, ord_dec_in=switched_ord_feat)

            pred = F.sigmoid(discriminator_predict(generated_img)[1]).round(decimals=3)
            matches_target = (pred > 0.5) == target_label.bool()
            result.extend(matches_target.all(dim=1).detach().cpu().tolist())

        percent.append(sum(result) / len(result) * 100)

    return np.mean(percent)


if __name__ == "__main__":
    swap = []
    mix = []
    for _ in range(1):
        swap = swap + [swap_check()]
        mix = mix + [mix_check()]

    print("SWAP CHECK:", np.mean(swap))
    print("MIX CHECK:", np.mean(mix))
