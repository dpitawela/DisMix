import argparse
import csv
import json
import os
import re
import sys

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.utils import save_image

# Add repository roots before importing project modules.
sys.path.append('../')
sys.path.append('../../')

from mixer.LatentMixupTransform import LatentMixupTransform as LatentMixupTransform
from utils.data_loader import Dataset_CLS

################ Training Config ################

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

parser = argparse.ArgumentParser(description='mixer config')
parser.add_argument('--mixup_aug_type', default=["all"], nargs='+', choices=["ord_mix", "nord_mix", "switch_mix", "swap", "all"])
parser.add_argument("--allowed_pairs", type=json.loads, default=[[1, 2]], help="Allowed class pairs to mix. eg:[[1,2], [3,4]]")
parser.add_argument("--num_classes", type=int, default=5, help="Number of classes in the dataset")
parser.add_argument('--experiment', type=str, default='experiment_1', help="Experiment name of vq-vae training")
parser.add_argument('--checkpoint', type=str, default='last', help="Checkpoint name of vq-vae generator")
args = parser.parse_args()

transforms_for_downstream = transforms.Compose([
        transforms.ToTensor(),
    ])

################ Using generator generate mixed images ################

# your default image transforms can be passed as base transforms
mixup_transform = LatentMixupTransform(
    base_transforms=transforms_for_downstream, 
    p=1.0,
    allowed_pairs=args.allowed_pairs, 
    path_ops=[args.experiment, args.checkpoint], # set the correct checkpoint of generator
    num_classes=args.num_classes,
    aug_type=args.mixup_aug_type, device=device)

################ Dataset ################
# Wrapper for downstream dataset to use it for offline mixing
class Wrapper_DS(Dataset_CLS):
    def __init__(self, root_dir, isTrain, num_classes=args.num_classes, transform=None):
        super().__init__(root_dir, isTrain, num_classes, transform)

        # getting unique classes from allowed pairs
        filterlist = list(set(sum(args.allowed_pairs, [])))

        # keeping only samples from classes in allowed_pairs
        mask = np.isin(self.label_modes, filterlist)
        self.image_paths = np.array(self.image_paths)[mask]
        self.soft_labels = np.array(self.soft_labels)[mask]
        self.soft_prog = np.array(self.soft_prog)[mask]
        self.label_modes = np.array(self.label_modes)[mask]
        self.votes = np.array(self.votes)[mask]

    def __getitem__(self, l1_idx):
        x1 =  self.images[l1_idx] if hasattr(self, 'images') else Image.open(self.image_paths[l1_idx]).convert('RGB')
        if self.transform:
            l1_mode = self.label_modes[l1_idx]
        
            if l1_mode in self.transform.lookup: # trying to mix
                x2, l2_idx = self._getItemForMix(l1_mode)
                x_mix, l_mix = self.transform.mix(x1, x2, l1_idx, l2_idx, self.soft_labels, self.soft_prog, self.label_modes)
                image, label = x_mix, l_mix

        return self.transform.base_transforms(image), label
    

trainset = Wrapper_DS(root_dir="../../dummy_data/", isTrain=True, transform=mixup_transform)
trainloader = DataLoader(trainset, batch_size=64, shuffle=False, num_workers=0)


################ Generating mixed images ################

# generating mixed images and their soft labels for downstream training.
# Run multiple times to generate more images

output_dir = "mixed_images"
os.makedirs(output_dir, exist_ok=True)
csv_path = os.path.join(output_dir, "mixed_images_labels.csv")

# Find the last image number
existing_images = [
    f for f in os.listdir(output_dir)
    if re.match(r"mixed_img_\d+\.png$", f)
]

if existing_images:
    image_counter = max(
        int(re.search(r"mixed_img_(\d+)\.png", f).group(1))
        for f in existing_images
    ) + 1
else:
    image_counter = 1

# Append to CSV; write header only if the file is new or empty
write_header = not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0

with open(csv_path, mode="a", newline="") as f:
    writer = csv.writer(f)

    if write_header:
        writer.writerow(["image_path", "label"])

    for images, labels in trainloader:
        for image, label in zip(images, labels):
            image_name = f"mixed_img_{image_counter}.png"
            image_path = os.path.join(output_dir, image_name)

            save_image(image, image_path)

            writer.writerow([
                image_path,
                [round(x, 1) for x in label.tolist()]
            ])

            image_counter += 1

print(f"Saved images up to mixed_img_{image_counter - 1}.png")
