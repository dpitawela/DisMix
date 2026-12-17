# DisMix: Generating Order-Aware Mixup Augmentations for Robust Medical Image Classification <br> GenAI for Health Workshop, NeurIPS 2026
<a href="https://openreview.net/forum?id=iAQeYhwVxI">
  <img src="./assets/neurips_logo.jpg" alt="NeurIPS Logo" width="50"/>
</a>
<a href="https://openreview.net/pdf?id=iAQeYhwVxI">
  <img src="./assets/pdf_logo.jpg" alt="PDF Logo" width="50"/>
</a>
<a href="https://arxiv.org/abs/2608.04652">
  <img src="./assets/arxiv_logo.jpg" alt="Arxiv Logo" width="50"/>
</a>

## Overview

DisMix is a data augmentation method for ordinal images. 
It disentangles ordinal and non-ordinal features, enabling the controlled mixing of those features for generating order-aware mixed images.

DisMix supports,
- Clean, Noisy and Multi-rater noisy labels.
- Both offline and online augmentation.

#### Repository Structure

```text
DisMix/
├── assets/
├── downstream/
│   ├── offline_augmentation/
│   │   └── offline_mixup.py             # Generate mixed samples ahead of training
│   ├── online_augmentation/
│   │   └── classifier.py                # Generating mixed samples during training
│   ├── utils/
│       └── data_loader.py               # Downstream dataset loader
├── dummy_data/                          # Example dataset layout
├── generator/
│   ├── components/                      # VQ-VAE, quantizers, discriminator, and heads
│   ├── models/out_models/               # Saved generator checkpoints
│   ├── utils/                           # Data loading, losses, and helpers for vqvae
│   └── train_vq_vae.py                  # Generator training script
├── mixer/
│   └── LatentMixupTransform.py          # Latent-space mixing strategies
├── .gitignore
├── config.yaml                          # Configs for generator training and online/offline augmentation
└── README.md
```

## Installation
```python
conda env create -f ddpm_dismix.yml
```

## Dataset Preparation
Organise your dataset following the structure in [`./dummy_data`](./dummy_data).

**The `train.csv` file supports two label formats:**

Multi-rater labels

```csv
path, gt(use label mode), votes
<image_path>,2,"[2, 2, 2, 1, 2]"
```
Single-label data (noisy or clean labels)
```csv
path, gt(use the availabel label), votes(same as gt in brackets)
<image_path>,3,"[3]"
```

**The `test.csv` formatted as:**
```csv
path, gt(use ground truth)
<image_path>,2
```

## Two-step Use of DisMix

### Step 1: Train the VQ-VAE
Train the DisMix generator backbone using `generator/train_vq_vae.py`.

- Pass the required training parameters through command-line arguments.
- Configure the dataset loaders in `generator/utils/data_loader.py` to match your dataset.
- Custom light-weight data augmentations can be used during VQ-VAE training. Ensure the corresponding inference-time transformations are applied in `__set_vq_transforms()` in `mixer/LatentMixupTransform.py` when generating mixed samples.

After training, use [`./generator/validator/validator.py`](./generator/validator/validator.py) script to evaluate checkpoints and identify the best to use in downstream tasks.

<hr>

### Step 2: Using DisMix for Data Augmentation

Customise [`./downstream/utils/data_loader.py`](./downstream/utils/data_loader.py) to your dataset.

The [`./mixer/LatentMixupTransform.py`](./mixer/LatentMixupTransform.py) provides the core image-mixing functionality and supports two augmentation options.

<hr>

#### Option 1: Offline Augmentation

Generate mixed samples before downstream model training. This approach does not require modifications to your existing training pipeline.

Use [`./downstream/offline_augmentation/offline_mixup.py`](./downstream/offline_augmentation/offline_mixup.py) to generate mixed images along with their corresponding soft labels.

The generated samples are saved in the `mixed_images/` directory, together with a CSV file containing the soft labels.


#### Option 2: Online Augmentation

Generate mixed samples dynamically during downstream model training.

The `LatentMixupTransform` class integrates DisMix into your existing image transformation pipeline, applying your original transformations alongside image mixing from DisMix.

See [`./downstream/online_augmentation/`](./downstream/online_augmentation/) for a complete implementation example. A simplified usage example is shown below:

```python
# Define your default training transforms
transforms_train = transforms.Compose([
    transforms.Resize((256, 256)),
    # Add other transforms
])

# Wrap your transforms with DisMix
mixup_transform = LatentMixupTransform(
    base_transforms=transforms_train,
    # Add other parameters
)

# Initialise the downstream training dataset
trainset = Dataset_For_Downstream(
    root_dir="../dummy_data/",
    isTrain=True,
    transform=mixup_transform
)
```
<hr>

```
@inproceedings{
  pitawela2026dismix,
  title={DisMix: Generating Order-Aware Mixup Augmentations for Robust Medical Image Classification},
  author={Dileepa Pitawela and Gustavo Carneiro and Hsiang-Ting Chen},
  booktitle={The Third Workshop on GenAI for Health: Agentic Systems, Clinical Trust, and Future Potential},
  year={2026},
  url={https://openreview.net/forum?id=iAQeYhwVxI}
}
```