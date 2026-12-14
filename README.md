# DisMix: Generating Order-Aware Mixup Augmentations for Robust Medical Image Classification (GenAI for Health Workshop, NeurIPS 2026)
<a href="https://openreview.net/forum?id=iAQeYhwVxI">
  <img src="./assets/neurips_logo.jpg" alt="NeurIPS Logo" width="50"/>
</a>
<a href="https://openreview.net/pdf?id=iAQeYhwVxI">
  <img src="./assets/pdf_logo.jpg" alt="PDF Logo" width="50"/>
</a>
<a href="https://arxiv.org/abs/2608.04652">
  <img src="./assets/arxiv_logo.jpg" alt="Arxiv Logo" width="50"/>
</a>

Code is being uploaded..! Stay tuned 📻

## Overview

DisMix is a data augmentation method for ordinal images. 
It disentangles ordinal and non-ordinal features, enabling the controlled mixing of those features for generating order-aware mixed images.

DisMix supports,
- Clean, Noisy and Multi-rater noisy labels.
- Both offline and online augmentation.

Repository structure:
`<to_do>`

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

## Steps to Use DisMix

### Step 1: Train the VQ-VAE
Use `train_vq_vae.py` to train the generator backbone.
Be sure to set the dataloaders for your dataset and pass command line arguments.

We provide a script to determine what checkpoint to use for downstream tasks.

### Step 2: Apply DisMix for Data Augmentation

**Option 1: For offline augmentation**


**Option 2: For online augmentation**

