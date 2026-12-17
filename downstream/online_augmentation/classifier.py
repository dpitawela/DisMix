import argparse
import json
import sys

sys.path.append('../')
sys.path.append('../../')

import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from torchvision import models, transforms

from mixer.LatentMixupTransform import LatentMixupTransform as LatentMixupTransform
from utils.data_loader import Dataset_CLS
from utils.losses import SoftCrossEntropyLoss
from utils.utils import saveModel


################ Training Config ################

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

with open("../../config.yaml", "r") as f:
    config = yaml.safe_load(f)

mixup_aug_type = config["mixup_aug_type"]
allowed_pairs = config["allowed_pairs"]
num_classes = config["num_classes"]
experiment = config["experiment"]
checkpoint = config["checkpoint"]
epochs = config["downstream_epochs"]
mix_prob = config["mix_prob"]

transforms_train = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ])

transforms_test = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor()
    ])

################ Using generator to online mixing ################

# your default image transforms can be passed as base transforms
mixup_transform = LatentMixupTransform(base_transforms=transforms_train, p=mix_prob, allowed_pairs=allowed_pairs, 
                                       path_ops=[experiment, checkpoint], num_classes=num_classes, aug_type=mixup_aug_type, device=device)

################ Dataset ################
trainset = Dataset_CLS(root_dir="../../dummy_data/", isTrain=True, num_classes=num_classes, transform=mixup_transform)
testset = Dataset_CLS(root_dir="../../dummy_data/", isTrain=False, num_classes=num_classes, transform=transforms_test)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=64, shuffle=True, num_workers=0)
testloader = torch.utils.data.DataLoader(testset, batch_size=64, shuffle=True, num_workers=0)


################ Downstream Model ################
class Your_Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.oriModel = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.oriModel.fc = nn.Linear(in_features=2048, out_features=num_classes, bias=True)

    def forward(self, x):
        out = self.oriModel(x)
        return out
    
your_model = Your_Model().to(device)
for param in your_model.parameters():
    param.requires_grad = True

experiment_name = "Downstream_Experiment1_{}_{}".format(mixup_aug_type, mix_prob)
writer = SummaryWriter('./logs/{}'.format(experiment_name))

# Use a loss of your choice that can work with soft labels
your_criterion = SoftCrossEntropyLoss()
your_optimizer = optim.Adam(your_model.parameters())
global_step = 0.0

################ Training Loop ################

EPOCHS = epochs
for e in range(EPOCHS):
    for i, (imgs, labels) in enumerate(trainloader):
        your_model.train()
        imgs = imgs.to(device)
        labels = labels.to(device)
        
        your_optimizer.zero_grad()
        dec_output = your_model(imgs)
        
        loss = your_criterion(dec_output, labels)
        
        loss.backward()
        your_optimizer.step()

        running_loss = loss.item()
        preds = torch.argmax(dec_output, 1)

        running_acc = torch.sum(preds == labels.argmax(dim=1).data).item() / len(labels)
        print("epoch:{}, batch:{}, loss:{}, acc:{}".format(e+1, i+1, running_loss, running_acc))
        global_step += 1
    

    saveModel(your_model, experiment_name, include_date=False)

    writer.flush()
