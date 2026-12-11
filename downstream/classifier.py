
import sys, argparse, torch, torch.nn as nn, torch.optim as optim, json
from torchvision import transforms, models
from torch.utils.tensorboard import SummaryWriter


sys.path.append('../')
from utils.data_loader import Dataset_CLS
from mixer.LatentMixupTransform import LatentMixupTransform as LatentMixupTransform
from utils.losses import SoftCrossEntropyLoss
from utils.utils import saveModel


################ Training Config ################

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
parser = argparse.ArgumentParser(description='mixer config')
parser.add_argument('--mix_prob', default=0.5, type=float, help='Mix probability between 0 and 1')
parser.add_argument('--mixup_aug_type', default=["all"], nargs='+', choices=["ord_mix", "nord_mix", "switch_mix", "swap", "all"])
parser.add_argument("--allowed_pairs", type=json.loads, default=[[1,2]], help="Allowed class pairs to mix. eg:[[1,2], [3,4]]")
parser.add_argument("--num_classes", type=int, default=5, help="Number of classes in the dataset")
parser.add_argument("--epochs", type=int, default=5, help="Number of epochs for downstream model")
args = parser.parse_args()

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
mixup_transform = LatentMixupTransform(base_transforms=transforms_train, p=args.mix_prob, allowed_pairs=args.allowed_pairs, 
                                       path_ops=['experiment_1', 'last'], num_classes=args.num_classes, aug_type=args.mixup_aug_type, device=device)

################ Dataset ################
trainset = Dataset_CLS(root_dir="../dummy_data/", isTrain=True, transform=mixup_transform)
testset = Dataset_CLS(root_dir="../dummy_data/", isTrain=False, transform=transforms_test)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=64, shuffle=True, num_workers=0)
testloader = torch.utils.data.DataLoader(testset, batch_size=64, shuffle=True, num_workers=0)


################ Downstream Model ################
class Your_Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.oriModel = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.oriModel.fc = nn.Linear(in_features=2048, out_features=args.num_classes, bias=True)

    def forward(self, x):
        out = self.oriModel(x)
        return out
    
model = Your_Model().to(device)
for param in model.parameters():
    param.requires_grad = True

experiment_name = "Your_Model_{}_{}".format(args.mixup_aug_type, args.mix_prob)
writer = SummaryWriter('./logs/{}'.format(experiment_name))

global_step = 0.0

cls_criterion = SoftCrossEntropyLoss()
optimizer = optim.Adam(model.parameters())

################ Training Loop ################

EPOCHS = args.epochs
for e in range(EPOCHS):
    for i, (imgs, labels) in enumerate(trainloader):
        model.train()
        imgs = imgs.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        dec_output = model(imgs)
        
        loss = cls_criterion(dec_output, labels)
        
        loss.backward()
        optimizer.step()

        running_loss = loss.item()
        preds = torch.argmax(dec_output, 1)

        running_acc = torch.sum(preds == labels.argmax(dim=1).data).item() / len(labels)
        print("epoch:{}, batch:{}, loss:{}, acc:{}".format(e+1, i+1, running_loss, running_acc))
        global_step += 1
    

    saveModel(model, experiment_name, include_date=False)

    writer.flush()
