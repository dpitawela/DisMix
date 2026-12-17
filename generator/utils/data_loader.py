from torchvision import transforms
from torch.utils.data import DataLoader
import torch, os, ast, pandas as pd, numpy as np

from scipy import stats
from PIL import Image
from utils import utils


class Dataset_VQ(torch.utils.data.Dataset):
    '''
    Dataset for loading ./dummy data for vq vae training. Customise as needed.
    Important: getting vote modes and soft progressive labels in get_image_paths_and_labels() method
    '''
    def __init__(self, root_dir, isTrain, num_classes, transform=None):
        self.num_classes = num_classes
        self.isTrain = isTrain
        self.root_dir = root_dir
        self.transform = transform
        self.label_dir = 'labels/train.csv' if self.isTrain else 'labels/test.csv'

        if self.isTrain:
            self.image_paths, self.labels, self.label_modes = self.get_image_paths_and_labels()
        else:
            self.image_paths, self.labels = self.get_image_paths_and_labels()

    def get_image_paths_and_labels(self):
            label_file = pd.read_csv(os.path.join(self.root_dir, self.label_dir)) # labels file
            image_paths = np.array(self.root_dir + label_file['path'])

            if self.isTrain:
                votes = label_file['votes'].apply(lambda x: np.array(ast.literal_eval(x))).to_numpy()
                soft_prog_labels = utils.get_soft_progressive_labels(votes, num_classes=self.num_classes)
                labels = np.array(soft_prog_labels).astype(np.float32)

                votes = np.stack(votes).astype(np.float32)
                vote_modes = stats.mode(votes, axis=1)[0].astype(np.float32)
                return image_paths, labels, vote_modes
            else:
                labels = np.array(label_file['gt']).astype(np.float32)
                return image_paths, labels

    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image =  Image.open(self.image_paths[idx]).convert('RGB')
        if self.transform:
            image = self.transform(image)
        # if train --> image and soft progressive labels
        # if test --> image and ground truth
        return image, self.labels[idx] 


def load_data(num_classes):
    '''
        Loading data for vq-vae training
    '''

    # Feel free to use transforms related to the dataset
    # Do not apply heavy transforms (keep the probability low) to reduce drift in self-supervision.
    transforms_train = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomApply([transforms.RandomRotation(degrees=(-20, 20))], p=0.2),
        transforms.RandomHorizontalFlip(p=0.2),
        transforms.RandomVerticalFlip(p=0.2),

        transforms.ToTensor(),
        transforms.Lambda(lambda x: (x * 2) - 1)
    ])

    # Although test transforms are not used in train_vq_vae.py, use these in
    # __set_vq_transforms() in LatentMixupTransform.py when generating images.
    transforms_test = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Lambda(lambda x: (x * 2) - 1)
    ])

    trainset = Dataset_VQ(root_dir="../dummy_data/", isTrain=True, num_classes=num_classes, transform=transforms_train)
    testset = Dataset_VQ(root_dir="../dummy_data/", isTrain=False, num_classes=num_classes, transform=transforms_test)

    trainloader = DataLoader(trainset, batch_size=6, shuffle=True, num_workers=4)
    testloader = DataLoader(testset, batch_size=64, shuffle=False, num_workers=4)

    return trainloader, testloader
