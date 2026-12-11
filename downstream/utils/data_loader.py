import torch, os, ast, random, sys, pandas as pd, numpy as np
from PIL import Image
from scipy import stats

from utils.utils import get_soft_labels, get_soft_progressive_labels

class Dataset_CLS(torch.utils.data.Dataset):
    '''
    Dataset for loading ./dummy data for downstream training. Customise as needed.
    Important: get_image_paths_and_labels(), __getItemForMix() and __getItem() methods are important
    '''
    
    def __init__(self, root_dir, isTrain, transform=None):
        self.num_classes = 5
        self.isTrain = isTrain
        self.root_dir = root_dir
        self.transform = transform
        self.label_dir = 'labels/train.csv' if self.isTrain else 'labels/test.csv'

        if self.isTrain:
            self.image_paths, self.soft_labels, self.soft_prog, self.label_modes, self.votes = self.get_image_paths_and_labels()
        else:
            self.image_paths, self.labels = self.get_image_paths_and_labels()

    def get_image_paths_and_labels(self):
        label_file = pd.read_csv(os.path.join(self.root_dir, self.label_dir)) # labels file
        image_paths = np.array(self.root_dir + label_file['path'])

        if self.isTrain:
            votes = label_file['votes'].apply(lambda x: np.array(ast.literal_eval(x))).to_numpy()

            soft_labels = get_soft_labels(votes, num_classes=self.num_classes)
            soft_labels = np.array(soft_labels).astype(np.float32)
            
            soft_prog_labels = get_soft_progressive_labels(votes, num_classes=self.num_classes)
            soft_prog_labels = np.array(soft_prog_labels).astype(np.float32)

            votes = np.stack(votes).astype(np.float32)
            vote_modes = stats.mode(votes, axis=1)[0].astype(np.float32)
            return image_paths, soft_labels, soft_prog_labels, vote_modes, votes
        else:
            labels = np.array(label_file['gt']).astype(np.float32)
            return image_paths, labels
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, l1_idx):
        return self._getitem(l1_idx)
    
    def __getItemForMix(self, l1_mode):
        label_to_mix = random.choice(list(self.transform.lookup[l1_mode])) # from allowed pairs
        indices = np.where(label_to_mix == self.label_modes)[0]
        l2_idx = random.choice(indices)

        x2 = self.images[l2_idx] if hasattr(self, 'images') else Image.open(self.image_paths[l2_idx]).convert('RGB')
        return x2, l2_idx # im2 and its index

    # this method supports data loading for this class as well as for downstream dataset classes
    def _getitem(self, l1_idx):
        x1 =  self.images[l1_idx] if hasattr(self, 'images') else Image.open(self.image_paths[l1_idx]).convert('RGB')

        if self.isTrain: # if training
            l1_soft = self.soft_labels[l1_idx] # soft label
            if self.transform:
                l1_mode = self.label_modes[l1_idx]
                
                if round(random.random(), 1) < self.transform.p and l1_mode in self.transform.lookup: # trying to mix
                    x2, l2_idx = self.__getItemForMix(l1_mode)
                    x_mix, l_mix = self.transform.mix(x1, x2, l1_idx, l2_idx, self.soft_labels, self.soft_prog, self.label_modes)
                    image, label = x_mix, l_mix

                else: # if did not mix
                    image, label = x1, l1_soft
                
                # applying other transforms regardless of mixed
                image = self.transform.base_transforms(image)
            else: # no transforms
                image, label = x1, l1_soft
        
        else: # if testing: img and ground truth
            image, label = self.transform(x1) if self.transform else x1, self.labels[l1_idx]

        return image, label
