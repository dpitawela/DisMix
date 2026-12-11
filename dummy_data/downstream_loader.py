import torch, os, ast, random, sys, pandas as pd, numpy as np
from PIL import Image
from scipy import stats

# sys.path.append('../../')
from disentangler.utils import utils

class IDRIDDataset_SL(torch.utils.data.Dataset):
    def __init__(self, root_dir, isTrain, mix_root_dir=None, transform=None, noise_level=None):
        self.num_classes = 5
        self.isTrain = isTrain
        self.root_dir = root_dir
        self.mix_root_dir = mix_root_dir
        self.transform = transform
        self.label_dir = 'labels/idrid_votes_train_{}.csv'.format(noise_level) if self.isTrain else 'labels/idrid_test.csv'

        if self.isTrain:
            self.image_paths, self.soft_labels, self.soft_prog, self.label_modes, self.votes = self.get_image_paths_and_labels()
            if self.mix_root_dir is not None: # adding mixed images too
                self.transform.lookup.clear()
                self.image_paths, self.soft_labels, self.soft_prog, self.label_modes, self.votes = self.include_mixup_image_paths_and_labels()
                self.transform.p = 0.0
        else:
            self.image_paths, self.labels = self.get_image_paths_and_labels()
        self.images = self.load_images()

    def get_image_paths_and_labels(self):
        label_file = pd.read_csv(os.path.join(self.root_dir, self.label_dir)) # labels file
        image_paths = np.array(self.root_dir + label_file['path'])

        if self.isTrain:
            votes = label_file['votes'].apply(lambda x: np.array(ast.literal_eval(x))).to_numpy()

            soft_labels = utils.get_soft_labels(votes, num_classes=self.num_classes)
            soft_labels = np.array(soft_labels).astype(np.float32)
            
            soft_prog_labels = utils.get_soft_progressive_labels(votes, num_classes=self.num_classes)
            soft_prog_labels = np.array(soft_prog_labels).astype(np.float32)

            votes = np.stack(votes).astype(np.float32)
            vote_modes = stats.mode(votes, axis=1)[0].astype(np.float32)
            return image_paths, soft_labels, soft_prog_labels, vote_modes, votes
        else:
            labels = np.array(label_file['gt']).astype(np.float32)
            return image_paths, labels

    def include_mixup_image_paths_and_labels(self):
        # getting image paths of mixed images
        mix_label_file = pd.read_csv(os.path.join(self.mix_root_dir, "mix_labels.csv"))
        mix_label_file = mix_label_file.sample(frac=self.transform.p)
        mix_image_paths = np.array(self.mix_root_dir + mix_label_file['filename'])

        # getting soft labels of mixed images
        mix_soft_labels = mix_label_file['label'].apply(lambda x: np.array(ast.literal_eval(x))).to_numpy()
        mix_soft_labels = np.stack(mix_soft_labels).astype(np.float32)
        mix_modes = np.argmax(mix_soft_labels, axis=1).astype(np.float32)

        # concatenating both ori and mix image paths and labels
        all_paths = np.concatenate((self.image_paths, mix_image_paths))
        all_soft_labels = np.concatenate((self.soft_labels, mix_soft_labels))
        all_modes = np.concatenate((self.label_modes, mix_modes))
        return all_paths, all_soft_labels, None, all_modes, None
    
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
        
        # return image, utils.soft_to_soft_ordinal(label) if self.isTrain else label (eccv rebut for pass soft ord label to downstream)
        return image, label

    def load_images(self):
        images = []
        for img_path in self.image_paths:
            try:
                image = Image.open(img_path).convert('RGB')
                if self.isTrain:
                    image = self.transform.base_transforms.transforms[0](image) # resizing is performed to save RAM space
                else:
                    image = self.transform.transforms[0](image) # resizing is performed to save RAM space
                images.append(image)
            except Exception as e:
                print(e, img_path)
        return images
