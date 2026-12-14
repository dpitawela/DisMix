
import random
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms

from generator.components.disc import MultiTaskPatchDisc
from generator.components.vq_vae import VQ_VAE_COND
from generator.utils import utils
from generator.utils.pretrained_model_loader import load_model

class LatentMixupTransform:
    def __init__(self, base_transforms, p, allowed_pairs, path_ops, num_classes, aug_type, device):
        """
        Initialize the latent mixup transform and load its trained models.

        Args:
            base_transforms: Image transform pipeline applied by the dataset after
                mixing (or when an image is left unchanged).
            p: Probability that the dataset attempts a mix for an eligible image.
            allowed_pairs: Iterable of class pairs that may be mixed; pairs
                are accepted in either order.
            path_ops: Two-part model path: experiment name and checkpoint suffix
                (for example, ``["experiment_1", "last"]``).
            num_classes: Number of classes used by the VQ-VAE and discriminator.
            aug_type: Enabled mix strategies: ``ord_mix``, ``nord_mix``, ``swap``,
                ``switch_mix``, or ``all``.
            device: Device on which to run the loaded models and tensors.
        """
        self.base_transforms = base_transforms
        self.p = p
        self.device = device
        self.num_classes = num_classes
        
        # mapping augmentations
        self.aug_type, self.aug_prob_map = self.__augtype_map(aug_type)
        print("AUG TYPE:", self.aug_type.keys(), "AUG PROB:", self.p)
        print("AUG TYPE PROB MAP:", self.aug_prob_map)

        # load models for mixup
        self.vq_vae = VQ_VAE_COND(numClasses=num_classes).eval().to(device=device)
        self.disc = MultiTaskPatchDisc(num_classes=num_classes, im_channels=3).eval().to(device=device)

        load_model(model=self.vq_vae, path=f"../generator/models/out_models/{path_ops[0]}/vq_vae_{path_ops[1]}")
        load_model(model=self.disc, path=f"../generator/models/out_models/{path_ops[0]}/discriminator_{path_ops[1]}")

        # defining mixup related transforms (specific for above models)
        self.transforms, self.inv_transform  = self.__set_vq_transforms()

        # pair lookup
        self.lookup = self.__build_pair_lookup(allowed_pairs)

    def __augtype_map(self, aug_type):
        aug_map = {}
        if "all" in aug_type or "ord_mix" in aug_type:
            aug_map["ord_mix"] = "try_ord_mix"
        if "all" in aug_type or "nord_mix" in aug_type:
            aug_map["nord_mix"] = "try_nord_mix"
        if "all" in aug_type or "swap" in aug_type:
            aug_map["swap"] = "try_ord_swap"
        if "all" in aug_type or "switch_mix" in aug_type:
            aug_map["switch_mix"] = "try_switch_mix"

        # can set augmentation probabilities if needed
        aug_prob_map = {
            "ord_mix": 0.25,
            "nord_mix": 0.25,
            "swap": 0.25,
            "switch_mix": 0.25
        }
        
        return aug_map, aug_prob_map

    def __set_vq_transforms(self):
        # Match the VQ-VAE's expected 256px, [-1, 1] input; invert this for output images.
        test_transforms = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Lambda(lambda x: (x * 2) - 1),
            transforms.Lambda(lambda x: x.unsqueeze(0))
        ])
        
        test_inv_transform = transforms.Compose([
            transforms.Lambda(lambda x: x.squeeze(0)),
            transforms.Lambda(lambda x: (x + 1) / 2),
            transforms.Lambda(lambda x: torch.clamp(x, -1., 1.)),
            transforms.ToPILImage()
        ])

        return test_transforms, test_inv_transform
    
    def __build_pair_lookup(self, allowed_pairs):
        lookup = defaultdict(set)
        # Treat each allowed pair as valid in either order.
        for a, b in allowed_pairs:
            lookup[a].add(b)
            lookup[b].add(a)
        return lookup

    def switch(self, x1, l1_idx, l2_mode, soft_lbl):
        x1 = self.transforms(x1).to(self.device)
        l2_pseudo_votes = np.array([[l2_mode] * 10])
        l2_soft_prog = utils.get_soft_progressive_labels(l2_pseudo_votes, num_classes=self.num_classes).astype(np.float32)

        switched_img, _, isGood = self.__grade_switch(x1, l2_mode, torch.from_numpy(l2_soft_prog).to(device=self.device))
        if not isGood:
            return self.inv_transform(x1), soft_lbl[l1_idx]

        l2_soft = utils.get_soft_labels(l2_pseudo_votes, num_classes=self.num_classes)[0]
        return switched_img, l2_soft
    
    def mix(self, x1, x2, l1_idx, l2_idx, soft_lbl, soft_prog, lbl_modes):
        # print("====Start====")
        x1, x2 = self.transforms(x1).to(self.device), self.transforms(x2).to(self.device)
        l1_soft_prog = torch.from_numpy(soft_prog[l1_idx]).unsqueeze(0).to(self.device)
        l2_soft_prog = torch.from_numpy(soft_prog[l2_idx]).unsqueeze(0).to(self.device)
        l1_mode, l2_mode = int(lbl_modes[l1_idx]), int(lbl_modes[l2_idx])
        try_more_augs = True

        # mixing image proportions
        (x1_nord, x1_ord), _ =  self.__get_features(x1, l1_soft_prog)
        (x2_nord, x2_ord), _ =  self.__get_features(x2, l2_soft_prog)

        def try_ord_mix():
            mixed_img, alphas, isGood = self.__ord_mix((x1_nord, x1_ord), (x2_nord, x2_ord), (l1_mode, l2_mode))
            return mixed_img, alphas, isGood
        
        def try_nord_mix():
            mixed_img, alphas, isGood = self.__nord_mix((x1_nord, x1_ord), (x2_nord, x2_ord), (l1_mode, l2_mode))
            return mixed_img, alphas, isGood

        def try_ord_swap():
            mixed_img, alphas, isGood = self.__ord_swap((x1_nord, x1_ord), (x2_nord, x2_ord), (l1_mode, l2_mode))
            return mixed_img, alphas, isGood
        
        def try_switch_mix():
            mixed_img, alphas, isGood = self.__switch_mix(x1=x1, x2=x2, x1_feat=(x1_nord, x1_ord), x2_feat=(x2_nord, x2_ord), lbl_modes=(l1_mode, l2_mode), lbl_soft_prog=(l1_soft_prog, l2_soft_prog))
            return mixed_img, alphas, isGood

        # shuffeling and choosing augs in different orders.
        rand_augs = random.sample(list(self.aug_type.keys()), k=len(self.aug_type))
        for aug_type in rand_augs:
            if try_more_augs:
                mixed_img, alphas, isGood = locals()[self.aug_type[aug_type]]()  # Call the corresponding inner method
                # Try another augmentation only when this candidate fails validation.
                try_more_augs = not isGood

        if not isGood:
            # if mixeup img is not good, returns x1 and its l1 soft label
            return self.inv_transform(x1), soft_lbl[l1_idx]

        alpha, inv_alpha = alphas
        # creating a new soft label for downstream task
        mix_l = np.zeros(self.num_classes).astype(np.float32)
        mix_l[l1_mode], mix_l[l2_mode] = alpha, inv_alpha
        
        # print(l1_mode, l2_mode, alphas, mix_l)
        return mixed_img, mix_l

    def __switch_mix(self, x1, x2, x1_feat, x2_feat, lbl_modes, lbl_soft_prog):
        x1_nord, x1_ord = x1_feat
        x2_nord, x2_ord = x2_feat
        l1_mode, l2_mode = lbl_modes
        l1_soft_prog, l2_soft_prog = lbl_soft_prog
        
        mixed_img, alphas = None, None
        # try to switch x1 ord to x2 ord else try vise versa
        _, _, isGood, switched_feat = self.__grade_switch(x1=x1, l2_mode=l2_mode, l2_soft_prog=l2_soft_prog, return_features=True)
        if isGood:
            mixed_img, alphas, isGood = self.__ord_mix((x1_nord, x1_ord), (switched_feat[0], switched_feat[1]), (l1_mode, l2_mode))

        if not isGood:
            _, _, isGood, switched_feat = self.__grade_switch(x1=x2, l2_mode=l1_mode, l2_soft_prog=l1_soft_prog, return_features=True)
            if isGood:
                mixed_img, alphas, isGood = self.__ord_mix((switched_feat[0], switched_feat[1]), (x2_nord, x2_ord), (l1_mode, l2_mode))
        return mixed_img, alphas, isGood


    def __grade_switch(self, x1, l2_mode, l2_soft_prog, return_features=False):
        # getting ord features after switching
        (x1_nord, x1_switched_ord), _ =  self.__get_features(x1, l2_soft_prog)
        
        # generating a new image
        switched_img = self.__generate(nord_dec_in=x1_nord, ord_dec_in=x1_switched_ord)
        alpha, inv_alpha = 0.0, 1.0 # indicative only, this is used in "all" option of mix, never at any other place

        # check if switched img is good
        isGood = self.__check_generated_img_label(swapped_img=switched_img, expected_lbl=l2_mode)
        if isGood:
            switched_img = self.inv_transform(switched_img)
        
        if return_features: # for switch_mix
            return switched_img, (alpha, inv_alpha), isGood, (x1_nord, x1_switched_ord)
        return switched_img, (alpha, inv_alpha), isGood

    def __ord_swap(self, x1_feat, x2_feat, lbl_modes):
        x1_nord, x1_ord = x1_feat
        x2_nord, x2_ord = x2_feat
        l1_mode, l2_mode = lbl_modes

        # 1st swap: add x2 ord to x1
        swapped_img = self.__generate(nord_dec_in=x1_nord, ord_dec_in=x2_ord)
        alpha, inv_alpha = 0.0, 1.0
        isGood = self.__check_generated_img_label(swapped_img, expected_lbl=l2_mode)
        
        if not isGood: # if 1st swap is not good
            # 2nd swap: add x1 ord to x2
            swapped_img = self.__generate(nord_dec_in=x2_nord, ord_dec_in=x1_ord)
            alpha, inv_alpha = 1.0, 0.0

            # check if the 2nd swap is good
            isGood = self.__check_generated_img_label(swapped_img, expected_lbl=l1_mode)
        
        if isGood: # if either of the tries worked         
            swapped_img = self.inv_transform(swapped_img)
        
        return swapped_img, (alpha, inv_alpha), isGood
        
    def __ord_mix(self, x1_feat, x2_feat, lbl_modes):
        x1_nord, x1_ord = x1_feat
        x2_nord, x2_ord = x2_feat
        l1_mode, l2_mode = lbl_modes

        for _ in range(2):
            # randomly choosing nord feat. of which image to use for mixing
            nord_feat_tomix = x1_nord if random.random()>0.5 else x2_nord

            # mix proportion [0.1, 0.9]
            alpha = round(np.random.uniform(0.1, 0.9), 1) # mix proportion [0.1, 0.9]
            inv_alpha = round(1.0-alpha, 1)

            mixed_img = self.__generate(nord_dec_in=nord_feat_tomix, ord_dec_in=alpha* x1_ord + inv_alpha* x2_ord)
            isGood = self.__check_mixed_img(mixed_img, (l1_mode, l2_mode), (alpha, inv_alpha))

            if isGood:                
                mixed_img = self.inv_transform(mixed_img)
                break

        return mixed_img, (alpha, inv_alpha), isGood
    
    def __nord_mix(self, x1_feat, x2_feat, lbl_modes):
        x1_nord, x1_ord = x1_feat
        x2_nord, x2_ord = x2_feat
        l1_mode, l2_mode = lbl_modes

        for _ in range(2):
            # randomly choosing ord feat. of which image to use
            if random.random()>0.5:
                ord_feat_tomix = x1_ord
                alpha, inv_alpha = 1.0, 0.0
                expected_lbl = l1_mode
            else: 
                ord_feat_tomix = x2_ord
                alpha, inv_alpha = 0.0, 1.0
                expected_lbl = l2_mode

            # mix proportion [0.1, 0.9]
            beta = round(np.random.uniform(0.1, 0.9), 1) # mix proportion [0.1, 0.9]
            inv_beta = round(1.0-beta, 1)

            nord_mixed_img = self.__generate(nord_dec_in=beta* x1_nord + inv_beta* x2_nord, ord_dec_in=ord_feat_tomix)
            isGood = self.__check_generated_img_label(nord_mixed_img, expected_lbl=expected_lbl)

            if isGood:                
                nord_mixed_img = self.inv_transform(nord_mixed_img)
                break

        return nord_mixed_img, (alpha, inv_alpha), isGood
    
    def __check_mixed_img(self, mixed_img, lbl_modes, alphas):
        l1_mode, l2_mode = lbl_modes
        alpha, inv_alpha = alphas
        min_lbl = np.min([l1_mode, l2_mode])

        # Use the discriminator's ordinal scores to reject mixes inconsistent with
        # the mixed label proportions.
        pred_label = self.__classify_disc(mixed_img)

        # pseudo label is only created to sanity check the generated image with below conditions
        pseudo_lbl = [[l1_mode] * int(alpha*10) + [l2_mode]* int(inv_alpha*10)]
        pseudo_prog_lbl = utils.get_soft_progressive_labels(pseudo_lbl, self.num_classes)[0]

        # if up to and including the min class is higher than 0.5 and after the max class is less than 0.4
        cond1 = torch.all(pred_label[:min_lbl] > 0.5) and torch.all(pred_label[min_lbl+1:] < 0.4)

        # if max class is above 0.5 if mixed proportion is above 0.5 else below (but not less than 0.1)
        cond2 = pred_label[min_lbl] >= 0.5 if pseudo_prog_lbl[min_lbl] >= 0.5 else pred_label[min_lbl] < 0.5 and pred_label[min_lbl] > 0.1
        return cond1 and cond2

    def __check_generated_img_label(self, swapped_img, expected_lbl):
        pred_label = self.__classify_disc(swapped_img)

        # if up to and including expected class is higher than 0.5 and after is less than 0.4
        cond1 = torch.all(pred_label[:expected_lbl] > 0.5) and torch.all(pred_label[expected_lbl:] < 0.3)
        return cond1
    
    def __get_features(self, x, class_label):
        '''
        pass an image tensor and get nord/ord features
        '''
        # Augmentation is inference-only
        with torch.no_grad():
            enc_out = self.vq_vae.encode(x)
            nord_dec_in, _, _, nord_z = self.vq_vae.nord_quantizer(enc_out)
            ord_dec_in, _, _, ord_z = self.vq_vae.ord_quantizer(enc_out, class_label)

            return (nord_dec_in, ord_dec_in), (nord_z, ord_z)
        
    def __generate(self, nord_dec_in, ord_dec_in):
        with torch.no_grad():
            dec_out = self.vq_vae.decode(nord_dec_in + ord_dec_in)
            return dec_out

    def __classify_disc(self,img):
        with torch.no_grad():
            pred = self.disc(img)
            return F.sigmoid(pred[1]).round(decimals=3)[0]
