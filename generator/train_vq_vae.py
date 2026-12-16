import os
import sys
import argparse

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
sys.path.append("../")

import torch
from torch.optim import Adam
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from lpips.lpips import LPIPS

from components.alpha_model import AlphaModel
from components.disc import MultiTaskPatchDisc
from components.grad_reversal import grad_reverse
from components.linear_heads import MiddleHead
from components.vq_vae import VQ_VAE_COND

from utils.data_loader import load_data
from utils.losses import OrthogonalityLoss, SoftOrdinalRegressionLoss
from utils.pretrained_model_loader import load_model, load_pretrain_vqvae
from utils.utils import saveModels

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

################################### Training Params ######################################

def parse_args():
    parser = argparse.ArgumentParser(description="Training configuration")
    
    parser.add_argument("--num_epochs", type=int, default=1, help="Number of training epochs")
    parser.add_argument("--disc_start_step", type=int, default=5000, help="Step at which to start training the discriminator")
    parser.add_argument("--best_g_loss", type=float, default=1.0, help="Initial best generator loss")
    parser.add_argument("--num_classes", type=int, default=5, help="Number of classes")
    parser.add_argument("--experiment_name", type=str, default="experiment_1", help="Experiment name")
    parser.add_argument("--previous_step_count", type=int, default=0,
                        help="Step count from last run. Used for continue training logs in a subsequent training run.")
    return parser.parse_args()

args = parse_args()
num_epochs = args.num_epochs
disc_start_step = args.disc_start_step
best_g_loss = args.best_g_loss
num_classes = args.num_classes
experiment_name = args.experiment_name
step_count = args.previous_step_count

################################### Data Loading ######################################

# Load DataLoaders
train_loader, test_loader = load_data(num_classes=num_classes)

################################### Model Loading ######################################

# models
vq_vae = VQ_VAE_COND(num_classes).to(device=device)
lpips_model = LPIPS().eval().to(device)
discriminator = MultiTaskPatchDisc(num_classes=num_classes, im_channels=3).to(device)
alpha_model = AlphaModel().to(device)

# Heads
nord_head = MiddleHead(input_dim=4, num_classes=num_classes).to(device=device)
ord_head = MiddleHead(input_dim=4, num_classes=num_classes).to(device=device)

################################### Loading Pre-Trained ######################################

load_pretrain_vqvae(vq_vae=vq_vae)

################################### Loading Weights From Last Run ######################################

# Use to continue training from a checkpoint.
# Set '--previous_step_count' to last step of previous training to continue logs from that point.

# load_model(model=vq_vae, path=f"./models/out_models/{experiment_name}/vq_vae_last")
# load_model(model=discriminator, path=f"./models/out_models/{experiment_name}/discriminator_last")
# load_model(model=nord_head, path=f"./models/out_models/{experiment_name}/nord_head_last")
# load_model(model=ord_head, path=f"./models/out_models/{experiment_name}/ord_head_last")
# load_model(model=alpha_model, path=f"./models/out_models/{experiment_name}/alpha_model_last")

################################### Freezing Params ######################################

vq_vae.encoder.down.requires_grad_(False)
vq_vae.encoder.conv_in.requires_grad_(False)

################################### Losses ######################################

recon_criterion = torch.nn.MSELoss() # L1/L2 loss for Reconstruction
disc_criterion = torch.nn.MSELoss()
ord_criterion = SoftOrdinalRegressionLoss()
orthogonal_criterion = OrthogonalityLoss()

################################### Loggers ######################################

writer = SummaryWriter('./logs/{}'.format(experiment_name))

################################### Optims ######################################

optimizer_d_rf = Adam(list(discriminator.encoder.parameters()) + list(discriminator.real_fake_head.parameters()),
                   lr=1E-5, betas=(0.5, 0.999))

optimizer_d_cls = Adam(list(discriminator.encoder.parameters()) + list(discriminator.cls_head.parameters()),
                       lr=1E-5, betas=(0.5, 0.999))

optimizer_g = Adam(vq_vae.parameters(), lr=1E-5, betas=(0.5, 0.999))

optimizer_nord_head = Adam(list(vq_vae.encoder.parameters()) + list(vq_vae.nord_quantizer.parameters()) + list(nord_head.parameters()),
                           lr=1E-5, betas=(0.5, 0.999))

optimizer_ord_head = Adam(list(vq_vae.encoder.parameters()) + 
                          list(vq_vae.ord_quantizer.parameters()) + 
                          list(ord_head.parameters()),
                          lr=1E-5, betas=(0.5, 0.999))

optimizer_alpha = Adam(alpha_model.parameters(), lr=1E-5, betas=(0.5, 0.999))

################################### Training Loop ######################################

def main_loop():
    vq_vae.train()
    for im, label in tqdm(train_loader):
        optimizer_g.zero_grad()
        optimizer_d_rf.zero_grad()
        optimizer_d_cls.zero_grad()
        optimizer_nord_head.zero_grad()
        optimizer_ord_head.zero_grad()
        optimizer_alpha.zero_grad()

        global step_count 
        step_count += 1
        im = im.to(device=device)
        label = label.to(device=device)

        ###### Generator ######
        dec_output, dec_inputs, q_outs, quantize_losses = vq_vae(im, label)

        nord_quantize_losses = quantize_losses[0]
        ord_quantize_losses = quantize_losses[1]
        
        nord_dec_in = dec_inputs[0]
        ord_dec_in = dec_inputs[1]
        
        nord_q = q_outs[0]
        ord_q = q_outs[1]

        alphas = torch.softmax(alpha_model.alphas, dim=0)

        recon_loss = recon_criterion(dec_output, im) 
        nord_codebook_loss = alphas[0] * nord_quantize_losses['codebook_loss']
        nord_commitment_loss = alphas[1] * nord_quantize_losses['commitment_loss']

        ord_codebook_loss = alphas[2] * ord_quantize_losses['codebook_loss']
        ord_commitment_loss = alphas[3] * ord_quantize_losses['commitment_loss']
        g_loss = recon_loss

        lpips_loss = torch.mean(lpips_model(dec_output, im))
        g_loss += alphas[4] * lpips_loss

        if step_count > disc_start_step:
            discriminator.eval()
            disc_fake_pred, disc_fake_cls_pred = discriminator(dec_output)
            disc_fake_loss = disc_criterion(disc_fake_pred, 
                                            torch.ones(disc_fake_pred.shape, device=disc_fake_pred.device))
            disc_fake_cls_loss = ord_criterion(disc_fake_cls_pred, label)
            
            g_loss += (alphas[5] * disc_fake_loss) + (alphas[6] * disc_fake_cls_loss)
        g_loss.backward(retain_graph=True)
        ######################

        ###### Discriminator ######
        if step_count > disc_start_step:
            discriminator.train()
            fake = dec_output.detach()
            disc_fake_pred, _ = discriminator(fake)
            disc_real_pred, disc_real_cls_pred = discriminator(im)

            disc_fake_loss = disc_criterion(disc_fake_pred, 
                                            torch.zeros(disc_fake_pred.shape, device=disc_fake_pred.device))
            disc_real_loss = disc_criterion(disc_real_pred,
                                            torch.ones(disc_real_pred.shape, device=disc_real_pred.device))

            disc_real_cls_loss = alphas[7] * ord_criterion(disc_real_cls_pred, label)
            disc_real_cls_loss.backward(retain_graph=True)

            disc_loss = alphas[8] * (disc_fake_loss + disc_real_loss) / 2
            # disc_loss += disc_real_cls_loss
            disc_loss.backward(retain_graph=True)
        #######################
            if step_count%10 == 0:
                writer.add_scalar("Train/D/Fake_loss", disc_fake_loss, step_count)
                writer.add_scalar("Train/D/Real_loss", disc_real_loss, step_count)
                writer.add_scalar("Train/D/Real_Reg_Loss", disc_real_cls_loss, step_count)
                writer.add_scalar("Train/D/Overall_loss", disc_loss, step_count)
        
        ###### Non-Ordinal Head ######
        n_ord_pred = nord_head(grad_reverse(nord_dec_in), grad_reverse(nord_q))
        nord_head_reg_loss = alphas[9] * ord_criterion(n_ord_pred, label)
        nord_head_loss = nord_head_reg_loss + nord_codebook_loss + nord_commitment_loss
        nord_head_loss.backward(retain_graph=True)

        ###### Ordinal Head ######
        ord_pred = ord_head(ord_dec_in, ord_q)
        ord_head_reg_loss = alphas[10] * ord_criterion(ord_pred, label)
        ord_head_loss = ord_head_reg_loss + ord_codebook_loss + ord_commitment_loss
        ord_head_loss.backward(retain_graph=True)

        ###### Orthogonality ######
        orthogonal_loss = alphas[11] * orthogonal_criterion(ord_dec_in, nord_dec_in) + alphas[12] * orthogonal_criterion(ord_q, nord_q)
        orthogonal_loss.backward()
        
        optimizer_g.step()
        if step_count > disc_start_step:
            optimizer_d_rf.step()
            optimizer_d_cls.step()
        optimizer_nord_head.step()
        optimizer_ord_head.step()
        optimizer_alpha.step()

        if step_count % 10 == 0:
            writer.add_scalar("Train/NOrd_Head/Codebook_Loss", nord_codebook_loss, step_count)
            writer.add_scalar("Train/NOrd_Head/Commitment_Loss", nord_commitment_loss, step_count)
            writer.add_scalar("Train/NOrd_Head/Reg_Loss", nord_head_reg_loss, step_count)

            writer.add_scalar("Train/Ord_Head/Codebook_Loss", ord_codebook_loss, step_count)
            writer.add_scalar("Train/Ord_Head/Commitment_Loss", ord_commitment_loss, step_count)
            writer.add_scalar("Train/Ord_Head/Reg_Loss", ord_head_reg_loss, step_count)

            writer.add_scalar("Train/OrthogonalLoss", orthogonal_loss, step_count)

            writer.add_scalar("Train/G/Reconstruction_loss", recon_loss, step_count)
            writer.add_scalar("Train/G/LPIPS_loss", lpips_loss, step_count)
            writer.add_scalar("Train/G/Overall_loss", g_loss, step_count)


for epoch_idx in range(num_epochs):
    print(f"EPOCH {epoch_idx}:")
    main_loop()
    print(alpha_model.alphas.data)
    saveModels(vq_vae, discriminator, nord_head, ord_head, alpha_model, experiment_name, epoch_idx)


if __name__ == '__main__':
    pass
