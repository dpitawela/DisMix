import shutil
import urllib.request
import zipfile
import torch

from pathlib import Path

# pretrained checkpoint from: https://github.com/CompVis/latent-diffusion

def ensure_vq_checkpoint(pretrained_dir):
    folder = Path(pretrained_dir)
    checkpoint = folder / "vq_f8.ckpt"

    if checkpoint.is_file():
        print("Pretrained checkpoint found..")
        return True, checkpoint


    print("Pretrained checkpoint not found..")
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / "vq_f8.zip"
    temporary = folder / "vq_f8.ckpt.part"
    url = "https://ommer-lab.com/files/latent-diffusion/vq-f8.zip"

    def show_progress(block_count, block_size, total_size):
        downloaded = block_count * block_size
        if total_size > 0:
            downloaded = min(downloaded, total_size)
            percent = downloaded / total_size * 100
            print(
                f"\rDownloading: {percent:5.1f}% "
                f"({downloaded / 1024**2:.1f}/{total_size / 1024**2:.1f} MB)",
                end="",
                flush=True,
            )
        else:
            print(f"\rDownloading: {downloaded / 1024**2:.1f} MB", end="", flush=True)

    try:
        urllib.request.urlretrieve(url, archive, reporthook=show_progress)
    finally:
        print()

    print("Extracting checkpoint...")
    try:
        with zipfile.ZipFile(archive) as z:
            with z.open("model.ckpt") as source, temporary.open("wb") as target:
                shutil.copyfileobj(source, target)

        temporary.replace(checkpoint)
    finally:
        temporary.unlink(missing_ok=True)

    archive.unlink()
    print(f"Saved to {checkpoint}")
    return True, checkpoint


def load_pretrain_vqvae(vq_vae):
    # load the pretrained checkpoint
    ckpt_status, ckpt_path = ensure_vq_checkpoint(pretrained_dir="models/pretrained/")
    if not ckpt_status:
        print("Pretrained checkpoint cannot be found or downloaded..")
        return 
    
    ckpt = torch.load(ckpt_path, weights_only=False)
    state_dict = ckpt["state_dict"]

    # loading pretrained weights
    encoder_state = {
        key.removeprefix("encoder."): value for key, value in state_dict.items() if key.startswith("encoder.")
    }

    decoder_state = {
        key.removeprefix("decoder."): value for key, value in state_dict.items() if key.startswith("decoder.")
    }

    quant_conv_state = {
        key.removeprefix("quant_conv."): value for key, value in state_dict.items() if key.startswith("quant_conv.")
    }

    post_quant_conv_state = {
        key.removeprefix("post_quant_conv."): value for key, value in state_dict.items() if key.startswith("post_quant_conv.")
    }

    quant_emb = {
        key.removeprefix("quantize.embedding."): value for key, value in state_dict.items() if key.startswith("quantize.")
    }

    vq_vae.encoder.load_state_dict(encoder_state, strict=True)
    vq_vae.decoder.load_state_dict(decoder_state, strict=True)

    vq_vae.nord_quantizer.pre_quant_conv.load_state_dict(quant_conv_state, strict=True)
    vq_vae.nord_quantizer.z.load_state_dict(quant_emb, strict=True)
    vq_vae.nord_quantizer.post_quant_conv.load_state_dict(post_quant_conv_state, strict=True)

    vq_vae.ord_quantizer.pre_quant_conv.load_state_dict(quant_conv_state, strict=True)
    vq_vae.ord_quantizer.post_quant_conv.load_state_dict(post_quant_conv_state, strict=True)

    print("Model initialised..")


def load_model(model, path):
    missing_keys, unexpected_keys = model.load_state_dict(torch.load(path, map_location=torch.device(next(model.parameters()).device)), strict=True)
    print("Missing keys:", missing_keys)
    print("Unexpected keys:", unexpected_keys)
    print("------------------------")