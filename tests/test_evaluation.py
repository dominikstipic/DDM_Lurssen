import torch

from diffusers import UNet2DModel
from diffusion import diffusion_schedule, evaluate
from dataset import get_rplan_loader

device = "cuda" if torch.cuda.is_available() else "cpu"

batch_size=32
image_size=32
_, test_dataloader = get_rplan_loader(batch_size=batch_size, image_size=image_size) 

model = UNet2DModel(
    sample_size=256,
    in_channels=3,
    out_channels=3,
    layers_per_block=1,
    block_out_channels=(32, 64, 128, 256),
    down_block_types=("DownBlock2D",) * 4,
    up_block_types=("UpBlock2D",) * 4,
    norm_num_groups=8,
    add_attention=False,
).to(device)

T = 1_000
betas = diffusion_schedule(T).to(device)
alpha_cumprod = torch.cumprod(1.0 - betas, dim=0).to(device)
kid_mean, kid_std = evaluate(test_dataloader, model, T, betas, alpha_cumprod, device)
print(kid_mean)