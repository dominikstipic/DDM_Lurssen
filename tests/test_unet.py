import torch
from diffusers import UNet2DModel

device = "cuda" if torch.cuda.is_available() else "cpu"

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

batch_size = 2
T = 1000

# Generate random input images
x = torch.randn(batch_size, 3, 256, 256).to(device)

# Generate random diffusion timesteps
t = torch.randint(0, T, (batch_size,)).to(device)

# Forward pass
model.eval()

with torch.no_grad():
    output = model(x, t).sample

print("Input shape:", x.shape)
print("Timesteps:", t)
print("Output shape:", output.shape)
print("Output type:", type(output))


print("Output min:", output.min().item())
print("Output max:", output.max().item())
print("Output mean:", output.mean().item())
print("Output std:", output.std().item())