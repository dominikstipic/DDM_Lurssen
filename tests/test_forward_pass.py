import torch
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from ..dataset import RPlanDataset

def diffusion_schedule(T, max_signal_rate=0.9999, min_signal_rate=0.02):
    assert T > 0
    assert 0 < min_signal_rate < max_signal_rate <= 1
    # Generate T + 1 diffusion times
    t = torch.linspace(0, 1, T + 1, dtype=torch.float64)
    # Convert signal limits to angles
    start_angle = torch.arccos(torch.tensor(max_signal_rate, dtype=torch.float64))
    end_angle = torch.arccos(torch.tensor(min_signal_rate, dtype=torch.float64))
    # Calculate signal rates
    angles = start_angle + t * (end_angle - start_angle)
    signal_rates = torch.cos(angles)
    # Calculate cumulative signal coefficients
    alpha_bars = signal_rates ** 2

    # Normalize initial cumulative signal to 1
    alpha_bars = alpha_bars / alpha_bars[0]

    # Calculate T beta values
    betas = 1 - alpha_bars[1:] / alpha_bars[:-1]
    return betas.clamp(1e-8, 0.999).float()


def get_rplan_loader(batch_size):
    seed = 42
    generator = torch.Generator()
    generator.manual_seed(seed)
    train_dataset = RPlanDataset(image_size=256)
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, generator=generator)
    return train_dataloader


train_dataloader = get_rplan_loader(batch_size=1) 


images = next(iter(train_dataloader))
image = images[0]

T = 1000

betas = diffusion_schedule(T)
alpha_bars = torch.cumprod(1 - betas, dim=0)

timesteps = [0, 100, 250, 500, 750, 999]

noise = torch.randn_like(image)

fig, axes = plt.subplots(1, len(timesteps), figsize=(18, 4))

for ax, t in zip(axes, timesteps):

    noisy_image = (
        torch.sqrt(alpha_bars[t]) * image
        + torch.sqrt(1 - alpha_bars[t]) * noise
    )

    # Denormalize for visualization
    display_image = ((noisy_image + 1) / 2).clamp(0, 1)

    ax.imshow(display_image.permute(1, 2, 0))
    ax.set_title(f"t = {t}")
    ax.axis("off")

plt.tight_layout()
plt.show()