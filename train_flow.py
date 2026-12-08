import matplotlib.pyplot as plt
import torch
from tqdm import tqdm
from diffusers import UNet2DModel
from utils import diffusion_schedule, evaluate, reverse_sample
import torch.optim as optim
from torch.optim.lr_scheduler import (
    LinearLR,
    CosineAnnealingLR,
    SequentialLR
)
from dataset import get_rplan_loader
from pathlib import Path
import torch.nn.functional as F

batch_size = 32
image_size = 32
train_dataloader, test_dataloader = get_rplan_loader(batch_size=batch_size, image_size=image_size) 

T = 1_000
epochs = 100
device = "cuda" if torch.cuda.is_available() else "cpu"

model = UNet2DModel(
    sample_size=image_size,
    in_channels=3,
    out_channels=3,
    layers_per_block=1,
    block_out_channels=(64, 128, 256, 512),
    down_block_types=(
        "DownBlock2D",
        "DownBlock2D",
        "AttnDownBlock2D",
        "AttnDownBlock2D",
    ),
    up_block_types=(
        "AttnUpBlock2D",
        "AttnUpBlock2D",
        "UpBlock2D",
        "UpBlock2D",
    ),
    norm_num_groups=8,
    add_attention=False,
).to(device)

optimizer = optim.AdamW(
    model.parameters(),
    lr=2e-4,  # Learning rate
    weight_decay=1e-4,  # L2 penalty (optional)
)
max_train_steps = 100_000
warmup_steps=1_000
warmup_scheduler = LinearLR(
    optimizer,
    start_factor=0.01,
    end_factor=1.0,
    total_iters=warmup_steps
)

cosine_scheduler = CosineAnnealingLR(
    optimizer,
    T_max=max_train_steps - warmup_steps,
    eta_min=1e-6
)

scheduler = SequentialLR(
    optimizer,
    schedulers=[
        warmup_scheduler,
        cosine_scheduler
    ],
    milestones=[warmup_steps]
)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"DEVICE={device}")
model = model.to(device)

# Generate the beta schedule
betas = diffusion_schedule(T).to(device)

# Precompute cumulative signal coefficients
alpha_cumprod = torch.cumprod(1.0 - betas, dim=0).to(device)

batch_losses = []
kid_steps    = []
kid_means    = []


best_model_path = Path("models/rplan_flow_best.pth")
best_model_path.parent.mkdir(parents=True, exist_ok=True)

patience = 30
min_delta = 0.0
best_kid = float("inf")
checks_without_improvement = 0
early_stop = False

for epoch in range(epochs):
    model.train()
    epoch_loss = 0.0

    for i, (img_batch, _) in enumerate(
        tqdm(train_dataloader, desc=f"Epoch {epoch + 1}/{epochs}")
    ):
        optimizer.zero_grad()

        # Real images
        x1 = img_batch.to(device)

        current_batch_size = x1.shape[0]

        # Gaussian noise
        x0 = torch.randn_like(x1)

        # Continuous timesteps
        t = torch.rand(current_batch_size, device=device)
        t_expanded = t.view(-1, 1, 1, 1)

        # Linear interpolation
        xt = (1.0 - t_expanded) * x0 + t_expanded * x1

        # Ground truth velocity
        target_velocity = x1 - x0

        # Predicted velocity
        predicted_velocity = model(xt, t * 1000).sample

        # Flow Matching objective
        batch_loss = F.mse_loss(
            predicted_velocity,
            target_velocity
        )

        batch_loss.backward()

        optimizer.step()
        scheduler.step()

        epoch_loss += batch_loss.item()
        batch_losses.append(batch_loss.item())

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
            },
            best_model_path,
        )


    epoch_loss /= len(train_dataloader)

    tqdm.write(f"* EPOCH LOSS={epoch_loss:.6f}")