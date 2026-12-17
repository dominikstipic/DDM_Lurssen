import torch
from tqdm import tqdm
from diffusers import UNet2DModel
from utils import diffusion_schedule
import torch.optim as optim
from torch.optim.lr_scheduler import (
    LinearLR,
    CosineAnnealingLR,
    SequentialLR
)
from dataset import get_rplan_loader
from pathlib import Path
import torch.nn.functional as F
from torchmetrics.image.kid import KernelInceptionDistance

@torch.no_grad()
def evaluate_flow(model, dataloader, metric, device,
                  num_steps=50, num_samples=512):

    model.eval()
    metric.reset()

    samples = 0

    # Use the same initial noise across evaluations
    generator = torch.Generator(device=device)
    generator.manual_seed(42)

    for img_batch, _ in dataloader:

        real = img_batch[:num_samples - samples].to(device)
        batch_size = real.shape[0]

        x = torch.randn(
            real.shape,
            device=device,
            generator=generator
        )

        dt = 1.0 / num_steps

        # Euler integration
        for step in range(num_steps):

            t = torch.full(
                (batch_size,),
                step * dt * 1000,
                device=device
            )

            velocity = model(x, t).sample
            x = x + dt * velocity

        real = ((real * 0.5 + 0.5).clamp(0, 1) * 255).byte()
        fake = ((x * 0.5 + 0.5).clamp(0, 1) * 255).byte()

        metric.update(real, real=True)
        metric.update(fake, real=False)

        samples += batch_size

        if samples >= num_samples:
            break

    kid_mean, kid_std = metric.compute()

    return kid_mean.item(), kid_std.item()

batch_size = 32
image_size = 32
train_dataloader, test_dataloader = get_rplan_loader(batch_size=batch_size, image_size=image_size) 

T = 1_000
epochs = 1_000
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

batch_losses = []
kid_steps    = []
kid_means    = []

best_model_path = Path("models/rplan_flow_best.pth")
best_model_path.parent.mkdir(parents=True, exist_ok=True)

kid_metric = KernelInceptionDistance(
    subset_size=100,
    subsets=20,
    normalize=False
).to(device)

eval_every = 5
patience = 6
min_delta = 0.0
best_kid = float("inf")
checks_without_improvement = 0
global_step = 0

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

        global_step += 1
        epoch_loss += batch_loss.item()
        batch_losses.append(batch_loss.item())

    epoch_loss /= len(train_dataloader)
    tqdm.write(f"* EPOCH LOSS={epoch_loss:.6f}")

    # ==========================================
    # Evaluation and early stopping
    # ==========================================

    if (epoch + 1) % eval_every == 0:
        print(f"Evaluating FLOW at epoch {epoch}")
        kid_mean, kid_std = evaluate_flow(
            model=model,
            dataloader=test_dataloader,
            metric=kid_metric,
            device=device
        )

        kid_steps.append(global_step)
        kid_means.append(kid_mean)

        tqdm.write(
            f"* KID={kid_mean:.6f} ± {kid_std:.6f}"
        )

        # Check whether the model has improved
        if kid_mean < best_kid - min_delta:

            best_kid = kid_mean
            checks_without_improvement = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "epoch": epoch + 1,
                    "global_step": global_step,
                    "kid": best_kid,
                },
                best_model_path
            )

            tqdm.write(
                f"New best model saved! KID={best_kid:.6f}"
            )

        else:

            checks_without_improvement += 1

            tqdm.write(
                f"No improvement: "
                f"{checks_without_improvement}/{patience}"
            )

        # Stop training
        if checks_without_improvement >= patience:

            tqdm.write(
                f"Early stopping triggered at epoch {epoch + 1}. "
                f"Best KID={best_kid:.6f}"
            )

            break


# Restore the best model
if best_model_path.exists():

    checkpoint = torch.load(
        best_model_path,
        map_location=device
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"Best epoch: {checkpoint['epoch']}")
    print(f"Best KID: {checkpoint['kid']:.6f}")
