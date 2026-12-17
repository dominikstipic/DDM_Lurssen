import matplotlib.pyplot as plt
import torch
from tqdm import tqdm
from utils import diffusion_schedule, evaluate, reverse_sample
from pathlib import Path
import torch.nn.functional as F
from polygon_transformer import PolygonTransformer
from dataset import get_rplan_loader
import torch.optim as optim
from torch.optim.lr_scheduler import (
    LinearLR,
    CosineAnnealingLR,
    SequentialLR
)

@torch.no_grad()
def evaluate_polygon_model(
    model,
    dataloader,
    T,
    alpha_cumprod,
    device
):
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_vertices = 0
    for _,_,points in dataloader:

        batch = points.to(device)

        loss = polygon_diffusion_loss(
            model=model,
            x=batch,
            T=T,
            alpha_cumprod=alpha_cumprod
        )

        B, N, C = batch.shape

        num_vertices = B * N

        total_loss += loss.item() * num_vertices
        total_vertices += num_vertices

    model.train(was_training)
    return total_loss / max(total_vertices, 1)

def polygon_diffusion_loss(model, x, T, alpha_cumprod):

    B, N, C = x.shape

    # Extract coordinates and structural information
    coordinates = x[..., :2]
    metadata = x[..., 2:]

    # Sample diffusion timesteps
    t = torch.randint(0, T, (B,), device=x.device)

    # Generate Gaussian noise for coordinates only
    epsilon = torch.randn_like(coordinates)

    # Extract cumulative signal coefficients
    alpha_bar_t = alpha_cumprod[t].view(B, 1, 1)

    # Forward diffusion
    noisy_coordinates = (
        alpha_bar_t.sqrt() * coordinates
        + (1.0 - alpha_bar_t).sqrt() * epsilon
    )

    # Reconstruct polygonal representation
    x_t = torch.cat(
        [noisy_coordinates, metadata],
        dim=-1
    )

    # Predict noise
    predicted_noise = model(
        x_t,
        t.float() / (T - 1)
    )

    # Calculate diffusion loss
    loss = F.mse_loss(predicted_noise, epsilon)

    return loss

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = PolygonTransformer(
    dim=128,
    heads=8,
    depth=4,
    max_distance=16
).to(device)

optimizer = optim.AdamW(
    model.parameters(),
    lr=2e-4,  # Learning rate
    weight_decay=1e-4,  # L2 penalty (optional)
)

T = 1_000
betas = diffusion_schedule(T).to(device)
alpha_cumprod = torch.cumprod(1.0 - betas, dim=0).to(device)

batch_losses = []
validation_steps = []
validation_losses = []

best_model_path = Path("models/rplan_polygon_best.pth")
best_model_path.parent.mkdir(parents=True, exist_ok=True)

patience = 30
min_delta = 0.0
best_val_loss = float("inf")

checks_without_improvement = 0
early_stop = False
global_step = 0

batch_size = 1
image_size = 256
train_dataloader, test_dataloader = get_rplan_loader(batch_size=batch_size, image_size=image_size) 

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

epochs = 1000
for epoch in range(epochs):

    model.train()
    epoch_loss = 0.0
    num_batches = 0

    progress_bar = tqdm(
        train_dataloader,
        desc=f"Epoch {epoch + 1}/{epochs}"
    )

    for img, _, points in progress_bar:

        optimizer.zero_grad(set_to_none=True)

        batch = points.to(device)

        batch_loss = polygon_diffusion_loss(
            model=model,
            x=batch,
            T=T,
            alpha_cumprod=alpha_cumprod
        )

        batch_loss.backward()

        optimizer.step()
        scheduler.step()

        #####################################
        # Backpropagation
        #####################################

        global_step += 1
        num_batches += 1

        epoch_loss += batch_loss.item()
        batch_losses.append(batch_loss.item())

        progress_bar.set_postfix({
            "loss": f"{batch_loss.item():.6f}",
            "lr": f"{scheduler.get_last_lr()[0]:.2e}"
        })

        if global_step % 3000 == 0:

            val_loss = evaluate_polygon_model(
                model=model,
                dataloader=test_dataloader,
                T=T,
                alpha_cumprod=alpha_cumprod,
                device=device
            )

            validation_steps.append(global_step)
            validation_losses.append(val_loss)

            tqdm.write(
                f"Step {global_step}: "
                f"Validation loss = {val_loss:.6f}"
            )

            #####################################
            # Checkpointing
            #####################################

            if val_loss < best_val_loss - min_delta:

                best_val_loss = val_loss
                checks_without_improvement = 0

                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "best_val_loss": best_val_loss,
                        "epoch": epoch,
                        "global_step": global_step,
                    },
                    best_model_path
                )

                tqdm.write("Best model saved.")

            else:

                checks_without_improvement += 1

            #####################################
            # Early stopping
            #####################################

            if checks_without_improvement >= patience:

                early_stop = True

                tqdm.write(
                    f"Early stopping: validation loss did not "
                    f"improve for {patience} checks."
                )

                break

        if global_step >= max_train_steps:
            break

    epoch_loss /= max(num_batches, 1)

    tqdm.write(
        f"* EPOCH LOSS = {epoch_loss:.6f}"
    )

    if early_stop or global_step >= max_train_steps:
        break