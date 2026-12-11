import matplotlib.pyplot as plt
import torchvision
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
from losses import architectural_diffusion_loss

def vizualize_batch(model, batch_size, image_size, T, betas, alpha_cumprod, device):
    batch_results = reverse_sample(model=model, 
                        shape=(batch_size, 3, image_size, image_size), 
                        T=T, 
                        betas=betas, 
                        alpha_cumprod=alpha_cumprod, 
                        sigmas=None, 
                        device=device)
    normalized_results = (batch_results * 0.5 + 0.5)
    grid_img = torchvision.utils.make_grid(normalized_results.cpu(), nrow=4, padding=10)
    plt.axis("off")
    _=plt.imshow(grid_img.permute(1, 2, 0).clamp(0,1).numpy())
    plt.show()

def diagnostics(step, batch_losses, kid_steps, kid_means, model, dataloader, T, betas, alpha_cumprod, device, evaluate_func=True):
    if evaluate_func:
        model.eval()
        print(f"\n--- Running KID Evaluation at Step {step} ---")
        kid_mean, kid_std = evaluate(dataloader, model, T, betas, alpha_cumprod, device)
        print(f"KID Score: {kid_mean:.5f} ± {kid_std:.5f}\n")
        # Store history for plotting
        kid_steps.append(step)
        kid_means.append(kid_mean)
        model.train()
    

    # Plot Loss and KID side-by-side or stacked
    # fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    
    # # Plot Training Loss
    # axes[0].plot(batch_losses, color='tab:blue', alpha=0.6)
    # axes[0].set_title(f"Training Loss (Step {step}) = {batch_losses[-1]}")
    # axes[0].set_xlabel("Iterations")
    # axes[0].set_ylabel("MSE Loss")
    # axes[0].grid(True)
    
    # # Plot KID Score Trend
    # axes[1].plot(kid_steps, kid_means, marker='o', color='tab:orange', linestyle='-')
    # axes[1].set_title("Kernel Inception Distance (KID) Trend")
    # axes[1].set_xlabel("Steps")
    # axes[1].set_ylabel("KID Mean (Lower is Better)")
    # axes[1].grid(True)
    
    # plt.tight_layout()
    # plt.show()
    # vizualize_batch(model, batch_size, 64, T, betas, alpha_cumprod, "cuda")

#####################################

batch_size = 32
image_size = 32
train_dataloader, test_dataloader = get_rplan_loader(batch_size=batch_size, image_size=image_size) 

T = 1_000
epochs = 1000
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


best_model_path = Path("models/rplan_best.pth")
best_model_path.parent.mkdir(parents=True, exist_ok=True)

patience = 30
min_delta = 0.0
best_kid = float("inf")
checks_without_improvement = 0
early_stop = False

lambda_geo = 0.1
lambda_topo = 0.1
lambda_align = 0.25
wall_color = (1.0, 0.0, 0.0)

#####################################

for epoch in range(epochs):
    model.train()
    epoch_loss = 0.0
    epoch_diffusion_loss = 0.0
    epoch_geometry_loss = 0.0
    epoch_topology_loss = 0.0

    pbar = tqdm(
        train_dataloader,
        desc=f"Epoch {epoch + 1}/{epochs}"
    )

    for i, (img_batch, _) in enumerate(pbar):
        global_step = epoch * len(train_dataloader) + i

        optimizer.zero_grad()
        img_batch = img_batch.to(device) # img_batch: 16, 3, 256, 256

        current_batch_size = img_batch.shape[0]
        t = torch.randint(0, T, (current_batch_size,), device=device)
        epsilon = torch.randn_like(img_batch) # 16, 3, 256, 256

        alpha_bar_t = alpha_cumprod[t]
        alpha_bar_t = alpha_bar_t.view(-1, 1, 1, 1)

        noisy_images = (
            torch.sqrt(alpha_bar_t) * img_batch
            + torch.sqrt(1.0 - alpha_bar_t) * epsilon
        )

        predicted_noise = model(noisy_images, t).sample

        batch_loss, loss_metrics = architectural_diffusion_loss(
            noise_pred=predicted_noise,
            noise=epsilon,
            x_t=noisy_images,
            x0=img_batch,
            t=t,
            alpha_cumprod=alpha_cumprod,
            lambda_geo=lambda_geo,
            lambda_topo=lambda_topo,
            lambda_align=lambda_align,
            wall_color=wall_color
        )

        batch_loss.backward()

        epoch_loss += batch_loss.item()
        optimizer.step()
        scheduler.step()

        epoch_loss += batch_loss.item()

        epoch_diffusion_loss += (
            loss_metrics["diffusion"].item()
        )

        epoch_geometry_loss += (
            loss_metrics["geometry"].item()
        )

        epoch_topology_loss += (
            loss_metrics["topology"].item()
        )

        batch_losses.append(batch_loss.item())

        pbar.set_postfix({
            "Loss": f"{batch_loss.item():.4f}",
            "Diff": f"{loss_metrics['diffusion'].item():.4f}",
            "Geo": f"{loss_metrics['geometry'].item():.4f}",
            "Topo": f"{loss_metrics['topology'].item():.4f}"
        })

        if global_step != 0 and global_step % 3000 == 0:
            diagnostics(
                step=global_step, 
                batch_losses=batch_losses, 
                kid_steps=kid_steps, 
                kid_means=kid_means, 
                model=model, 
                dataloader=test_dataloader, 
                T=T, 
                betas=betas, 
                alpha_cumprod=alpha_cumprod, 
                device=device
            )
            current_kid = kid_means[-1]
            if current_kid < best_kid - min_delta:
                best_kid = current_kid
                checks_without_improvement = 0

                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "best_kid": best_kid,
                        "epoch": epoch,
                        "global_step": global_step,
                    },
                    best_model_path,
                )
            else:
                checks_without_improvement += 1

            if checks_without_improvement >= patience:
                early_stop = True
                tqdm.write(f"Early stopping: validation KID did not improve for {patience} checks.")
                break
        
    epoch_loss /= len(train_dataloader)
    tqdm.write(f"* EPOCH LOSS={epoch_loss:.6f}")
    if early_stop:
        break