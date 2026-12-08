import torch
from torchmetrics.image.kid import KernelInceptionDistance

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

@torch.no_grad()
def reverse_sample(model, shape, T, betas, alpha_cumprod, sigmas=None, device="cuda"):
    model.eval()
    model = model.to(device)
    
    z = torch.randn(shape, device=device)

    for t in range(T, 1, -1):
        idx = t - 1  
        
        beta_t = betas[idx]
        alpha_t = alpha_cumprod[idx]
        
        t_batch = torch.full((shape[0],), idx, device=device, dtype=torch.long)
        g_t = model(z, t_batch).sample
        
        # ADDED: Reconstruct, clamp and recalculate noise
        x0_pred = (z - torch.sqrt(1.0 - alpha_t) * g_t) / torch.sqrt(alpha_t)
        x0_pred = x0_pred.clamp(-1.0, 1.0)
        g_t = (z - torch.sqrt(alpha_t) * x0_pred) / torch.sqrt(1.0 - alpha_t)
        
        coef_z = 1.0 / torch.sqrt(1.0 - beta_t)
        coef_g = beta_t / (torch.sqrt(1.0 - alpha_t) * torch.sqrt(1.0 - beta_t))
        z_hat = coef_z * z - coef_g * g_t

        epsilon = torch.randn_like(z)

        sigma_t = torch.sqrt((1-alpha_cumprod[idx-1])/(1-alpha_t)*beta_t) if sigmas is None else sigmas[idx]
        z = z_hat + sigma_t * epsilon

    beta_1 = betas[0]
    alpha_1 = alpha_cumprod[0]
    t_1 = torch.zeros((shape[0],), device=device, dtype=torch.long)
    g_1 = model(z, t_1).sample
    
    coef_z1 = 1.0 / torch.sqrt(1.0 - beta_1)
    coef_g1 = beta_1 / (torch.sqrt(1.0 - alpha_1) * torch.sqrt(1.0 - beta_1))
    
    x = coef_z1 * z - coef_g1 * g_1
    return x.clamp(-1.0, 1.0)

@torch.no_grad()
def flow_sample(
    model,
    shape,
    device,
    num_steps=50
):
    model.eval()

    # Start from Gaussian noise
    x = torch.randn(shape, device=device)

    dt = 1.0 / num_steps

    for i in range(num_steps):

        t = torch.full(
            (shape[0],),
            i * dt,
            device=device
        )

        predicted_velocity = model(
            x, t * 1000
        ).sample

        x = x + dt * predicted_velocity

    return x

@torch.no_grad()
def evaluate(dataloader,
             model, 
             T, 
             betas, 
             alpha_cumprod, 
             device):
    kid = KernelInceptionDistance(subset_size=100).to(device)

    # Accumulate across multiple batches until you hit at least 100 images
    i = 0
    for real_imgs, _ in dataloader:
        # real_imgs.shape is e.g. [32, 3, 256, 256]
        batch_size = len(real_imgs)
        fake_imgs = reverse_sample(model=model, 
                                   shape=real_imgs.shape, 
                                   T=T, 
                                   betas=betas, 
                                   alpha_cumprod=alpha_cumprod, 
                                   sigmas=None, 
                                   device=device)

        # Preprocess fake images to match requirements [0, 255] uint8
        fake_imgs = ((fake_imgs * 0.5 + 0.5).clamp(0, 1) * 255.0).byte()        
        real_imgs = ((real_imgs * 0.5 + 0.5).clamp(0,1) * 255.0).byte()
        
        # Feed them into the KID metric (it keeps an internal buffer)
        kid.update(real_imgs.to(device), real=True)
        kid.update(fake_imgs.to(device), real=False)
        i += 1
        # Optional: break once you've collected enough batches (e.g., 4 batches * 32 = 128 images)
        if i*batch_size >= 100:
            break

    kid_mean, kid_std = kid.compute()
    return kid_mean, kid_std