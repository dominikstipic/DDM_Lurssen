import torch
import torch.nn.functional as F


def soft_wall_mask(x, wall_color, hard=False,
                   radius=0.35, temperature=0.02):

    x = (x.float() + 1.0) / 2.0

    color = x.new_tensor(wall_color).view(1, 3, 1, 1)

    distance = (x - color).square().sum(
        dim=1, keepdim=True
    )

    if hard:
        return (distance < radius**2).float()

    return torch.sigmoid(
        (radius**2 - distance) / temperature
    )


# ==========================================
# GEOMETRIC LOSS COMPONENTS
# ==========================================

def gradient_loss(pred, target):

    dx_pred = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    dy_pred = pred[:, :, 1:, :] - pred[:, :, :-1, :]

    dx_true = target[:, :, :, 1:] - target[:, :, :, :-1]
    dy_true = target[:, :, 1:, :] - target[:, :, :-1, :]

    loss_x = (dx_pred - dx_true).abs().mean(dim=(1, 2, 3))
    loss_y = (dy_pred - dy_true).abs().mean(dim=(1, 2, 3))

    return loss_x + loss_y


def alignment_loss(pred, eps=1e-6):

    kernel_x = pred.new_tensor([
        [-1., 0., 1.],
        [-2., 0., 2.],
        [-1., 0., 1.]
    ]).view(1, 1, 3, 3) / 8.0

    kernel_y = kernel_x.transpose(-1, -2)

    padded = F.pad(pred, (1, 1, 1, 1), mode="replicate")

    gx = F.conv2d(padded, kernel_x).square()
    gy = F.conv2d(padded, kernel_y).square()

    loss = 4 * gx * gy / (gx + gy + eps)

    return loss.mean(dim=(1, 2, 3))


# ==========================================
# TOPOLOGICAL LOSS COMPONENTS
# ==========================================

def soft_erode(x):

    vertical = -F.max_pool2d(
        -x, (3, 1), stride=1, padding=(1, 0)
    )

    horizontal = -F.max_pool2d(
        -x, (1, 3), stride=1, padding=(0, 1)
    )

    return torch.minimum(vertical, horizontal)


def soft_dilate(x):

    return F.max_pool2d(
        x, 3, stride=1, padding=1
    )


def soft_open(x):

    return soft_dilate(soft_erode(x))


def soft_skeletonize(x, iterations=5):

    skeleton = F.relu(x - soft_open(x))

    for _ in range(iterations):

        x = soft_erode(x)
        delta = F.relu(x - soft_open(x))

        skeleton = skeleton + delta * (1 - skeleton)

    return skeleton


def cldice_loss(pred, target, iterations=5, eps=1e-6):

    skel_pred = soft_skeletonize(pred, iterations)
    skel_true = soft_skeletonize(target, iterations)

    dims = (1, 2, 3)

    precision = (
        (skel_pred * target).sum(dims) + eps
    ) / (
        skel_pred.sum(dims) + eps
    )

    sensitivity = (
        (skel_true * pred).sum(dims) + eps
    ) / (
        skel_true.sum(dims) + eps
    )

    cldice = (
        2 * precision * sensitivity
    ) / (
        precision + sensitivity
    ).clamp_min(eps)

    return 1 - cldice


def dice_loss(pred, target, eps=1e-6):

    dims = (1, 2, 3)

    intersection = (pred * target).sum(dims)
    denominator = pred.sum(dims) + target.sum(dims)

    return 1 - (
        (2 * intersection + eps) /
        (denominator + eps)
    )


# ==========================================
# ARCHITECTURAL DIFFUSION LOSS
# ==========================================

def architectural_diffusion_loss(
    noise_pred,
    noise,
    x_t,
    x0,
    t,
    alpha_cumprod,
    lambda_geo=0.1,
    lambda_topo=0.1,
    lambda_align=0.25,
    wall_color=(1.0, 0.0, 0.0)
):

    # 1. Standard diffusion loss
    loss_diff = F.mse_loss(
        noise_pred.float(),
        noise.float()
    )

    loss_geo = loss_diff.new_zeros(())
    loss_topo = loss_diff.new_zeros(())

    if lambda_geo != 0 or lambda_topo != 0:

        # 2. Obtain cumulative signal coefficients
        alpha_t = alpha_cumprod.to(
            device=x_t.device,
            dtype=torch.float32
        )[t.long()].view(-1, 1, 1, 1)

        # 3. Reconstruct the clean image
        x0_pred = (
            x_t.float()
            - torch.sqrt(1 - alpha_t) * noise_pred.float()
        ) / torch.sqrt(alpha_t.clamp_min(1e-6))

        # 4. Extract wall masks
        wall_pred = soft_wall_mask(
            x0_pred,
            wall_color=wall_color
        )

        with torch.no_grad():
            wall_true = soft_wall_mask(
                x0,
                wall_color=wall_color,
                hard=True
            )

        # Timestep-dependent weighting
        weight = alpha_t.flatten()

        # 5. Geometry-aware loss
        if lambda_geo != 0:

            loss_geo_per_sample = (
                gradient_loss(wall_pred, wall_true)
                + lambda_align * alignment_loss(wall_pred)
            )

            loss_geo = (
                weight * loss_geo_per_sample
            ).mean()

        # 6. Topology-aware loss
        if lambda_topo != 0:

            loss_topo_per_sample = (
                0.8 * cldice_loss(wall_pred, wall_true)
                + 0.2 * dice_loss(wall_pred, wall_true)
            )

            loss_topo = (
                weight * loss_topo_per_sample
            ).mean()

    # 7. Combined architectural diffusion objective
    loss = (
        loss_diff
        + lambda_geo * loss_geo
        + lambda_topo * loss_topo
    )

    # 8. Metrics for training diagnostics
    metrics = {
        "diffusion": loss_diff.detach(),
        "geometry": loss_geo.detach(),
        "topology": loss_topo.detach(),
        "total": loss.detach()
    }

    return loss, metrics