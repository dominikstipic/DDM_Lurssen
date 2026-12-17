import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from polygon_transformer import PolygonTransformer

def collate_polygons(samples, resolution=256):

    batch = pad_sequence(
        samples,
        batch_first=True,
        padding_value=-1
    )

    polygon_id = batch[..., 2].long()
    vertex_idx = batch[..., 3].long()

    valid = polygon_id >= 0

    # Normalize coordinates
    x = 2 * batch[..., :2] / (resolution - 1) - 1

    # Mask padded coordinates
    x = x.masked_fill(~valid[..., None], 0.0)

    return x, polygon_id, vertex_idx, valid

if __name__ == "__main__":
    torch.manual_seed(7)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    # Floor plan 1: two polygons
    polygon1 = torch.tensor([
        [109., 26., 0., 0.],
        [167., 26., 0., 1.],
        [167., 39., 0., 2.],
        [109., 39., 0., 3.],

        [74., 43., 1., 0.],
        [105., 43., 1., 1.],
        [105., 97., 1., 2.],
        [74., 97., 1., 3.]
    ])

    # Floor plan 2: one polygon
    polygon2 = torch.tensor([
        [20., 30., 0., 0.],
        [80., 30., 0., 1.],
        [80., 90., 0., 2.],
        [20., 90., 0., 3.]
    ])

    # Construct batch
    samples = [polygon1, polygon2]

    x, polygon_id, vertex_idx, valid = collate_polygons(
        samples
    )

    x = x.to(device)
    polygon_id = polygon_id.to(device)
    vertex_idx = vertex_idx.to(device)
    valid = valid.to(device)

    print(f"X: {x.shape}")
    print(f"Polygon id: {polygon_id.shape}")
    print(f"Vertex id: {vertex_idx.shape}")

    # Initialize model
    model = PolygonTransformer(
        dim=128,
        heads=8,
        depth=4
    ).to(device)

    B, N, C = x.shape

    # Diffusion schedule
    T = 1000

    betas = torch.linspace(
        1e-4, 0.02, T, device=device
    )

    alphas = 1 - betas
    alpha_bar = torch.cumprod(alphas, dim=0)

    # Independent timestep for each batch sample
    t = torch.randint(0, T, (B,), device=device)

    # Generate Gaussian noise
    noise = torch.randn_like(x)

    noise = noise.masked_fill(
        ~valid[..., None], 0.0
    )

    # Forward diffusion
    a = alpha_bar[t].view(B, 1, 1)

    x_t = (
        a.sqrt() * x
        + (1 - a).sqrt() * noise
    )

    # Transformer forward pass
    noise_pred = model(
        x=x_t,
        t=t.float() / (T - 1),
        polygon_id=polygon_id,
        vertex_idx=vertex_idx,
        valid=valid
    )

    # Calculate loss over valid vertices only
    loss = F.mse_loss(
        noise_pred[valid],
        noise[valid]
    )

    # Backpropagation
    loss.backward()

    print("Input shape:", x.shape)
    print("Output shape:", noise_pred.shape)
    print("Polygon IDs:", polygon_id)
    print("Validity mask:", valid)
    print("Predicted noise:", noise_pred)
    print("Loss:", loss.item())

    # Test correctness
    assert noise_pred.shape == x.shape
    assert torch.isfinite(noise_pred).all()
    assert (noise_pred[~valid] == 0).all()

    print("All tests passed.")