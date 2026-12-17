import torch
import torch.nn as nn
import torch.nn.functional as F


class PolygonTransformerBlock(nn.Module):

    def __init__(self, dim, heads, max_distance=16):
        super().__init__()

        self.heads = heads
        self.max_distance = max_distance

        self.cyclic_bias = nn.Embedding(
            max_distance + 1,
            heads
        )

        nn.init.zeros_(self.cyclic_bias.weight)

        self.intra_attention = nn.MultiheadAttention(
            dim,
            heads,
            batch_first=True
        )

        self.global_attention = nn.MultiheadAttention(
            dim,
            heads,
            batch_first=True
        )

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)

        self.ffn = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Linear(4 * dim, dim)
        )

    def forward(
        self,
        h,
        cyclic_distance,
        local_allowed,
        global_allowed,
        valid
    ):
        B, N, _ = h.shape

        # Cyclic relative positional bias
        bias = self.cyclic_bias(
            cyclic_distance.clamp(0, self.max_distance)
        )

        bias = bias.permute(0, 3, 1, 2).to(h.dtype)

        # Intra-polygon attention mask
        local_mask = bias.masked_fill(
            ~local_allowed[:, None],
            float("-inf")
        )

        local_mask = local_mask.reshape(
            B * self.heads, N, N
        )

        # Intra-polygon attention
        z = self.norm1(h)

        local_features, _ = self.intra_attention(
            z,
            z,
            z,
            attn_mask=local_mask,
            need_weights=False
        )

        h = h + local_features

        # Global attention mask
        global_mask = (~global_allowed).repeat_interleave(
            self.heads,
            dim=0
        )

        # Global attention
        z = self.norm2(h)

        global_features, _ = self.global_attention(
            z,
            z,
            z,
            attn_mask=global_mask,
            need_weights=False
        )

        h = h + global_features

        # Feed-forward network
        h = h + self.ffn(self.norm3(h))

        # Remove padded vertices
        return h.masked_fill(~valid[..., None], 0.0)


class PolygonTransformer(nn.Module):

    def __init__(
        self,
        dim=128,
        heads=8,
        depth=4,
        max_distance=16
    ):
        super().__init__()

        self.coordinate_embedding = nn.Linear(2, dim)

        self.time_embedding = nn.Sequential(
            nn.Linear(1, dim),
            nn.SiLU(),
            nn.Linear(dim, dim)
        )

        self.blocks = nn.ModuleList([
            PolygonTransformerBlock(
                dim,
                heads,
                max_distance
            )
            for _ in range(depth)
        ])

        self.output = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 2)
        )

    def forward(self, x, t):

        # x: (B, N, 4)
        # [x_coordinate, y_coordinate, polygon_id, vertex_id]

        B, N, C = x.shape

        assert C == 4, "Expected input shape (B, N, 4)"

        #####################################
        # Extract polygonal representation
        #####################################

        coordinates = x[..., :2]

        polygon_id = x[..., 2].long()

        vertex_idx = x[..., 3].long()

        # Polygon ID -1 represents padding
        valid = polygon_id >= 0

        #####################################
        # Polygon membership
        #####################################

        same_polygon = (
            polygon_id[:, :, None]
            == polygon_id[:, None, :]
        )

        same_polygon = (
            same_polygon
            & valid[:, :, None]
            & valid[:, None, :]
        )

        #####################################
        # Cyclic vertex distance
        #####################################

        # Number of vertices in each polygon
        K = same_polygon.sum(
            dim=-1,
            keepdim=True
        )

        # Ordinary vertex index distance
        d = (
            vertex_idx[:, :, None]
            - vertex_idx[:, None, :]
        ).abs()

        # Account for polygon closure
        cyclic_distance = torch.minimum(
            d,
            K - d
        )

        cyclic_distance = cyclic_distance.masked_fill(
            ~same_polygon,
            0
        )

        #####################################
        # Attention masks
        #####################################

        eye = torch.eye(
            N,
            device=x.device,
            dtype=torch.bool
        )[None]

        local_allowed = torch.where(
            valid[:, :, None],
            same_polygon,
            eye
        )

        global_allowed = torch.where(
            valid[:, :, None],
            valid[:, None, :],
            eye
        )

        #####################################
        # Coordinate and timestep embedding
        #####################################

        coordinates = coordinates.masked_fill(
            ~valid[..., None],
            0.0
        )

        h = self.coordinate_embedding(coordinates)

        time_features = self.time_embedding(
            t.reshape(B, 1).to(
                device=x.device,
                dtype=coordinates.dtype
            )
        )

        h = h + time_features[:, None, :]

        h = h.masked_fill(
            ~valid[..., None],
            0.0
        )

        #####################################
        # Polygon-aware Transformer blocks
        #####################################

        for block in self.blocks:

            h = block(
                h,
                cyclic_distance,
                local_allowed,
                global_allowed,
                valid
            )

        #####################################
        # Predict coordinate noise
        #####################################

        noise_pred = self.output(h)

        return noise_pred.masked_fill(
            ~valid[..., None],
            0.0
        )

if __name__ == "__main__":

    torch.manual_seed(7)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    x = torch.tensor([
        [
            [109., 26., 0., 0.],
            [167., 26., 0., 1.],
            [167., 39., 0., 2.],
            [109., 39., 0., 3.],

            [74., 43., 1., 0.],
            [105., 43., 1., 1.],
            [105., 97., 1., 2.],
            [74., 97., 1., 3.]
        ],
        [
            [20., 30., 0., 0.],
            [80., 30., 0., 1.],
            [80., 90., 0., 2.],
            [20., 90., 0., 3.],

            [0., 0., -1., -1.],
            [0., 0., -1., -1.],
            [0., 0., -1., -1.],
            [0., 0., -1., -1.]
        ]
    ], device=device)

    # Normalize only coordinates
    x[..., :2] = 2 * x[..., :2] / 255 - 1

    # Independent timestep for each floor plan
    t = torch.tensor(
        [0.3, 0.7],
        device=device
    )

    model = PolygonTransformer(
        dim=128,
        heads=8,
        depth=4
    ).to(device)

    model.eval()
    with torch.no_grad():
        noise_pred = model(x, t)

    print("Input shape:", x.shape)
    print("Output shape:", noise_pred.shape)
    print("Predicted noise:", noise_pred)

    assert noise_pred.shape == x[..., :2].shape
    assert torch.isfinite(noise_pred).all()
    assert (noise_pred[x[..., 2] < 0] == 0).all()