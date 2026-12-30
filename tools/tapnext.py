"""TAPNext++ by Google DeepMind (Apache 2.0): follows points through a video, also when they are hidden for a while.

The network of github.com/google-deepmind/tapnet (tapnet/tapnext/tapnext_torch.py and tapnext_lru_modules.py,
Copyright 2026 Google LLC, Licensed under the Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0),
written again in one file for IZANAGI: frame by frame only, without einops and torchvision. The names of the weights and
the results are the same. The weights are not part of IZANAGI: tools/models.py downloads them from Google."""
import numpy as np
import dlls  # before torch
import torch
from torch import nn
from torch.nn import functional as F

SIZE, WIDTH, HEADS, DEPTH, PATCH = 256, 768, 12, 12, 8


class RMSNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(WIDTH))

    def forward(self, x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * (self.scale + 1)


class Blocks(nn.Module):
    """A linear layer in 12 separate blocks."""
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(HEADS, WIDTH // HEADS, WIDTH // HEADS))
        self.b = nn.Parameter(torch.zeros(HEADS, WIDTH // HEADS))

    def forward(self, x):
        return (torch.einsum("nhi,hij->nhj", x.reshape(len(x), HEADS, -1), self.w) + self.b).reshape(len(x), -1)


class LRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.a_param = nn.Parameter(torch.zeros(WIDTH))
        self.input_gate, self.a_gate = Blocks(), Blocks()

    def forward(self, x, state):
        log_a = -8. * torch.sigmoid(self.a_gate(x)) * F.softplus(self.a_param)
        y = x * torch.sigmoid(self.input_gate(x))
        if state is None:
            return y, y.float()
        y = y * torch.sqrt(1 - torch.exp(2 * log_a)).type(x.dtype)
        state = torch.exp(log_a).float() * state + y.float()
        return state.type(x.dtype), state


class Conv(nn.Module):
    """Over the last four frames."""
    def __init__(self):
        super().__init__()
        self.w, self.b = nn.Parameter(torch.zeros(4, WIDTH)), nn.Parameter(torch.zeros(WIDTH))

    def forward(self, x, state):
        state = x.new_zeros(len(x), 3, WIDTH) if state is None else state
        x = torch.cat([state, x[:, None]], 1)
        return (x * self.w).sum(1) + self.b, x[:, 1:]


class Recurrent(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_y, self.linear_x, self.linear_out = (nn.Linear(WIDTH, WIDTH) for _ in range(3))
        self.conv_1d, self.rg_lru = Conv(), LRU()

    def forward(self, x, state):
        a, b = state or (None, None)
        y = F.gelu(self.linear_y(x), approximate="tanh")
        x, a = self.conv_1d(self.linear_x(x), a)
        x, b = self.rg_lru(x, b)
        return self.linear_out(x * y), (a, b)


class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.w, self.b = nn.Parameter(torch.zeros(2, WIDTH, 4 * WIDTH)), nn.Parameter(torch.zeros(2, 1, 1, 4 * WIDTH))

    def forward(self, x):
        return F.gelu(x @ self.w[0] + self.b[0, 0, 0], approximate="tanh") * (x @ self.w[1] + self.b[1, 0, 0])


class Feed(nn.Module):
    def __init__(self):
        super().__init__()
        self.ffw_up, self.ffw_down = Gate(), nn.Linear(4 * WIDTH, WIDTH)

    def forward(self, x):
        return self.ffw_down(self.ffw_up(x))


class Time(nn.Module):
    """Each token looks back at itself in the earlier frames."""
    def __init__(self):
        super().__init__()
        self.temporal_pre_norm, self.channel_pre_norm = RMSNorm(), RMSNorm()
        self.recurrent_block, self.mlp_block = Recurrent(), Feed()

    def forward(self, x, state):
        y, state = self.recurrent_block(self.temporal_pre_norm(x), state)
        x = x + y
        return x + self.mlp_block(self.channel_pre_norm(x)), state


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.in_proj_weight, self.in_proj_bias = nn.Parameter(torch.zeros(3 * WIDTH, WIDTH)), nn.Parameter(torch.zeros(3 * WIDTH))
        self.out_proj = nn.Linear(WIDTH, WIDTH)

    def forward(self, x):
        n, k, _ = x.shape
        q = F.linear(x, self.in_proj_weight, self.in_proj_bias).reshape(n, k, 3, HEADS, -1).permute(2, 0, 3, 1, 4)
        return self.out_proj(F.scaled_dot_product_attention(q[0], q[1], q[2]).transpose(1, 2).reshape(n, k, -1))


class Space(nn.Module):
    """All tokens of one frame look at each other."""
    def __init__(self):
        super().__init__()
        self.ln_1, self.ln_2, self.self_attention = nn.LayerNorm(WIDTH, eps=1e-6), nn.LayerNorm(WIDTH, eps=1e-6), Attention()
        self.mlp = nn.ModuleDict({"0": nn.Linear(WIDTH, 4 * WIDTH), "3": nn.Linear(4 * WIDTH, WIDTH)})

    def forward(self, x):
        x = x + self.self_attention(self.ln_1(x))
        return x + self.mlp["3"](F.gelu(self.mlp["0"](self.ln_2(x))))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ssm_block, self.vit_block = Time(), Space()

    def forward(self, x, state):
        n, k, c = x.shape
        x, state = self.ssm_block(x.reshape(n * k, c), state)
        return self.vit_block(x.reshape(n, k, c)), state


def _head(out):
    return nn.Sequential(nn.Linear(WIDTH, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, out))


def _places():
    y, x = np.mgrid[:SIZE, :SIZE]
    w = 1. / 10000. ** (np.arange(WIDTH // 4) / (WIDTH // 4 - 1))
    y, x = y.reshape(-1, 1) * w, x.reshape(-1, 1) * w
    return np.concatenate([np.sin(x), np.cos(x), np.sin(y), np.cos(y)], 1).astype(np.float32)[None]


class TAPNext(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin_proj, self.blocks, self.encoder_norm = nn.Conv2d(3, WIDTH, PATCH, PATCH), nn.ModuleList([Block() for _ in range(DEPTH)]), nn.LayerNorm(WIDTH)
        self.mask_token, self.point_query_token = (nn.Parameter(torch.zeros(1, 1, 1, WIDTH)) for _ in range(2))
        self.unknown_token = nn.Parameter(torch.zeros(1, 1, WIDTH))
        self.image_pos_emb = nn.Parameter(torch.zeros(1, (SIZE // PATCH) ** 2, WIDTH))
        self.register_buffer("query_pos_embed", torch.tensor(_places()))
        self.visible_head, self.coordinate_head = _head(1), _head(512)

    def forward(self, picture, points, state=None):
        """picture: (n, 3, 256, 256), -1..1. points: (n, q, 3), how many frames until the point is given (0: now, more:
        not yet, less: it was given before) and its y and x, 0..256. Returns y and x, how sure (0..1), seen or not, state."""
        n, q, _ = points.shape
        v = self.lin_proj(picture).flatten(2).transpose(1, 2) + self.image_pos_emb
        grid = self.query_pos_embed.view(1, SIZE, SIZE, WIDTH).expand(n, -1, -1, -1).permute(0, 3, 2, 1)
        here = F.grid_sample(grid, (points[:, None, :, 1:] / SIZE) * 2 - 1, align_corners=False)[:, :, 0].transpose(1, 2)
        wait = points[..., :1]
        t = torch.where(wait == 0, self.point_query_token[0] + here, self.mask_token[0].expand(n, q, -1))
        x = torch.cat([v, torch.where(wait > 0, self.unknown_token.expand(n, q, -1), t)], 1)
        new = []
        for k, block in enumerate(self.blocks):
            x, s = block(x, state[k] if state else None)
            new.append(s)
        x = self.encoder_norm(x)[:, v.shape[1]:]
        logits = self.coordinate_head(x.float()).reshape(n, q, 2, SIZE)
        index = torch.arange(SIZE, device=x.device, dtype=torch.float32)
        near = (index - logits.argmax(-1, keepdim=True)).abs() <= 20
        p = F.softmax(logits * .5, -1) * near
        at = (p * index).sum(-1) / p.sum(-1) + .5
        sharp = F.softmax(logits, -1) * ((index + .5 - at[..., None]).abs() <= 8)
        return at, sharp.sum(-1).prod(-1), torch.sigmoid(self.visible_head(x)[..., 0]), new


def load(path, device="cpu"):
    data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    data = {k[len("tapnext."):] if k.startswith("tapnext.") else k: v for k, v in data.get("state_dict", data).items()}
    net = TAPNext()
    net.load_state_dict(data)
    return net.eval().to(device)
