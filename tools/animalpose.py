"""Finds 39 points on a four-legged animal (eyes, nose, ears, knees, paws...) with SuperAnimal-Quadruped.

The weights come from the DeepLabCut Model Zoo (Ye et al., Nature Communications 2024, https://doi.org/10.1038/s41467-024-48792-2;
M. W. Mathis Lab, EPFL). Its makers provide them for research, not for commercial use: they are not part of IZANAGI,
tools/models.py downloads them. The network is HRNet-w32, written here with the names of the weights in timm."""
import cv2
import numpy as np
import dlls  # before torch
import torch
from torch import nn

PARTS = """nose upper_jaw lower_jaw mouth_end_right mouth_end_left right_eye right_earbase right_earend right_antler_base right_antler_end
left_eye left_earbase left_earend left_antler_base left_antler_end neck_base neck_end throat_base throat_end back_base back_end back_middle
tail_base tail_end front_left_thai front_left_knee front_left_paw front_right_thai front_right_knee front_right_paw back_left_paw
back_left_thai back_right_thai back_left_knee back_right_knee back_right_paw belly_bottom body_middle_right body_middle_left""".split()


def _swap(name):
    return name.replace("left", "#").replace("right", "left").replace("#", "right")


MIRROR = [PARTS.index(_swap(p)) for p in PARTS]


def conv(a, b, k=3, s=1):
    return nn.Conv2d(a, b, k, s, k // 2, bias=False)


class Basic(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv1, self.bn1, self.conv2, self.bn2 = conv(c, c), nn.BatchNorm2d(c), conv(c, c), nn.BatchNorm2d(c)

    def forward(self, x):
        return torch.relu(x + self.bn2(self.conv2(torch.relu(self.bn1(self.conv1(x))))))


class Neck(nn.Module):
    def __init__(self, a, c):
        super().__init__()
        self.conv1, self.bn1, self.conv2, self.bn2, self.conv3, self.bn3 = conv(a, c, 1), nn.BatchNorm2d(c), conv(c, c), nn.BatchNorm2d(c), conv(c, 4 * c, 1), nn.BatchNorm2d(4 * c)
        self.downsample = nn.Sequential(conv(a, 4 * c, 1), nn.BatchNorm2d(4 * c)) if a != 4 * c else None

    def forward(self, x):
        y = self.bn3(self.conv3(torch.relu(self.bn2(self.conv2(torch.relu(self.bn1(self.conv1(x))))))))
        return torch.relu(y + (self.downsample(x) if self.downsample else x))


def _step(a, b, act, s=2):
    return nn.Sequential(conv(a, b, 3, s), nn.BatchNorm2d(b), *([nn.ReLU()] if act else []))


class Fuse(nn.Module):
    """Branches at several sizes that talk to each other."""
    def __init__(self, c):
        super().__init__()
        self.branches = nn.ModuleList([nn.Sequential(*[Basic(x) for _ in range(4)]) for x in c])
        layer = lambda i, j: (nn.Identity() if i == j else nn.Sequential(conv(c[j], c[i], 1), nn.BatchNorm2d(c[i]), nn.Upsample(scale_factor=2 ** (j - i))) if j > i else
                              nn.Sequential(*[_step(c[j], c[i] if k == i - j - 1 else c[j], k < i - j - 1) for k in range(i - j)]))
        self.fuse_layers = nn.ModuleList([nn.ModuleList([layer(i, j) for j in range(len(c))]) for i in range(len(c))])

    def forward(self, x):
        x = [b(v) for b, v in zip(self.branches, x)]
        return [torch.relu(sum(f(v) for f, v in zip(row, x))) for row in self.fuse_layers]


class HRNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1, self.bn1, self.conv2, self.bn2 = conv(3, 64, 3, 2), nn.BatchNorm2d(64), conv(64, 64, 3, 2), nn.BatchNorm2d(64)
        self.layer1 = nn.Sequential(Neck(64, 64), *[Neck(256, 64) for _ in range(3)])
        self.transition1 = nn.ModuleList([_step(256, 32, True, 1), nn.Sequential(_step(256, 64, True))])
        self.transition2 = nn.ModuleList([nn.Identity(), nn.Identity(), nn.Sequential(_step(64, 128, True))])
        self.transition3 = nn.ModuleList([nn.Identity(), nn.Identity(), nn.Identity(), nn.Sequential(_step(128, 256, True))])
        self.stage2, self.stage3, self.stage4 = (nn.Sequential(*[Fuse([32 * 2 ** i for i in range(n)]) for _ in range(k)]) for n, k in ((2, 1), (3, 4), (4, 3)))

    def forward(self, x):
        x = self.layer1(torch.relu(self.bn2(self.conv2(torch.relu(self.bn1(self.conv1(x)))))))
        x = self.stage2([t(x) for t in self.transition1])
        x = self.stage3(x + [self.transition2[-1](x[-1])])
        return self.stage4(x + [self.transition3[-1](x[-1])])[0]


class Pose(nn.Module):
    def __init__(self):
        super().__init__()
        self.model, self.last = HRNet(), nn.ConvTranspose2d(32, len(PARTS), 1)

    def forward(self, x):
        return self.last(self.model(x))


def load(path, device="cpu"):
    data = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("model", "state_dict"):
        data = data[key] if key in data and isinstance(data[key], dict) else data
    net, own = Pose(), {}
    for k in net.state_dict():  # by the end of the name: whatever the file calls the parts around it
        tail = "." + k if k.startswith("model.") else ".heatmap_head.deconv_layers.0." + k.split(".")[1]
        found = [n for n in data if ("." + n).endswith(tail)]
        if len(found) != 1:
            if k.endswith("num_batches_tracked"):
                continue
            raise ValueError("these are not the weights of SuperAnimal-Quadruped: %s is missing" % k)
        own[k] = data[found[0]]
    net.load_state_dict(own, strict=False)
    return net.eval().to(device)


@torch.no_grad()
def look(net, frame, box, device="cpu"):
    """frame: BGR. box: x, y, w, h of the animal. Returns (39, 3): x and y in the frame, and how sure (0..1)."""
    x, y, w, h = box
    side = 1.12 * max(w, h)
    ox, oy, s = x + w / 2 - side / 2, y + h / 2 - side / 2, 256 / side
    im = cv2.warpAffine(frame, np.float32([[s, 0, -ox * s], [0, s, -oy * s]]), (256, 256), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    t = torch.from_numpy(im[..., ::-1].copy()).permute(2, 0, 1)[None].float().to(device) / 255
    t = (t - torch.tensor([.485, .456, .406], device=device)[:, None, None]) / torch.tensor([.229, .224, .225], device=device)[:, None, None]
    a, b = net(torch.cat([t, t.flip(3)]))
    m = (a + b.flip(2)[MIRROR]) / 2
    m = m.cpu().numpy()
    out = np.zeros((len(PARTS), 3))
    for k, q in enumerate(m):
        v, u = np.unravel_index(q.argmax(), q.shape)
        v0, v1, u0, u1 = max(0, v - 2), min(64, v + 3), max(0, u - 2), min(64, u + 3)
        c = np.clip(q[v0:v1, u0:u1], 0, None) ** 2 + 1e-9  # between the pixels
        gy, gx = np.mgrid[v0:v1, u0:u1]
        out[k] = ((gx * c).sum() / c.sum() + .5) * 4 / s + ox, ((gy * c).sum() / c.sum() + .5) * 4 / s + oy, np.clip(q[v, u], 0, 1)
    return out
