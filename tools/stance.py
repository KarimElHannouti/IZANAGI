"""The stance makes sense from every side.

One camera tells where a paw is in the picture, not how far away it is: a leg can match its outline and still cross
in front of the other one. A paw on the ground has only one place, where the line of sight meets the ground. The
legs go there first (izanagi.solver.rig.stand); then trunk and legs are fitted to the outline once more, with the
planted paws held in their places."""
import copy
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt as edt
from scipy.spatial import cKDTree

LEGS = ("hip", "knee", "hock", "scapula", "front_shoulder", "front_elbow", "front_wrist")


def solve(rig, R, P, V, F, I, W, masks, cam_R, cam_t, focal, contacts, size, its=240, log=print):
    """R, P: (T, J, 3, 3) and (T, J, 3) in the footage's world, the ground at 0, y up. contacts: first frame, last
    frame, joint of the paw. Returns both, corrected."""
    import dlls  # before torch
    import torch
    from izanagi.solver import neutral, rig as rigging
    torch.manual_seed(0)
    T, J, parent, names = len(R), len(rig.pos), rig.parent, list(rig.names)
    D = torch.float32
    T_ = lambda x: torch.tensor(np.asarray(x), dtype=D)
    r = copy.copy(rig)
    r.R, r.P = np.asarray(R, float).copy(), np.asarray(P, float).copy()
    dense = np.zeros((len(V), J))
    np.put_along_axis(dense, I, W, 1)
    paws = neutral.at_rest(r, V, dense, {int(c[2]) for c in contacts})
    steps = rigging.stand(r, contacts, (cam_R, cam_t), size, paws, log) if paws else []
    if not steps:
        return R, P
    if max(s["moved"] for s in steps) < .06:
        log("Stance: the paws already stand where the picture shows them, nothing changed")
        return R, P
    # A leg that cannot reach stays as long as it is: positions come from the rotations.
    local = np.stack([r.R[:, j] if p < 0 else np.swapaxes(r.R[:, p], 1, 2) @ r.R[:, j] for j, p in enumerate(parent)], 1)
    local, root, rest, Rc, tc = T_(local), T_(r.P[:, 0]), T_(rig.pos), T_(cam_R), T_(cam_t)
    goal, hold, flat = T_(r.P), torch.zeros(T, J), torch.zeros(T, J)
    for s in steps:
        goal[s["t"], s["j"]] = goal[s["t"], s["j"]].median(0).values
        hold[s["t"], s["j"]] = 1.
    H, Wd = masks.shape[1:]
    masks = (np.asarray(masks[:T]) > 0).astype(np.uint8)
    N, rng = 220, np.random.default_rng(0)
    line, span, away = np.zeros((T, N, 2)), np.zeros(T), np.zeros((T, H // 2, Wd // 2), np.float32)
    keep = np.zeros((T, N), np.float32)
    for t in range(T):
        away[t] = edt(cv2.resize(masks[t], (Wd // 2, H // 2), interpolation=cv2.INTER_NEAREST) == 0) * 2
        cs, _ = cv2.findContours(masks[t], cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cs = [c[:, 0] for c in cs if len(c) > 60]
        if not cs:
            span[t] = 1
            continue
        c = np.concatenate(cs).astype(float)
        line[t] = c[np.linspace(0, len(c) - 1, N).astype(int)]
        keep[t] = ((line[t] > 2) & (line[t] < [Wd - 3, H - 3])).all(1)
        span[t] = np.hypot(*np.ptp(c, axis=0))
    tail = np.array([names[j].startswith(("tail", "L_ear", "R_ear")) for j in dense.argmax(1)])
    body = np.nonzero(~tail)[0]
    Vt, It, Wt = T_(V), torch.tensor(I), T_(W)
    line_, span_, keep_, away_ = T_(line), T_(span), T_(keep), torch.tensor(away)

    def rodrigues(v):
        a = (v.square().sum(-1, keepdim=True) + 1e-12).sqrt()
        k, z = v / a, torch.zeros_like(v[..., 0])
        S = torch.stack([torch.stack([z, -k[..., 2], k[..., 1]], -1), torch.stack([k[..., 2], z, -k[..., 0]], -1), torch.stack([-k[..., 1], k[..., 0], z], -1)], -2)
        a = a[..., None]
        return torch.eye(3) + torch.sin(a) * S + (1 - torch.cos(a)) * (S @ S)

    def pose(par):
        d, Q, X = rodrigues(par["bend"]), [], []
        for j, p in enumerate(parent):
            if p < 0:
                Q.append(rodrigues(par["turn"]) @ local[:, j])
                X.append(root + par["move"])
            else:
                Q.append(Q[p] @ local[:, j] @ d[:, j])
                X.append(X[p] + torch.einsum("tab,b->ta", Q[p], rest[j] - rest[p]))
        return torch.stack(Q, 1), torch.stack(X, 1)

    def points(Q, X, v):  # v: (T, n) vertices
        j = It[v]
        tt = torch.arange(T)[:, None, None].expand(j.shape)
        x = torch.einsum("...kab,...kb->...ka", Q[tt, j], Vt[v][..., None, :] - rest[j]) + X[tt, j]
        x = (Wt[v][..., None] * x).sum(-2)
        c = torch.einsum("tab,tnb->tna", Rc, x) + tc[:, None]
        return torch.stack([c[..., 0] / c[..., 2] * focal + Wd / 2, c[..., 1] / c[..., 2] * focal + H / 2], -1)

    par = dict(turn=torch.zeros(T, 3, requires_grad=True), move=torch.zeros(T, 3, requires_grad=True), bend=torch.zeros(T, J, 3, requires_grad=True))
    ease = torch.full((J,), 60.)  # joints that may move little
    for j, n in enumerate(names):
        if n[:2] in ("L_", "R_") and n[2:] in LEGS:
            ease[j] = 1.2 if n[2:] != "scapula" else 6.
        elif n.startswith(("spine", "chest", "neck", "head")):
            ease[j] = 8.
    ease = ease[None, :, None]
    opt = torch.optim.Adam([dict(params=[par["turn"]], lr=.004), dict(params=[par["move"]], lr=.0012 * size), dict(params=[par["bend"]], lr=.008)])
    some = torch.tensor(body[::9])
    feet = [s["j"] for s in steps]
    before, near = None, None
    for it in range(its):
        for g in opt.param_groups:
            g.setdefault("first", g["lr"])
            g["lr"] = g["first"] * (1 if it < .7 * its else .3)
        opt.zero_grad()
        Q, X = pose(par)
        if it % 12 == 0:
            with torch.no_grad():
                sub = torch.tensor(body[::3])
                uv = points(Q, X, sub[None].expand(T, -1)).numpy()
                near = torch.stack([sub[torch.tensor(cKDTree(uv[t]).query(line[t])[1])] for t in range(T)])
        off = (points(Q, X, near) - line_).square().sum(-1) / span_[:, None] ** 2
        look = (keep_ * off / (1 + off / .03 ** 2)).sum(1) / keep_.sum(1).clamp_min(1)
        # the tail and the ears have their own ways: contour points far from the body count less and less
        u = points(Q, X, some[None].expand(T, -1))
        g = torch.stack([u[..., 0] / (Wd - 1) * 2 - 1, u[..., 1] / (H - 1) * 2 - 1], -1)[:, None]
        out = torch.nn.functional.grid_sample(away_[:, None], g, align_corners=True, padding_mode="border")[:, 0, 0]
        out = out.square() / span_[:, None] ** 2 * (g[:, 0].abs() < 1).all(-1)
        out = (out / (1 + out / .03 ** 2)).mean(1)
        loss = 9000 * look.mean() + 26000 * out.mean()
        slip = ((X - goal) / size).square().sum(-1)
        loss = loss + 60000 * (hold * slip / (1 + slip / .05 ** 2)).sum() / hold.sum()
        jerk = lambda x: (x[3:] - 3 * x[2:-1] + 3 * x[1:-2] - x[:-3]).square()
        loss = loss + (ease * par["bend"].square()).sum((1, 2)).mean() + 260 * jerk(par["bend"]).sum((1, 2)).mean()
        loss = loss + 30 * par["turn"].square().sum(1).mean() + 4000 * jerk(par["turn"]).sum(1).mean()
        loss = loss + 60 * (par["move"] / size).square().sum(1).mean() + 30000 * jerk(par["move"] / size).sum(1).mean()
        loss.backward()
        opt.step()
        if it == 0:
            before = float(look.detach().sqrt().mean())
    with torch.no_grad():
        Q, X = pose(par)
        slip = float(((X - goal).square().sum(-1).sqrt() * hold).sum() / hold.sum() / size)
        log("Stance: planted paws %.1f%% of the size from their places on the ground, outline %.2f%% off (%.2f%% before the last fit)" % (100 * slip, 100 * float(look.sqrt().mean()), 100 * before))
        return Q.numpy().astype(float), X.numpy().astype(float)
