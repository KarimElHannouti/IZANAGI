"""How thick the trunk is: the model's maker saw one picture, the footage shows the animal from many sides. The trunk is
made thinner or thicker around its own middle until its back and belly lie where the footage has them."""
import cv2
import numpy as np


def middle(V, own, f):
    """Cross-sections of the trunk along the body: the middle of each vertex's own section."""
    x = V @ f
    a = x[own > .6]
    at = np.linspace(a.min(), a.max(), 24)
    mid = np.array([[(V[k] .min(0) + V[k].max(0)) / 2 if (k := (own > .6) & (np.abs(x - c) < (at[1] - at[0]) * 1.2)).sum() > 4 else [np.nan] * 3 for c in at]])[0]
    ok = ~np.isnan(mid[:, 0])
    mid = np.stack([np.interp(at, at[ok], mid[ok, i]) for i in range(3)], 1)
    g = np.exp(-.5 * (np.arange(-4, 5) / 2.) ** 2)
    mid = np.stack([np.convolve(np.pad(mid[:, i], 4, mode="edge"), g / g.sum(), "valid") for i in range(3)], 1)
    return np.stack([np.interp(x, at, mid[:, i]) for i in range(3)], 1)


def shaped(V, names, W, pos, s):
    """The model with a trunk s times as thick."""
    trunk = [j for j, n in enumerate(names) if n.startswith(("pelvis", "spine", "chest", "scapula")) or n.endswith("scapula")]
    near = [j for j, n in enumerate(names) if n.endswith(("hip", "front_shoulder", "neck_01"))]
    own = np.clip(W[:, trunk].sum(1) + .6 * W[:, near].sum(1), 0, 1)
    f = pos[names.index("chest")] - pos[names.index("pelvis")]
    f = f / np.linalg.norm(f)
    d = V - middle(V, own, f)
    d -= (d @ f)[:, None] * f
    return V + own[:, None] * (s - 1) * d


def measure(V, F, names, W, I, w, pos, R, P, masks, cam_R, cam_t, focal, log=print):
    H, Wd = masks.shape[1:]
    T = len(R)
    some = np.unique(np.linspace(0, T - 1, min(T, 26)).astype(int))

    def fit(s):
        X, out = shaped(V, names, W, pos, s), []
        for t in some:
            x = np.einsum("vk,vka->va", w, np.einsum("vkab,vkb->vka", R[t][I], X[:, None] - pos[I]) + P[t][I]) @ cam_R[t].T + cam_t[t]
            uv = x[:, :2] / x[:, 2:] * focal + [Wd / 2, H / 2]
            m = np.zeros((H // 2, Wd // 2), np.uint8)
            for q in np.round(uv[F] * 4).astype(np.int32):
                cv2.fillConvexPoly(m, q, 1, cv2.LINE_8, 3)
            k = cv2.resize(masks[t].astype(np.uint8), (Wd // 2, H // 2), interpolation=cv2.INTER_NEAREST)
            out.append((m & k).sum() / max((m | k).sum(), 1))
        return np.mean(out)
    tries = np.arange(.8, 1.13, .04)
    got = np.array([fit(s) for s in tries])
    k = int(got.argmax())
    best = tries[k]
    if 0 < k < len(tries) - 1:
        a, b, c = got[k - 1:k + 2]
        best += .04 * .5 * (a - c) / (a - 2 * b + c)
    log("trunk: %.2f times as thick as the model's; overlap %.3f instead of %.3f" % (best, got.max(), fit(1.)))
    if got.max() - fit(1.) < .008:  # nothing to gain
        return 1.
    return float(np.clip(best, .88, 1.12))


def apply(project, rig, info, s):
    """The model and its animation with a trunk s times as thick, as a file of its own; the skeleton and the weights stay."""
    import os
    from izanagi.solver.__main__ import _load, _write_mesh
    from izanagi.solver.glb import load_animated_glb
    back_ = info.get("backwards", False)
    _, verts, _, seam, _, _, _ = _load(info["source"], info.get("clip"), 0, back_, 0)
    raw = load_animated_glb(info["source"], info.get("clip"), 0)
    scale, offset, names, pos = info["scale"], np.array(info["offset"]), list(rig.names), np.asarray(rig.pos, float)
    W = np.asarray(rig.weights, float)[seam]
    V = (raw.rest.astype(float) + offset) * scale
    d = (shaped(V, names, W, pos, s) - V) / scale
    T = raw.num_frames
    out = np.zeros((T, len(d), 3), np.float32)
    for t in range(T):
        k = T - 1 - t if back_ else t
        out[t] = raw.frames([t])[0] + (np.einsum("vj,jab,vb->va", W, rig.R[k], d) if k < len(rig.R) else 0)
    path = os.path.join(project, "proportions.npz")
    more = dict(uv=raw.uv) if raw.uv is not None else {}
    if raw.image:
        more.update(image=np.frombuffer(raw.image[1], np.uint8), kind=np.array(raw.image[0]))
    np.savez(path, rest=(raw.rest + d).astype(np.float32), faces=raw.faces, fps=raw.fps, frames=out, **more)
    # the solver's own points on the new surface, with the weights of the model's
    import pickle
    from scipy.spatial import cKDTree
    again = _load(path, None, 0, back_, 0)[1]
    far, near = cKDTree(raw.rest + d).query(again, k=3)
    w = 1 / np.maximum(far, 1e-9) ** 2
    rig.weights = np.einsum("nk,nkj->nj", w / w.sum(1, keepdims=True), W[near])
    with open(os.path.join(project, "solved.pkl"), "wb") as f:
        pickle.dump(rig, f)
    _write_mesh(project, load_animated_glb(path), scale, offset, dict(source=os.path.abspath(path), clip=None, first=info.get("first", 0), backwards=back_, still=0))
    return path
