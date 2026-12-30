"""Paints the footage on the clean mesh: every frame gives the part of the body it sees.

    python texture.py --project PROJECT [--size 2048]

Reads what izanagi.texture.export wrote (the skinned mesh on every frame, with UVs), the camera of the shot,
the plate and the cut-out. Writes PROJECT/texture.png. numpy, scipy and opencv."""
import argparse
import json
import os

import cv2
import pictures  # noqa: F401, E402  (folders with accents)
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from izanagi.bundle import Reader


def fan(counts, ids, uv_ids):
    """Triangles of the faces, as vertices and as UV points."""
    start, F, G = np.r_[0, np.cumsum(counts)[:-1]], [], []
    for k in range(1, counts.max() - 1):
        s = start[counts > k + 1]
        F.append(np.stack([ids[s], ids[s + k], ids[s + k + 1]], 1))
        G.append(np.stack([uv_ids[s], uv_ids[s + k], uv_ids[s + k + 1]], 1))
    return np.concatenate(F), np.concatenate(G)


def cover(P, F, W, H, grow=0.):
    """Every pixel centre inside every triangle: (triangle, x, y, weights of its corners)."""
    a, b, c = (P[F[:, k]] for k in range(3))
    lo = np.floor(np.minimum(np.minimum(a, b), c) - grow).astype(int).clip(0, [W - 1, H - 1])
    hi = np.ceil(np.maximum(np.maximum(a, b), c) + grow).astype(int).clip(0, [W - 1, H - 1])
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    n = (hi - lo + 1)
    many = np.where(np.abs(area) > 1e-9, n[:, 0] * n[:, 1], 0)
    out = []
    ends = np.cumsum(many)
    first = 0
    while first < len(F):  # in slices, for the memory
        last = max(first + 1, int(np.searchsorted(ends, (ends[first - 1] if first else 0) + 6000000)))
        t = np.repeat(np.arange(first, last), many[first:last])
        k = np.arange(len(t)) - np.repeat(np.cumsum(many[first:last]) - many[first:last], many[first:last])
        x, y = lo[t, 0] + k % n[t, 0], lo[t, 1] + k // n[t, 0]
        A, B, C, D = a[t], b[t], c[t], area[t]
        w1 = ((x - A[:, 0]) * (C[:, 1] - A[:, 1]) - (y - A[:, 1]) * (C[:, 0] - A[:, 0])) / D
        w2 = ((B[:, 0] - A[:, 0]) * (y - A[:, 1]) - (B[:, 1] - A[:, 1]) * (x - A[:, 0])) / D
        w0 = 1 - w1 - w2
        e = -1e-6 if not grow else -.02
        ok = (w0 >= e) & (w1 >= e) & (w2 >= e)
        out.append((t[ok], x[ok], y[ok], np.stack([w0, w1, w2], 1)[ok].astype(np.float32)))
        first = last
    return tuple(np.concatenate(q) for q in zip(*out))


def graph(F, n):
    i = np.concatenate([F[:, 0], F[:, 1], F[:, 2]])
    j = np.concatenate([F[:, 1], F[:, 2], F[:, 0]])
    A = coo_matrix((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr()
    A.data[:] = 1
    return A


def blur_inside(im, m, s):
    """A wide blur that takes nothing from outside of the cut-out. im: float32, m: float32."""
    q = 4
    h, w = m.shape
    small = lambda x: cv2.resize(x, (w // q, h // q), interpolation=cv2.INTER_AREA)
    a = cv2.GaussianBlur(small(im * m[..., None]), (0, 0), s / q)
    b = cv2.GaussianBlur(small(m), (0, 0), s / q)
    return cv2.resize(a / np.maximum(b, 1e-3)[..., None], (w, h), interpolation=cv2.INTER_CUBIC)


def sample(a, uv, how=cv2.INTER_LINEAR):
    """Colours of a picture at any number of points."""
    r = 1024
    q = np.pad(uv, ((0, -len(uv) % r), (0, 0)), mode="edge").reshape(-1, r, 2).astype(np.float32)
    return cv2.remap(a, q, None, how).reshape(-1, 3)[:len(uv)]


def harmonics(N):
    x, y, z = N[..., 0], N[..., 1], N[..., 2]
    return np.stack([np.ones_like(x), x, y, z, x * y, y * z, x * z, x * x - z * z, 3 * y * y - 1], -1)


def unlight(I, w, N, seen, rounds=12):
    """The light stands still in the world while the skin turns in it: that tells one from the other.
    I: colours, frames x vertices x 3. Returns the colour of every vertex in even light, and the light."""
    Y, light = harmonics(N), np.ones(I.shape, np.float32)
    middle = np.average(I.reshape(-1, 3), axis=0, weights=w.ravel() + 1e-9)
    base = np.tile(middle, (I.shape[1], 1)).astype(np.float32)
    use = w > .05
    keep = np.eye(9) * use.sum() * .004
    keep[0, 0] = 0
    trust = w.copy()
    for k in range(rounds):
        for c in range(3):
            X = (Y * base[None, :, c, None])[use] / middle[c]
            ww = trust[use]
            coef = np.linalg.solve((X * ww[:, None]).T @ X + keep, (X * ww[:, None]).T @ (I[..., c][use] / middle[c]))
            light[..., c] = Y @ coef
        light = light.clip(.35, 2.5)
        off = np.abs(I - light * base).max(2) / middle.mean()  # cast shadows and slips count for less
        agree = 1 / (1 + (off / .14) ** 2)
        trust = w * agree
        base = (trust[..., None] * light * I).sum(0) / ((trust[..., None] * light ** 2).sum(0) + 1e-9)
        level = np.average(light.reshape(-1, 3), axis=0, weights=w.ravel() + 1e-9)
        base[~seen] = middle
    return (base * level).astype(np.float64), light.mean(2) / level.mean(), agree


def parts(project, rest):
    """The body part of every vertex: the bone that moves it most, with the ears, jaw and eyes in the head."""
    stand, rig = Reader(project, "standing"), Reader(project, "rig")
    joints, k = stand["joints"], rig["influences"]
    ids = np.array(rig.array("weight_joints")).reshape(-1, k)
    main_ = ids[np.arange(len(ids)), np.array(rig.array("weights")).reshape(-1, k).argmax(1)]
    of = np.arange(len(joints))
    head = [i for i, j in enumerate(joints) if j["name"] == "head"]
    for i, j in enumerate(joints):
        up = i
        while head and up >= 0:
            if up == head[0]:
                of[i] = up
            up = joints[up]["parent"]
    return of[main_][cKDTree(np.array(stand.array("points")).reshape(-1, 3)).query(rest, k=1)[1]]


def onto_skin(P, V, F):
    """The closest place on a mesh for each of P: (triangle, weights of its corners)."""
    n = len(V)
    first = coo_matrix((np.ones(3 * len(F)), (F.ravel(), np.repeat(np.arange(len(F)), 3))), shape=(n, len(F))).tocsr()
    near = cKDTree(V).query(P, k=3)[1]
    best, tri, bary = np.full(len(P), np.inf), np.zeros(len(P), int), np.zeros((len(P), 3))
    for k in range(3):
        a, b = first.indptr[near[:, k]], first.indptr[near[:, k] + 1]
        for i in range(int((b - a).max())):
            on = np.flatnonzero(a + i < b)
            f = first.indices[a[on] + i]
            o, u, v = V[F[f, 0]], V[F[f, 1]] - V[F[f, 0]], V[F[f, 2]] - V[F[f, 0]]
            w = P[on] - o
            uu, uv, vv, wu, wv = ((x * y).sum(1) for x, y in ((u, u), (u, v), (v, v), (w, u), (w, v)))
            d = np.maximum(uu * vv - uv * uv, 1e-20)
            q = np.stack([(vv * wu - uv * wv) / d, (uu * wv - uv * wu) / d], 1).clip(0, 1)
            over = np.maximum(q.sum(1), 1)
            q /= over[:, None]
            off = np.linalg.norm(w - q[:, :1] * u - q[:, 1:] * v, axis=1)
            ok = off < best[on]
            best[on[ok]], tri[on[ok]], bary[on[ok]] = off[ok], f[ok], np.c_[1 - q.sum(1), q][ok]
    return tri, bary


def turntable(project, rest):
    """The 360 video that the body came from: (points of the skin as they stood there, cameras as in Maya, size, focal, cut-out, picture of a frame), or None."""
    note = os.path.join(project, "turntable.json")
    if not os.path.isfile(note):
        return None
    folder = json.load(open(note, encoding="utf-8"))["folder"]
    folder = folder if os.path.isfile(os.path.join(folder, "turntable.npz")) else os.path.join(project, "turntable")
    if not os.path.isfile(os.path.join(folder, "turntable.npz")):
        return None
    z, stand = np.load(os.path.join(folder, "turntable.npz")), Reader(project, "standing")
    tri, bary = onto_skin(rest, np.array(stand.array("points")).reshape(-1, 3), z["F"])
    X = (z["V"][z["F"][tri]] * bary[..., None]).sum(1)
    M = np.zeros((len(z["R"]), 4, 4))
    M[:, 3, 3] = 1
    M[:, :3, :3] = np.array([1., -1, -1])[None, :, None] * z["R"]
    M[:, 3, :3] = -np.einsum("tba,tb->ta", z["R"], z["t"])
    masks = np.load(os.path.join(folder, "masks.npy")).astype(np.uint8)
    good = z["off"] < max(.14, 1.6 * np.median(z["off"]))
    path = os.path.join(folder, "frames", "f_%04d.png")
    def picture(t):
        im = cv2.imread(path % (t + 1))
        return im if im is not None else cv2.imread(path[:-3] % (t + 1) + "jpg")
    return X, M, masks.shape[2], masks.shape[1], float(z["f"]), masks, picture, good


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--size", type=int, help="2048, or 4096 for a video of 1080p and more")
    ap.add_argument("--frames", help="sharper than the plate of the project, such as frames/f_%%04d.png")
    args = ap.parse_args()
    d, cam = Reader(args.project, "texture_mesh"), Reader(args.project, "camera")
    T, W, H, f, S = d["frames"], cam["width"], cam["height"], cam["focal"], args.size or (4096 if cam["width"] >= 1900 else 2048)
    rest = np.array(d.array("rest")).reshape(-1, 3)
    n = len(rest)
    X = np.array(d.array("points"), np.float32).reshape(T, n, 3)
    F, G = fan(*(np.array(d.array(k)) for k in ("counts", "ids", "uv_ids")))
    UV = np.stack([np.array(d.array("u")), np.array(d.array("v"))], 1)
    M = np.array(cam.array("matrix")).reshape(-1, 4, 4)
    z = np.load(os.path.join(args.project, "cut.npz"))
    cut = np.unpackbits(z["bits"], axis=1)[:, :H * W].reshape(-1, H, W)
    path = args.frames or os.path.join(args.project, "plate", "plate.%04d.jpg")

    def picture(t):  # a plate that is larger or smaller than the camera's picture
        im = cv2.imread(path % (t + 1))
        return im if im is None or im.shape[:2] == (H, W) else cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA if im.shape[1] > W else cv2.INTER_CUBIC)
    around = turntable(args.project, rest)
    if around:  # every side of it, from close, standing still
        still, M, W, H, f, cut, picture, fits = around
        T, X, S = len(M), np.broadcast_to(still.astype(np.float32), (len(M), n, 3)), max(S, 4096)
        print("painting it from the 360 video: %d frames" % T)
    size, tall, A = np.ptp(X[0] if around else rest, 0).max(), np.ptp(rest, 0).max(), graph(F, n)
    deg = np.asarray(A.sum(1)).ravel()

    # ---- on every vertex and every frame: seen how well?
    U, Q, NW = np.zeros((T, n, 2), np.float32), np.zeros((T, n), np.float32), np.zeros((T, n, 3), np.float32)
    for t in range(T):
        c = (X[t] - M[t, 3, :3]) @ M[t, :3, :3].T  # Maya's camera: looks along -z, y up
        U[t] = np.stack([c[:, 0] / -c[:, 2] * f + W / 2, -c[:, 1] / -c[:, 2] * f + H / 2], 1)
        k = np.cross(c[F[:, 1]] - c[F[:, 0]], c[F[:, 2]] - c[F[:, 0]])
        N = np.stack([sum(np.bincount(F[:, j], k[:, a], n) for j in range(3)) for a in range(3)], 1)
        N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
        NW[t] = N @ M[t, :3, :3]
        facing = -(N * c).sum(1) / np.linalg.norm(c, axis=1)
        tri, x, y, w = cover(U[t] - .5, F, W, H)
        depth = (w * -c[:, 2][F[tri]]).sum(1)
        buf = np.full(W * H, np.inf)
        np.minimum.at(buf, y * W + x, depth)
        buf = buf.reshape(H, W)
        iu = np.round(U[t] - .5).astype(int)
        on = (iu[:, 0] > 1) & (iu[:, 1] > 1) & (iu[:, 0] < W - 2) & (iu[:, 1] < H - 2)
        iu = iu.clip(0, [W - 1, H - 1])
        front = -c[:, 2] < np.where(np.isfinite(buf), buf, 0)[iu[:, 1], iu[:, 0]] + .012 * size
        inside = cv2.distanceTransform(cut[t], cv2.DIST_L2, 3)[iu[:, 1], iu[:, 0]]
        good = on & front & (inside > 2.5) & (facing > .18)
        # Beside a hidden vertex the picture shows something else.
        clear = good & (np.asarray(A @ (~(on & front)).astype(float)).ravel() == 0)
        Q[t] = clear * np.clip(facing, 0, 1) ** 1.5 * np.clip((inside - 2.5) / 9, .02, 1) * (f / -c[:, 2])
    # What moves fast is blurred.
    speed = np.linalg.norm(np.gradient(U, axis=0), axis=2) if T > 1 and not around else np.zeros((T, n))
    if around:
        Q[~fits] = 0
    Q /= 1 + (speed / 4) ** 2
    for _ in range(4):  # soft edges, still nothing where a vertex is hidden
        Q = np.where(Q > 0, .5 * Q + .5 * (A @ Q.T).T / deg, 0)
    # What faces the ground is in its own shadow: better when the light was on it.
    lit = np.clip((NW[..., 1] + .8) / .8, 0, 1)
    if not around:
        Q *= .08 + .92 * lit * lit * (3 - 2 * lit)
    best = Q.max(0)
    seen = best > 1e-6
    print("the footage shows %.0f%% of the skin" % (100 * seen.mean()))
    rel = Q / np.maximum(best, 1e-9)
    # ---- few frames for the detail: every part of the body from the frames that show it whole and sharp
    part = parts(args.project, rest)
    whole = np.stack([np.bincount(part, q, part.max() + 1) for q in Q])
    whole = (whole / np.maximum(whole.max(0), 1e-9))[:, part] ** 2
    pick_from, picks, have = rel * whole, [], np.zeros(n)
    while len(picks) < 20:
        gain = np.maximum(pick_from - have, 0).sum(1)
        t = int(gain.argmax())
        if gain[t] < .004 * n:
            break
        picks.append(t)
        have = np.maximum(have, pick_from[t])
    print("detail from %d frames: %s" % (len(picks), " ".join(str(t + 1) for t in sorted(picks))))

    # ---- the wide tones on the vertices, with the light of the shot taken out
    blur = max(5., .03 * np.median(np.ptp(U, axis=1).max(1)))
    wide = sorted(set(range(0, T, max(1, T // 40))) | set(picks))
    lows, I = {}, np.zeros((len(wide), n, 3), np.float32)
    for i, t in enumerate(wide):
        im = picture(t).astype(np.float32)
        low = blur_inside(im, cv2.erode(cut[t], np.ones((3, 3), np.uint8)).astype(np.float32), blur)
        lows[t] = low.clip(1, 255).astype(np.float16) if t in picks else None
        I[i] = sample(low, U[t] - .5)
    w = rel[wide].astype(np.float32) ** 2
    if around:  # soft light from all sides: its colours are as they are
        tone, light, agree = ((w[..., None] * I).sum(0) / (w.sum(0)[:, None] + 1e-9)).astype(np.float64), np.ones(w.shape, np.float32), np.ones(w.shape, np.float32)
        tone[~seen] = np.average(tone[seen], axis=0)
    else:
        tone, light, agree = unlight(I, w, NW[wide], seen)
    # Where the frames disagree, or saw little, the skin around it and the other side of the body help.
    dist, twin = cKDTree(rest).query(rest * [-1, 1, 1], k=1)
    sure = (agree * Q[wide]).max(0) / np.median(best[seen])
    sure = np.clip(sure, 0, 1.5) ** 2 + 1e-5
    pair = np.where(dist < .03 * tall, .06, 0) * np.minimum(1, sure[twin] / (sure + .05))
    B = coo_matrix((pair, (np.arange(n), twin)), shape=(n, n)).tocsr()
    tone = splu((diags(sure + .04 * deg + pair) - .04 * A - B).tocsc()).solve(sure[:, None] * tone)
    for i, t in enumerate(wide):  # no detail from a frame that shows something else there
        rel[t] *= agree[i]
    print("light of the shot: from %.1f to %.1f times the average" % tuple(np.percentile(light[w > .1], [2, 98])))

    # ---- texels
    P = np.stack([UV[:, 0] * S, (1 - UV[:, 1]) * S], 1) - .5
    tri, x, y, w = cover(P, G, S, S, grow=.7)
    at = y * S + x
    _, keep = np.unique(at, return_index=True)
    tri, at, w = tri[keep], at[keep], w[keep]
    corner = F[tri]
    m = len(tri)
    fine, fine_w = np.zeros((m, 3), np.float32), np.zeros(m, np.float32)
    score = np.zeros((T, n), np.float32)
    score[picks] = (rel * whole)[picks] ** 6
    for _ in range(8):  # one frame melts into the next
        score = np.where(Q > 0, .5 * score + .5 * (A @ score.T).T / deg, 0)
    for t in sorted(picks):
        use = np.flatnonzero((score[t][corner] > 1e-9).any(1))
        co, ww = corner[use], w[use]
        uv = (U[t][co] * ww[..., None]).sum(1) - .5
        im = picture(t).astype(np.float32)
        b = (score[t][co] * ww).sum(1).clip(0)
        fine[use] += (sample(im, uv, cv2.INTER_CUBIC) + 4) / (sample(lows[t].astype(np.float32), uv) + 4) * b[:, None]
        fine_w[use] += b
    detail = fine / np.maximum(fine_w, 1e-12)[:, None]

    # ---- what no frame shows: tones from around the hole, markings from the other side of the body
    def near(pts, to):  # further than this it counts for nothing, and a search without an end takes minutes
        d, i = cKDTree(pts).query(to, k=1, distance_upper_bound=.025 * tall, workers=-1)
        return d, np.minimum(i, len(pts) - 1)
    trust = np.clip(fine_w / .02, 0, 1)
    miss, src = np.flatnonzero(trust < 1), np.flatnonzero(trust >= 1)
    R = (rest[corner] * w[..., None]).sum(1)
    dist, k = near(R[src], R[miss] * [-1, 1, 1])
    m_w = np.clip(2 - dist / (.012 * tall), 0, 1)[:, None]
    own = np.where(fine_w[miss] > 1e-8, 1, 0)[:, None]
    weak = 1 + (detail[miss] - 1) * own
    detail[miss] = weak * trust[miss, None] + (weak + (detail[src][k] - weak) * m_w) * (1 - trust[miss, None])
    print("the rest: %.0f%% from the other side of the body, %.0f%% blended" % (
        100 * (m_w[:, 0] > .5).sum() / m, 100 * (m_w[:, 0] <= .5).sum() / m))
    C = (tone[corner] * w[..., None]).sum(1) * np.where(detail > 1.35, 1.35 + (detail - 1.35) * .3, detail).clip(.12, 1.7)
    # The strip that no camera sees and that has no other side, like the middle of a face or a belly: the colours of the skin around it
    # run into each other there. Without this a hard line goes down the middle.
    sure_t = trust.copy()
    sure_t[miss] = np.maximum(trust[miss], m_w[:, 0])
    known, dv = np.zeros(n), np.zeros((n, 3))
    for j in range(3):
        g = np.where(sure_t > .95, w[:, j].clip(0), 0)  # texels beside a triangle have weights below zero
        known += np.bincount(corner[:, j], g, n)
        dv += np.stack([np.bincount(corner[:, j], g * C[:, c], n) for c in range(3)], 1)
    k_v = np.minimum(known, 1.)
    flow = splu((diags(k_v + .3 * deg + 1e-6) - .3 * A).tocsc()).solve(k_v[:, None] * dv / np.maximum(known, 1e-9)[:, None] + 1e-6 * dv.sum(0) / max(known.sum(), 1e-9))
    for _ in range(2):  # and in a soft way
        sure_v = sum(np.bincount(corner[:, j], sure_t * w[:, j].clip(0), n) for j in range(3)) / np.maximum(sum(np.bincount(corner[:, j], w[:, j].clip(0), n) for j in range(3)), 1e-9)
        for _ in range(6):
            sure_v = np.minimum(sure_v, .5 * sure_v + .5 * (A @ sure_v) / deg)
        sure_t = np.minimum(sure_t, (sure_v[corner] * w).sum(1))
    soft_ = (sure_t * sure_t * (3 - 2 * sure_t))[:, None]
    C = C * soft_ + (flow[corner] * w[..., None]).sum(1) * (1 - soft_)
    tex = np.zeros((S * S, 3), np.uint8)
    tex[at] = C.clip(0, 255).round()
    tex = tex.reshape(S, S, 3)
    # Nothing of the empty parts may show at the seams.
    empty = np.ones(S * S, np.uint8)
    empty[at] = 0
    _, lab = cv2.distanceTransformWithLabels(empty.reshape(S, S), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    of = np.zeros(lab.max() + 1, np.int64)
    of[lab.ravel()[at]] = at
    tex = tex.reshape(-1, 3)[of[lab.ravel()]].reshape(S, S, 3)
    out = os.path.join(args.project, "texture.png")
    cv2.imwrite(out, tex)
    print("texture: %s" % out)


if __name__ == "__main__":
    main()
