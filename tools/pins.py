"""Marks on the footage that settle what an outline cannot: python pins.py --project P --marks marks.json

An outline does not say which leg is in front, or where a face looks when the animal comes at the camera. A few marks do:
{"points": {"eye_R": {"joint": "head", "at": [x, y, z]}},          a spot on the skin of the rest pose, moving with a joint
 "frames": {"60": {"eye_R": [333, 242], "L_knee": [390, 330], "tail": [[545, 290], [600, 310]]}},   pixels; a name of "points", or of a joint
 "planted": {"L_paw": [[57, 80]]},                                  frames in which a foot carries the animal
 "horizon": 194,                                                     the row of the horizon in the first picture, if one sees it
 "keep": {"spine": 60, "neck": 250},                                 joints whose motion is good already, and how firmly it stays
 "trust": {"spine": 30, "neck": 20, "front": 6, "pelvis": 40},       how firmly these joints hold on to the motion of the animated mesh: it knows the body in depth
 "steady": 400,                                                      what the marks change on the trunk comes and goes slowly
 "still": [[118, 137]],                                              frames in which the animal hardly moves (its tail may)
 "still_joints": ["L_", "R_"],                                        only these are still then, a head may look around
 "fixed": ["pelvis", "spine", "chest", "tail"],                      joints that stay exactly as they are; with the pelvis, the place of the animal too
 "natural": {"spine": 14, "neck": 14},                               joints that bend no more than the picture asks for: what a camera in front of the animal cannot see
 "balance": [[116, 137]],                                            frames in which the animal stands still over its feet
 "apart": 4000,                                                      legs never cross: each stays on its own side, and one passes the other without touching it (0 turns this off)
 "even": ["pelvis", "head"],                                         start with the whole turn between these two spread over the joints between them
 "level": {"head": [82, 137]}, "roll": {"head": [0, 81]},             a head that is carried level in these frames; or that only does not lie over to a side
 "from": 52, "to": 137,                                             what may change
 "reset": {"joints": ["L_hip", "L_knee"], "frames": [79, 113]}}     start these joints from a clean swing between two good frames
Frames count from 0. The marks need not be on every frame: the motion in between stays smooth and inside the outline."""
import argparse, json, os, pickle, shutil, sys
import dlls  # before torch
import cv2, numpy as np, torch
from scipy.ndimage import distance_transform_edt as edt, gaussian_filter1d, median_filter
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from izanagi.bundle import Reader, Writer

T_ = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)


def turn(v):
    a = (v.square().sum(-1, keepdim=True) + 1e-12).sqrt()
    k, z = v / a, torch.zeros_like(v[..., 0])
    S = torch.stack([torch.stack([z, -k[..., 2], k[..., 1]], -1), torch.stack([k[..., 2], z, -k[..., 0]], -1), torch.stack([-k[..., 1], k[..., 0], z], -1)], -2)
    a = a[..., None]
    return torch.eye(3) + torch.sin(a) * S + (1 - torch.cos(a)) * (S @ S)


def solve(project, masks, marks, iterations=700, log=print):
    rig = pickle.load(open(os.path.join(project, "solved.pkl"), "rb"))
    names, parent, pos = list(rig.names), list(rig.parent), np.asarray(rig.pos, float)
    z = dict(np.load(os.path.join(project, "match.npz")))
    z.setdefault("contacts", np.zeros((0, 3), int))  # a motion that was taken as it is: nobody said yet where a foot stands
    def true(R):  # turns only: a rounding error of one run grows along the chain in the next
        u, _, v = np.linalg.svd(R)
        return u @ v
    R0, X0, f = true(z["R"]), z["P"], float(z["f"])
    if marks.get("horizon") is not None:  # the row of the horizon: the camera is made level with it, the animal keeps its place in the picture
        W_, H_ = [int(v) for v in z["size"]]
        p = np.arctan2(H_ / 2 - marks["horizon"], f)
        old = z["cam_R"][0]
        out = old.T @ [0, 0, 1.] * [1, 0, 1]
        out /= np.linalg.norm(out)
        side = np.cross(out, [0, 1., 0])
        ahead = out * np.cos(p) - np.array([0, 1., 0]) * np.sin(p)
        Rn = np.stack([side, np.cross(ahead, side), ahead])
        seen_ = np.einsum("tab,tjb->tja", z["cam_R"], X0) + z["cam_t"][:, None]
        root = np.einsum("ba,tb->ta", Rn, seen_[:, 0])
        X0 = X0 - X0[:, :1] + root[:, None]
        feet = [k for k in marks.get("planted", {})]
        low = np.median([X0[t, names.index(k), 1] for k in feet for q in marks["planted"][k] for t in range(q[0], q[1] + 1)])
        up_ = pos[[names.index(k) for k in feet], 1].mean() - low
        X0 = X0 + [0, up_, 0]
        z["P"], z["cam_R"], z["cam_t"] = X0, np.repeat(Rn[None], len(X0), 0), np.repeat((-Rn @ [0, up_, 0])[None], len(X0), 0)
        log("horizon at row %g: the camera looks down %.1f degrees" % (marks["horizon"], np.degrees(p)))
        for k in feet:
            log("  %s, height where it stands: %s" % (k, [round(float(np.median(X0[q[0]:q[1] + 1, names.index(k), 1])), 1) for q in marks["planted"][k]]))
    T, J = R0.shape[:2]
    W, H = [int(v) for v in z["size"]]
    mesh, r = Reader(project, "mesh"), Reader(project, "rig")
    V, K = np.array(mesh.array("points")).reshape(-1, 3), r["influences"]
    I, w = np.array(r.array("weight_joints")).reshape(-1, K), np.array(r.array("weights")).reshape(-1, K)
    size = float(np.ptp(V, axis=0).max())
    a, b = marks.get("from", 0), marks.get("to", T - 1)
    t0, t1 = max(0, a - 2), min(T, b + 3)  # two frames on each side hold still
    n = t1 - t0
    if masks:
        M = np.load(masks)[:T].astype(bool)[t0:t1]
    else:
        M = np.unpackbits(np.load(os.path.join(project, "cut.npz"))["bits"], axis=1)[:, :W * H].reshape(-1, H, W).astype(bool)[t0:t1]
    free = np.array([a <= t <= b for t in range(t0, t1)])
    local = np.stack([R0[t0:t1, j] if p < 0 else np.swapaxes(R0[t0:t1, p], 1, 2) @ R0[t0:t1, j] for j, p in enumerate(parent)], 1)
    for q in marks.get("reset", []) if isinstance(marks.get("reset"), list) else [marks["reset"]] if marks.get("reset") else []:
        s, e = q["frames"]
        for j in (names.index(x) for x in q["joints"]):
            m = Slerp([s, e], Rotation.from_matrix(local[[s - t0, e - t0], j]))
            local[s - t0:e - t0 + 1, j] = m(np.arange(s, e + 1)).as_matrix()
    body = local.copy()  # the motion of the animated mesh
    if marks.get("trust"):
        Rm = true(np.asarray(rig.R, float))[:T]
        for j, p in enumerate(parent):
            if p >= 0:
                body[:, j] = np.swapaxes(Rm[t0:t1, p], 1, 2) @ Rm[t0:t1, j]
        # its hips, turned the way the video shows them: the turn between the two worlds, and slowly, what is left of it around the upright
        w_ = Rotation.from_matrix(np.einsum("tab,tcb->tac", R0[:, 0], Rm[:, 0]))
        whole = w_.mean()
        for _ in range(8):
            off = (w_ * whole.inv()).magnitude()
            whole = w_[off <= np.median(off) * 1.5].mean()
        left_ = np.unwrap((w_ * whole.inv()).as_euler("yxz")[:, 0])
        left_ = gaussian_filter1d(median_filter(left_, 9, mode="nearest"), 4., mode="nearest")
        hips_ = (Rotation.from_rotvec(np.outer(left_, [0., 1., 0.])) * whole).as_matrix() @ Rm[:, 0]
        body[:, 0] = hips_[t0:t1]
        for j, x in enumerate(names):
            if x.startswith(tuple(marks["trust"])) and not marks.get("again"):  # a second run goes on from the first
                local[:, j] = body[:, j]
    if marks.get("even"):  # the turn from the hips to the head, shared by all the joints between them
        p, j = [names.index(x) for x in marks["even"]]
        chain = []
        while j != p:
            chain.append(j)
            j = parent[j]
        q = Rotation.from_matrix(np.swapaxes(R0[t0:t1, p], 1, 2) @ R0[t0:t1, chain[0]]).as_rotvec()
        for t in range(1, n):  # the same way round as in the frame before
            a_ = np.linalg.norm(q[t])
            if a_ > 1e-6 and np.linalg.norm(q[t] - q[t - 1]) > np.linalg.norm(q[t] * (1 - 2 * np.pi / a_) - q[t - 1]):
                q[t] = q[t] * (1 - 2 * np.pi / a_)
        for j in chain:
            local[:, j] = Rotation.from_rotvec(q / len(chain)).as_matrix()
    L0, rest = T_(local), T_(pos)
    cR, ct = T_(z["cam_R"][t0:t1]), T_(z["cam_t"][t0:t1])
    # a foot that carries the animal stands on the ground: its place in the picture says how far away the animal is
    flat = lambda j: float(pos[j, 1] - V[(w * (I == j)).sum(1) > .3, 1].min()) if ((w * (I == j)).sum(1) > .3).any() else float(pos[j, 1])  # a joint over the sole that hangs on it
    level = {names.index(k): marks.get("height", {}).get(k, flat(names.index(k))) for k in marks.get("planted", {})}
    seen = {}
    with torch.no_grad():
        Rl, Xl = [], []
        for j, p in enumerate(parent):
            Rl.append(L0[:, j] if p < 0 else Rl[p] @ L0[:, j])
            Xl.append(T_(X0[t0:t1, 0]) if p < 0 else Xl[p] + torch.einsum("tab,b->ta", Rl[p], rest[j] - rest[p]))
        Xl = torch.stack(Xl, 1).numpy()
    for k, q in marks.get("planted", {}).items():
        for s_, e_ in q:
            for t in range(max(s_, a), min(e_, b) + 1):
                xy = marks["frames"].get(str(t), {}).get(k)
                if xy:
                    ray = z["cam_R"][t].T @ np.array([(xy[0] - W / 2) / f, (xy[1] - H / 2) / f, 1.])
                    eye = -z["cam_R"][t].T @ z["cam_t"][t]
                    at = eye + ray * (level[names.index(k)] - eye[1]) / ray[1]
                    seen.setdefault(t - t0, []).append(at - Xl[t - t0, names.index(k)])
    first = np.zeros((n, 3))
    if seen and not marks.get("keep") and not marks.get("fixed"):  # a motion that is kept is in its place already
        ts = sorted(seen)
        v = np.array([np.mean(seen[t], 0) for t in ts])
        ts, v = [a - t0 - 1] + ts + ([b - t0 + 1] if b < T - 1 else []), np.concatenate([np.zeros((1, 3)), v] + ([np.zeros((1, 3))] if b < T - 1 else []))
        first = np.stack([np.interp(np.arange(n), ts, v[:, c]) for c in range(3)], 1)
        log("planted feet move the animal by up to %.1f%% of its size" % (100 * np.linalg.norm(first, axis=1).max() / size))
    d = torch.zeros(n, J, 3, requires_grad=True)
    move = T_(first / size).clone().requires_grad_(True)
    ok = T_(free.astype(float))[:, None]
    root0 = T_(X0[t0:t1, 0])

    loose = torch.tensor([0. if x.startswith(tuple(marks.get("fixed", [])) or ("\0",)) else 1. for x in names])[None, :, None]
    go_ = 0. if names[0].startswith(tuple(marks.get("fixed", [])) or ("\0",)) else 1.

    def pose():
        q = turn(d * loose * ok[..., None])
        R, X = [], []
        for j, p in enumerate(parent):
            if p < 0:
                R.append(L0[:, j] @ q[:, j])
                X.append(root0 + move * go_ * ok * size)
            else:
                R.append(R[p] @ L0[:, j] @ q[:, j])
                X.append(X[p] + torch.einsum("tab,b->ta", R[p], rest[j] - rest[p]))
        return torch.stack(R, 1), torch.stack(X, 1)

    def see(x):  # (n, m, 3) to pixels
        c = torch.einsum("tab,tmb->tma", cR, x) + ct[:, None]
        return c[..., :2] / c[..., 2:].clamp_min(1e-3) * f + T_([W / 2, H / 2])

    rng = np.random.default_rng(0)
    some = rng.choice(len(V), min(len(V), marks.get("samples", 3500)), replace=False)
    Vs, Is, ws = T_(V[some]), torch.tensor(I[some]), T_(w[some])

    def skin(R, X):
        return (ws[None, ..., None] * (torch.einsum("tvkab,vkb->tvka", R[:, Is], Vs[:, None] - rest[Is]) + X[:, Is])).sum(2)

    # the outline: how far outside a point is, and points along it
    far, edge = [], []
    for m in M:
        e, g = edt(~m, return_indices=True)
        far.append(np.stack([g[1], g[0]], -1))
        c = [q[:, 0] for q in cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0] if len(q) > 40]
        c = np.concatenate(c) if c else np.zeros((1, 2))
        edge.append(c[np.linspace(0, len(c) - 1, 260).astype(int)])
    edge = T_(np.stack(edge))
    scale = np.sqrt(np.array([max(m.sum(), 1) for m in M]))  # how large the animal is in the picture
    unit = T_(100. / scale)[:, None]
    # the marks
    P_t, P_j, P_J, P_W, P_at, P_xy, P_w, curves = [], [], [], [], [], [], [], []
    points, near_skin = marks.get("points", {}), cKDTree(V)
    for t, row in marks["frames"].items():
        t = int(t)
        if not t0 <= t < t1:
            continue
        for k, xy in row.items():
            if k == "tail":
                curves.append((t - t0, T_(xy)))
                continue
            q = points.get(k)
            j = names.index(q["joint"] if q else k)
            at = np.array(q["at"], float) if q else pos[j]
            if q:  # a point on the skin moves with every joint that pulls on the skin there
                v = near_skin.query(at)[1]
                J_, W_ = I[v], w[v] / w[v].sum()
            else:
                J_, W_ = np.full(K, j), np.eye(K)[0]
            P_t.append(t - t0); P_j.append(j); P_J.append(J_); P_W.append(W_); P_at.append(at - pos[J_]); P_xy.append(xy); P_w.append((q or {}).get("weight", marks.get("weights", {}).get(k, 1.)))
    P_t, P_j, P_J, P_W, P_at, P_xy, P_w = torch.tensor(P_t), torch.tensor(P_j), torch.tensor(np.array(P_J)), T_(np.array(P_W)), T_(np.array(P_at)), T_(np.array(P_xy)), T_(P_w)

    def pinned(R, X):
        return (P_W[..., None] * (torch.einsum("mkab,mkb->mka", R[P_t[:, None], P_J], P_at) + X[P_t[:, None], P_J])).sum(1)

    tail = [names.index(x) for x in names if x.startswith("tail_")]
    tail = sorted(tail, key=lambda j: names[j] if names[j] != "tail_end" else "tail_99")
    hold = [(names.index(k), s - t0, e - t0) for k, q in marks.get("planted", {}).items() for s, e in q if e >= t0 and s < t1]
    hold = [(j, max(0, s), min(n - 1, e)) for j, s, e in hold]
    end = {j: names.index(names[j] + "_end") for j, _, _ in hold if names[j] + "_end" in names}
    old = [(s, e, k) for s, e, k in z["contacts"] if e < a]
    tip = {j: marks.get("height", {}).get(names[e], level[j] * .6) for j, e in end.items()}
    trunk = [names.index(x) for x in ("pelvis", "chest") if x in names]
    left = T_(rig.left)
    stiff = torch.ones(J)
    for j, x in enumerate(names):
        if x.startswith(("spine", "chest", "pelvis")): stiff[j] = 2.
        if x.startswith("tail"): stiff[j] = .5
        if x.startswith(("neck", "head")): stiff[j] = .35
        if x.endswith(("knee", "hock", "elbow")): stiff[j] = .8
    # a leg bends in one plane, straight ahead under its hip: no knee swings out to the side
    legs = [[names.index(s + k) for k in chain if s + k in names] for s in ("L_", "R_") for chain in (("hip", "knee", "hock", "paw"), ("hip", "knee", "ankle"))]
    legs = [q for q in legs if len(q) >= 3 and names[q[-1]][2:] in ("paw", "ankle")]
    hips = names.index("pelvis") if "pelvis" in names else 0
    ahead = T_(np.cross(np.asarray(rig.left, float), [0., 1., 0.]))
    head_ = next((j for j, x in enumerate(names) if x == "head"), None)
    if head_ is not None and float(ahead @ T_(pos[head_] - pos[hips])) < 0:
        ahead = -ahead

    def splay(R, X):
        out = X.new_zeros(())
        go = torch.einsum("tab,b->ta", R[:, hips], ahead)
        side = torch.einsum("tab,b->ta", R[:, hips], left)
        for q in legs:
            a, b = X[:, q[0]], X[:, q[-1]]
            long = sum(float(np.linalg.norm(pos[j] - pos[i])) for i, j in zip(q, q[1:]))
            m = torch.linalg.cross(b - a, go)
            m = m / m.norm(dim=1, keepdim=True).clamp_min(.25 * long)
            for j in q[1:-1]:
                out = out + (((X[:, j] - a) * m).sum(1) / long).square().mean()
            away = ((b - a) * side).sum(1) / long * (1. if names[q[0]][0] == "L" else -1.)
            out = out + .5 * (away - .12).clamp_min(0).square().mean()  # and the foot stays under the body
        return out

    # two legs of a pair keep to their own side, and one swings past the other without going through it
    thick = {}
    for q in legs:
        for i, j in zip(q, q[1:]):
            on = (w * (I == i)).sum(1) > .6
            if on.sum() > 8:
                k = pos[j] - pos[i]
                g = np.clip((V[on] - pos[i]) @ k / (k @ k), 0, 1)
                thick[i] = float(np.median(np.linalg.norm(V[on] - pos[i] - g[:, None] * k, axis=1)))
    pairs = [(a_, b_) for i, a_ in enumerate(legs) for b_ in legs[i + 1:] if names[a_[0]][0] != names[b_[0]][0] and names[a_[0]][2:] == names[b_[0]][2:]]
    along = torch.linspace(0, 1, 6)[None, :, None]

    def apart(R, X):
        out = X.new_zeros(())
        side = torch.einsum("tab,b->ta", R[:, hips], left)
        for a_, b_ in pairs:
            if names[a_[0]][0] != "L":
                a_, b_ = b_, a_
            mid = (X[:, a_[0]] + X[:, b_[0]]) / 2
            wide = float(abs((T_(pos[a_[0]] - pos[b_[0]]) @ left)) / 2)
            for q, way in ((a_, 1.), (b_, -1.)):
                go = q[1:] + ([end[q[-1]]] if q[-1] in end else [])
                for n_, j in enumerate(go):
                    out = out + ((.55 if j in end.values() else .75) * wide - way * ((X[:, j] - mid) * side).sum(1)).clamp_min(0).square().mean() / size ** 2
            for q in (a_, b_):  # a knee stays lower than its hip
                out = out + (X[:, q[1], 1] - X[:, q[0], 1] + .03 * size).clamp_min(0).square().mean() / size ** 2
            def rods(q):
                go = q[1:] + ([end[q[-1]]] if q[-1] in end else [])
                return torch.cat([X[:, i][:, None] + (X[:, j] - X[:, i])[:, None] * along for i, j in zip(go, go[1:])], 1), torch.cat([torch.full((6,), thick.get(i, .02 * size)) for i in go[:-1]])
            (A, ra), (B, rb) = rods(a_), rods(b_)
            D = torch.cdist(A, B)
            out = out + .15 * ((.8 * (ra[:, None] + rb[None]) - D).clamp_min(0) / size).square().sum((1, 2)).mean()
        return out

    # a head that is carried level: neither tipped up or down nor to the side
    even = [(names.index(k), max(0, q[0] - t0), min(n, q[1] + 1 - t0)) for k, q in marks.get("level", {}).items()]
    upright = [(names.index(k), max(0, q[0] - t0), min(n, q[1] + 1 - t0)) for k, q in marks.get("roll", {}).items()]

    def tipped(R):
        out = R.new_zeros(())
        for j, a, b in even:
            u = R[a:b, j, :, 1]  # where its up axis points now
            out = out + (u[:, 0].square() + u[:, 2].square() - .06 ** 2).clamp_min(0).mean() * (b - a) / n
        for j, a, b in upright:
            u = R[a:b, j] @ left
            out = out + (u[:, 1].square() - .05 ** 2).clamp_min(0).mean() * (b - a) / n
        return out

    ease = torch.zeros(J)  # joints that bend no more than they must
    for x, strong in marks.get("natural", {}).items():
        for j in [j for j, n_ in enumerate(names) if n_.startswith(x)]:
            ease[j] = strong
    hold_on, Lb = torch.zeros(J), T_(body)
    for x, strong in marks.get("trust", {}).items():
        for j in [j for j, n_ in enumerate(names) if n_.startswith(x)]:
            hold_on[j] = strong
    slow = torch.tensor([j for j, x in enumerate(names) if x.startswith(("pelvis", "spine", "chest", "neck"))])
    still = [(max(0, q[0] - t0), min(n, q[1] + 1 - t0)) for q in marks.get("balance", [])]
    soles = [names.index(k) for k in marks.get("planted", {})]
    under = float(ahead @ T_(pos[soles].mean(0) - pos[hips])) / size if soles else 0.  # how far in front of the hips the feet stand

    def balance(R, X):
        out = X.new_zeros(())
        for a, b in still:
            go = torch.einsum("tab,b->ta", R[a:b, hips], ahead) * T_([1, 0, 1])
            go = go / go.norm(dim=1, keepdim=True).clamp_min(1e-3)
            out = out + ((((X[a:b, soles].mean(1) - X[a:b, hips]) * go).sum(1) / size - under).square()).mean() * (b - a) / n
        return out

    quiet = [(max(0, q[0] - t0), min(n, q[1] + 1 - t0)) for q in marks.get("still", [])]
    rest_ = torch.tensor([j for j, x in enumerate(names) if j == 0 and not marks.get("still_joints") or not x.startswith("tail") and x.startswith(tuple(marks.get("still_joints", [""])))])
    turns_ = rest_[rest_ > 0]
    path = torch.tensor([j for j, x in enumerate(names) if x.startswith(("pelvis", "chest", "head"))])

    def calmly(X, full):
        y = X[:, path] / size
        out = 60 * marks.get("steady", 0.) * (y[2:] - 2 * y[1:-1] + y[:-2]).square().sum((1, 2)).mean()
        for a, b in quiet:
            v = (X[a + 1:b, rest_] - X[a:b - 1, rest_]) / size
            ease_in = T_(np.clip((np.arange(b - a - 1) + (99 if a == 0 else .5)) / 8., 0, 1) ** 2)  # it comes to rest
            out = out + (ease_in * (4e4 * v.square().sum((1, 2)) + 200 * (full[a + 1:b, turns_] - full[a:b - 1, turns_]).square().sum((1, 2, 3)))).sum() / n
        return out

    calm = torch.zeros(J)  # joints whose motion is good already
    for x, strong in marks.get("keep", {}).items():
        for j in [j for j, n_ in enumerate(names) if n_.startswith(x)]:
            calm[j] = strong
    firm = T_(np.asarray(marks.get("firm", np.ones(T)), float)[t0:t1])[:, None]  # frames far from any mark hold on to what was there
    bones, over = [], {}
    for x, strong in marks.get("calm", {}).items():
        j = names.index(x)
        d_ = next((c for c, p in enumerate(parent) if p == j and c in {h_[0] for h_ in hold}), None)
        if d_ is not None:
            bones.append((j, d_, strong))
            over[d_] = T_(np.array([any(q0 <= t <= q1 for j_, q0, q1 in hold if j_ == d_) for t in range(n)], float))
    # How far the legs of an animal on four legs fold, and to which side. Without it a mark on a paw can be reached with a hock that breaks.
    folds, ways = [], []
    if {"L_hock", "R_hock", "L_front_elbow", "R_front_elbow"} <= set(names):
        for side in "LR":
            for top, most, chain in (("pelvis", 138., ("hip", "knee", "hock")), ("pelvis", 138., ("knee", "hock", "paw")), ("chest", 138., ("front_shoulder", "front_elbow", "front_wrist")), ("chest", 125., ("front_elbow", "front_wrist", "front_paw"))):
                i_ = [names.index(side + "_" + q) for q in chain]
                u_, v_ = pos[i_[1]] - pos[i_[0]], pos[i_[2]] - pos[i_[1]]
                folds.append((i_, float(np.cos(np.radians(most)))))
                out_ = max(abs(float(w @ np.asarray(rig.left))) / max(float(np.linalg.norm(w)), 1e-9) for w in (u_, v_))
                if chain[-1] != "front_paw" and out_ < .5 and top in names:  # a wrist gives both ways, and the legs of a lizard go out to the side
                    ways.append((i_, names.index(top), float(np.sign(np.cross(u_, v_) @ np.asarray(rig.left)))))

    def sound(R, X):
        out = X.new_zeros(())
        way = lambda i_: (X[:, i_[1]] - X[:, i_[0]], X[:, i_[2]] - X[:, i_[1]])
        for i_, least in folds:
            u, v = way(i_)
            out = out + (least - (u * v).sum(1) / (u.norm(dim=1) * v.norm(dim=1)).clamp_min(1e-6)).clamp_min(0).square().mean()
        for i_, top, sign in ways:
            u, v = way(i_)
            bow = (torch.linalg.cross(u, v) * torch.einsum("tab,b->ta", R[:, top], left)).sum(1) / (u.norm(dim=1) * v.norm(dim=1)).clamp_min(1e-6)
            out = out + (.05 - sign * bow).clamp_min(0).square().mean()
        return out
    opt = torch.optim.Adam([dict(params=[d], lr=.03), dict(params=[move], lr=.006)])
    near = None
    for i in range(iterations):
        for g in opt.param_groups:
            g["lr"] = g["lr"] * (.1 if i == int(iterations * .8) else 1)
        R, X = pose()
        x = pinned(R, X)
        c = torch.einsum("mab,mb->ma", cR[P_t], x) + ct[P_t]
        uv = c[:, :2] / c[:, 2:].clamp_min(1e-3) * f + T_([W / 2, H / 2])
        e = ((uv - P_xy) * unit[P_t]).square().sum(1)
        pin = (P_w * torch.log1p(e / 9.) * 9.).sum() / n
        s = X.new_zeros(())
        for t, q in curves:
            y = X[t, tail]
            y = torch.cat([y[:-1] + (y[1:] - y[:-1]) * g for g in (0., .25, .5, .75)] + [y[-1:]])
            v = y @ cR[t].T + ct[t]
            v = v[:, :2] / v[:, 2:].clamp_min(1e-3) * f + T_([W / 2, H / 2])
            D = (torch.cdist(q[None], v[None])[0] * unit[t])
            s = s + (D[:-1].min(1).values.square() + 0).clamp_max(900).sum() * .5 + D[-1, -1].square().clamp_max(2500)
        s = s / n
        sk = see(skin(R, X))
        if i % 20 == 0 or near is None:
            with torch.no_grad():
                p = sk.numpy()
                near = torch.tensor(np.stack([cKDTree(p[t]).query(edge[t].numpy())[1] for t in range(n)]))
                q = np.round(p).astype(int)
                back = T_(np.stack([far[t][np.clip(q[t][:, 1], 0, H - 1), np.clip(q[t][:, 0], 0, W - 1)] for t in range(n)]))
        out = ((sk - back) * unit[:, None]).square().sum(-1)
        cover = ((torch.gather(sk, 1, near[..., None].expand(-1, -1, 2)) - edge) * unit[:, None]).square().sum(-1)
        rim = torch.log1p(out / 25.).mean() * 25 + torch.log1p(cover / 25.).mean() * 25 * .6
        foot = X.new_zeros(())
        for j, q0, q1 in hold:
            y = X[q0:q1 + 1, j] / size
            foot = foot + (y[:, [0, 2]] - y[:, [0, 2]].mean(0)).square().sum() + (y[:, 1] - level[j] / size).square().sum()
            if j in end:
                y = X[q0:q1 + 1, end[j]] / size
                foot = foot + .5 * (y[:, [0, 2]] - y[:, [0, 2]].mean(0)).square().sum() + .5 * (y[:, 1] - tip[j] / size).square().sum()
        low = (-(X[:, [j for j in end] + list(end.values())] if end else X[:, :1])[..., 1] / size).clamp_min(0).square().sum()
        lean = torch.einsum("tjab,b->tja", R[:, trunk], left)[..., 1].square().sum(1).mean()
        jerk = ((X[2:] - 2 * X[1:-1] + X[:-2]) / size).square().sum((1, 2)).mean()
        for j, d_, strong in bones:  # the bone over a foot that stands: no trembling towards the camera, which the picture does not show
            y = (X[:, j] - X[:, d_]) / size
            jerk = jerk + strong * ((y[3:] - 3 * y[2:-1] + 3 * y[1:-2] - y[:-3]).square().sum(1) * over[d_][1:-2]).mean()
        full = L0 @ turn(d * loose * ok[..., None])
        bend = ((full[2:] - 2 * full[1:-1] + full[:-2]).square().sum((2, 3)) * stiff).sum(1).mean()
        stay = ((d * ok[..., None]).square().sum(-1) * stiff).sum(1).mean()
        loss = 2.4 * pin + marks.get("limits", 900.) * sound(R, X) + marks.get("outline", 1.) * (.8 * s + 1.0 * rim) + 9e4 * foot / n + 5e4 * low / n + 300 * jerk + 6. * bend + .7 * stay + marks.get("upright", 6.) * lean + marks.get("knees", 3e3) * splay(R, X) + 900. * tipped(R) + marks.get("apart", 4e3) * 25 * apart(R, X) + ((3 - full.diagonal(dim1=2, dim2=3).sum(-1)) * ease).sum(1).mean() + 4e3 * balance(R, X) + calmly(X, full) + ((3 - (Lb * full).sum((2, 3))) * hold_on).sum(1).mean() + marks.get("steady", 0.) * ((d[2:, slow] - 2 * d[1:-1, slow] + d[:-2, slow]).square().sum((1, 2)).mean() * 20 + (d[1:, slow] - d[:-1, slow]).square().sum((1, 2)).mean()) + ((d * ok[..., None]).square().sum(-1) * calm * firm).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if i % 100 == 0 or i == iterations - 1:
            log("%4d  marks %.1f px  outline %.2f  feet %.2f%%  smooth %.3f  knees %.1f%%  legs too close %.1f cm" % (i, float((e.detach().sqrt() / unit[P_t][:, 0]).mean()) if len(e) else 0., rim.item(), 100 * ((foot / max(1, sum(q1 - q0 + 1 for _, q0, q1 in hold))).sqrt().item()), bend.item(), 100 * float((splay(R, X).detach() / max(1, 2 * len(legs))).sqrt()), size * float(apart(R, X).detach().sqrt())))
    with torch.no_grad():
        R, X = pose()
        x = pinned(R, X)
        c = torch.einsum("mab,mb->ma", cR[P_t], x) + ct[P_t]
        e = (c[:, :2] / c[:, 2:] * f + T_([W / 2, H / 2]) - P_xy).square().sum(1).sqrt().numpy()
    Rn, Xn = R0.copy(), X0.copy()
    k = np.where(free)[0]
    Rn[t0 + k], Xn[t0 + k] = true(R.numpy()[k].astype(float)), X.numpy()[k]
    held = {names.index(k): q for k, q in marks.get("planted", {}).items()}  # a stand counts to its end, also where only a part of the clip was solved again
    con = [list(c) for c in z["contacts"] if c[2] not in held and (c[1] < a or c[0] > b)] + [[max(0, s), min(T - 1, e), j] for j, q in held.items() for s, e in q]
    con = sorted({tuple(int(v) for v in c) for c in con})  # each stand once
    z.update(R=Rn, P=Xn, contacts=np.array(con, int))
    return z, e, (P_t.numpy() + t0, P_j.numpy())

TRUNK = ("pelvis", "spine", "chest")


def shown(project):
    """The skin as Maya shows it: a function of the frame, and how many frames there are."""
    st = Reader(project, "standing")
    n = len(st["joints"])
    r = st if "weight_joints" in st["arrays"] else Reader(project, "rig")
    P = np.array(st.array("points")).reshape(-1, 3)
    M = np.array(st.array("motion")).reshape(-1, n, 4, 4)
    I, w = np.array(r.array("weight_joints")).reshape(len(P), -1), np.array(r.array("weights")).reshape(len(P), -1)
    hp = np.c_[P, np.ones(len(P))]
    return (lambda t: np.einsum("vk,vb,vkbc->vc", w, hp, M[t][I])[:, :3]), len(M)


def marks_from(project, pins, log=print, now=None):
    """What was pinned in Maya, as marks for solve(). Only the limb that was pinned moves, unless the whole body may."""
    rig = pickle.load(open(os.path.join(project, "solved.pkl"), "rb"))
    names, parent, z = list(rig.names), list(rig.parent), np.load(os.path.join(project, "match.npz"))
    now = now or z  # the motion that Maya shows
    mesh, r = Reader(project, "mesh"), Reader(project, "rig")
    V, K = np.array(mesh.array("points")).reshape(-1, 3), r["influences"]
    I, w = np.array(r.array("weight_joints")).reshape(-1, K), np.array(r.array("weights")).reshape(-1, K)
    T, skin = len(z["R"]), None
    points, frames, touched, held = {}, {}, [], []
    for p in pins.get("pins", []) + pins.get("auto", []):
        goals = {int(k): (v, 1.6) for k, v in p.get("goals", {}).items()}
        for k, v in p.get("tracked", {}).items():
            goals.setdefault(int(k), (v, .2 if p["name"].startswith("auto") else .5))
        goals = {k: v for k, v in goals.items() if 0 <= k < T}
        if not goals:
            continue
        if "at" in p and "joint" in p and p["joint"] in names:
            j = names.index(p["joint"])
        else:
            if "index" not in p:  # the spot on the skin that was grabbed
                skin = skin or shown(project)[0]
                p["index"] = int(np.linalg.norm(skin(int(p["frame"])) - np.array(p["world"]), axis=1).argmin())
            i = p["index"]
            by = {}
            for j, v in zip(I[i], w[i]):
                by[int(j)] = by.get(int(j), 0.) + float(v)
            j = max(by, key=by.get)
            while names[j].endswith("_end"):
                j = parent[j]
            p["joint"] = names[j]
        touched.append(j)
        if "at" not in p:  # where that spot lies on the solver's own mesh, which is not quite the skin that Maya shows
            skin = skin or shown(project)[0]
            near, spots = sorted(goals), []
            for t in np.unique(np.linspace(max(0, near[0] - 5), min(T - 1, near[-1] + 5), 12).astype(int)):
                Rt, Xt, u = now["R"][t][I[i]], now["P"][t][I[i]], w[i] / w[i].sum()
                A = np.einsum("k,kab->ab", u, Rt)
                y = skin(t)[i] - np.einsum("k,ka->a", u, Xt - np.einsum("kab,kb->ka", Rt, np.asarray(rig.pos)[I[i]]))
                spots.append(np.linalg.solve(A + 1e-3 * np.eye(3), y + 1e-3 * V[i]))
            spot = np.median(spots, 0)
            p["at"] = (V[i] if np.linalg.norm(spot - V[i]) > .06 * np.ptp(V, axis=0).max() else spot).tolist()
        spot = np.array(p["at"])
        for strong in {v[1] for v in goals.values()}:
            points["%s_%g" % (p["name"], strong)] = dict(joint=names[j], at=spot.tolist(), weight=strong)
        for k, (xy, strong) in goals.items():
            frames.setdefault(str(k), {})["%s_%g" % (p["name"], strong)] = xy
            held.append(k)
    contacts = [[int(v) for v in c] for c in z["contacts"]] if "contacts" in z else []
    earlier = {}
    for s, e, j in contacts:
        earlier.setdefault(j, []).append(float(np.median(z["P"][s:e + 1, j, 1])))
    for a, b in pins.get("still", []):
        held += [int(a), int(b)]
    for s in pins.get("stands", []):  # a stand that was named by hand replaces what was found there
        j = names.index(s["foot"])
        contacts = [c for c in contacts if c[2] != j or c[1] < s["from"] or c[0] > s["to"]] + [[int(s["from"]), int(s["to"]), j]]
        touched.append(j)
        held += [int(s["from"]), int(s["to"])]
    if pins.get("level_head") and "head" in names:
        touched.append(names.index("head"))
        held += [] if held else [0, T - 1]
    for a, b, legs in pins.get("apart", []):  # legs that cross or go through each other there
        held += [int(a), int(b)]
        touched += [names.index(n) for n in legs if n in names]
    if not held:
        raise ValueError("no pins yet")
    whole = bool(pins.get("whole") or pins.get("still")) or any(names[j].startswith(TRUNK) for j in touched)
    free = set()
    for j in touched:
        top = j
        while parent[top] >= 0 and not names[parent[top]].startswith(TRUNK):
            top = parent[top]
        grow = {top}
        for c in range(len(names)):  # parents come first
            if parent[c] in grow:
                grow.add(c)
        free |= grow
    reach = int(pins.get("reach", 10))
    a, b = max(0, min(held) - reach), min(T - 1, max(held) + reach)
    if a <= 3:
        a = 0
    if b >= T - 4:
        b = T - 1
    for _ in range(3):  # a stand of a leg that moves is solved as one: the foot must not slide in the middle of it
        for s, e, j in contacts:
            if (j in free or whole) and s <= b and e >= a:
                a, b = max(0, min(a, s - 4)), min(T - 1, max(b, e + 4))
    planted, height = {}, {}
    for s, e, j in contacts:
        planted.setdefault(names[j], []).append([s, e])
        height[names[j]] = float(np.median(earlier[j]) if j in earlier else np.percentile(z["P"][:, j, 1], 5))
    marks = dict(points=points, frames=frames, planted=planted, height=height, knees=0, apart=4e3 if pins.get("apart") else 0, upright=0, samples=3000 if whole else 1600)
    marks.update({"from": a, "to": b, "still": pins.get("still", [])})
    if whole:
        marks["keep"] = {**{k: 14. for k in TRUNK}, "neck": 3., "head": 1., "tail": 6., "L_": 1.5, "R_": 1.5}
        marks["steady"] = 60.
    else:
        marks["fixed"] = [n for j, n in enumerate(names) if j not in free]
        marks["keep"] = {"neck": .6, "head": .3, "tail": 2., "L_": .5, "R_": .5, "L_scapula": 12., "R_scapula": 12.}
        if any(names[j].startswith(("neck", "head")) for j in touched):
            marks["natural"] = {"neck": 5.}  # the neck shares the turn between its joints
    marks["calm"] = {names[parent[j]]: 80. for j in {c[2] for c in contacts} if (j in free or whole) and len([l for l in rig.limbs if j == l["joints"][-1] and len(l["joints"]) > 3])}
    away = np.abs(np.arange(T)[:, None] - np.array(sorted(set(held)))[None]).min(1)
    marks["firm"] = (1 + 25 * np.clip((away - 3) / 6., 0, 1) ** 2).tolist()
    if pins.get("auto"):  # a network is right within a few pixels, the edge of the animal is exact
        marks["outline"] = 2.5
    marks.update(pins.get("also", {}))
    if pins.get("level_head") and "head" in names:
        marks["roll"] = {k: [min(held), max(held)] for k in ("head", "neck_02") if k in names}
    log("solved again: frames %d to %d, %s" % (a, b, "the whole body" if whole else ", ".join(names[j] for j in sorted(free) if not names[j].endswith("_end"))))
    return marks


def camera(project, z):
    """The camera for Maya: world matrices as row vectors. A new horizon turns it."""
    old = Reader(project, "camera")
    R, t = z["cam_R"], z["cam_t"]
    m = np.zeros((len(R), 4, 4))
    m[:, 3, 3] = 1
    m[:, :3, :3] = np.swapaxes(np.swapaxes(R, 1, 2) @ np.diag([1., -1., -1.]), 1, 2)
    m[:, 3, :3] = -np.einsum("tba,tb->ta", R, t)
    w = Writer(project, "camera")
    w.add("matrix", m.reshape(-1), "d")
    w.data = {k: v for k, v in old.data.items() if k != "arrays"}
    w.save()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--marks", help="a file with marks, as described above")
    ap.add_argument("--pins", help="the pins that were set in Maya; their file")
    ap.add_argument("--masks", help="the cut-out as an array of frames; the one of the project otherwise")
    ap.add_argument("--iterations", type=int, default=0)
    args = ap.parse_args()
    say = lambda s: print(s, flush=True)
    torch.set_num_threads(max(2, (os.cpu_count() or 4) // 2))
    m = os.path.join(args.project, "match.npz")
    if not os.path.isfile(m + ".before"):
        shutil.copyfile(m, m + ".before")
    shown_now = dict(np.load(m))
    shutil.copyfile(m + ".before", m)  # always from the motion before any pin: a pin that is taken away leaves nothing behind
    if args.pins:
        pins = json.load(open(args.pins, encoding="utf-8"))
        if not any(pins.get(k) for k in ("pins", "auto", "stands", "still", "level_head", "apart")):
            say("No pins: back to the motion from before the pins.")
            sys.exit(0)
        marks = marks_from(args.project, pins, say, shown_now)
        json.dump(pins, open(args.pins, "w", encoding="utf-8"), indent=1)
    else:
        marks = json.load(open(args.marks))
    out, e, _ = solve(args.project, args.masks, marks, args.iterations or (260 if args.pins else 700), log=say)
    np.savez(m, **out)
    if marks.get("horizon") is not None:
        camera(args.project, out)
    say(("Pins: %.1f pixels away on average, %.1f at worst." % (e.mean(), e.max()) if len(e) else "Done, without pins on the skin.") if args.pins else
        "marks: %.1f pixels away on average, %.1f at worst. Now: python -m izanagi.solver match --project %s" % (e.mean(), e.max(), args.project))
