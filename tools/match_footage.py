"""Locks the solved rig to the footage: python match_footage.py --project P --camera cam.npz --masks masks.npy --frames "f_%03d.png"

cam.npz: R (T,3,3), t (T,3), f: world to camera, x right, y down, z forward, focal in pixels.
Every frame, the outline of the skin is pulled on the outline of the animal and points of the
fur are followed in the image; joints may leave ActionMesh's motion a little, smoothly. Paws
that stand still stay still in the world. Needs PyTorch (CPU is enough)."""
import argparse, copy, json, os, pickle, re, sys
import dlls  # before torch
import cv2, numpy as np, torch
import pictures  # noqa: F401, E402  (folders with accents)
from scipy.ndimage import distance_transform_edt as edt
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from izanagi.bundle import Reader, Writer
import first_look, girth, legs, proportions, relief, stance, tails

ap = argparse.ArgumentParser()
for a in ("project", "camera", "masks", "frames"):
    ap.add_argument("--" + a, required=True)
ap.add_argument("--level", action="store_true", help="the camera's world already has +y up")
ap.add_argument("--iterations", type=int, default=500)
ap.add_argument("--free", type=float, default=1., help="how far joints may leave ActionMesh's motion")
ap.add_argument("--pitch", type=float, help="degrees the camera looks down on the first frame, if known; found from the feet otherwise")
ap.add_argument("--swing", type=float, default=60., help="how firmly the legs stay under the body, seen from the front")
ap.add_argument("--steady", type=float, default=30., help="how firmly the trunk and head stay on a smooth path")
ap.add_argument("--arcs", type=float, default=30., help="how firmly a limb blurred by speed goes on a smooth arc between its clear poses")
ap.add_argument("--smear", type=float, default=.4, help="how much hands and feet go where their blur is")
ap.add_argument("--back", type=float, default=1.2, help="how firmly the back stays a smooth curve")
ap.add_argument("--no-stance", dest="stance", action="store_false", help="leave the depth of planted paws as the outline alone has it")
ap.add_argument("--no-hinges", dest="hinges", action="store_false", help="leave the legs free in depth, not as hinges under the body")
ap.add_argument("--pins", help="a file that says where hooves or paws stand in the footage: {\"L_front_paw\": {\"12\": [x, y]}}, pixels, frames from 1; pins.json next to the cut-out if there is one")
ap.add_argument("--no-proportions", dest="proportions", action="store_false", help="keep the length of the model's tail")
ap.add_argument("--no-tail", dest="tail", action="store_false", help="leave the tail as the outline alone has it")
ap.add_argument("--without", default="", help="track,depth,animal: go on without this network, with a weaker result. Four legs need all three: tools/together.py")
ap.add_argument("--no-depth", dest="depth", action="store_false", help="do not ask Depth Anything V2 which way the animal faces and where its tail goes")
args = ap.parse_args()
D = torch.float32
torch.set_num_threads(2)
T_ = lambda a: torch.tensor(np.asarray(a), dtype=D)
rig = pickle.load(open(os.path.join(args.project, "solved.pkl"), "rb"))
stand = Reader(args.project, "standing")
size, names, parent = stand["size"], list(rig.names), rig.parent
T, J = rig.R.shape[:2]
legs.WALKS = stand["type"] == "quadruped"
WITHOUT = [w for w in args.without.split(",") if w]
TOGETHER = stand["type"] == "quadruped" and "animal" not in WITHOUT and args.iterations > 100
if TOGETHER:  # everything that the last step needs has to be there before the first one starts
    import together
    together.stop_without(WITHOUT)
    # The outline alone only has to say where the animal is and how the camera looks at it: the legs and the tail come later.
    args.iterations, args.stance, args.hinges, args.tail = max(101, int(.4 * args.iterations)), False, False, False
    torch.set_num_threads(max(2, min(6, (os.cpu_count() or 4) // 2)))
cam = np.load(args.camera)
if stand["type"] == "serpent":  # its motion comes from its middle line alone
    import serpent
    m_, r_ = Reader(args.project, "mesh"), Reader(args.project, "rig")
    k_ = r_["influences"]
    serpent.match(args.project, rig, stand, np.array(m_.array("points")).reshape(-1, 3), np.array(m_.array("faces")).reshape(-1, 3), np.array(r_.array("weight_joints")).reshape(-1, k_),
                  np.array(r_.array("weights")).reshape(-1, k_), np.load(args.masks), cam, args.frames, log=lambda m: print(m, flush=True))
    sys.exit()
import manylegs
if manylegs.fits(names, cam):  # eight legs are followed one by one
    manylegs.run(args.project, args.camera, args.masks, args.frames, lambda m: print(m, flush=True))
    sys.exit()
M = np.load(args.masks)[:T].astype(bool)
H, Wd = M.shape[1:]
f = float(cam["f"])
flip = np.diag([1., -1, -1])
if args.pitch is not None and "level" in cam:
    print("The camera of this folder knows how it is tilted. --pitch %.1f takes its place" % args.pitch, flush=True)
args.level = args.pitch is None and (args.level or "level" in cam)
Rc, tc = np.asarray(cam["R"])[:T] , np.asarray(cam["t"])[:T]
G = [cv2.imread(args.frames % (i + 1), 0) for i in range(T)]
RELIEF = relief.load(args.frames, M, os.path.dirname(os.path.abspath(args.masks)), log=lambda m: print(m, flush=True)) if args.depth else None

# skin of the solver's mesh, on its rest pose
mesh = Reader(args.project, "mesh")
V = np.array(mesh.array("points")).reshape(-1, 3)
F = np.array(mesh.array("faces")).reshape(-1, 3)
rj = Reader(args.project, "rig")
K = rj["influences"]
SI = np.array(rj.array("weight_joints")).reshape(-1, K)
SW = np.array(rj.array("weights")).reshape(-1, K)
SI, SW = SI[:, :6], SW[:, :6] / SW[:, :6].sum(1, keepdims=True)
Vt, SIt, SWt = T_(V), torch.tensor(SI, dtype=torch.long), T_(SW)
rest = T_(rig.pos)
local = np.stack([rig.R[:, j] if p < 0 else np.swapaxes(rig.R[:, p], 1, 2) @ rig.R[:, j] for j, p in enumerate(parent)], 1)
local = T_(local)


BACK = [[names.index(n) for n in row if n in names] for row in
        (["pelvis"] + [n for n in names if n.startswith("spine")] + ["chest", "neck_01"], ["pelvis"] + [n for n in names if n.startswith("tail_")])]
BACK = [c for c in BACK if len(c) > 3]


def swings():
    """Legs swing forwards and back, hardly sideways: for the lower joints of every leg, the bone
    that carries the leg, the leg's first joint, the sideways direction and the usual distance."""
    out = []
    for first, rest_ in (("hip", ("knee", "hock", "paw")), ("front_shoulder", ("front_elbow", "front_wrist", "front_paw"))):
        row = [[names.index(s + n) for s in ("L_", "R_") if s + n in names] for n in (first,) + rest_]
        if any(len(r) < 2 for r in row):
            continue
        carry = parent[row[0][0]]
        while names[carry][:2] in ("L_", "R_"):
            carry = parent[carry]
        across = rig.pos[row[0][0]] - rig.pos[row[0][1]]
        across = across / np.linalg.norm(across)
        for l, r in row[1:]:
            far = [(rig.pos[l] - rig.pos[row[0][0]]) @ across, -(rig.pos[r] - rig.pos[row[0][1]]) @ across]
            out += [(carry, row[0][0], l, across, np.mean(far)), (carry, row[0][1], r, -across, np.mean(far))]
    return out


SWING = swings()
CORE = [j for j, n in enumerate(names) if n.startswith(("pelvis", "spine", "chest", "neck", "head")) and not n.endswith("_end")]


def rodrigues(v):
    a = (v.square().sum(-1, keepdim=True) + 1e-12).sqrt()
    k, z = v / a, torch.zeros_like(v[..., 0])
    S = torch.stack([torch.stack([z, -k[..., 2], k[..., 1]], -1), torch.stack([k[..., 2], z, -k[..., 0]], -1), torch.stack([-k[..., 1], k[..., 0], z], -1)], -2)
    a = a[..., None]
    return torch.eye(3) + torch.sin(a) * S + (1 - torch.cos(a)) * (S @ S)


# The rig lives in ActionMesh's space: seen from the front (+z). view: that space to the camera.
par = dict(turn=torch.zeros(T, 3), move=torch.zeros(T, 3), bend=torch.zeros(T, J, 3))


def pose(par):
    """World rotations and positions in the camera's axes (x right, y up, z towards the viewer)."""
    d = rodrigues(par["bend"])
    R, P = [], []
    for j, p in enumerate(parent):
        if p < 0:
            R.append(rodrigues(par["turn"]) @ local[:, j] @ d[:, j])
            P.append(par["move"])
        else:
            R.append(R[p] @ local[:, j] @ d[:, j])
            P.append(P[p] + torch.einsum("tab,b->ta", R[p], rest[j] - rest[p]))
    return torch.stack(R, 1), torch.stack(P, 1)


def skin(R, P, t, v):
    """Points of vertices v at frames t (same shape)."""
    j = SIt[v]
    tt = t[..., None].expand(j.shape)
    x = torch.einsum("...kab,...kb->...ka", R[tt, j], Vt[v][..., None, :] - rest[j]) + P[tt, j]
    return (SWt[v][..., None] * x).sum(-2)


def project(x):
    z = (-x[..., 2:]).clamp_min(1e-3)
    return torch.cat([x[..., :1] / z * f + Wd / 2, -x[..., 1:2] / z * f + H / 2], -1)


# From how high the camera looks: the animal stands upright in ActionMesh's space, the footage may look down on it.
LOOK = None
with torch.no_grad():
    few, faces_ = first_look.simpler(V, F)
    R, P = pose(par)
    P = P + T_(rig.P[:, :1])
    few = torch.tensor(few)
    seen_ = skin(R, P, torch.arange(T)[:, None].expand(T, len(few)), few[None].expand(T, -1)).numpy()
    down = np.degrees(np.arcsin(np.clip(-Rc[:, 2, 1], -1, 1)))
    known = float(down[0]) if args.level else args.pitch
    look_ = lambda known: first_look.solve(seen_, faces_, M, down - down[0], known, relief=RELIEF, log=lambda m: print(m, flush=True))
    tilt, yaw, before_, after_ = look_(known)
    if args.level and "doubt" in cam:  # this ground is a guess from the background: a slope or a wall behind the animal passes for one
        free = look_(None)
        if abs(free[0] - tilt) > 12 and free[3] > after_ + .06:
            print("The ground that the background shows is not the one the animal stands on (%.0f degrees apart; the outline fits %.2f with it and %.2f without): "
                  "it is taken from under the feet instead" % (abs(free[0] - tilt), after_, free[3]), flush=True)
            args.level, known = False, None
            tilt, yaw, before_, after_ = free
    if args.level or known is not None or np.ptp(yaw) + abs(yaw[0]) > 0 or tilt > 10 and after_ > before_ + .01:
        LOOK = tilt
        VIEW = T_(np.stack([first_look.view(tilt + d, y) for d, y in zip(down - down[0], yaw)]))
        local[:, 0] = VIEW @ local[:, 0]

BIRD_ = "L_wing_shoulder" in names


def share_height(glb, info):
    """The standing height stays the same when a tail that was held up gets shorter."""
    from izanagi.solver.glb import load_animated_glb
    return np.ptp(load_animated_glb(glb).rest[:, 1]) * info["scale"] / np.ptp(V[:, 1])


# first placing: size and position of the outline
box = np.array([[*(np.nonzero(m.any(0))[0][[0, -1]]), *(np.nonzero(m.any(1))[0][[0, -1]])] for m in M], float)
with torch.no_grad():
    par["move"][:] = T_(rig.P[:, 0])
    R, P = pose(par)
    ids = torch.arange(0, len(V), 7)
    pts = skin(R, P, torch.arange(T)[:, None].expand(T, len(ids)), ids[None].expand(T, -1)).numpy()
wide, tall = np.ptp(pts[..., 0], 1), np.ptp(pts[..., 1], 1)
area = np.array([m.sum() for m in M])
depth = f * np.sqrt(wide * tall) / np.sqrt((box[:, 1] - box[:, 0]) * (box[:, 3] - box[:, 2]))
depth = np.full(T, 1.) * cv2.GaussianBlur(depth[:, None], (1, 31), 0, borderType=cv2.BORDER_REPLICATE)[:, 0]
mid = np.stack([(box[:, 0] + box[:, 1]) / 2 - Wd / 2, H / 2 - (box[:, 2] + box[:, 3]) / 2], 1) / f * depth[:, None]
c = np.stack([(pts[..., 0].min(1) + pts[..., 0].max(1)) / 2, (pts[..., 1].min(1) + pts[..., 1].max(1)) / 2, pts[..., 2].mean(1)], 1)
par["move"] = par["move"] + T_(np.c_[mid, -depth] - c)
if LOOK is not None:  # a long tail in the depth says nothing about the size: the trunk does
    with torch.no_grad():
        R, P = pose(par)
        x_ = skin(R, P, torch.arange(T)[:, None].expand(T, len(few)), few[None].expand(T, -1)).numpy()
        par["move"] = par["move"] + T_(first_look.place(x_, faces_, M, f))
        depth = -(par["move"][:, 2]).numpy()
TAIL = proportions.chain(rig)
if args.proportions and len(TAIL) > 3 and not BIRD_ and stand["type"] not in ("spider", "octopus") and args.iterations > 100:  # is the model's tail as long as the animal's?
    with torch.no_grad():
        few_, fine_ = first_look.simpler(V, F, 2500)
        w_ = np.zeros((len(few_), J))
        for i in range(SI.shape[1]):
            np.add.at(w_, (np.arange(len(few_)), SI[few_, i]), SW[few_, i])
        p0, t_ = dict(par, move=T_(rig.P[:, 0])), torch.tensor(few_)[None].expand(T, -1)
        R, P = pose(p0)
        x_, R, P = skin(R, P, torch.arange(T)[:, None].expand(T, len(few_)), t_).numpy().astype(float), R.numpy().astype(float), P.numpy().astype(float)
        at_ = first_look.place(x_, fine_, M, f)
        share = proportions.measure(lambda t, s: proportions.shorter(x_[t], w_, TAIL, R[t], P[t], s) + at_[t], fine_, M, f, log=lambda m: print(m, flush=True))
    if share < .8 or share > 1.3:
        import subprocess
        print("The model's tail is made %.2f times as long, and the rig is made again from there" % share, flush=True)
        glb = proportions.rebuild(args.project, rig, mesh, share)
        solver = lambda *a: subprocess.run([sys.executable, "-m", "izanagi.solver", *a, "--project", args.project], check=True, env=dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])))
        high = np.ptp(V[:, 1]) * float(share_height(glb, mesh))
        guides, was_ = json.load(open(os.path.join(args.project, "skeleton.json"), encoding="utf-8")), (mesh["scale"], np.array(mesh["offset"]))
        solver("detect", "--glb", glb, "--type", stand["type"], "--height", str(high), *(["--backwards"] if mesh.get("backwards", False) else []))
        # the guides as they were, moved by hand or not, on the new tail
        now_ = Reader(args.project, "mesh")
        if [g["name"] for g in guides["joints"]] == names:
            old_ = proportions.shorter(np.asarray(rig.pos, float), np.eye(J), TAIL, None, np.asarray(rig.pos, float), share)
            for g, x in zip(guides["joints"], (old_ / was_[0] - was_[1] + np.array(now_["offset"])) * now_["scale"]):
                if g["name"] in guides.get("auto", {}):  # what the lessons and the person changed stays the same change
                    guides["auto"][g["name"]] = (x + np.array(guides["auto"][g["name"]]) - g["position"]).tolist()
                g["position"] = x.tolist()
            json.dump(guides, open(os.path.join(args.project, "skeleton.json"), "w", encoding="utf-8"), indent=1)
        solver("bind")
        sys.exit(subprocess.run([sys.executable, *sys.argv, "--no-proportions"]).returncode)
print("distance / size of the animal: %.1f" % (depth.mean() / size))

# outlines and distance maps
N = 320
CT = []
for m in M:
    q = max(cv2.findContours(m.astype(np.uint8), 0, 1)[0], key=len)[:, 0]
    CT.append(q[np.linspace(0, len(q) - 1, N).astype(int)])
CT = np.array(CT, float)
edge = (CT[..., 0] < 3) | (CT[..., 0] > Wd - 4) | (CT[..., 1] < 3) | (CT[..., 1] > H - 4)  # cut by the frame
# Next to something the cut-out left out (a hand smeared by speed), its edge is not the edge of the body.
DOUBT = os.path.join(os.path.dirname(os.path.abspath(args.masks)), "doubts.npz")
DOUBT = np.load(DOUBT)["arr_0"][:T] if os.path.isfile(DOUBT) else np.zeros_like(M)
if len(DOUBT) != T or DOUBT.shape != M.shape:
    DOUBT = np.zeros_like(M)
OUT = T_(np.stack([edt(~(m | d)) for m, d in zip(M, DOUBT)]))
r_ = 2 * int(.012 * max(H, Wd) / 2) + 1
beside = np.stack([cv2.blur(d.astype(np.float32), (r_, r_))[c[:, 1].astype(int), c[:, 0].astype(int)] for d, c in zip(DOUBT, CT)])
CTt, KEEP = T_(CT), T_(~edge * np.clip(1.15 - 3.5 * beside, .1, 1))
# Errors count in parts of the animal, not in pixels: it can be far away on one frame and close on another.
across = np.hypot(box[:, 1] - box[:, 0], box[:, 3] - box[:, 2])
across = cv2.GaussianBlur(cv2.medianBlur(across.astype(np.float32)[:, None], 5), (1, 15), 0, borderType=cv2.BORDER_REPLICATE)[:, 0]
ZOOM = T_(np.clip(500 / across, .5, 2.5) ** 2)[:, None]
# What touches the ground matters most: the lowest stretch of the outline.
LOW = T_(np.exp(-((CT[..., 1].max(1, keepdims=True) - CT[..., 1]) / (.05 * across[:, None])) ** 2))
TT = torch.arange(T)[:, None]
part = np.array([0 if n[:2] in ("L_", "R_") else 1 for n in names])
end = np.array([not rig.deform[j] for j in range(J)])
loose = np.array([.10 if part[j] else .16 for j in range(J)])
for j, n in enumerate(names):
    if n.startswith("tail"):
        loose[j] = .5
    if n in ("head", "neck_02"):
        loose[j] = .25
    if n[2:] in ("paw", "front_paw"):
        loose[j] = .25
BIRD = "L_wing_shoulder" in names
if BIRD:  # a bird's trunk is one piece of bone, and folded wings lie on it
    folded = np.ptp([rig.pos[names.index(n)][0] for n in ("L_wing_end", "R_wing_end") if n in names]) < .6 * size
    for j, n in enumerate(names):
        if n.startswith(("spine", "chest")) or folded and ("wing" in n or "clavicle" in n):
            loose[j] = .03
loose = T_(loose * args.free)[None, :, None]
stand_low = min(rig.pos[j][1] for j in range(J)) - V[:, 1].min()
feet = [j for j, n in enumerate(names) if n[2:] in ("paw", "front_paw", "ball") or re.match(r"leg\d_paw$", n[2:])]
if "L_front_paw" in names and "L_paw" in names and len(legs.chains(names, rig.pos)) == 2:  # hands that never touch the ground
    feet = [j for j in feet if names[j][2:] != "front_paw"]
toes = [names.index(names[j] + "_end") if names[j] + "_end" in names else j for j in feet]
POINTED = any(re.match(r"leg\d_paw$", names[j][2:]) for j in feet)  # a spider stands on the tips of its legs and pivots over them
THIN = 3. if POINTED else 1.  # its legs are thin for the size of the whole animal: the outline has to sit closer
if POINTED:
    feet = list(toes)
Rw, tw = T_(np.swapaxes(Rc, 1, 2)), T_(tc)  # camera to world
FL = T_(flip)


def world(x):  # (T, n, 3) in the camera's axes to the footage's world, unit of the rig
    return torch.einsum("tab,tnb->tna", Rw, torch.einsum("ab,tnb->tna", FL, x) - SC * tw[:, None])


SC = torch.ones(())  # the footage's unit in units of the rig, once feet are used


def fur(par):
    """Points of the fur followed in the image for a few frames, each held by the vertex it is on."""
    with torch.no_grad():
        R, P = pose(par)
        A, B, VI, Q, OFF = [], [], [], [], []
        for t in range(0, T - 2, 4):
            allv = torch.arange(len(V))
            x = skin(R, P, torch.full((len(V),), t), allv)
            u, x = project(x).numpy(), x.numpy()
            n = np.cross(x[F[:, 1]] - x[F[:, 0]], x[F[:, 2]] - x[F[:, 0]])
            vn = np.zeros_like(x)
            for k in range(3):
                np.add.at(vn, F[:, k], n)
            front = (vn * -x).sum(1) > .15 * np.linalg.norm(vn, axis=1) * np.linalg.norm(x, axis=1)
            cell = (u // 4).astype(int)
            ok = front & (cell[:, 0] >= 0) & (cell[:, 1] >= 0) & (cell[:, 0] <= Wd // 4) & (cell[:, 1] <= H // 4)
            near = np.full((H // 4 + 1, Wd // 4 + 1), 1e9)
            np.minimum.at(near, (cell[ok, 1], cell[ok, 0]), -x[ok, 2])
            ok[ok] = -x[ok, 2] < near[cell[ok, 1], cell[ok, 0]] + .05 * size
            vis = np.nonzero(ok)[0]
            if len(vis) < 50:
                continue
            tree = cKDTree(u[vis])
            m = cv2.erode(M[t].astype(np.uint8), np.ones((9, 9)))
            p0 = cv2.goodFeaturesToTrack(G[t], 260, .003, 6, mask=m)
            if p0 is None:
                continue
            d, k = tree.query(p0[:, 0])
            good, q = d < 4, p0
            off = p0[:, 0] - u[vis[k]]
            for s in range(t + 1, min(t + 9, T)):
                nx, st, _ = cv2.calcOpticalFlowPyrLK(G[s - 1], G[s], q, None, winSize=(17, 17), maxLevel=3)
                bk, s2, _ = cv2.calcOpticalFlowPyrLK(G[s], G[s - 1], nx, None, winSize=(17, 17), maxLevel=3)
                good &= (st[:, 0] & s2[:, 0]).astype(bool) & (np.linalg.norm((bk - q)[:, 0], axis=1) < .6)
                q = nx
                i = np.clip(np.round(nx[:, 0]).astype(int), 0, [Wd - 1, H - 1])
                good &= M[s][i[:, 1], i[:, 0]]
                if (s - t) % 2 == 0:
                    g = np.nonzero(good)[0]
                    A += [t] * len(g); B += [s] * len(g); VI.append(vis[k[g]]); Q.append(nx[g, 0]); OFF.append(off[g])
    if not VI:
        return None
    print("fur observations", len(A), flush=True)
    return torch.tensor(B), torch.tensor(np.concatenate(VI)), T_(np.concatenate(Q) - np.concatenate(OFF))


BASE = VIEW if LOOK is not None else torch.eye(3).expand(T, 3, 3)  # what was turned already
FIRST = local.clone()  # ActionMesh's own pose
HEAD = None  # where the head was found again by its looks
NEXT = torch.ones(T, N)  # how close a point of the outline is, along the outline, to a part that was found
OPEN, DEEP = torch.zeros(T), torch.zeros(T)  # frames where the wings are open and the model's are not, and how far away the bird is then
SHUTTER = .5
BLOB = []  # points of what is smeared: its middle is where the hand or the foot is halfway through the frame
for t, d in enumerate(DOUBT):
    q_, l_ = cv2.connectedComponents(d.astype(np.uint8))
    for i in range(1, q_):
        y, x = np.nonzero(l_ == i)
        pick = np.random.default_rng(t).choice(len(y), 24, replace=len(y) < 24)
        BLOB.append(np.c_[np.full(24, t), x[pick], y[pick]])
BLOB = np.array(BLOB, int).reshape(-1, 3)
LIMB = [j for j, n in enumerate(names) if n[:2] in ("L_", "R_") and not n.endswith("_end") and rig.deform[j] and not (BIRD and ("wing" in n or "clavicle" in n))]
OWNER = torch.tensor(SI[np.arange(len(V)), SW.argmax(1)], dtype=torch.long)
below = np.eye(J, dtype=bool)  # below[j, k]: k hangs on j
for j in range(J - 1, 0, -1):
    below[parent[j]] |= below[j]


# The hand or foot of every limb: the last joints that carry skin.
TIPS = [j for j in LIMB if (OWNER == j).sum() > 20 and not any(below[j][k] and k != j and (OWNER == k).sum() > 20 for k in LIMB)]


def smear(par):
    """(T, V) how far the outline can be trusted at every vertex: little where speed smears it in the picture."""
    with torch.no_grad():
        R, P = pose(par)
        u = torch.stack([project(skin(R, P, torch.full((len(V),), t), torch.arange(len(V)))) for t in range(T)])
        v = torch.zeros(T, len(V))
        v[1:-1] = (u[2:] - u[:-2]).norm(dim=-1) / 2
        v[0], v[-1] = (u[1] - u[0]).norm(dim=-1), (u[-1] - u[-2]).norm(dim=-1)
        v = SHUTTER * v / T_(across)[:, None]
        return (1 / (1 + (v / .08) ** 4)).clamp_min(.5)


def between(near, trust):
    """(T, limb joints) 1 where a limb is a blur: there it goes from the clear pose before to the clear pose
    after on a smooth arc, 0 where the picture shows it."""
    own = OWNER[near].numpy()
    out = np.zeros((T, len(LIMB)), np.float32)
    for i, j in enumerate(LIMB):
        mine = below[j][own]
        out[:, i] = 1 - (trust * mine).sum(1) / np.maximum(mine.sum(1), 1) * np.clip(mine.sum(1) / 4, 0, 1)
    return T_(np.clip((out - .25) / .5, 0, 1))


def hold(par):
    """The pose found so far, held steady by the rig: pops go, and joints the camera does not see follow the
    joints around them rather than what ActionMesh imagined. The fit goes on from there."""
    global local, BASE
    from izanagi.solver import rig as rigging
    owner = rig.weights.argmax(1)[: len(V)] if len(rig.weights) == len(V) else SI[np.arange(len(V)), SW.argmax(1)]
    count = np.maximum(np.bincount(owner, minlength=J), 1)
    seen = np.zeros((T, J))
    with torch.no_grad():
        R, P = pose(par)
        for t in range(T):
            x = skin(R, P, torch.full((len(V),), t), torch.arange(len(V)))
            u, x = project(x).numpy(), x.numpy()
            n = np.cross(x[F[:, 1]] - x[F[:, 0]], x[F[:, 2]] - x[F[:, 0]])
            vn = np.zeros_like(x)
            for k in range(3):
                for a in range(3):
                    vn[:, a] += np.bincount(F[:, k], n[:, a], len(V))
            front = (vn * -x).sum(1) > 0
            cell = (u // 4).astype(int)
            ok = front & (cell[:, 0] >= 0) & (cell[:, 1] >= 0) & (cell[:, 0] <= Wd // 4) & (cell[:, 1] <= H // 4)
            near = np.full((H // 4 + 1, Wd // 4 + 1), 1e9)
            np.minimum.at(near, (cell[ok, 1], cell[ok, 0]), -x[ok, 2])
            ok[ok] = -x[ok, 2] < near[cell[ok, 1], cell[ok, 0]] + .05 * size
            seen[t] = np.bincount(owner[ok], minlength=J) / count
        seen = np.clip(seen / .3, 0, 1)
        for j in range(J):  # a joint without skin of its own is seen as well as its parent
            if count[j] < 20 and parent[j] >= 0:
                seen[:, j] = seen[:, parent[j]]
        body = copy.copy(rig)
        body.R, body.P = R.numpy().astype(float), P.numpy().astype(float)
        rigging.steady(body, seen, print)
        BASE = (rodrigues(par["turn"]) @ BASE).detach()
        local = T_(np.stack([body.R[:, j] if p < 0 else np.swapaxes(body.R[:, p], 1, 2) @ body.R[:, j] for j, p in enumerate(parent)], 1))
        par = dict(turn=torch.zeros(T, 3), move=par["move"].detach().clone(), bend=torch.zeros(T, J, 3))
    return par


def fit(par, its, stage, fur_obs=None, plant=None):
    global SC, GROUND, LEVEL, OWN
    v = [par["turn"], par["move"]] + ([par["bend"]] if stage else [])
    for x in par.values():
        x.requires_grad_(False)
    for x in v:
        x.requires_grad_(True)
    groups = [dict(params=[par["turn"]], lr=.008), dict(params=[par["move"]], lr=.004 * size)] + ([dict(params=[par["bend"]], lr=.006)] if stage else [])
    if plant is not None:
        SC = SC.detach().clone().requires_grad_(True)
        groups.append(dict(params=[SC], lr=.01 * float(SC)))
        LEVEL = LEVEL.detach().clone().requires_grad_(True)
        groups.append(dict(params=[LEVEL], lr=.002))
    GROUND = GROUND.detach().clone()
    if not args.level and args.pitch is None and not SURE:
        GROUND.requires_grad_(True)
        groups.append(dict(params=[GROUND], lr=.004 if plant is None else .002))
    if plant is not None:
        OWN = OWN.detach().clone().requires_grad_(True)
        groups.append(dict(params=[OWN], lr=.002))
    opt = torch.optim.Adam(groups)
    down = torch.zeros(T, len(feet))
    for t0, t1, k in SEG:
        down[t0:t1 + 1, k] = 1
    rng = np.random.default_rng(0)
    sub = torch.tensor(rng.choice(len(V), min(2600, len(V)), replace=False))[None].expand(T, -1)
    SHARP = smear(par)
    START = 12 * int(.4 * its / 12)  # smears are given out once the outline has put the limbs in place
    for it in range(its):
        if it == int(.7 * its):
            for g in opt.param_groups:
                g["lr"] *= .3
        # At first even what is far off pulls: a leg ActionMesh put in the wrong place must find its way.
        wide = max(0., 1 - it / (.5 * its))
        soft, loose_fur = (30. if stage == 0 else PIXELS + 18 * wide) ** 2, (5 + 35 * wide) ** 2
        if OPEN.any():
            soft = soft * (1 + (5 if HEAD is None else 12) * max(wide, 0 if HEAD is None else .5) * OPEN[:, None])
        opt.zero_grad()
        R, P = pose(par)
        if it % 12 == 0:  # which vertex answers to which point of the outline
            with torch.no_grad():
                step = 3
                ids = torch.arange(it % step, len(V), step)
                near = []
                for t in range(T):
                    u = project(skin(R, P, torch.full((len(ids),), t), ids)).numpy()
                    near.append(ids[torch.tensor(cKDTree(u).query(CT[t])[1])])
                near = torch.stack(near)
                if stage and len(BLOB) and TIPS and it >= START:
                    limb = torch.nonzero(torch.isin(OWNER, torch.tensor(TIPS)))[:, 0]
                    own, group = OWNER[limb].numpy(), np.repeat(np.arange(len(BLOB) // 24), 24)
                    if it == START:  # every hand and foot follows at most one smear: the closest, if it is close at all
                        whose = np.full(len(BLOB), -1)
                    held = torch.zeros(len(BLOB), dtype=torch.long)
                    for t in np.unique(BLOB[:, 0]):
                        w_ = np.nonzero(BLOB[:, 0] == t)[0]
                        at = project(skin(R, P, torch.full((len(limb),), int(t)), limb)).numpy()
                        for tip in TIPS:
                            tree = cKDTree(at[own == tip])
                            if it == START:
                                d_ = np.median(tree.query(BLOB[w_, 1:])[0].reshape(-1, 24), 1) / across[t]
                                g_ = w_[24 * d_.argmin()] // 24
                                if d_.min() < .08 and whose[24 * g_] < 0:
                                    whose[group == g_] = tip
                            m_ = w_[whose[w_] == tip]
                            if len(m_):
                                held[m_] = limb[torch.tensor(np.nonzero(own == tip)[0][tree.query(BLOB[m_, 1:])[1]])]
                    mine = T_(whose >= 0)
                sharp = torch.gather(SHARP, 1, near)
                blur = between(near, KEEP.numpy())
                if OPEN.any():  # a wing tip is not a foot
                    trunk = 1 - torch.isin(OWNER[near], torch.tensor(LIMB)).to(D)
                    sharp = sharp * (1 - OPEN[:, None] * (1 - trunk))
        u = project(skin(R, P, TT.expand(T, N), near))
        r = (u - CTt).square().sum(-1) * ZOOM
        loss = THIN * .08 * (KEEP * NEXT * sharp * (1 + 2 * LOW) * r / (1 + r / (soft * (1 + 3 * LOW)))).mean()
        body = skin(R, P, TT.expand(T, sub.shape[1]), sub)
        u = project(body)
        g = torch.stack([u[..., 0] / (Wd - 1) * 2 - 1, u[..., 1] / (H - 1) * 2 - 1], -1)[:, None]
        o = torch.nn.functional.grid_sample(OUT[:, None], g, align_corners=True, padding_mode="border")[:, 0, 0]
        inside = ((g[:, 0].abs() < 1).all(-1)).float()
        o = o.square() * ZOOM
        loss = loss + THIN * .16 * (inside * SHARP[TT, sub] * o / (1 + o / soft)).mean()
        if fur_obs is not None:
            b, vi, q = fur_obs
            r2 = (project(skin(R, P, b, vi)) - q).square().sum(-1)
            loss = loss + .10 * (r2 / (1 + r2 / loose_fur)).mean()
        if OPEN.any():
            loss = loss + (4000 if HEAD is None else 40) * (OPEN * ((par["move"][:, 2] - DEEP) / size).square()).mean()
        if HEAD is not None:
            r2h = (project(skin(R, P, HEAD[0], HEAD[1])) - HEAD[2]).square().sum(-1) / T_(across)[HEAD[0]].square()
            loss = loss + .08 * 500 ** 2 * (r2h / (1 + r2h / .3 ** 2)).sum() / 40 / T
        if stage and len(BLOB) and TIPS and it >= START:
            bt = torch.tensor(BLOB[:, 0])
            r2_ = (project(skin(R, P, bt, held)) - T_(BLOB[:, 1:])).square().sum(-1) / T_(across)[bt].square()
            loss = loss + args.smear * (500 ** 2) * .08 * (mine * r2_ / (1 + r2_ / .12 ** 2)).sum() / (T * N)
        s = lambda x: (x[2:] - 2 * x[1:-1] + x[:-2]).square()
        loss = loss + 60 * s(par["turn"]).mean() * 3 + 400 * s(par["move"] / size)[:, :2].mean() * 6 + 1500 * s(par["move"] / size)[:, 2].mean()
        # The animal stands upright on the ground, seen from however high the camera is.
        n = GROUND / GROUND.norm()
        up = torch.einsum("ab,tcb,c->ta", FL, Rw, n)
        own = torch.stack([OWN[0], torch.ones(()), OWN[1]])
        top = torch.einsum("tab,tb->ta", rodrigues(par["turn"]), torch.einsum("tab,b->ta", BASE, own / own.norm()))
        loss = loss + 40 * OWN.square().sum() + 20 * (top - up).square().sum(-1).mean() + 2 * (par["turn"] * up).sum(-1).square().mean()
        if stage:
            # The trunk and the head are heavy: a fast leg in the outline must not jolt them for a frame.
            heavy = R[:, CORE]
            jolt = heavy[3:] - 3 * heavy[2:-1] + 3 * heavy[1:-2] - heavy[:-3]
            loss = loss + args.steady * jolt.square().sum((-1, -2)).mean()
            clear = torch.ones(T, J, 1)  # what ActionMesh made of a blur is a guess
            clear[:, LIMB] = 1 - .9 * blur[..., None]
            loss = loss + 1.2 * (clear * (par["bend"] / loose).square()).mean() + 260 * (clear[1:-1] * s(par["bend"])).mean() * 3 + 30 * (par["bend"][1:] - par["bend"][:-1]).square().mean() * 3
            arc = local[:, LIMB] @ rodrigues(par["bend"][:, LIMB])
            loss = loss + args.arcs * (blur[1:-1] * (arc[2:] - 2 * arc[1:-1] + arc[:-2]).square().sum((-1, -2))).mean()
            for chain in BACK:  # the back may curve, not zigzag from one bone to the next
                d = P[:, chain[1:]] - P[:, chain[:-1]]
                d = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                loss = loss + args.back * (d[:, 2:] - 2 * d[:, 1:-1] + d[:, :-2]).square().sum(-1).mean()
            if SWING:
                q, a, j = (list(x) for x in list(zip(*SWING))[:3])
                side = torch.einsum("tjab,jb->tja", R[:, q], T_(np.array([x[3] for x in SWING])))
                off = (((P[:, j] - P[:, a]) * side).sum(-1) - T_([x[4] for x in SWING])) / size
                loss = loss + args.swing * off.square().mean()
        if plant is not None:  # feet on the ground do not slide in the world
            w = world(torch.cat([P[:, feet], P[:, toes]], 1)) / size - (LEVEL[:, None] * n)[:, None]
            loss = loss + 150 * LEVEL.square().mean() + 4e4 * s(LEVEL).mean() + 300 * (LEVEL[1:] - LEVEL[:-1]).square().mean()
            mark = torch.cat([plant, plant], 1)
            slide = 0.
            for t0, t1, k in SEG:
                for kk in (k, k + len(feet)):
                    x = w[t0:t1 + 1, kk]
                    slide = slide + (x - x.mean(0)).square().sum()
            loss = loss + 6000 * slide / max(1, sum(2 * (b - a + 1) for a, b, _ in SEG))
            if SEG:  # they all stand on one flat ground, and flat on it
                # Feet that stand at the same time tell how the ground lies; how it goes on from one step to
                # the next is only followed, because size and distance are never exact enough for that.
                still = n.detach()
                own_h = (w @ n)[:, :len(feet)] - TALL
                share = down / down.sum(1, keepdim=True).clamp_min(1)
                apart = (own_h - (share * own_h).sum(1, keepdim=True)) * down * (down.sum(1, keepdim=True) > 1)
                loss = loss + 2500 * (apart.square() / (1 + apart.square() / .01)).sum() / down.sum().clamp_min(1)
                h = torch.cat([w[t0:t1 + 1, k] @ still - TALL[k] for t0, t1, k in SEG])
                h = h - h.mean()
                tilt = torch.cat([1 - torch.einsum("tab,tb->ta", Rw[t0:t1 + 1] @ FL, R[t0:t1 + 1, feet[k], :, 1]) @ n for t0, t1, k in SEG])
                loss = loss + 2500 * (h.square() / (1 + h.square() / .01)).mean() + (0 if POINTED else 14) * tilt.mean()
                # Nothing goes through the ground, and a foot or any other part of the body lies on it (a dog that
                # rolls on its back) unless it is well up in a leap.
                zero = torch.cat([w[t0:t1 + 1, k] @ still - TALL[k] for t0, t1, k in SEG]).mean().detach()
                every = w[:, :len(feet)] @ still - TALL - zero
                fur_h = (world(body) / size - (LEVEL[:, None] * n)[:, None]) @ still - zero
                low = -torch.logsumexp(-torch.cat([every, fur_h], 1) / .01, 1) * .01
                soft_ = lambda x, a: x.square() / (1 + x.square() / a ** 2)  # the floor may push a little, never crush a pose
                loss = loss + 1500 * soft_(torch.relu(-every), .05).mean() + 1.5e4 * soft_(torch.relu(-.01 - fur_h), .03).mean() + 500 * soft_(low, .06 + (.25 * wide if SURE else 0)).mean()
                if OPEN.any():  # with no size to go by, the floor tells where the bird lies
                    loss = loss + 3000 * (OPEN[:, None] * torch.relu(-.01 - fur_h).square()).sum() / OPEN.sum() / 10 + 300 * (OPEN * low.square()).mean()
        loss.backward()
        opt.step()
        if it % 100 == 0 or it == its - 1:
            with torch.no_grad():
                print(stage, it, "loss %.2f, outline %.1f px median" % (float(loss), float(r[KEEP > 0].sqrt().median())), "looking down %.1f deg, model leans %.1f" % (pitch(), float(np.degrees(np.arctan(float(OWN.detach().norm()))))), "" if fur_obs is None else "fur %.1f px" % float(r2.sqrt().median()), flush=True)


def pitch():
    """Degrees the camera looks down on the first frame."""
    return float(np.degrees(np.arcsin(np.clip(-(Rc[0] @ (GROUND / GROUND.norm()).detach().numpy())[2], -1, 1))))


# How far the ground seems to rise or sink during the shot, in sizes of the animal. Zero when its size and
# its place in the picture agree; in generated video they often do not, and the camera takes the difference.
LEVEL = torch.zeros(T)
OWN = torch.zeros(2)  # how far the model itself leans (x, z): some come out of the generator tilted
# the ground's normal, in the footage's world
a = np.radians(args.pitch if args.pitch is not None else LOOK if LOOK is not None else 5.)
GROUND = T_([0, 1., 0]) if args.level else T_(Rc[0].T @ [0, -np.cos(a), -np.sin(a)])
TALL = T_([(rig.pos[j][1] - V[:, 1].min()) / size for j in feet])  # height of every foot joint above its sole
if POINTED:  # some of its feet are in the air on the first frame
    TALL = T_([(rig.pos[j][1] - V[SI[np.arange(len(V)), SW.argmax(1)] == parent[j], 1].min()) / size if (SI[np.arange(len(V)), SW.argmax(1)] == parent[j]).any() else 0. for j in feet])


def ground(w, seg, up):
    """How far every planted foot is from the plane that carries them all, a plane close to `up`."""
    a = np.cross(up, [1., 0, 0] if abs(up[0]) < .8 else [0, 0, 1.])
    a /= np.linalg.norm(a)
    b = np.cross(up, a)
    p = np.concatenate([w[t0:t1 + 1, k] for t0, t1, k in seg])
    tall = np.concatenate([np.full(t1 - t0 + 1, float(TALL[k])) for t0, t1, k in seg])
    y, X, keep = p @ up - tall, np.stack([p @ a, p @ b, np.ones(len(p))], 1), np.ones(len(p))
    X[:, :2] -= X[:, :2].mean(0)
    for _ in range(12):  # a foot that only looked planted must not tilt the ground
        A = (X * keep[:, None]).T @ X + np.diag([1e-3 * len(p) * .05, 1e-3 * len(p) * .05, 0])
        q = np.linalg.solve(A, (X * keep[:, None]).T @ y)
        off = y - X @ q
        keep = 1 / (1 + (off / .04) ** 2)
    return off


def two_places(p):
    """A small step can hide inside of one long stand: the foot is in one place, then a little further on. Returns the
    last frame of the first stand and the first of the second, or None. p: the foot's path, in sizes of the body."""
    best = None
    for i in range(3, len(p) - 6):
        for j in range(i + 3, min(i + 10, len(p) - 3)):
            one, two = np.median(p[:i + 1], 0), np.median(p[j:], 0)
            left = np.concatenate([p[:i + 1] - one, p[j:] - two])
            left = (left ** 2).sum(1).mean() ** .5
            if best is None or left < best[0]:
                best = (left, i, j, np.linalg.norm(one - two))
    if best is None:
        return None
    whole = ((p - np.median(p, 0)) ** 2).sum(1).mean() ** .5
    return best[1:3] if best[3] > .035 and best[3] > 4 * best[0] and best[0] < .5 * whole else None


def planted(par):
    """Frames where a paw stands still: slowest in the world, and low."""
    global SC, SEG
    with torch.no_grad():
        R, P = pose(par)
        # unit of the footage: the one that makes the slowest feet stand still
        best = None
        x = torch.cat([P[:, feet]], 1)
        for sc in np.geomspace(.02, 60, 90) * size:
            SC = torch.tensor(float(sc), dtype=D)
            w = world(x).numpy() / size
            v = np.linalg.norm(np.diff(w, axis=0), axis=2)
            score = np.sort(v.ravel())[: int(.4 * v.size)].mean()
            if best is None or score < best[0]:
                best = (score, float(sc))
        SC = torch.tensor(best[1] if np.ptp(tc, axis=0).max() > 1e-6 else 1., dtype=D)
        if args.level:  # the camera's height over the ground is known in the footage's unit: the lowest paw tells it in the rig's
            SC = torch.zeros(())
            y = world(x).numpy()[..., 1] - TALL.numpy() * size
            SC = torch.tensor(float(np.median(-y.min(1) / -np.einsum("tba,tb->ta", Rc, tc)[:, 1])), dtype=D)
        w = world(x).numpy() / size - (LEVEL[:, None] * GROUND / GROUND.norm()).detach().numpy()[:, None]
        v = np.linalg.norm(np.gradient(cv2.GaussianBlur(w.reshape(T, -1), (1, 5), 0, borderType=cv2.BORDER_REPLICATE).reshape(w.shape), axis=0), axis=2)
        still = v < max(.010, .8 * np.percentile(v, 30))
        SEG = []
        for k in range(len(feet)):
            t = 0
            while t < T:
                if still[t, k]:
                    e = t
                    while e + 1 < T and still[e + 1, k]:
                        e += 1
                    if e - t >= 4:
                        step = two_places(w[t:e + 1, k])
                        if step:
                            print("a small step inside of one stand:", names[feet[k]], "between", t + step[0], "and", t + step[1], flush=True)
                            SEG += [(t, t + step[0], k), (t + step[1], e, k)]
                            still[t + step[0] + 1:t + step[1], k] = False
                        else:
                            SEG.append((t, e, k))
                    t = e
                t += 1
        # A foot does not leave and come back to the same spot in half a second, with the animal's outline there all
        # along: the model lost it for a moment, for instance to the leg next to it. It is one stand.
        body_, joined = np.stack([cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) for m in M]), []
        for k in range(len(feet)):
            for a, b, _ in sorted(x for x in SEG if x[2] == k):
                if joined and joined[-1][2] == k and a - joined[-1][1] <= 24:
                    a0, b0, _ = joined[-1]
                    here, there = np.median(w[a0:b0 + 1, k], 0), np.median(w[a:b + 1, k], 0)
                    if np.linalg.norm(here - there) < .06:
                        gap = np.arange(b0 + 1, a)
                        way = here + (there - here) * ((gap - b0) / (a - b0))[:, None]
                        x_ = torch.einsum("tba,tb->ta", Rw[gap], T_(way * size + (LEVEL[gap][:, None] * GROUND / GROUND.norm()).detach().numpy() * size) + SC * tw[gap])
                        u = project(torch.einsum("ab,tb->ta", FL, x_)[:, None]).numpy()[:, 0].round().astype(int)
                        ok = [0 <= x < Wd and 0 <= y < H and body_[t, y, x] for t, (x, y) in zip(gap, u)]
                        if np.mean(ok) > .8:
                            joined[-1] = (a0, b, k)
                            still[a0:b + 1, k] = True
                            print("one stand, not two: %s from %d to %d" % (names[feet[k]], a0, b), flush=True)
                            continue
                joined.append((a, b, k))
        SEG = joined
        if SEG and not args.level:
            off = ground(w, SEG, (GROUND / GROUND.norm()).detach().numpy().astype(float))
            at = 0
            good = []
            for a, b, k in SEG:  # still, but in the air
                if abs(np.median(off[at:at + b - a + 1])) < .07:
                    good.append((a, b, k))
                at += b - a + 1
            SEG = good or SEG
        print("camera unit %.3g, planted:" % float(SC), [(names[feet[k]], a, b) for a, b, k in SEG], flush=True)
    return T_(still)


def folded_wings(par):
    """A model with folded wings blows itself up to fill open ones. On those frames it keeps the size it has before
    and after, seen from where the camera is, and only its trunk, neck and head look at the outline."""
    global local, OPEN, DEEP, KEEP, LOW, HEAD, NEXT
    with torch.no_grad():
        R, P = pose(par)
        fits = np.zeros(T)
        for t in range(T):
            u = project(skin(R, P, torch.full((len(V),), t), torch.arange(len(V)))).numpy() / 4
            k = np.zeros((H // 4, Wd // 4), np.uint8)
            for a in np.round(u[F[::3]] * 8).astype(np.int32):
                cv2.fillConvexPoly(k, a, 1, cv2.LINE_8, 3)
            k, m = cv2.morphologyEx(k, cv2.MORPH_CLOSE, np.ones((5, 5))) > 0, M[t, ::4, ::4][:H // 4, :Wd // 4]
            fits[t] = (k & m).sum() / max(1, (k | m).sum())
        bad = fits < np.median(fits) - .07
        bad = cv2.morphologyEx(bad.astype(np.uint8)[:, None], cv2.MORPH_CLOSE, np.ones((9, 1), np.uint8))
        bad = cv2.dilate(cv2.morphologyEx(bad, cv2.MORPH_OPEN, np.ones((4, 1), np.uint8)), np.ones((5, 1), np.uint8))[:, 0] > 0
        if not bad.any() or bad.mean() > .6:
            return par
        # The head shows even when the outline is all wing: find it again by its looks, and hold on to it.
        from anchor import find_part, follow_part
        uv, seen = np.zeros((T, len(V), 2)), np.zeros((T, len(V)), bool)
        for t in range(T):
            x = skin(R, P, torch.full((len(V),), t), torch.arange(len(V)))
            uv[t], x = project(x).numpy(), x.numpy()
            n = np.cross(x[F[:, 1]] - x[F[:, 0]], x[F[:, 2]] - x[F[:, 0]])
            vn = np.stack([sum(np.bincount(F[:, k], n[:, a], len(V)) for k in range(3)) for a in range(3)], 1)
            cell = (uv[t] // 4).astype(int)
            ok = ((vn * -x).sum(1) > 0) & (cell >= 0).all(1) & (cell[:, 0] <= Wd // 4) & (cell[:, 1] <= H // 4)
            near = np.full((H // 4 + 1, Wd // 4 + 1), 1e9)
            np.minimum.at(near, (cell[ok, 1], cell[ok, 0]), -x[ok, 2])
            ok[ok] = -x[ok, 2] < near[cell[ok, 1], cell[ok, 0]] + .03 * size
            seen[t] = ok
        necks = sorted(n for n in names if n.startswith("neck"))[-1:]
        head = np.isin(OWNER.numpy(), [names.index(n) for n in ["head", "head_end"] + necks if n in names])
        pics = [cv2.imread(args.frames % (t + 1)) for t in range(T)]
        owned = lambda *start: np.isin(OWNER.numpy(), [j for j, n in enumerate(names) if n.startswith(start)])
        found = [find_part(pics, M, uv, seen, head, ~bad, across), follow_part(pics, M, uv, seen, owned("tail"), ~bad, across),
                 follow_part(pics, M, uv, seen, owned("chest", "spine", "pelvis"), ~bad, across, least=6, what="the body")]
        rng = np.random.default_rng(0)
        rows = [(t, v[i], q[i]) for part_ in found for t, (v, q, off) in part_.items() if off < 70 for i in [rng.choice(len(v), 40)]]
        if rows:
            HEAD = (torch.tensor(np.repeat([r[0] for r in rows], 40)), torch.tensor(np.concatenate([r[1] for r in rows])), T_(np.concatenate([r[2] for r in rows])))
            # From the head along the throat to the chest, and from the tail along the rump, the outline is the body's.
            # Further on it is a wing.
            near_, places = np.ones((T, N)), {}
            for r_ in rows:
                places.setdefault(r_[0], []).append(r_[2])
            for t in np.nonzero(bad)[0]:
                q = np.concatenate(places.get(t, [np.zeros((0, 2))]))
                q = q[(q > 2).all(1) & (q < [Wd - 3, H - 3]).all(1)]
                if len(q):
                    at = np.nonzero(cKDTree(q).query(CT[t])[0] < .035 * across[t])[0]
                    step = np.linalg.norm(np.diff(CT[t], axis=0), axis=1).sum() / N
                    if len(at):
                        gap = np.abs(np.arange(N)[:, None] - at[None])
                        gap = np.minimum(gap, N - gap).min(1) * step
                        near_[t] = .06 + 2.4 * np.exp(-(gap / (.30 * across[t])) ** 2)
            NEXT = T_(near_)
        good_, all_ = np.nonzero(~bad)[0], np.arange(T)
        W = world(P[:, :1])[:, 0].numpy()
        W = T_(np.stack([np.interp(all_, good_, W[good_, a]) for a in range(3)], 1))
        X = torch.einsum("ab,tb->ta", FL, torch.einsum("tba,tb->ta", Rw, W) + SC * tw)
        OPEN, DEEP = T_(bad), X[:, 2]
        par = {k: x.detach().clone() for k, x in par.items()}
        b = torch.tensor(bad)
        par["move"][b] = par["move"][b] * (DEEP[b] / par["move"][b][:, 2])[:, None]
        local = local.clone()
        local[b, 1:] = FIRST[b, 1:]
        par["bend"][b] = 0
        KEEP, LOW = KEEP0.clone(), LOW0 * T_(~bad)[:, None]  # the lowest point may be the tip of a wing
        print("wings are open on %d frames, between %d and %d, and the model's are folded: there it keeps its size" % (bad.sum(), all_[bad][0], all_[bad][-1]), flush=True)
    return par


def reach(par):
    """(T, N) distance from every point of the outline to the model, in sizes of the animal in the picture."""
    with torch.no_grad():
        R, P = pose(par)
        ids = torch.arange(0, len(V), 2)
        return np.stack([cKDTree(project(skin(R, P, torch.full((len(ids),), t), ids)).numpy()).query(CT[t])[0] / across[t] for t in range(T)])


def unknown(par):
    """Outline the model does not have, like a wing that opens when the model's is folded: not followed."""
    global KEEP, LOW
    far = .06 if BIRD else .10
    have = T_(np.clip((1.5 * far - reach(par)) / (.5 * far), 0, 1))
    KEEP, LOW = KEEP0 * have, LOW0 * have
    lost = np.nonzero(have.numpy().mean(1) < .85)[0]
    if len(lost):
        print("the model lacks a part that shows on %d frames, between %d and %d: only the rest is followed there" % (len(lost), lost[0], lost[-1]), flush=True)
    return len(lost)


def run_floor(par):
    """How far the camera looks down, from the lowest point of the body on every frame: over a run or a
    walk towards the camera it comes back to one floor. None when the clip does not tell."""
    if args.level or args.pitch is not None or POINTED:  # eight legs that reach to all sides say less about it than the body itself
        return None
    with torch.no_grad():
        R, P = pose(par)
        ids = torch.arange(0, len(V), 5)[None].expand(T, -1)
        w = world(skin(R, P, TT.expand(T, ids.shape[1]), ids)).numpy() / size

    def cost(deg):
        a = np.radians(deg)
        h = (w @ (Rc[0].T @ [0, -np.cos(a), -np.sin(a)])).min(1)
        o = h - np.quantile(h, np.linspace(.02, .6, 40))[:, None]
        return np.where(o < 0, (o / .03) ** 2, (o / .06) ** 2 / (1 + (o / .06) ** 2)).mean(1).min()
    grid = np.arange(-10, 50, .2)
    c = np.array([cost(d) for d in grid])
    if c.min() < .85 * cost(pitch()) or (SURE and c.min() < cost(pitch())):
        return float(grid[c.argmin()])


PIXELS = float(os.environ.get("IZ_PIXELS", 16))
KEEP0, LOW0 = KEEP, LOW
SEG = []
SURE = False  # the floor was found from the run itself
n = args.iterations
STAGE = os.environ.get("IZ_STAGE")
if STAGE and os.path.isfile(STAGE):
    d = torch.load(STAGE); par, GROUND, KEEP, LOW = d["par"], d["GROUND"], d.get("KEEP", KEEP), d.get("LOW", LOW)
else:
    fit(par, int(.4 * n), 0)
    if LOOK is not None and not BIRD:  # a head held higher is no missing part: first let the joints bend
        fit(par, int(.6 * n), 1)
    for _ in range(3):
        if not unknown(par):
            break
        fit(par, int(.2 * n), int(LOOK is not None and not BIRD))
    fit(par, int(.6 * n), 1)
    fit(par, int(.6 * n), 1, fur(par))
    if STAGE: torch.save(dict(par=par, GROUND=GROUND, KEEP=KEEP, LOW=LOW), STAGE)
def settle(par):
    global SURE, GROUND
    found = run_floor(par)
    if found is not None:
        SURE, a = True, np.radians(found)
        GROUND = T_(Rc[0].T @ [0, -np.cos(a), -np.sin(a)])
        print("the run shows the floor: the camera looks down %.1f deg" % found, flush=True)


print("ends of the limbs:", [names[j] for j in TIPS], "smeared parts on", len(np.unique(BLOB[:, 0])), "frames", flush=True)
par = hold(par)
def good(par):
    look = (KEEP * (1 - OPEN[:, None])).numpy() > .5
    return float(((reach(par) < .02) * look).sum() / look.sum())


free, was, floor, held_, kept = {k: x.detach().clone() for k, x in par.items()}, good(par), GROUND.clone(), local, KEEP
settle(par)
pl = planted(par)
obs = fur(par)
fit(par, int(.8 * n), 1, obs, pl)
settle(par)
if BIRD and folded:
    par = folded_wings(par)
    obs = fur(par) if OPEN.any() else obs
pl = planted(par)  # with a level ground, contacts are clearer
fit(par, int(.6 * n), 1, obs, pl)
now = good(par)
if OPEN.any():
    local, KEEP, held_, kept = held_, kept, local, KEEP
    was = good(free)
    local, KEEP, held_, kept = held_, kept, local, KEEP
print("outline within 2%% of the body: %.0f%% of it, %.0f%% before the ground was used" % (100 * now, 100 * was), flush=True)
if now < was - .08:
    print("WARNING: the ground and the picture do not agree on this clip. The picture is kept: feet may slide.", flush=True)
    par, SEG, SURE, LEVEL, local, KEEP = free, [], False, torch.zeros(T), held_, kept
    GROUND = floor

with torch.no_grad():
    R, P = pose(par)
    q, slide = [], []
    for t in range(T):
        u = project(skin(R, P, torch.full((len(V),), t), torch.arange(len(V)))).numpy()
        k = np.zeros((H, Wd), np.uint8)
        for a in np.round(u[F] * 8).astype(np.int32)[::1]:
            cv2.fillConvexPoly(k, a, 1, cv2.LINE_8, 3)
        q.append((k & M[t]).sum() / (k | M[t]).sum())
    w = (world(P[:, feet]) / size - (LEVEL[:, None] * GROUND / GROUND.norm())[:, None]).detach().numpy()
    for a, b, k in SEG:
        slide.append(np.linalg.norm(w[a:b + 1, k] - w[a:b + 1, k].mean(0), axis=1).max())
    print("overlap with the cut-out: mean %.3f, worst %.3f; planted paws slide at most %.2f%% of the body" % (np.mean(q), min(q), 100 * max(slide or [0])))
    # to the footage's world, y up and the ground at 0, in the unit of the rig
    Rw_, C = np.swapaxes(Rc, 1, 2), flip
    X = Rw_ @ C
    Rn = X[:, None] @ R.numpy()
    Pn = np.einsum("tab,tjb->tja", X, P.numpy()) - float(SC) * np.einsum("tab,tb->ta", Rw_, tc)[:, None]
    drift = ((LEVEL - LEVEL.mean())[:, None] * GROUND / GROUND.norm()).detach().numpy() * size
    Pn = Pn - drift[:, None]
    if np.ptp(LEVEL.detach().numpy()) > .01:
        print("the animal's size and its place on the ground disagree by up to %.1f%% of the body: the camera carries it as a slow drift" % (100 * np.ptp(LEVEL.detach().numpy())))
    # Level: the ground that carries the planted feet.
    up = np.array([0, 1., 0]) if args.level else (GROUND / GROUND.norm()).numpy().astype(float)
    v, c = np.cross(up, [0, 1., 0]), up[1]
    S = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    A = np.eye(3) + S + S @ S / (1 + c)
    Rn, Pn = A @ Rn, Pn @ A.T
    # On the first frame the animal stands on the rig's ground control and faces the way it does.
    chest = names.index("chest") if "chest" in names else 0
    d = Pn[0, chest] - Pn[0, 0]
    if all(q in names for q in ("L_hip", "R_hip")) and np.abs(d[1]) > np.hypot(d[0], d[2]):  # upright: the way the hips face
        d = np.cross(Pn[0, names.index("L_hip")] - Pn[0, names.index("R_hip")], [0, 1., 0]) * 9
    if chest and np.hypot(d[0], d[2]) > .05 * size:
        a = -np.arctan2(d[0], d[2])
        Y = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        A, Rn, Pn = Y @ A, Y @ Rn, Pn @ Y.T
    if SEG:
        low = np.median(np.concatenate([Pn[a:b + 1, feet[k], 1] - float(TALL[k]) * size for a, b, k in SEG]))
        print("planted feet: %.2f%% of the body above or below the ground, %.1f degrees from flat, on average" % (
            100 * np.mean(np.abs(np.concatenate([Pn[a:b + 1, feet[k], 1] - float(TALL[k]) * size - low for a, b, k in SEG]))) / size,
            np.degrees(np.mean(np.concatenate([np.arccos(np.clip(Rn[a:b + 1, feet[k], 1, 1], -1, 1)) for a, b, k in SEG])))))
    else:
        low = np.sort(Pn[:, toes, 1].ravel())
        low = low[: max(3, len(low) // 6)].mean() - min(stand_low, .02 * size)
    home = stand["joints"][0]["position"]
    shift = np.array([home[0] - Pn[0, 0, 0], -low, home[2] - Pn[0, 0, 2]])
    Pn = Pn + shift
    cam_R = Rc @ A.T
    cam_t = tc * float(SC) + np.einsum("tab,tb->ta", Rc, drift) - np.einsum("tab,b->ta", cam_R, shift)
    if args.stance and SEG and not BIRD and "chest" in names and any(n.endswith("front_wrist") for n in names):
        with torch.enable_grad():
            Rn, Pn = stance.solve(rig, Rn, Pn, V, F, SI, SW, M[:T], cam_R, cam_t, f, np.array([(a, b, feet[k]) for a, b, k in SEG], int), size, log=lambda m: print(m, flush=True))
    CONTACTS = np.array([(a, b, parent[feet[k]] if POINTED else feet[k]) for a, b, k in SEG], int).reshape(-1, 3)
    if args.hinges and not BIRD and legs.flat(rig):
        pins = args.pins or os.path.join(os.path.dirname(os.path.abspath(args.masks)), "pins.json")
        pins = json.load(open(pins)) if os.path.isfile(pins) else None
        if pins:
            pins = {k: {str(int(t) - 1): xy for t, xy in v.items()} for k, v in pins.items()}
        with torch.enable_grad():
            Rn, Pn, CONTACTS = legs.solve(rig, Rn, Pn, V, F, SI, SW, M[:T], cam_R, cam_t, f, CONTACTS, size, min(420, max(60, args.iterations)), pins=pins, log=lambda m: print(m, flush=True))
    if not BIRD and args.tail and not POINTED:
        with torch.enable_grad():
            Rn, Pn = tails.solve(rig, Rn, Pn, V, F, SI, SW, M[:T], cam_R, cam_t, f, relief=RELIEF, log=lambda m: print(m, flush=True))
    if not BIRD and args.proportions and stand["type"] in ("quadruped", "dinosaur") and args.iterations > 100:  # is the trunk as thick as the animal's?
        dense = np.zeros((len(V), J))
        np.add.at(dense, (np.arange(len(V))[:, None], SI), SW)
        share = girth.measure(V, F, names, dense, SI, SW, np.asarray(rig.pos), Rn, Pn, M[:T], cam_R, cam_t, f, log=lambda m: print(m, flush=True))
        if abs(share - 1) > .05:
            girth.apply(args.project, rig, mesh.data, share)
    for old in ("match.npz.raw", "match.npz.before"):  # they belong to an earlier match
        if os.path.isfile(os.path.join(args.project, old)):
            os.remove(os.path.join(args.project, old))
    np.savez(os.path.join(args.project, "match.npz"), R=Rn, P=Pn, cam_R=cam_R, cam_t=cam_t, f=f, size=[Wd, H],
             contacts=CONTACTS)
    # The camera, for Maya: world matrices as row vectors.
    m = np.zeros((T, 4, 4)); m[:, 3, 3] = 1
    m[:, :3, :3] = np.swapaxes(np.swapaxes(cam_R, 1, 2) @ flip, 1, 2)
    m[:, 3, :3] = -np.einsum("tba,tb->ta", cam_R, cam_t)
    w = Writer(args.project, "camera")
    w.add("matrix", m, "d")
    w.data = dict(version=1, frames=T, focal=f, width=int(Wd), height=int(H), fps=stand["fps"])
    w.save()
    # The footage, as Maya's image plane reads it.
    plate = os.path.join(args.project, "plate")
    os.makedirs(plate, exist_ok=True)
    for t in range(T):
        cv2.imwrite(os.path.join(plate, "plate.%04d.jpg" % (t + 1)), cv2.imread(args.frames % (t + 1)), [cv2.IMWRITE_JPEG_QUALITY, 95])
    # The cut-out, for tools/texture.py.
    np.savez_compressed(os.path.join(args.project, "cut.npz"), bits=np.packbits(M[:T].reshape(T, -1), axis=1))
if TOGETHER:  # until here the outline was alone. Now everything that is known about the shot has a say
    import gc, subprocess
    for k_ in [k for k, v in globals().items() if isinstance(v, (np.ndarray, torch.Tensor, dict, tuple)) and not k.startswith("__")]:
        del globals()[k_]  # one or two gigabytes that the next step may need
    gc.collect()
    print("Now everything together: ActionMesh, SuperAnimal, the outline, the depth, TAPNext++ and the ground", flush=True)
    done = subprocess.run([sys.executable, "-u", os.path.join(os.path.dirname(os.path.abspath(__file__)), "together.py"), "--project", args.project, "--folder", os.path.dirname(os.path.abspath(args.masks)),
                           "--inside", *(["--without", args.without] if args.without else [])]).returncode
    if done:
        print("WARNING: that step did not work on this shot (see above). Now the outline alone, thoroughly: the rig will be weaker than others. Say so to the person", flush=True)
        sys.exit(subprocess.run([sys.executable, "-u", *sys.argv, "--without", ",".join(WITHOUT + ["animal"])]).returncode)
