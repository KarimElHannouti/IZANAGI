"""An example for an agent that rebuilds a mesh: the front of a torn tarantula, modelled in code from solids (tools/solid.py).

    python samples/rebuild_spider_front.py animated.glb spider.obj
    python tools/mesh.py use --mesh animated.glb --repaired spider.obj --stiff spider_stiff.txt

What to take from it: the good parts of the mesh stay (as a distance on a grid), the torn ones are cut away, and the new ones are
balls and tubes that are joined with soft edges. Sizes and places come from the joints, so they fit the animal. Look at it from
the front, both sides and above after every change; the numbers below took many looks."""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix, diags


HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools")
SCRIPTS = os.path.join(os.path.dirname(HERE), "scripts")
sys.path.insert(0, HERE)
from solid import Field, cut, join
# The roots of the legs of the spider the front was modelled on: x forward, y up. Every other one is laid on them first.
ROOTS = dict(L_leg1=(91.0, 111.2, -63.5), R_leg1=(84.5, 106.5, 73.9), L_leg2=(47.8, 88.8, -92.2), R_leg2=(36.4, 112.3, 96.1),
             L_leg3=(18.1, 116.0, -95.7), R_leg3=(-11.9, 107.6, 70.3), L_leg4=(-18.9, 95.0, -84.5), R_leg4=(-32.4, 103.6, 66.2))
MID = 3.


def skeleton(path, log=print):
    """The joints of the spider in the space of the file: {name: (3,)}, or None when it is none."""
    with tempfile.TemporaryDirectory() as folder:
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([SCRIPTS] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]))
        flags = dict(creationflags=0x08000000) if os.name == "nt" else {}
        run = subprocess.run([sys.executable, "-m", "izanagi.solver", "detect", "--glb", path, "--project", folder, "--type", "spider", "--height", "100"],
                             env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **flags)
        for line in run.stdout.decode("utf-8", "replace").splitlines():
            log(line)
        if run.returncode:
            return None
        info = json.load(open(os.path.join(folder, "mesh.json")))
        joints = json.load(open(os.path.join(folder, "skeleton.json")))["joints"]
    level = np.eye(3) if info.get("level") is None else np.asarray(info["level"], float)
    return {j["name"]: (np.asarray(j["position"], float) / info["scale"] - info["offset"]) @ level for j in joints}


def similar(A, B):
    """(s, R, t) that lays A on B."""
    a, b = A.mean(0), B.mean(0)
    u, e, v = np.linalg.svd((B - b).T @ (A - a))
    k = np.array([1, 1, np.sign(np.linalg.det(u @ v))])
    R = (u * k) @ v
    s = (e * k).sum() / ((A - a) ** 2).sum()
    return s, R, b - s * R @ a


def section(field, S, J):
    """A leg cut across, some way out from the body: where its middle is there, how thick it is, and which way it goes."""
    best, first = None, np.linalg.norm(J[1] - J[0])
    t = np.arange(-60, 61, 2.5)
    A, B = np.meshgrid(t, t, indexing="ij")
    for D in np.arange(52, 96, 4.):
        a, c = (J[0], J[1]) if D < first else (J[1], J[2])
        e = (c - a) / np.linalg.norm(c - a)
        o = a + e * (D if D < first else D - first)
        r = np.cross(e, [0, 1, 0])
        r /= np.linalg.norm(r)
        p = o + A[..., None] * r + B[..., None] * np.cross(r, e)
        lab, k = ndimage.label(field.at(S, p) < 0)
        if not k:
            continue
        m = lab == min((np.hypot(A[lab == q], B[lab == q]).min(), q) for q in range(1, k + 1))[1]
        if m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any():  # not alone: it runs into the body or another leg
            continue
        radius = float(np.sqrt(m.sum() * 6.25 / np.pi))
        if best is None or radius + .12 * D < best[0]:
            best = radius + .12 * D, p[m].mean(0), radius, e
    if best is None or best[2] > 30:  # nowhere clean: from the knee on
        e = (J[2] - J[1]) / np.linalg.norm(J[2] - J[1])
        return J[1] + 8 * e, 19., e
    return best[1:]


def build(V, F, joints, h=2.9, log=print):
    """(V, F) of the spider with a new front, which part every point belongs to: 0 leg or abdomen, 1 the hard front, 2 between."""
    names = list(ROOTS)
    if not all(n + "_hip" in joints for n in names):
        raise SystemExit("ERROR: This is not a spider: eight legs are needed for a new front.")
    s, R, t = similar(np.array([joints[n + "_hip"] for n in names]), np.array([ROOTS[n] for n in names]))
    to = lambda p: s * np.asarray(p) @ R.T + t
    U, q = to(V), {k: to(v) for k, v in joints.items()}
    f = Field(U.min(0).clip(None, [-60, 40, -110]) - 14, U.max(0).clip([225, 140, 110], None) + 14, h)
    log("a new front: %d x %d x %d cells" % f.shape)
    S0 = f.mesh(U, F)
    # What was torn: the old feelers, and all between them.
    for side in "LR":
        p = [q[side + "_palp_" + k] for k in ("01", "02", "03", "end") if side + "_palp_" + k in q]
        for a, b in zip(p, p[1:]):
            S0 = cut(S0, -f.tube(a, b, 24, 24), 4)
    S0 = cut(S0, -f.ball((112, 100, MID), (42, 60, 52)), 4)
    # The abdomen: what lies behind the legs and is no leg.
    bones = [(q["%s_%s" % (n, a)], q["%s_%s" % (n, b)]) for n in names for a, b in (("hip", "knee"), ("knee", "hock"), ("hock", "paw"), ("paw", "paw_end")) if "%s_%s" % (n, b) in q]
    apart = np.full(len(U), 1e9)
    for a, b in bones:
        k = ((U - a) @ (b - a) / ((b - a) @ (b - a))).clip(0, 1)
        apart = np.minimum(apart, np.linalg.norm(U - a - k[:, None] * (b - a), axis=1))
    back = U[(U[:, 0] < -30) & (apart > 36)]
    if len(back) < 200:
        raise SystemExit("ERROR: No abdomen was found behind the legs.")
    low, high = np.percentile(back, 1, axis=0), np.percentile(back, 99, axis=0)
    high[0] = max(high[0], -19)
    c, r = (low + high) / 2, (high - low) / 2 * 1.03
    S = cut(S0, f.ball(c, r), 26)
    legs, cuts = None, []
    for n in names:
        p = lambda k: q["%s_%s" % (n, k)]
        sleeve = None
        for a, b, r0, r1 in (("hip", "knee", 27, 40), ("knee", "hock", 42, 34), ("hock", "paw", 32, 30), ("paw", "paw_end", 30, 34)):
            if n + "_" + b in q:
                d = f.tube(p(a), p(b), r0, r1)
                sleeve = d if sleeve is None else np.minimum(sleeve, d)
        c0, r0, u = section(f, S0, [p("hip"), p("knee"), p("hock")])
        cuts.append((n, c0, u))
        sleeve = np.where(f.near(p("hip"), 1.15 * np.linalg.norm(c0 - p("hip"))), np.maximum(sleeve, -f.beyond(c0, u) - 6), sleeve)
        if n.endswith("4"):  # it lies on the abdomen
            S = cut(S, -f.tube(c0 - u * 25, c0 + u * 75, r0 * 1.2, r0 * 1.2), 6)
        leg = cut(cut(S0, -f.ball(c, r * 1.1), 3) if n.endswith("4") else S0, sleeve, 6)
        hip = p("hip")
        root = np.array([42 + (hip[0] - 42) * .45, 88, MID + (hip[2] - MID) * .45])
        middle = hip * .4 + (root * .45 + c0 * .55) * .6
        leg = join(leg, join(f.tube(root, middle, 17, 20.5), f.tube(middle, c0 + u * 8, 20.5, r0 * .98), 6), 13)
        legs = leg if legs is None else np.minimum(legs, leg)
    # The front: a flat shield with the hill of the eyes, and the waist behind it.
    body = join(f.ball((40, 106, MID), (66, 18, 67)), f.ball((40, 92, MID), (60, 34, 54)), 8)
    body = join(body, f.ball((76, 108, MID), (32, 15, 30)), 12)
    body = join(body, f.ball((88, 117, MID), (10, 6, 11)), 6)
    waist = c + np.array([r[0] * .55, 0, 0])
    body = join(join(body, f.tube((min(-50, waist[0]), waist[1] * .5 + 42, waist[2] * .5), (0, 88, 2), 24, 26), 14), f.ball((-24, 88, 0), (24, 25, 56)), 10)
    A = join(join(body, legs, 9), S, 7)
    down = np.array((.80, -.60, 0.))
    feelers = []
    for side in (-1, 1):
        o = np.array((118., 83., MID + side * 20.2))
        jaw, tip = f.ball(o, (37, 22, 17.2), (down[0], down[1], side * .05)), o + down * 31
        fang = join(f.tube(tip + (2, -1, 0), tip + (0, -15, -side), 9, 7), f.tube(tip + (0, -15, -side), tip + (-11, -28, -side * 2), 7, 3.6), 4)
        A = join(A, join(jaw, fang, 6), 2.6)
        p, thick, feeler = [np.array((x, y, MID + side * w)) for x, y, w in ((84, 84, 40), (112, 95, 49), (171, 101, 59), (195, 65, 59), (199, 21, 57))], (13.5, 13, 11.8, 11, 8.6), None
        for a, b, r0, r1 in zip(p, p[1:], thick, thick[1:]):
            d = f.tube(a, b, r0, r1)
            feeler = d if feeler is None else join(feeler, d, 5)
        feeler = join(feeler, f.ball(p[3] * .42 + p[4] * .58, (27, 12.8, 12.8), p[4] - p[3]), 4)
        A = join(A, join(feeler, f.ball(p[1] * .55 + p[2] * .45, (34, 14.2, 14.2), p[2] - p[1]), 4), 5)
        feelers.append(p)
    X, G = f.skin(ndimage.gaussian_filter(A, .7))
    used = np.unique(G)
    from scipy.sparse.csgraph import connected_components
    e = np.concatenate([G[:, [0, 1]], G[:, [1, 2]]])
    _, piece = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(X),) * 2), directed=False)
    main = piece == np.bincount(piece[used]).argmax()
    new = np.cumsum(main) - 1
    X, G = X[main], new[G[main[G].all(1)]]
    e = np.unique(np.sort(np.concatenate([G[:, [0, 1]], G[:, [1, 2]], G[:, [2, 0]]]), 1), axis=0)
    N = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(len(X),) * 2).tocsr()
    N = diags(1 / np.asarray(N.sum(1)).ravel()) @ N
    for k in (.5, -.53) * 8:
        X = X + k * (N @ X - X)
    # Which part: a hard front moves as one piece, a leg from its cut on like the old one.
    part = np.full(len(X), 2)
    part[(np.linalg.norm((X - c) / r, axis=1) < 1.08) & (X[:, 0] < -24)] = 0
    reach = np.full((len(X), len(names)), 1e9)
    for i, n in enumerate(names):
        for a, b in (("hip", "knee"), ("knee", "hock"), ("hock", "paw"), ("paw", "paw_end")):
            if n + "_" + b in q:
                a, b = q[n + "_" + a], q[n + "_" + b]
                k = ((X - a) @ (b - a) / ((b - a) @ (b - a))).clip(0, 1)
                reach[:, i] = np.minimum(reach[:, i], np.linalg.norm(X - a - k[:, None] * (b - a), axis=1))
    mine = reach.argmin(1)
    for i, (n, c0, u) in enumerate(cuts):
        hip = q[n + "_hip"]
        part[(mine == i) & (reach[:, i] < 45) & (((X - c0) @ u > 0) | (np.linalg.norm(X - hip, axis=1) > 1.15 * np.linalg.norm(c0 - hip))) & (part != 0)] = 0
    front = np.linalg.norm((X - (40, 104, MID)) / (62, 40, 58), axis=1) < 1
    front |= (X[:, 0] > 88) & (np.abs(X[:, 2] - MID) < 44) & (reach.min(1) > 20)
    for p in feelers:
        for a, b in zip(p[1:], p[2:]):
            k = ((X - a) @ (b - a) / ((b - a) @ (b - a))).clip(0, 1)
            front |= np.linalg.norm(X - a - k[:, None] * (b - a), axis=1) < 17
    part[front & (part != 0)] = 1
    return ((X - t) @ R) / s, G, part


if __name__ == "__main__":
    from mesh import draw, load, sides, write_obj
    V, F = load(sys.argv[1])
    X, G, part = build(V, F, skeleton(sys.argv[1]))
    write_obj(X, G, sys.argv[2])
    np.savetxt(os.path.splitext(sys.argv[2])[0] + "_stiff.txt", np.flatnonzero(part == 1), "%d")  # shield, jaws and feelers are one hard piece
    draw(X, G, sides(X), os.path.splitext(sys.argv[2])[0] + ".jpg")
