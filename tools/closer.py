"""A new body, pulled closer to the picture: python closer.py --project izanagi_new_body

body.py put the motion of the old mesh on a clean body, and both are built a little differently: its back may lie lower, its
paws a little beside the paws of the footage. From there the trunk, the legs and the tail go to the outline once more, softly:
the motion is known already, and nothing starts over. Kept only when it covers the animal better."""
import argparse
import json
import os
import pickle
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from izanagi.bundle import Reader


def skinned(V, I, W, pos, R, P):
    out = np.zeros((len(V), 3))
    for k in range(I.shape[1]):
        j = I[:, k]
        out += W[:, k:k + 1] * (np.einsum("vab,vb->va", R[j], V - pos[j]) + P[j])
    return out


def cover(V, F, I, W, pos, R, P, masks, cam_R, cam_t, f):
    """How much of the animal the body covers, and how little beside it: 1 is all of it, on every frame."""
    H, Wd = masks.shape[1:]
    out = []
    for t in range(len(R)):
        c = skinned(V, I, W, pos, R[t], P[t]) @ cam_R[t].T + cam_t[t]
        u = c[:, :2] / c[:, 2:] * f + [Wd / 2, H / 2]
        k = np.zeros((H // 2, Wd // 2), np.uint8)
        for a in np.round(u[F] * 4).astype(np.int32):
            cv2.fillConvexPoly(k, a, 1, cv2.LINE_8, 3)
        m = masks[t, ::2, ::2][:H // 2, :Wd // 2] > 0
        out.append((k.astype(bool) & m).sum() / max(1, (k.astype(bool) | m).sum()))
    return np.array(out)


def snout(project):
    """The tip of the nose of a clean body, on the rest pose: it looks straight ahead there."""
    rig = pickle.load(open(os.path.join(project, "solved.pkl"), "rb"))
    names, pos, left = list(rig.names), np.asarray(rig.pos, float), np.asarray(rig.left, float)
    if "head" not in names or "pelvis" not in names:
        return None
    mesh, r = Reader(project, "mesh"), Reader(project, "rig")
    V, K = np.array(mesh.array("points")).reshape(-1, 3), r["influences"]
    I, W = np.array(r.array("weight_joints")).reshape(-1, K), np.array(r.array("weights")).reshape(-1, K)
    mine = [names.index("head")] + [j for j, n in enumerate(names) if n == "head_end"]
    X = V[(W * np.isin(I, mine)).sum(1) > .5] - pos[mine[0]]
    ahead = np.cross(left, [0, 1., 0])
    ahead = ahead * np.sign(ahead @ (pos[mine[0]] - pos[names.index("pelvis")])) / np.linalg.norm(ahead)
    far = X @ ahead
    return [float(v) for v in X[far > np.percentile(far, 99.5)].mean(0) + pos[mine[0]]] if len(X) > 200 else None


def paws(project, log):
    """Where SuperAnimal sees the paws, the knees and the face, when its network is there and the rig has them elsewhere:
    ({paw: {frame: [x, y]}}, [the other places])."""
    import models
    weights = models.path("animal")
    if not weights:
        return None, []
    import animalpose
    import auto
    keep = os.path.join(project, "seen.npy")
    q = np.load(keep) if os.path.isfile(keep) else auto.seen(project, weights, log)
    np.save(keep, q)
    found = auto.pins(project, q, log)
    nose = snout(project)
    if nose is not None:  # the tip of the nose is one spot on the model and one in the picture: it leads the head
        found = [m for m in found if m["name"] != "auto_nose"]
        k = q[:, animalpose.PARTS.index("nose")]
        k = auto.clean(k.copy(), np.ptp(k[k[:, 2] > .5, 0]) if (k[:, 2] > .5).any() else 1., k[:, :2])
        there = {str(t): [float(v) for v in k[t, :2]] for t in np.flatnonzero(k[:, 2] > .6)}
        if len(there) > 4:
            found.append(dict(name="auto_nose", joint="head", at=nose, tracked=there))
    return {m["joint"].replace("_end", ""): m["tracked"] for m in found if m["name"].endswith("_paw")} or None, [m for m in found if not m["name"].endswith("_paw")]


def closer(project, rounds=300, pins=None, spots=None, log=lambda m: print(m, flush=True)):
    import dlls  # before torch
    import legs
    import tails
    path = os.path.join(project, "match.npz")
    known = dict(np.load(path))
    rig = pickle.load(open(os.path.join(project, "solved.pkl"), "rb"))
    kind = json.load(open(os.path.join(project, "skeleton.json")))["type"]
    legs.WALKS = kind == "quadruped"
    if kind not in ("quadruped", "dinosaur") or not legs.flat(rig):
        log("This kind of body keeps the place that its motion gave it.")
        return
    mesh, r = Reader(project, "mesh"), Reader(project, "rig")
    V, F = np.array(mesh.array("points")).reshape(-1, 3), np.array(mesh.array("faces")).reshape(-1, 3)
    K = r["influences"]
    I, W = np.array(r.array("weight_joints")).reshape(-1, K)[:, :6], np.array(r.array("weights")).reshape(-1, K)[:, :6]
    W = W / W.sum(1, keepdims=True)
    Wd, H = (int(v) for v in known["size"])
    masks = np.unpackbits(np.load(os.path.join(project, "cut.npz"))["bits"], axis=1)[:, :H * Wd].reshape(-1, H, Wd)
    R, P, cam_R, cam_t, f, pos = known["R"], known["P"], known["cam_R"], known["cam_t"], float(known["f"]), np.asarray(rig.pos, float)
    T = min(len(R), len(masks), len(cam_R))
    R, P, masks, cam_R, cam_t = R[:T], P[:T], masks[:T], cam_R[:T], cam_t[:T]
    size = np.linalg.norm(np.ptp(V, axis=0))
    before = cover(V, F, I, W, pos, R, P, masks, cam_R, cam_t, f)
    contacts = [tuple(int(v) for v in c) for c in known.get("contacts", ())]
    seen = None
    source = json.load(open(os.path.join(project, "mesh.json"))).get("swap")
    if source:  # how the body leans is known from the animated mesh, not from the match that this motion came from
        source = source if os.path.isdir(source) else os.path.join(os.path.dirname(os.path.abspath(project)), os.path.basename(source.replace("\\", "/")))
        if os.path.isfile(os.path.join(source, "solved.pkl")):
            first = pickle.load(open(os.path.join(source, "solved.pkl"), "rb"))
            seen = legs.rolls(list(first.names), list(first.parent), np.asarray(first.pos, float), first.R[:T])
    Rn, Pn, contacts = legs.solve(rig, R, P, V, F, I, W, masks, cam_R, cam_t, f, contacts, size, rounds, pins=pins, seen_roll=seen, spots=spots, log=log)
    try:
        Rn, Pn = tails.solve(rig, Rn, Pn, V, F, I, W, masks, cam_R, cam_t, f, log=log)
    except (ValueError, IndexError) as error:
        log("The tail stays as it was: %s" % error)
    after = cover(V, F, I, W, pos, Rn, Pn, masks, cam_R, cam_t, f)
    log("the new body covers the animal by %.0f%%, before it was %.0f%%" % (100 * after.mean(), 100 * before.mean()))
    if after.mean() < before.mean() + (-.01 if pins or spots else .003):  # a paw is a small part of the outline
        return
    shutil.copyfile(path, path + ".far")
    known.update(R=Rn, P=Pn, contacts=contacts)
    np.savez(path, **known)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--rounds", type=int, default=300)
    ap.add_argument("--paws", action="store_true", help="after izanagi.solver match: SuperAnimal says where the paws are")
    a = ap.parse_args()
    found, more = paws(a.project, lambda m: print(m, flush=True)) if a.paws else (None, [])
    if not a.paws or found or more:
        closer(a.project, a.rounds, found, more)
