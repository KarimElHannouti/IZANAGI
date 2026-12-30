"""python -m izanagi.solver detect --glb animated.glb --project folder
python -m izanagi.solver bind --project folder"""
import argparse
import copy
import json
import os
import pickle
import shutil
import sys
import time

import numpy as np

from ..bundle import Reader, Writer
from . import apart, dinosaur, lessons, moves, neutral, octopus, skintest, spider
from . import rig as rigging
from .glb import load_animated_glb
from .skeleton import detect
from .volume import densify, weld

KEYS = 40


SHAPE = .06  # of the character's size: details smaller than this come from the model, not from the skin


def log(message):
    print("[IZANAGI] " + message, flush=True)


STILL = 24  # frames of a snake that comes as a model alone: its motion is read from the footage


def _source(project, path):
    """The mesh the project was made from, also when the folder has moved to another place since."""
    name = path.replace("\\", "/").split("/")[-1]
    for file in (path, os.path.join(project, name), os.path.join(os.path.dirname(os.path.abspath(project)), name)):
        if os.path.isfile(file):
            return file
    raise RuntimeError("The mesh this rig was made from is gone: %s" % path)


def _of_clip(glb):
    """How many frames the footage has, when it was cut out here. ActionMesh's website fills a clip up to its next step with its last
    picture: 23 frames come back as 31, and a rig that goes on after the clip fits nothing."""
    path = os.path.join(os.path.dirname(os.path.abspath(glb)), "clip.json")
    try:
        with open(path, encoding="utf-8") as f:
            return int(json.load(f)["frames"])
    except (OSError, ValueError, KeyError):
        return None


def _load(glb, clip=None, first=0, backwards=False, still=0, level=None, last=None):
    anim = load_animated_glb(glb, clip, still)
    if last and not still and 1 < last < anim.num_frames:
        anim.num_frames = last
    if level is not None:  # a model that came out of the generator leaning
        read_, turn = anim._evaluate, np.asarray(level, float)
        anim.rest = (anim.rest @ turn.T).astype(np.float32)
        anim._evaluate = lambda frame, ids: read_(frame, ids) @ turn.T
    if backwards:  # ActionMesh saw the clip from its last frame to its first
        turned, last = anim._evaluate, anim.num_frames - 1
        anim._evaluate = lambda frame, ids: turned(last - frame, ids)
    if first:  # frames before the action: the mesh keeps its first pose, the motion starts later
        if first > anim.num_frames - 2:
            raise ValueError("The first frame is past the end of the animation (%d frames)." % anim.num_frames)
        read = anim._evaluate
        anim._evaluate = lambda frame, ids, start=first: read(frame + start, ids)
        anim.num_frames -= first
    a, b, c = (anim.rest[anim.faces[:, k]] - anim.rest.mean(0) for k in range(3))
    if (np.cross(a, b) * c).sum() < 0:  # inside out: Maya would show it black
        anim.faces = anim.faces[:, [0, 2, 1]]
    if anim.num_frames < 2:
        raise ValueError("The animation has a single frame: nothing to learn a rig from.")
    verts, faces, seam = weld(anim.rest, anim.faces)
    _, first = np.unique(seam, return_index=True)
    ids = np.unique(np.linspace(0, anim.num_frames - 1, KEYS).round().astype(int))
    faces, fine = densify(faces, len(verts))
    sample = lambda frames, rows=None: _sample(anim, first, fine, frames, rows)
    return anim, fine @ verts, faces, seam, sample, ids, sample(ids)


def _sample(anim, first, fine, frames, rows=None):
    """(T, n, 3) positions of the solver's vertices (all, or some rows)."""
    matrix = fine if rows is None else fine[rows]
    used = np.unique(matrix.indices)
    matrix = matrix[:, used]
    return np.stack([matrix @ f for f in anim.frames(frames, first[used])]).astype(np.float32)


def command_detect(args):
    _unmatch(args.project)
    last = _of_clip(args.glb)
    anim, verts, faces, _, sample, ids, frames = _load(args.glb, args.clip, args.first, args.backwards, STILL if args.type == "serpent" else 0, None, last)
    log("%d frames at %.3g fps, %d vertices, %d triangles" % (anim.num_frames, anim.fps, len(anim.rest), len(anim.faces)))
    travel = np.linalg.norm(frames - frames[:1], axis=2).max() / np.ptp(verts, axis=0).max()
    if travel < .02:
        log("WARNING: the character hardly moves. Joints and weights will come from its shape alone.")
    if args.first or args.backwards:  # the rest pose is a frame of its own then
        frames, ids = np.concatenate([verts[None].astype(np.float32), frames]), np.r_[0, ids]
    level = spider.lean(verts, faces, frames, args.detail) if args.type in ("auto", "spider") else None
    if level is not None:
        found = detect(verts @ level.T, faces, frames @ level.T.astype(np.float32), args.type, args.front, args.detail, ids, log)
        if found["kind"] == "spider":
            log("The model leans by %.0f degrees: put upright, by the ground under its feet" % np.degrees(np.arccos(level[1, 1])))
            anim, verts = _load(args.glb, args.clip, args.first, args.backwards, 0, level, last)[:2]
        else:
            level = None
    if level is None:
        found = detect(verts, faces, frames, args.type, args.front, args.detail, ids, log)
    alone = np.array(found["positions"], float)  # what the rules say, before what was learned
    found["positions"] = lessons.joints(found["kind"], found["names"], found["parents"], alone, verts, log)
    lo, hi = verts.min(0), verts.max(0)
    scale = args.height / max(hi[1] - lo[1], _stature(found))
    offset = np.array([-found["positions"][0][0], -lo[1], -found["positions"][0][2]])

    _write_mesh(args.project, anim, float(scale), offset, dict(source=os.path.abspath(args.glb), clip=args.clip, first=args.first, backwards=args.backwards, still=STILL if args.type == "serpent" else 0, last=last,
                                                                 level=None if level is None else level.tolist()))
    joints = [dict(name=n, parent=p, position=((x + offset) * scale).tolist())
              for n, p, x in zip(found["names"], found["parents"], found["positions"])]
    auto = {n: ((x + offset) * scale).tolist() for n, x in zip(found["names"], alone)}
    with open(os.path.join(args.project, "skeleton.json"), "w", encoding="utf-8") as f:
        json.dump(dict(type=found["kind"], score=found["score"], frame=found["frame"], joints=joints, auto=auto), f, indent=1)
    log("Skeleton: %d joints" % len(joints))


def _write_mesh(project, anim, scale, offset, info):
    """The model for Maya: seam duplicates merged exactly, UVs kept per corner."""
    size = np.ptp(anim.rest, axis=0).max()
    points, pfaces, pmap = weld(anim.rest, anim.faces, 1e-6)
    keep = pmap[anim.faces]
    keep = (keep[:, 0] != keep[:, 1]) & (keep[:, 1] != keep[:, 2]) & (keep[:, 0] != keep[:, 2])
    out = Writer(project, "mesh")
    out.data = dict(vertices=len(points), triangles=int(keep.sum()), uvs=anim.uv is not None, texture=None, fps=anim.fps, frames=anim.num_frames,
                    scale=scale, offset=np.asarray(offset).tolist(), size=float(size * scale), **info)
    out.add("points", (points + offset) * scale, "f")
    out.add("faces", pfaces, "i")
    if anim.uv is not None:
        out.add("uv", anim.uv, "f")
        out.add("uv_faces", anim.faces[keep], "i")
    if anim.image:
        out.data["texture"] = "basecolor." + anim.image[0]
        os.makedirs(project, exist_ok=True)
        with open(os.path.join(project, out.data["texture"]), "wb") as f:
            f.write(anim.image[1])
    out.save()


def _stature(found):
    """How tall a person stands: the first frame may show him running, crouched or on the floor."""
    if found["kind"] != "biped":
        return 0.
    at = dict(zip(found["names"], np.asarray(found["positions"], float)))
    legs = [np.linalg.norm(at[s + "_hip"] - at[s + "_knee"]) + np.linalg.norm(at[s + "_knee"] - at[s + "_ankle"]) for s in "LR" if s + "_ankle" in at]
    trunk = [n for n in ("pelvis", "spine_01", "spine_02", "chest", "neck", "head", "head_end") if n in at]
    if not legs or len(trunk) < 4:
        return 0.
    body = sum(np.linalg.norm(at[a] - at[b]) for a, b in zip(trunk, trunk[1:]))
    return (max(legs) + body) * 1.06  # and the height of the ankles


def _unmatch(project):
    """A new skeleton or solve: an earlier match to the footage no longer applies."""
    for name in ("match.npz", "match.npz.before", "match.npz.raw", "learned.npz", "camera.json", "camera.bin"):
        if os.path.isfile(os.path.join(project, name)):
            os.remove(os.path.join(project, name))
            log("Removed the earlier match to the footage: %s" % name)


def command_bind(args):
    _unmatch(args.project)
    info = Reader(args.project, "mesh")
    with open(os.path.join(args.project, "skeleton.json"), encoding="utf-8") as f:
        skeleton = json.load(f)
    anim, verts, faces, seam, sample, ids, frames = _load(_source(args.project, info["source"]), info.get("clip"), info.get("first", 0), info.get("backwards", False), info.get("still", 0), info.get("level"), info.get("last"))
    scale, offset = info["scale"], np.array(info["offset"])
    move = lambda x: (x + offset) * scale
    joints = skeleton["joints"]
    rig = rigging.solve([j["name"] for j in joints], [j["parent"] for j in joints], [j["position"] for j in joints],
                        move(verts), faces, move(frames),
                        lambda v: move(sample(range(anim.num_frames), v)), anim.num_frames,
                        args.influences, log)
    rigging.calm(rig, log)
    rigging.steady(rig, None, log, root=True)
    with open(os.path.join(args.project, "solved.pkl"), "wb") as f:
        pickle.dump(rig, f)
    kind = skeleton.get("type", "generic")
    if any("move_y" in l and l["kind"] == kind for l in lessons.load()):  # solved.pkl keeps the motion as it was found: the footage starts from there
        better = moves.improve(rig, kind, move(verts), rig.weights, info["size"], anim.fps, lessons.load(), _stands(rig, kind, move(verts), info["size"]), log=log)
        if better:
            rig.R, rig.P = better
            np.savez(os.path.join(args.project, "learned.npz"), R=rig.R, P=rig.P)
            frames = None  # it is not the source motion any more, and it is not measured against it
    _finish(args, info, skeleton, anim, verts, seam, ids, frames, rig)


def _stands(rig, kind, points, size):
    """Which foot stands when, from the motion alone."""
    S = moves.neutral_pose(rig, points, rig.weights, kind)
    if S is None:
        return ()
    turn, pos = rig.R @ np.swapaxes(S, -1, -2)[None], neutral_joints(rig, S)
    pos = pos - [0, rigging.skin(points, rig.weights, rig.pos, S[None], pos[None])[0][:, 1].min(), 0]
    motion = np.zeros((len(rig.R), len(rig.pos), 4, 4))
    motion[..., :3, :3] = np.swapaxes(turn, -1, -2)
    motion[..., 3, :3] = rig.P - np.einsum("tjab,jb->tja", turn, pos)
    return neutral.contacts(rig, motion, pos, size)


def neutral_joints(rig, S):
    pos = rig.pos.copy()
    for j, p in enumerate(rig.parent):
        if p >= 0:
            pos[j] = pos[p] + S[p] @ (rig.pos[j] - rig.pos[p])
    return pos


def _body(project):
    """The mesh as it is bound, and its weights: (V, 3), (V, J)."""
    points, rig = np.array(Reader(project, "mesh").array("points")).reshape(-1, 3), Reader(project, "rig")
    k = rig["influences"]
    ids, values = np.array(rig.array("weight_joints")).reshape(-1, k), np.array(rig.array("weights")).reshape(-1, k)
    W = np.zeros((len(ids), len(rig["joints"])))
    np.add.at(W, (np.arange(len(ids))[:, None], ids), values)
    return points[:len(W)], W


def command_match(args):
    """The rig again, with the motion that was matched to the footage (match.npz)."""
    info = Reader(args.project, "mesh")
    with open(os.path.join(args.project, "skeleton.json"), encoding="utf-8") as f:
        skeleton = json.load(f)
    anim, verts, faces, seam, sample, ids, frames = _load(_source(args.project, info["source"]), info.get("clip"), info.get("first", 0), info.get("backwards", False), info.get("still", 0), info.get("level"), info.get("last"))
    with open(os.path.join(args.project, "solved.pkl"), "rb") as f:
        rig = pickle.load(f)
    path, kind = os.path.join(args.project, "match.npz"), skeleton.get("type", "generic")
    matched = dict(np.load(path))
    rig.R, rig.P = matched["R"], matched["P"]
    if "as_is" in matched:  # the animation of the footage mesh on another skin: nothing evens it, nothing puts a foot elsewhere (tools/retarget.py)
        anim.num_frames = len(rig.R)
        return _finish(args, info, skeleton, anim, verts, seam, ids, None, rig, as_is=True)
    known = [] if getattr(args, "keep", False) or os.path.isfile(path + ".raw") or os.path.isfile(path + ".before") else lessons.load()
    if any("move_y" in l and l["kind"] == kind for l in known) and "cam_R" in matched:  # once, on a new match: pins start from there
        cut = os.path.join(args.project, "cut.npz")
        better = moves.improve(rig, kind, *_body(args.project), info["size"], anim.fps, known, [tuple(int(v) for v in c) for c in matched.get("contacts", ())], matched,
                               np.load(cut)["bits"] if os.path.isfile(cut) else None, log)
        if better:
            shutil.copyfile(path, path + ".raw")
            rig.R, rig.P = matched["R"], matched["P"] = better
            np.savez(path, **matched)
    anim.num_frames = len(rig.R)  # can go on after ActionMesh's last frame: see command_extend
    # a tail was read from the footage already, as quick as it is there
    rigging.calm(rig, log, skip=() if "L_wing_shoulder" in rig.names else ("tail",))
    if skeleton.get("type") != "serpent":
        rigging.clean(rig, matched["contacts"] if "contacts" in matched else (), log)
    _finish(args, info, skeleton, anim, verts, seam, ids, None, rig)


def command_extend(args):
    """More frames than ActionMesh gave: the body holds its last pose, and the legs settle into a stand. The match
    to the footage then finds the real poses there."""
    with open(os.path.join(args.project, "solved.pkl"), "rb") as f:
        rig = pickle.load(f)
    T, more = len(rig.R), args.frames - len(rig.R)
    if more < 1:
        raise ValueError("The rig already has %d frames." % T)
    still = copy.copy(rig)
    still.R, still.P = np.eye(3)[None, None].repeat(len(rig.pos), 1), rig.pos[None]
    try:
        stand, _ = neutral.standing(still)
    except (ValueError, IndexError):
        stand = None
    R = np.concatenate([rig.R, np.repeat(rig.R[-1:], more, 0)])
    P = np.concatenate([rig.P, np.repeat(rig.P[-1:], more, 0)])
    legs = {j for l in rig.limbs if l["type"] != "arm" for j in l["joints"]}
    for t in range(T, T + more):
        s = np.clip((t - T + 1) / 6., 0, 1)
        s = s * s * (3 - 2 * s)
        for j, p in enumerate(rig.parent):
            if p < 0:
                continue
            own = R[T - 1, p].T @ R[T - 1, j]
            if stand is not None and (j in legs or p in legs):
                own = own @ rigging.exp_map(s * rigging.log_map(own.T @ stand[p].T @ stand[j]))
            R[t, j] = R[t, p] @ own
            P[t, j] = P[t, p] + R[t, p] @ (rig.pos[j] - rig.pos[p])
    rig.R, rig.P = R, P
    with open(os.path.join(args.project, "solved.pkl"), "wb") as f:
        pickle.dump(rig, f)
    log("%d frames instead of %d: now match them to the footage" % (T + more, T))


def _finish(args, info, skeleton, anim, verts, seam, ids, frames, rig, as_is=False):
    scale, offset = info["scale"], np.array(info["offset"])
    move = lambda x: (x + offset) * scale
    curves = rigging.control_curves(rig)
    error = np.zeros(1)
    if frames is not None:
        fitted = rigging.skin(move(verts), rig.weights, rig.pos, rig.R[ids], rig.P[ids])
        error = np.linalg.norm(fitted - move(frames), axis=2) / info["size"] * 100
        log("Rig against the source motion: mean %.2f%%, 95%% of points under %.2f%%, worst %.2f%% of the character's size"
            % (error.mean(), np.percentile(error, 95), error.max()))

    points, _, pmap = weld(anim.rest, anim.faces, 1e-6)
    _, original = np.unique(pmap, return_index=True)
    W, faces = rig.weights[seam[original]], pmap[anim.faces]
    if skeleton.get("type") == "dinosaur" and not info["uvs"]:
        faces, W = dinosaur.free_arms(move(points), faces, rig.names, rig.pos, W, log)
        _new_faces(args.project, faces)
    learned = []
    if as_is:  # weights that were fitted together with this motion
        few = np.argsort(-W, axis=1)[:, args.influences:]
        np.put_along_axis(W, few, 0, 1)
        W /= W.sum(1, keepdims=True)
    else:
        W, _, _ = skintest.relax(move(points), faces, rig.names, rig.parent, rig.pos, W, log, limit=args.influences)
        W = skintest.even(move(points), faces, W, limit=args.influences)
        log("Weights evened out over the surface")
        if skeleton.get("type") == "dinosaur":  # a belly that hangs low between legs out to the sides moves with them: a reptile keeps its own weights
            W = skintest.firm_trunk(move(points), faces, rig.names, rig.parent, rig.pos, W, log)
        if skeleton.get("type") == "dinosaur":
            W = skintest.stiff_head(move(points), rig.names, rig.pos, W)
        W, learned = lessons.skin(skeleton.get("type", "generic"), list(rig.names), [int(p) for p in rig.parent], rig.pos, move(points), W, log)
    order = np.argsort(-W, axis=1)[:, :args.influences]
    out = Writer(args.project, "rig")
    out.add("weight_joints", order, "i")
    out.add("weights", np.take_along_axis(W, order, 1), "d")
    n, data = len(rig.names), []
    reach = np.array([np.linalg.norm(rig.pos[c] - rig.pos[p]) if p >= 0 else 0 for c, p in enumerate(rig.parent)])
    owner = rig.weights.argmax(1)
    for j in range(n):
        p = rig.parent[j]
        mine = move(verts)[owner == j]
        if len(mine):
            x = rig.O[j][:, 0]
            d = mine - rig.pos[j]
            near = np.abs(d @ x) < .5 * max(np.abs(d @ x).max(), 1e-9)
            radius = float(np.percentile(np.linalg.norm(d - (d @ x)[:, None] * x, axis=1)[near], 85)) if near.any() else 1.
        else:
            radius = float(.02 * info["size"])
        Op, gp = (rig.O[p], rig.pos[p]) if p >= 0 else (np.eye(3), np.zeros(3))
        data.append(dict(
            name=rig.names[j], parent=p, deform=bool(rig.deform[j]), radius=radius, length=float(reach[j]),
            position=rig.pos[j].tolist(), axes=rig.O[j].T.tolist(),
            translate=(Op.T @ (rig.pos[j] - gp)).tolist(), orient=rigging.euler_xyz((Op.T @ rig.O[j])[None])[0].tolist(),
            world_orient=rigging.euler_xyz(rig.O[j][None])[0].tolist()))
    limbs = [dict(name=l["name"], type=l["type"], side=l["side"], joints=l["joints"], pole=l["pole"].tolist()) for l in rig.limbs]
    T = anim.num_frames
    for name, c in curves.items():
        for part in "tr":
            if c[part] is not None:
                out.add("curve:%s:%s" % (name, part), c[part], "d")
    # What Maya must reproduce: vertices of the finished rig on a few frames.
    pick = np.unique(np.linspace(0, len(points) - 1, 400).round().astype(int))
    check = np.unique(np.linspace(0, T - 1, 6).round().astype(int))
    expected = rigging.skin(move(points[pick]), W[pick], rig.pos, rig.R[check], rig.P[check])
    out.add("check_vertices", pick, "i")
    out.add("check_points", expected, "d")
    out.data = dict(version=1, type=skeleton.get("type", "generic"), joints=data, limbs=limbs, influences=args.influences, frames=T, fps=anim.fps,
                    size=info["size"], curves=sorted(curves), check_frames=check.tolist(),
                    learned=[[rig.names[j], a, b] for j, a, b in learned], error=dict(mean=float(error.mean()), p95=float(np.percentile(error, 95)), max=float(error.max())))
    out.save()
    _standing(args.project, rig, move(points), faces, W, skeleton.get("type", "generic"), info["size"], anim, getattr(args, "keep", False), as_is)
    log("Rig data ready")


def _new_faces(project, faces):
    """The same vertices, joined in another way."""
    old = Reader(project, "mesh")
    out = Writer(project, "mesh")
    out.add("points", np.array(old.array("points")), "f")
    out.add("faces", faces, "i")
    out.data = {k: v for k, v in old.data.items() if k != "arrays"}
    out.data["triangles"] = len(faces)
    out.save()


def _standing(project, rig, points, faces, W, kind, size, anim, keep=False, as_is=False):
    """What Advanced Skeleton needs: the mesh and joints in a symmetric standing pose, and the
    motion of every joint from that pose."""
    path = os.path.join(project, "standing.json")
    old = Reader(project, "standing") if keep and os.path.exists(path) else None
    was = {k: np.array(old.array(k)) for k in old["arrays"] if k in ("points", "open") or k.startswith("ring:")} if old else {}
    if os.path.exists(path):
        os.remove(path)
    poles = np.zeros((anim.num_frames, len(rig.limbs), 3))
    for k, limb in enumerate(rig.limbs):
        a, b, c = limb["joints"][:3]
        reach = np.linalg.norm(rig.pos[b] - rig.pos[a]) + np.linalg.norm(rig.pos[c] - rig.pos[b])
        path = getattr(rig, "pole_paths", {}).get(limb["name"])
        poles[:, k] = path if path is not None else rigging._pole(rig.P[:, a], rig.P[:, b], rig.P[:, c], rig.R[:, a] @ limb["axis"], reach)
    try:
        # The pose of the model itself, not the mean of the clip: a stand to pose from, and the
        # skin is the clean one there.
        still = copy.copy(rig)
        still.R, still.P = np.eye(3)[None, None].repeat(len(rig.pos), 1), rig.pos[None]
        if kind == "serpent":
            rot, pos = neutral.outstretched(rig, still.R[0].copy(), still.P[0].copy(), points, W)
        elif kind == "octopus":
            rot, pos = octopus.star(rig)
        else:
            rot, pos = neutral.standing(still)
            rot = neutral.straighten(rig, rot, pos, points, W)
        if kind == "spider":
            rot, pos = spider.planted(rig, rot, pos, points, W)
        if kind == "biped":
            rot, pos = neutral.tpose(rig, rot, pos)
            rot = neutral.face_forward(rig, rot, pos, points, faces, W)
            rot = neutral.hinged(rig, rot, pos, poles)
    except (ValueError, IndexError):
        log("No symmetric pose for this body: it gets the IZANAGI rig only")
        return
    mesh = rigging.skin(points, W, rig.pos, rot[None], pos[None])[0]
    legs = [l["joints"] for l in rig.limbs if l["type"] == "leg"]
    if kind == "dinosaur" and len(legs) == 2:  # the feet beside each other, not in each other
        mine = [W[:, apart._below(rig.parent, q[1])].sum(1) > .5 for q in legs]
        a, b = (mine if rig.names[legs[0][0]].startswith("L_") else mine[::-1])
        for _ in range(4):
            gap = apart.overlap(mesh, a, b, .006 * size) + .02 * size
            if gap < .002 * size:
                break
            for q in legs:
                rot, pos = apart.spread(rig.names, rig.parent, rot, pos, q, np.degrees(.5 * gap / max(pos[q[0]][1] - pos[q[-1]][1], 1e-6)), q[-1])
            mesh = rigging.skin(points, W, rig.pos, rot[None], pos[None])[0]
        log("Legs apart in the neutral pose: the feet clear each other by %.1f%% of the size" % (-100 * apart.overlap(mesh, a, b, .006 * size) / size))
    ground = mesh[:, 1].min()
    mesh[:, 1] -= ground
    pos = pos - [0, ground, 0]
    turn = rig.R @ np.swapaxes(rot, -1, -2)[None]
    motion = np.zeros((anim.num_frames, len(pos), 4, 4))  # row vectors, as in Maya
    motion[..., :3, :3] = np.swapaxes(turn, -1, -2)
    motion[..., 3, :3] = rig.P - np.einsum("tjab,jb->tja", turn, pos)
    motion[..., 3, 3] = 1
    some = np.unique(np.linspace(0, anim.num_frames - 1, 16).round().astype(int))
    goals = rigging.skin(points, W, rig.pos, rig.R[some], rig.P[some])
    estimate = mesh
    mesh = neutral.bind_mesh(neutral.carried(rig.parent, pos, motion[some]), W, goals, mesh)
    # Only the slow part of the correction: a vertex on its own must not move.
    mesh = estimate + rigging.diffuse(mesh - estimate, estimate, faces, .02 * size)
    # And the surface stays the one of the model.
    turns = neutral._rotation(np.einsum("vj,jab->vab", W, rot))
    mesh = estimate if as_is else neutral.keep_shape(points, mesh, turns, faces, SHAPE * size)
    if kind == "biped":
        neutral.hinge(rig, motion, pos, poles)
    matched = os.path.join(project, "match.npz")
    saved = np.load(matched) if os.path.isfile(matched) else {}
    found = [tuple(c) for c in saved["contacts"]] if "contacts" in saved else neutral.contacts(rig, motion, pos, size)
    hoof, before = None, None
    if kind == "quadruped":
        flat = neutral.hooves(rig, pos, mesh, W, motion)
        if flat:  # retopo and UVs stay those of the model
            before, (mesh, pos, motion, hoof) = mesh, flat
            if "placed" in saved:  # these feet were put in place by hand: the joints stand where they belong
                hoof = {j: (q[0], 0.) for j, q in hoof.items()}
            log("Hooves: they stand flat on their soles")
    if found and not as_is:
        sole = {}
        for j in {c[2] for c in found}:
            foot = W[:, [j] + [c for c, p in enumerate(rig.parent) if p == j]].sum(1) > .5
            if foot.sum() > 20:
                sole[j] = max(0., float(np.percentile(mesh[foot, 1], 2)))
        motion = neutral.ground_feet(rig, motion, pos, found, size, hoof=hoof, sole=sole)
        log("Feet on the ground: %d contacts, flat and still" % len(found))
    rings = neutral.outlines(rig, pos, mesh, W, size, goals, motion[some])
    level, planted = neutral.level(rig, motion, pos)
    rings.update(neutral.paws(rig, pos, W, goals, level, planted, some, motion, size))
    names, parent, deform, limbs, more, extra = list(rig.names), rig.parent, rig.deform, rig.limbs, {}, {}
    if kind == "dinosaur":
        W = skintest.haunch(mesh, faces, rig.names, rig.parent, pos, W, log)
        extra = dinosaur.standing(rig, pos, motion, mesh, W, rings, poles, 8)
        names, parent, deform, limbs = (extra[a] for a in ("names", "parent", "deform", "limbs"))
        pos, motion, W, rings, poles = (extra[a] for a in ("pos", "motion", "W", "rings", "poles"))
        near = W.argmax(1)
        far = [np.linalg.norm(mesh[near == j] - pos[j], axis=1) for j in range(len(pos))]
        more = dict(influences=8, radius=[float(np.percentile(d, 30)) if len(d) else 0. for d in far])
    more["same_body"] = False
    if old:  # only the motion is new: the body stays the one that the rig in Maya has
        there, ways = np.array([j["position"] for j in old["joints"]]), list(names) == [j["name"] for j in old["joints"]]
        if ways and np.abs(there - pos).max() < .02 * size:
            motion = motion.copy()
            motion[..., 3, :3] += np.einsum("ja,tjab->tjb", pos - there, motion[..., :3, :3])
            pos, mesh, more["same_body"] = there, was["points"].reshape(-1, 3), True
            rings = {k[5:]: v for k, v in was.items() if k.startswith("ring:")}
            log("Same body as before: only the motion is new")
        else:
            log("The neutral pose is another one now: the rig has to be built again")
    out = Writer(project, "standing")
    if before is not None:
        out.add("open", was["open"] if more["same_body"] and "open" in was else before, "f")
        more = dict(more, drawn="open")
    if kind == "dinosaur":  # nothing touches here: Maya draws the clean mesh in this pose
        wide, there = np.eye(3)[None].repeat(len(rig.pos), 0), pos[:len(rig.pos)].copy()
        for l in rig.limbs:
            wide, there = apart.spread(rig.names, rig.parent, wide, there, l["joints"], 16. if l["type"] == "leg" else 48.)
        w = np.zeros((len(mesh), len(rig.pos)))
        w[:] = W[:, :len(rig.pos)]
        for j in range(len(rig.pos), W.shape[1]):  # the toes go with their foot
            w[:, parent[j]] += W[:, j]
        out.add("open", was["open"] if more["same_body"] and "open" in was else rigging.skin(mesh, w, pos[:len(rig.pos)], wide[None], there[None])[0], "f")
    if extra:  # its own weights: the toes are joints of their own there
        out.add("weight_joints", extra["weight_joints"], "i")
        out.add("weights", extra["weights"], "f")
    out.add("level", level, "d")
    for key, ring in rings.items():
        out.add("ring:" + key, ring, "d")
    out.add("points", mesh, "f")
    out.add("motion", motion, "d")
    out.add("poles", poles, "d")
    lowest = [float(mesh[W[:, j] > .3, 1].min()) if (W[:, j] > .3).any() else float(pos[j, 1]) for j in range(len(pos))]
    if more["same_body"] and old.data.get("drawn") == "open" and "open" in was:  # sculpted by hand
        more["drawn"] = "open"
        if "open" not in out.arrays and before is None and kind != "dinosaur":
            out.add("open", was["open"], "f")
    out.data = dict(version=1, rings=sorted(rings), type=kind, size=size, frames=anim.num_frames, fps=anim.fps,
                    joints=[dict(name=n, parent=int(p), deform=bool(d), position=x.tolist(), lowest=y)
                            for n, p, d, x, y in zip(names, parent, deform, pos, lowest)],
                    limbs=[dict(name=l["name"], type=l["type"], side=l["side"], joints=[int(j) for j in l["joints"]]) for l in limbs], **more)
    out.save()


def command_learn(args):
    """A rig that a person says is right, as izanagi/teach.py read it from Maya (taught.json), becomes a lesson."""
    with open(os.path.join(args.project, "skeleton.json"), encoding="utf-8") as f:
        skeleton = json.load(f)
    kind, names = skeleton.get("type", "generic"), [j["name"] for j in skeleton["joints"]]
    parents = [None if j["parent"] is None else names.index(j["parent"]) for j in skeleton["joints"]]
    now = np.array([j["position"] for j in skeleton["joints"]], float)
    was = skeleton.get("auto", {})
    auto = np.array([was.get(n, p) for n, p in zip(names, now.tolist())], float)
    points = np.array(Reader(args.project, "mesh").array("points")).reshape(-1, 3)
    size, right, soft = float(np.ptp(points, axis=0).max()), now.copy(), []
    for j, n in enumerate(names):  # a joint the person added teaches nothing about where IZANAGI puts its own
        if was and n not in was:
            right[j] = np.nan
    if os.path.isfile(os.path.join(args.project, "taught.json")):
        t, stand = Reader(args.project, "taught"), Reader(args.project, "standing")
        there = [j["name"] for j in stand["joints"]]
        at, up = np.array([j["position"] for j in stand["joints"]], float), [j["parent"] for j in stand["joints"]]
        bound = np.array(t.array("bound")).reshape(-1, 3)
        own = [k for k, n in enumerate(there) if n in names]
        seen = lessons.Shape(kind, there, up, at, np.array(stand.array("points")).reshape(-1, 3))
        rest = lessons.Shape(kind, names, parents, now, points)
        fresh = np.full_like(bound, np.nan)  # without it, a rig of an earlier version teaches its skin and its guides only
        if os.path.isfile(os.path.join(args.project, "fresh.json")):
            fresh = np.array(Reader(args.project, "fresh").array("bound")).reshape(-1, 3)
        for k in own:  # joints that were moved on the finished rig, in its neutral pose
            j, step = names.index(there[k]), bound[k] - fresh[k]
            if np.isfinite(step).all() and np.linalg.norm(step) > .004 * size:
                right[j] = now[j] + rest.axes[j].T @ seen.inward(k, step) * rest.unit[j]
        if "right" in t["arrays"]:
            k, column = t["influences"], np.array(t.array("column"))
            ids, values = np.array(t.array("weight_joints")).reshape(-1, k), np.array(t.array("weights")).reshape(-1, k)
            painted = np.array(t.array("right")).reshape(len(ids), -1)
            first = {}
            for i, c in enumerate(column):
                first.setdefault(int(c), i)
            before, after = np.zeros((len(ids), len(there))), np.zeros((len(ids), len(there)))
            for q in range(k):
                np.add.at(before, (np.arange(len(ids)), np.array([first.get(int(column[i]), i) for i in ids[:, q]])), values[:, q])
            for c, i in first.items():
                if c >= 0:
                    after[:, i] = painted[:, c]

            def above(i):
                p = up[i]
                while p >= 0 and first.get(int(column[p])) in (None, i):
                    p = up[p]
                return first.get(int(column[p]), -1) if p >= 0 else -1
            soft = lessons.softness([above(i) if first.get(int(column[i])) == i else -1 for i in range(len(there))], before, after)
            done = {n: (a, b) for n, a, b in Reader(args.project, "rig").get("learned", [])}
            soft = [(names.index(there[i]), a * done.get(there[i], (1, 0))[0], a * done.get(there[i], (1, 0))[1] + b) for i, a, b in soft if there[i] in names]
    done = _motion(args.project, kind, size, skeleton)
    moved = np.linalg.norm(right - auto, axis=1) / size
    changed = sum(abs(np.log(a)) > .1 or abs(b) > .2 for _, a, b in soft)
    log("This rig: %d joints away from where IZANAGI first put them, the skin changed at %d joints" % (int((moved > .003).sum()), changed))
    lessons.save(kind, names, parents, auto, right, points, soft, dict(id=os.path.abspath(args.project), made=args.name or os.path.basename(os.path.normpath(args.project))), done)
    lessons.report(log)


def _motion(project, kind, size, skeleton):
    """What the person changed in the motion, with pins or with keys, as a part of the lesson."""
    try:
        with open(os.path.join(project, "solved.pkl"), "rb") as f:
            rig = pickle.load(f)
    except OSError:
        return None
    if kind not in moves.KINDS or {j["name"] for j in skeleton["joints"]} != set(rig.names) or len(rig.R) < 8:
        return None
    points, W = _body(project)
    S = moves.neutral_pose(rig, points, W, kind)
    if S is None:
        return None
    path = os.path.join(project, "match.npz")
    first = next((p for p in (path + ".raw", path + ".before", path) if os.path.isfile(p)), None)
    last = path if first else os.path.join(project, "learned.npz")
    now = dict(np.load(last)) if os.path.isfile(last) else dict(R=rig.R, P=rig.P)
    if first:
        raw = dict(np.load(first))
        rig.R, rig.P = raw["R"], raw["P"]
        contacts = [tuple(int(v) for v in c) for c in raw.get("contacts", ())]
    else:
        raw, contacts = None, _stands(rig, kind, points, size)
    if now["R"].shape != rig.R.shape:
        return None
    clip, right = moves._clip(rig, S, kind, size, Reader(project, "standing")["fps"], contacts, raw), now["R"] @ np.swapaxes(S, -1, -2)[None]
    lift = now["P"][:, clip.top, 1] - rig.P[:, clip.top, 1]
    t = Reader(project, "taught") if os.path.isfile(os.path.join(project, "taught.json")) else None
    keyed = 0
    if t and "motion" in t["arrays"] and os.path.isfile(os.path.join(project, "plays.json")):  # what Maya plays now, against the rig as it was built
        stand = Reader(project, "standing")
        there, there_up = [j["name"] for j in stand["joints"]], [j["parent"] for j in stand["joints"]]
        mine, gave = (np.array(q.array("motion")).reshape(-1, len(there), 4, 4) for q in (t, Reader(project, "plays")))
        if len(mine) == len(gave) == len(right):
            a, b = (moves.bends(there_up, np.swapaxes(np.nan_to_num(q[..., :3, :3]), -1, -2)) for q in (gave, mine))
            known = np.isfinite(mine[..., 0, 0] + gave[..., 0, 0]).all(0)
            bend = moves.bends(rig.parent, right)
            for k, n in enumerate(there):
                j = rig.names.index(n) if n in rig.names else None
                p = there_up[k]
                if j is None or not known[k] or p >= 0 and (not known[p] or there[p] != (rig.names[rig.parent[j]] if rig.parent[j] >= 0 else None)):
                    continue
                change = np.swapaxes(a[:, k], -1, -2) @ b[:, k]
                angle = np.degrees(np.linalg.norm(moves._log(change), axis=1))
                if angle.max() < 1.5:
                    continue
                keyed += 1
                bend[:, j] = bend[:, j] @ change
            for j, p in enumerate(rig.parent):
                right[:, j] = bend[:, j] if p < 0 else right[:, p] @ bend[:, j]
            top = there_up.index(-1)
            if known[top]:
                x = np.array(stand["joints"][top]["position"])
                at = [np.einsum("a,tab->tb", x, q[:, top, :3, :3]) + q[:, top, 3, :3] for q in (gave, mine)]
                up = at[1][:, 1] - at[0][:, 1]
                if np.abs(up).max() > .004 * size:
                    lift = lift + up
    out = moves.lesson(clip, right, lift)
    out.update(names=list(rig.names), top=rig.names[clip.top])
    size_ = np.degrees(np.linalg.norm(out["move_y"], axis=2))
    log("Its motion: %d joints corrected with pins, keys or lessons%s" % (int((size_.max(0) > 2.5).sum()), ", %d of them with keys in Maya" % keyed if keyed else ""))
    return out


def command_feed(args):
    """A finished rig from anywhere, as izanagi/teach.py read it from Maya (fed.json)."""
    t = Reader(args.project, "fed")
    points, faces = np.array(t.array("points")).reshape(-1, 3), np.array(t.array("faces")).reshape(-1, 3)
    weights = np.zeros((len(points), len(t["names"])), np.float32)
    values = np.array(t.array("weights"))
    for block in t["blocks"]:  # one for every mesh
        n, own = block["points"], block["joints"]
        weights[np.ix_(np.arange(block["first"], block["first"] + n), own)] = values[block["at"]:block["at"] + n * len(own)].reshape(n, -1)
    lessons.feed(args.type, args.front, t["names"], t["parents"], np.array(t.array("positions")).reshape(-1, 3), points, faces, t["title"], weights, log)
    lessons.report(log)


def command_lessons(args):
    if args.forget:
        log("%d lessons forgotten" % lessons.forget(args.forget))
    lessons.report(log)


def main():
    parser = argparse.ArgumentParser(prog="izanagi.solver")
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("detect")
    d.add_argument("--glb", required=True)
    d.add_argument("--project", required=True)
    d.add_argument("--type", choices=["auto", "biped", "quadruped", "dinosaur", "bird", "serpent", "spider", "octopus", "generic"], default="auto")
    d.add_argument("--front", choices=["auto", "+x", "-x", "+z", "-z"], default="auto", type=str.lower)
    d.add_argument("--height", type=float, default=170., help="height of the character in Maya units (cm)")
    d.add_argument("--detail", type=float, default=.07, help="smallest extremity, as a fraction of the size")
    d.add_argument("--clip", default=None, help="animation to use, by name or number, when the file has several")
    d.add_argument("--backwards", action="store_true", help="the animation runs from the clip's last frame to its first")
    d.add_argument("--first", type=int, default=0, help="frame where the action starts; the ones before are dropped")
    b = sub.add_parser("bind")
    b.add_argument("--project", required=True)
    b.add_argument("--influences", type=int, default=8)
    m = sub.add_parser("match")
    m.add_argument("--project", required=True)
    m.add_argument("--influences", type=int, default=8)
    m.add_argument("--keep", action="store_true", help="the body stays exactly as it is, for a rig that was built already: only its motion changes")
    e = sub.add_parser("extend")
    e.add_argument("--project", required=True)
    e.add_argument("--frames", type=int, required=True, help="how many frames the footage has")
    l = sub.add_parser("learn", help="this rig is right: learn from it")
    l.add_argument("--project", required=True)
    l.add_argument("--name", default="")
    f = sub.add_parser("feed", help="learn from a finished rig that was made elsewhere")
    f.add_argument("--project", required=True)
    f.add_argument("--type", choices=["auto", "biped", "quadruped", "dinosaur", "bird", "spider", "octopus"], default="auto")
    f.add_argument("--front", choices=["auto", "+x", "-x", "+z", "-z"], default="auto", type=str.lower)
    n = sub.add_parser("lessons", help="what was learned so far")
    n.add_argument("--forget", choices=["last", "all"])
    args = parser.parse_args()
    start = time.time()
    try:
        {"detect": command_detect, "bind": command_bind, "match": command_match, "extend": command_extend, "learn": command_learn, "feed": command_feed, "lessons": command_lessons}[args.command](args)
    except (ValueError, OSError, KeyError) as e:
        log("ERROR: %s" % e)
        sys.exit(1)
    log("Done in %.0f s" % (time.time() - start))


if __name__ == "__main__":
    main()
