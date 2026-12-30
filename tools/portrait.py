"""The two pictures that tell whether a mesh from ActionMesh is good, next to the video it came from.

    is_the_mesh_good.jpg   the video and the mesh at the same moment, the side that the video hides, the face from three sides, the feet, the tail
    mesh_moves.jpg         moments of the whole clip: the video, the mesh from the same side, from the front and from above

The mesh came back whole on its first frame? It can still fall apart in a leap: that is what the second one is for.
"""
import json
import os

import cv2
import pictures  # noqa: F401, E402  (folders with accents)
import numpy as np

from izanagi.solver.__main__ import _load, _of_clip
from izanagi.solver.skeleton import detect

UP, DARK, GOLD = np.array([0., 1., 0.]), 36, (90, 220, 255)
unit = lambda v: v / max(np.linalg.norm(v), 1e-9)


def bones(verts, faces, frames, ids, kind):
    """Where the head, the feet and the tail are: the joints that the rig will find too."""
    try:
        found = detect(verts, faces, frames, kind, "auto", .07, ids, lambda *a: None)
    except Exception:  # a body that it does not know, or skin in pieces: the pictures come without names
        return None
    return dict(zip(found["names"], np.array(found["positions"], float))), dict(zip(found["names"], found["parents"]))


def places(V, joints, parents):
    """Which part of the body every point is on: the bone next to it says."""
    kind = lambda n: ("body" if "wing" in n else "face" if n.startswith("head") or "jaw" in n or "ear_" in n else "tail" if n.startswith("tail") else
                      "front feet" if n.endswith(("front_paw", "front_paw_end", "front_wrist")) else "hands" if n.endswith(("hand_end", "wrist")) else
                      "back feet" if n.endswith(("_paw", "_paw_end")) else "feet" if n.endswith(("_ball", "_toe_end", "_ankle")) else "body")
    far, out = np.full(len(V), np.inf), np.full(len(V), "body", object)
    for n, p in parents.items():
        if p is None or p not in joints:
            continue
        a, b = joints[p], joints[n]
        u = np.clip((V - a) @ (b - a) / max((b - a) @ (b - a), 1e-12), 0, 1)
        d = np.linalg.norm(V - a - u[:, None] * (b - a), axis=1)
        k = kind(n)
        if k == "face" and n == "head":  # this bone is the neck
            k = "body"
        if k.endswith("feet") and not n.endswith(("_end", "_ball")) or k == "hands" and not n.endswith("_end"):
            k += " "  # the lower leg: drawn with the foot, not counted as one
        if n.startswith("tail_01"):
            k = "body"
        near = d < far
        far[near], out[near] = d[near], k
    if "head_end" in joints and "head" in joints:  # that bone runs along the skull: the cheeks and the jaw are nearer to the neck
        a, L = joints["head"], np.linalg.norm(joints["head_end"] - joints["head"])
        ahead = (V - a) @ (joints["head_end"] - a) / L
        out[(ahead > -.5 * L) & (np.linalg.norm(V - a, axis=1) < 1.7 * L) & (out == "body")] = "face"
    return out


def clip(folder):
    """What ActionMesh saw, and where the animal is in it."""
    path, frames = os.path.join(folder, "for_actionmesh.mp4"), []
    if not os.path.isfile(path):
        return None
    video = cv2.VideoCapture(path)
    while True:
        ok, f = video.read()
        if not ok:
            break
        ground = np.median(np.r_[f[:4].reshape(-1, 3), f[-4:].reshape(-1, 3)], axis=0)
        frames.append((f, cv2.morphologyEx((np.abs(f.astype(int) - ground).max(2) > 26).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))))
    return frames if len(frames) > 1 else None


def _outline(p, n=72):
    """A shape in a square of n x n, as large as it fits."""
    low, high = p.min(0), p.max(0)
    q = ((p - (low + high) / 2) * (n - 6) / (high - low).max() + n / 2).astype(int)
    im = np.zeros((n, n), np.uint8)
    im[q[:, 1], q[:, 0]] = 1
    return cv2.morphologyEx(im, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool)


def same_side(poses, masks):
    """From where the camera looks at the mesh: the outlines say."""
    best = (-1., 0., 0.)
    for lift in (0., .18, .4):
        for yaw in np.arange(0, 360, 10.):
            way = unit(np.array([np.sin(np.radians(yaw)), lift, np.cos(np.radians(yaw))]))
            right = unit(np.cross(UP, way))
            up, both = np.cross(way, right), 0.
            for V, m in zip(poses, masks):
                a = _outline(np.stack([V @ right, -V @ up], 1))
                both += (a & m).sum() / (a | m).sum()
            best = max(best, (both / len(poses), yaw, lift))
    share, yaw, lift = best
    return unit(np.array([np.sin(np.radians(yaw)), lift, np.cos(np.radians(yaw))])), share


def _cut(frame, w, h):
    """The animal of the video, as large as it fits, like the mesh next to it."""
    f, m = frame
    y, x = np.nonzero(m)
    if len(x) < 50:
        y, x = np.nonzero(np.ones_like(m))
    s = min(w * .9 / (np.ptp(x) + 1), h * .9 / (np.ptp(y) + 1))
    A = np.float32([[s, 0, w / 2 - s * (x.min() + x.max()) / 2], [0, s, h / 2 - s * (y.min() + y.max()) / 2]])
    return cv2.warpAffine(f, A, (w, h), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _name(im, text, high=38):
    """A strip with its name above it."""
    strip = np.full((high, im.shape[1], 3), DARK, np.uint8)
    cv2.putText(strip, text, (12, high - 12), 0, high / 54, GOLD, 1 + high // 30, cv2.LINE_AA)
    return np.vstack([strip, im])


def sheets(path, picture, normals, crumpled, kind="auto"):
    """Both pictures, next to the mesh. Returns what can be said in words."""
    folder, said = os.path.dirname(os.path.abspath(path)), []
    last = _of_clip(path)
    anim, V, F, _, sample, ids, frames = _load(path, last=last)
    T = anim.num_frames
    film = clip(folder)
    turned = os.path.join(folder, "clip.json")
    turned = os.path.isfile(turned) and json.load(open(turned)).get("backwards")
    number = lambda t: T - 1 - int(t) if turned else int(t)  # the frames of the video, also when ActionMesh got it backwards
    found = bones(V, F, frames, ids, kind)
    pose = lambda t: sample([int(t)])[0].astype(float)
    part = (lambda keep, X, N, way, w, h: _part(keep, X, F, N, way, w, h, picture))
    # the directions: along the body to its face, and across
    if found:
        joints, parents = found
        where = places(V, joints, parents)
        root, head = joints["pelvis" if "pelvis" in joints else next(iter(joints))], next((joints[n] for n in ("head_end", "head", "neck") if n in joints), None)
    if found and head is not None and np.hypot(*(head - root)[[0, 2]]) > .15 * np.ptp(V[:, 1]):
        ahead = unit((head - root) * [1, 0, 1])
    elif found and "L_hip" in joints and "R_hip" in joints:  # upright: across the hips, and it faces square to them
        ahead = unit(np.cross((joints["L_hip"] - joints["R_hip"]) * [1, 0, 1], UP))
    else:
        flat = V[:, [0, 2]] - V[:, [0, 2]].mean(0)
        ahead = np.linalg.eigh(flat.T @ flat)[1][:, 1]
        ahead = np.array([ahead[0], 0., ahead[1]])
    side, up = np.cross(UP, ahead), .16 * UP
    eye, sure = side + up, 0.
    if film:
        k = np.unique(np.linspace(0, min(T, len(film)) - 1, 6).astype(int))
        square = [_outline(np.argwhere(film[t][1])[:, ::-1].astype(float)) for t in k if film[t][1].sum() > 50]
        if len(square) == len(k):
            eye, sure = same_side([pose(t) for t in k], square)
            if sure < .45:
                said.append("The mesh and the video hardly look alike from any side (%.0f%%): LOOK at mesh_moves.jpg" % (100 * sure))
        if eye @ side < 0:
            side = -side
    N, rows = normals(V, F), []
    # 1. the person
    first = [_name(_cut(film[0], 960, 480), "YOUR VIDEO")] if film else []
    first.append(_name(picture(V, F, N, eye, 960, 480), "THE MESH, same moment" if film else "the mesh"))
    rows.append(np.hstack(first if len(first) == 2 else first + [_name(picture(V, F, N, -side + up, 960, 480), "")]))
    far = max(range(0, T, max(1, T // 24)), key=lambda t: np.linalg.norm((lambda x: (x - x.mean(0)) - (V - V.mean(0)))(pose(t)), axis=1).mean())
    X = pose(far)
    rows.append(np.hstack([_name(picture(V, F, N, -side + up, 800, 420), "the side that the video hides" if film else "from the other side"),
                           _name(picture(V, F, N, ahead + up, 520, 420), "from the front"),
                           _name(picture(X, F, normals(X, F), eye, 600, 420), "frame %d" % number(far))]))
    if found:
        lines = []
        if (where == "face").sum() > 60:
            nose = joints["head_end"] - joints["head"] if "head_end" in joints else ahead
            nose = unit(nose * [1, 0, 1]) if np.hypot(nose[0], nose[2]) > .5 * abs(nose[1]) else ahead  # where it looks, which is not always where it goes
            cheek = np.cross(UP, nose) * np.sign(np.cross(UP, nose) @ side or 1)
            lines.append([part(where == "face", V, N, w, 640, 440) for w in (cheek + .1 * UP, nose + .1 * UP, -cheek + .1 * UP)])
            lines[-1] = [_name(im, n) for im, n in zip(lines[-1], ("face", "face, from the front", "face, from the other side"))]
        few = []
        for a in ("front feet", "back feet", "hands", "feet", "tail"):
            keep = np.isin(where, (a, a + " "))
            if keep.sum() > 60:
                few.append(_name(part(keep, V, N, (side if a == "tail" else ahead + .7 * side) + .25 * UP, 640, 440), a))
        if few:
            lines.append((few + [np.full_like(few[0], DARK)] * 3)[:3])
        rows += [np.hstack(l) for l in lines]
        c = crumpled(V, F)
        for a in ("face", "front feet", "back feet", "hands", "feet", "tail"):
            k = where == a
            if k.sum() > 60:
                bad = 100 * (c[k] > .16).mean()
                said.append("%s: %.0f%% of its skin is crumpled%s" % (a.capitalize(), bad, "  <- LOOK there first" if bad > (30 if a == "face" else 50 if a != "tail" else 70) else ""))
    if os.path.splitext(os.path.basename(path))[0] != "animated":  # a second mesh: the pictures of the one before stay, to hold them side by side
        for name in ("is_the_mesh_good", "mesh_moves"):
            old, kept = (os.path.join(folder, name + e) for e in (".jpg", "_before.jpg"))
            if os.path.isfile(old) and not os.path.isfile(kept):
                os.replace(old, kept)
                print("The picture of the mesh before is now %s" % os.path.basename(kept), flush=True)
    out = os.path.join(folder, "is_the_mesh_good.jpg")
    cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("To look at, and to show: %s" % out, flush=True)
    # 2. through the whole clip
    n = min(T, 16)
    tiles = []
    for t in np.unique(np.linspace(0, T - 1, n).round().astype(int))[::-1 if turned else 1]:
        X = pose(t)
        M = normals(X, F)
        row = [_cut(film[t], 300, 220)] if film and t < len(film) else []
        row += [picture(X, F, M, d, w, 220) for d, w in ((eye, 300), (ahead + up, 180), (UP + .001 * ahead, 180))]
        tiles.append(_name(np.hstack(row), str(number(t)), 28))
    if len(tiles) % 2:
        tiles.append(np.full_like(tiles[0], DARK))
    half = len(tiles) // 2
    out = os.path.join(folder, "mesh_moves.jpg")
    cv2.imwrite(out, np.hstack([np.vstack(tiles[:half]), np.vstack(tiles[half:])]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("The whole clip, video | same side | front | above: %s. The numbers are the frames of your video, as in check_large_00.jpg" % out, flush=True)
    if last and last == T:
        said.append("%d frames, like your clip" % T)
    return said


def _part(keep, V, F, N, way, w, h, picture):
    f = F[keep[F].all(1)]
    used, G = np.unique(f, return_inverse=True)
    return picture(V[used], G.reshape(-1, 3), N[used], unit(way), w, h) if len(used) > 30 else np.full((h, w, 3), DARK, np.uint8)
