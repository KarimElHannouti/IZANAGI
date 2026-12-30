"""Pins that set themselves, for four-legged animals: python auto.py --project P --pins pins.json

SuperAnimal (animalpose.py) finds the head and the legs in every frame. Where it and the rig agree, nothing is touched.
Where the rig leaves the spot that it kept to all the way, the frames get a pin. A person looks at the result and keeps
it or not: they are written as "auto" next to the pins set by hand."""
import argparse, json, os, pickle, sys
import cv2
import pictures  # noqa: F401, E402  (folders with accents)
import numpy as np
from scipy.optimize import least_squares
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import animalpose, models
from track import Video

# What the network calls a part, and the joints of the rig that may carry it: the one that fits its path best is taken.
LEGS = {"front_%s_paw": ("%s_front_paw", "%s_front_paw_end"), "front_%s_knee": ("%s_front_wrist", "%s_front_elbow"),
        "back_%s_paw": ("%s_paw", "%s_paw_end"), "back_%s_knee": ("%s_hock", "%s_knee"),
        "front_%s_thai": ("%s_front_elbow", "%s_shoulder"), "back_%s_thai": ("%s_knee", "%s_hip")}
HEAD = ("nose", "left_eye", "right_eye", "left_earbase", "right_earbase")


def seen(project, weights, log=print):
    """(T, 39, 3) what the network sees in the footage: x, y, how sure."""
    video = Video(project)
    net, out = animalpose.load(weights), []
    for t in range(video.T):
        im = cv2.imread(os.path.join(project, "plate", "plate.%04d.jpg" % (t + 1)))
        im = im if im.shape[:2] == (video.H, video.W) else cv2.resize(im, (video.W, video.H), interpolation=cv2.INTER_AREA)
        ys, xs = np.nonzero(video.cut(t))
        if len(xs) < 50:
            out.append(np.zeros((len(animalpose.PARTS), 3)))
            continue
        out.append(animalpose.look(net, im, (xs.min(), ys.min(), np.ptp(xs) + 1, np.ptp(ys) + 1)))
        if t % 10 == 9:
            log("looking at the animal %d/%d" % (t + 1, video.T))
    return np.stack(out)


def clean(q, size, rig):
    """The path of one part without the frames where it jumps away and comes back. q: (T, 3). rig: where the rig has it.
    A leg that swings does jump: where the rig says about the same, the frame stays."""
    q, T, sure = q.copy(), len(q), q[:, 2] > .5
    same = np.linalg.norm(q[:, :2] - rig - np.median((q[:, :2] - rig)[sure], 0), axis=1) < .06 * size if sure.any() else sure
    for limit in (.16, .07, .05):  # the wild ones first: they spoil what is around them
        bad = []
        for t in range(T):
            near = np.array([k for k in range(max(0, t - 4), min(T, t + 5)) if k != t and q[k, 2] > .35])
            if len(near) < 4 or q[t, 2] == 0 or same[t]:
                continue
            u, p = near - t, q[near, :2]  # where its neighbours, moving on evenly, would have it
            go = np.median([(p[j] - p[i]) / (u[j] - u[i]) for i in range(len(u)) for j in range(i + 1, len(u))], 0)
            if np.linalg.norm(q[t, :2] - np.median(p - u[:, None] * go, 0)) > limit * size:
                bad.append(t)
        q[bad, 2] = 0
    return q


def pins(project, found, log=print):
    """found: what seen() gives. Returns the pins, as in pins.json."""
    rig = pickle.load(open(os.path.join(project, "solved.pkl"), "rb"))
    z = os.path.join(project, "match.npz")
    z = np.load(z + ".before" if os.path.isfile(z + ".before") else z)  # the motion from before any pin: that is where the solve starts
    names, pos, R, X, f = list(rig.names), np.asarray(rig.pos, float), z["R"], z["P"], float(z["f"])
    W, H = [int(v) for v in z["size"]]
    T = min(len(R), len(found))
    cR, ct = z["cam_R"], z["cam_t"]
    body = float(np.ptp(pos, axis=0).max())

    def px(x, t):  # x: (n, 3) for the frames t
        c = np.einsum("nab,nb->na", cR[t], x) + ct[t]
        return c[:, :2] / np.maximum(c[:, 2:], 1e-3) * f + [W / 2, H / 2]
    wide = px(X[:T].reshape(-1, 3), np.repeat(np.arange(T), len(names))).reshape(T, -1, 2)
    size = np.median(np.linalg.norm(np.ptp(wide, axis=1), axis=1))  # of the animal in the picture
    kp = {p: found[:T, k].copy() for k, p in enumerate(animalpose.PARTS)}
    trunk = next((names.index(n) for n in ("spine_02", "spine_01", "chest", "pelvis") if n in names), 0)
    lies = R[:T, trunk, 1, 1] < .5  # on its side or on its back: the network learned from animals that stand and walk
    if lies.any():
        log("it lies or rolls on %d frames: those stay as they are" % lies.sum())
        for q in kp.values():
            q[lies, 2] = 0
    spot = lambda j, at, t: px(np.einsum("tab,b->ta", R[t, j], at - pos[j]) + X[t, j], t)

    def fit(q, j):
        """Where on this joint the part sits, so that it explains most frames: (place, how far off in general)."""
        t = np.where(q[:, 2] > .5)[0]
        if len(t) < 12:
            return None
        near = lambda at: np.r_[(((spot(j, at, t) - q[t, :2]) / (.02 * size)) * q[t, 2:]).ravel() / len(t) ** .5, (at - pos[j]) / (.10 * body)]
        s = least_squares(near, pos[j], loss="soft_l1", max_nfev=60)
        off = np.linalg.norm(spot(j, s.x, t) - q[t, :2], axis=1)
        return s.x, float(np.median(off)) / size, j
    swapped = 0
    for part in ("front", "back"):  # left and right of a pair change places now and then
        pair = [[kp["%s_%s_%s" % (part, s, k)] for k in ("knee", "paw")] for s in ("left", "right")]
        legs = [[next((names.index(n % s) for n in LEGS["%s_%%s_%s" % (part, k)] if n % s in names), None) for k in ("knee", "paw")] for s in "LR"]
        if None in legs[0] + legs[1]:
            continue
        cost = lambda t, a, b: sum(min(np.linalg.norm(pair[a][k][t, :2] - wide[t, legs[b][k]]) / size, .3) * pair[a][k][t, 2] for k in (0, 1))
        for t in range(T):
            stay, swap = cost(t, 0, 0) + cost(t, 1, 1), cost(t, 0, 1) + cost(t, 1, 0)
            if swap < .6 * stay - .02:
                swapped += 1
                for k in (0, 1):
                    pair[0][k][t], pair[1][k][t] = pair[1][k][t].copy(), pair[0][k][t].copy()
    if swapped:
        log("left and right leg put back in order on %d frames" % swapped)
    todo = [(k % s, [n % l for n in v if n % l in names]) for k, v in LEGS.items() for s, l in (("left", "L"), ("right", "R"))] + [(k, ["head"]) for k in HEAD if "head" in names]
    spots, cut = {}, Video(project).cut
    ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(.012 * size) + 1,) * 2)
    body_ = np.stack([cv2.dilate(cut(t), ring) for t in range(T)]) > 0

    def on(x):  # whether these places, one for each frame, lie on the animal
        i = np.round(x).astype(int)
        return ((i >= 0) & (i < [W, H])).all(1) & body_[np.arange(T), np.clip(i[:, 1], 0, H - 1), np.clip(i[:, 0], 0, W - 1)]
    for part, joints in todo:
        q = clean(kp[part], size, wide[:, names.index(joints[0])]) if joints else kp[part]
        best = min(filter(None, (fit(q, names.index(n)) for n in joints)), key=lambda b: b[1], default=None)
        if best is None or best[1] > .05:  # it never stays at one place of the body: not to be trusted
            continue
        at, usual, j = best
        rig_at = spot(j, at, np.arange(T))
        off = np.linalg.norm(rig_at - q[:, :2], axis=1) / size
        # far from the rig, and the rig is on the animal too: then it may as well be the other leg. The rig is asked first.
        sure = (q[:, 2] > .5) & (off < .30) & on(q[:, :2]) & ((off < .06) | ~on(rig_at))
        spots[part] = at, j, q, sure, sure & (off > max(.024, 2.8 * usual)), off
    face = [p for p in HEAD if p in spots]
    if face:  # one eye that wanders says nothing about the head: most of the face has to say the same
        votes, said = np.sum([spots[p][4] for p in face], 0), np.sum([spots[p][3] for p in face], 0)
        for p in face:
            at, j, q, sure, wrong, off = spots[p]
            spots[p] = at, j, q, sure, sure & (votes >= 2) & (votes > .6 * said), off
    out, held, legs = [], 0, {}
    for part, (at, j, q, sure, wrong, off) in spots.items():
        kept = np.zeros(T, bool)
        for t in np.where(wrong)[0]:  # a real error lasts, or it is large; what wavers a little around the rig is the network itself
            near = wrong[max(0, t - 2):t + 3]
            if near.sum() >= 3 or near.sum() >= 2 and off[t] > .06:
                kept[max(0, t - 2):t + 3] = True
        spots[part] = at, j, q, sure, kept & sure, off
        if part not in HEAD:
            legs.setdefault(part.rsplit("_", 1)[0], []).append(part)
    stands = ~lies
    for leg, parts in list(legs.items()):  # a leg that it does not know most of the time (a reptile's, say) is left alone
        if np.mean([spots[p][3][stands].mean() for p in parts]) < .6:
            log("%s leg: not sure enough, it stays as it is" % leg.replace("_", " "))
            for p in legs.pop(leg):
                spots.pop(p)
    for leg, parts in legs.items():  # a leg that is off somewhere is led by the network all the way, not only there
        loose = max(np.percentile(spots[p][5][spots[p][3]], 90) if spots[p][3].sum() > 12 else 0. for p in parts)
        if sum(spots[p][4].sum() for p in parts) >= 3 or loose > .035:
            for p in parts:
                at, j, q, sure, wrong, off = spots[p]
                spots[p] = at, j, q, sure, sure, off
            log("%s leg: %d frames, up to %.1f%% off" % (leg.replace("_", " "), max(spots[p][4].sum() for p in parts), 100 * loose))
    for part, (at, j, q, sure, kept, off) in spots.items():
        if kept.sum() < 3:
            continue
        held += int(kept.sum())
        out.append(dict(name="auto_" + part, joint=names[j], at=[float(v) for v in at], goals={},
                        tracked={str(int(t)): [round(float(v), 2) for v in q[t, :2]] for t in np.where(kept)[0]}))
    log("%d pins set by themselves, on %d places" % (len(out), held) if out else "The network and the rig agree: nothing to correct.")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--pins", required=True)
    args = ap.parse_args()
    say = lambda s: print(s, flush=True)
    weights = models.path("animal")
    if not weights:
        say("ERROR: SuperAnimal is not downloaded yet")
        sys.exit(1)
    data = json.load(open(args.pins, encoding="utf-8")) if os.path.isfile(args.pins) else dict(pins=[])
    keep = os.path.join(args.project, "seen.npy")
    q = np.load(keep) if os.path.isfile(keep) else seen(args.project, weights, say)
    np.save(keep, q)
    data["auto"] = pins(args.project, q, say)
    try:  # legs that cross or go through each other: the video does not show it, from the front everybody sees it
        import doctor
        found = doctor.examine(args.project, False, False)[0]
        data["apart"] = [[p["from"], p["to"], ["L_front_paw", "R_front_paw"] if p["part"].startswith("front") else ["L_paw", "R_paw"]]
                         for p in found if p["kind"] in ("cross", "through") and p["part"].endswith("legs") and p["score"] > .8]
        if data["apart"]:
            say("legs cross on %d places: they go to their own sides" % len(data["apart"]))
    except (KeyError, ValueError, IndexError, OSError) as error:
        say("no look from the front: %s" % error)
    json.dump(data, open(args.pins, "w", encoding="utf-8"), indent=1)
