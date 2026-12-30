"""Finds the frames that need a look: python check.py --project P

Compares the rig with the picture, frame by frame, and looks for what an animator's eye would stop at. Writes
problems.json, the worst first: {"from", "to", "frame", "what", "part", "tip", "score"}. Frames count from 0."""
import argparse, json, os, sys
import cv2, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from izanagi.bundle import Reader


def runs(flags, gap=3):
    """[(first, last)] of the frames that are set; short gaps are closed."""
    out = []
    for t in np.where(flags)[0]:
        if out and t - out[-1][1] <= gap:
            out[-1][1] = int(t)
        else:
            out.append([int(t), int(t)])
    return out


def plain(name):
    """R_hock -> right hock."""
    side = {"L_": "left ", "R_": "right "}.get(name[:2], "")
    return side + (name[2:] if side else name).replace("_end", "").replace("front_", "front ").replace("_", " ").strip()


def check(project):
    if not os.path.isfile(os.path.join(project, "cut.npz")):  # not locked to a video: only the views from the other sides
        import views
        return [dict(p, name=plain(p["part"])) for p in views.look(project)]
    st, cam, mesh = Reader(project, "standing"), Reader(project, "camera"), Reader(project, "mesh")
    r = st if "weight_joints" in st["arrays"] else Reader(project, "rig")
    names, n, size = [j["name"] for j in st["joints"]], len(st["joints"]), st["size"]
    P = np.array(st.array("points")).reshape(-1, 3)
    I, w = np.array(r.array("weight_joints")).reshape(len(P), -1), np.array(r.array("weights")).reshape(len(P), -1)
    M, faces = np.array(st.array("motion")).reshape(-1, n, 4, 4), np.array(mesh.array("faces")).reshape(-1, 3)
    C = np.array(cam.array("matrix")).reshape(-1, 4, 4)
    W, H, f = cam["width"], cam["height"], cam["focal"]
    bits = np.load(os.path.join(project, "cut.npz"))["bits"]
    T = min(len(M), len(C), len(bits))
    X = np.einsum("jb,tjbc->tjc", np.c_[np.array([j["position"] for j in st["joints"]]), np.ones(n)], M[:T])[..., :3]
    hp, view, s = np.c_[P, np.ones(len(P))], np.linalg.inv(C[:T]), .5
    see = lambda x, t: (lambda q: np.stack([W / 2 - f * q[:, 0] / q[:, 2], H / 2 + f * q[:, 1] / q[:, 2]], 1))(np.c_[x, np.ones(len(x))] @ view[t])
    owner = I[np.arange(len(P)), w.argmax(1)]
    w_, h_ = int(W * s), int(H * s)
    out, gone, late = [], np.zeros((T, n)), np.zeros((T, n))
    for t in range(T):  # the outline
        x = np.einsum("vk,vb,vkbc->vc", w, hp, M[t][I])[:, :3]
        q = see(x, t)
        rig = np.zeros((h_, w_), np.uint8)
        for tri in np.round(q[faces] * s * 16).astype(np.int32).clip(-10 ** 6, 10 ** 6):
            cv2.fillConvexPoly(rig, tri, 1, shift=4)
        cut = cv2.resize(np.unpackbits(bits[t])[:W * H].reshape(H, W), (w_, h_), interpolation=cv2.INTER_AREA)
        room = max(3, int(.012 * np.sqrt(max(cut.sum(), 1)) * 2))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * room + 1, 2 * room + 1))
        area = max(int(cut.sum()), 1)
        for extra, store in ((cut & ~cv2.dilate(rig, k) & 1, late), (rig & ~cv2.dilate(cut, k) & 1, gone)):
            ys, xs = np.nonzero(extra[::2, ::2])
            if len(xs):  # which part of the body is that?
                spot = np.stack([xs, ys], 1) * 2 / s
                pick = np.random.default_rng(0).choice(len(q), min(len(q), 2500), replace=False)
                d = ((spot[::max(1, len(spot) // 400), None] - q[pick][None]) ** 2).sum(-1).argmin(1)
                store[t] += np.bincount(owner[pick][d], minlength=n) * max(1, len(spot) // 400) * 4. / area
    group = {j: (names[j][:-4] if names[j].endswith("_end") else names[j]) for j in range(n)}
    for amount, tip in ((late, "The footage shows more here than the rig covers. Pin it where it belongs."),
                        (gone, "The rig sticks out of the animal here. Pin it where it belongs.")):
        by = {}
        for j in range(n):
            by[group[j]] = by.get(group[j], 0) + amount[:, j]
        for name, a in by.items():
            if name.startswith("tail"):
                continue
            for a0, a1 in runs(a > max(.012, 2.5 * np.median(a))):
                if a1 - a0 < 2:
                    continue
                k = a0 + int(a[a0:a1 + 1].argmax())
                out.append(dict([("from", a0), ("to", a1), ("frame", k), ("what", "off the picture"), ("part", name), ("tip", tip), ("score", float(a[k]) * 60)]))
    acc, ends = np.zeros((T, n)), {l["joints"][-1] for l in st["limbs"]} | {j for j, x in enumerate(names) if x.endswith(("paw", "ball", "ankle", "wrist", "hand"))}  # a joint that jumps
    acc[1:-1] = np.linalg.norm(X[2:] - 2 * X[1:-1] + X[:-2], axis=2) / size
    for j, name in enumerate(names):
        if name.startswith("tail") or name.endswith("_end"):
            continue
        usual = np.array([np.median(acc[max(0, t - 8):t + 9, j]) for t in range(T)])
        quick = 1.9 if j in ends else 1.  # a foot that lands stops at once
        for a0, a1 in runs(acc[:, j] > np.maximum(.016 * quick, 3.5 * usual), 2):
            k = a0 + int(acc[a0:a1 + 1, j].argmax())
            out.append(dict([("from", a0), ("to", a1), ("frame", k), ("what", "jumps"), ("part", name), ("score", float(acc[k, j]) * 40 / quick),
                             ("tip", "One or two pins just before and after it, then follow them through the video.")]))
    if "head" in names and st["type"] in ("quadruped", "dinosaur"):  # a head on its side
        j = names.index("head")
        left = np.array([1., 0, 0, 0]) @ np.swapaxes(M[:T, j], 0, 1).reshape(4, -1)
        left = left.reshape(T, 4)[:, :3]
        roll = np.degrees(np.arcsin(np.clip(left[:, 1] / np.linalg.norm(left, axis=1), -1, 1)))
        for a0, a1 in runs(np.abs(roll) > 24):
            if a1 - a0 < 3:
                continue
            k = a0 + int(np.abs(roll[a0:a1 + 1]).argmax())
            out.append(dict([("from", a0), ("to", a1), ("frame", k), ("what", "leans %d degrees" % round(abs(roll[k]))), ("part", "head"), ("score", abs(float(roll[k])) / 20),
                             ("tip", "Right if the animal does that. If not: pin the eye, the snout and the nostril, with 'The head stays level' on.")]))
    con = np.load(os.path.join(project, "match.npz"))
    con = con["contacts"] if "contacts" in con else []
    for l in st["limbs"]:  # a foot that rests on the ground, and nobody told it to stay there
        j = l["joints"][-1]
        if l["type"] == "arm" or j >= n:
            continue
        low = X[:, j, 1] < X[:, j, 1].min() + .035 * size
        v = np.r_[np.linalg.norm(np.diff(X[:, j], axis=0), axis=1), 0] / size
        held = np.zeros(T, bool)
        for a, b, k in con:
            if k == j:
                held[max(0, int(a) - 4):int(b) + 5] = True
        for a0, a1 in runs(low & (v < .006) & ~held, 1):
            slide = float(np.linalg.norm(np.ptp(X[a0:a1 + 1, j], axis=0)) / size)
            if a1 - a0 >= 6 and slide > .01:
                out.append(dict([("from", a0), ("to", a1), ("frame", (a0 + a1) // 2), ("what", "slides on the ground"), ("part", names[j]), ("score", .5 + 10 * slide),
                                 ("tip", "Mark these frames on the time slider and press 'This foot stands here'.")]))
    jumps = sorted((p for p in out if p["what"] == "jumps"), key=lambda p: p["frame"])
    for a in list(jumps):  # everything at once: that is one jump
        same = [p for p in jumps if abs(p["frame"] - a["frame"]) <= 1 and p in out]
        if len(same) >= 4 and a in out:
            out = [p for p in out if p not in same]
            out.append(dict(a, part="body", **{"from": min(p["from"] for p in same), "to": max(p["to"] for p in same)}, score=max(p["score"] for p in same),
                            tip="Is there a cut or a dropped frame in the footage? If not: 'The whole body may move', and a pin on the chest and one on the hips."))
    try:  # what the camera of the shot cannot see
        import views
        out += views.look(project)
    except (ImportError, KeyError, ValueError) as error:
        print("no look from three sides: %s" % error, flush=True)
    out.sort(key=lambda p: -p["score"])
    kept = []
    for p in out:  # one line for one place
        if not any(p["from"] <= q["to"] + 4 and q["from"] <= p["to"] + 4 and p["part"][:2] == q["part"][:2] and (p["what"] == q["what"] or p["part"] == q["part"]) for q in kept):
            kept.append(dict(p, name=plain(p["part"])))
    return [p for p in kept if p["score"] > .45][:10]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    args = ap.parse_args()
    found = check(args.project)
    json.dump(found, open(os.path.join(args.project, "problems.json"), "w", encoding="utf-8"), indent=1)
    for p in found:
        print("frames %d-%d  %s %s  (%.1f)" % (p["from"], p["to"], p["name"], p["what"], p["score"]), flush=True)
    print("%d places to look at" % len(found) if found else "Nothing stands out: play it once and trust your eye.", flush=True)
