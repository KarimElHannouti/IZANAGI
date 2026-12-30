"""The bones of the rig over the video, large: python bones.py --project P --frames 8,20,31

    bones.jpg in the project. Left legs are blue, right ones red. Crosses are the marks: those of SuperAnimal, or the ones that you wrote (--marks FILE).
    The ruler at the edges counts the pixels of the video: read the place of a joint there and write it as a mark.

    python bones.py --project P --joints        joints.jpg: the joints in the mesh from four sides, right after they were found

Here you see at once what the skin hides: a knee where the hock should be, left and right the wrong way round, a paw beside the real one."""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import cv2
import numpy as np

SIDE = {"L_": (255, 170, 60), "R_": (70, 70, 255)}


def draw(b, frames, out, marks=None, cols=2):
    marks, parent, tiles = marks or {}, list(b.parent), []
    W = 1880 // cols
    H = int(W * .66)
    show = [not any(w in n for w in ("ear", "_end")) for n in b.names]
    for t in frames:
        ys, xs = np.where(b.cut(t))
        q, _ = b.see(b.X[t], t)
        if not len(xs):
            xs, ys = q[:, 0], q[:, 1]
        p = .06 * max(np.ptp(xs), np.ptp(ys)) + 8
        l, r, u, d = xs.min() - p, xs.max() + p, ys.min() - p, ys.max() + p
        k = min(W / (r - l), H / (d - u))
        l, u = l - (W / k - (r - l)) / 2, u - (H / k - (d - u)) / 2
        im = cv2.warpAffine(b.plate(t), np.float32([[k, 0, -l * k], [0, k, -u * k]]), (W, H), flags=cv2.INTER_CUBIC)
        im = cv2.convertScaleAbs(im, alpha=1.1, beta=10)
        q = np.clip((q - [l, u]) * k, -9999, 9999).astype(int)
        for j, n in enumerate(b.names):
            if show[j]:
                c, a = SIDE.get(n[:2], (230, 230, 230)), parent[j]
                if a >= 0:
                    cv2.line(im, tuple(map(int, q[a])), tuple(map(int, q[j])), c, 2, cv2.LINE_AA)
                cv2.circle(im, tuple(map(int, q[j])), 4, c, -1, cv2.LINE_AA)
        for n, v in marks.get(str(t), {}).items():
            if n in ("stands", "hidden") or not isinstance(v, (list, tuple)) or len(v) < 2:
                continue
            at = int((v[0] - l) * k), int((v[1] - u) * k)
            c = (255, 220, 120) if n.startswith("left") else (140, 140, 255) if n.startswith("right") else (120, 255, 120)
            cv2.drawMarker(im, at, (0, 0, 0), cv2.MARKER_CROSS, 18, 4)
            cv2.drawMarker(im, at, c, cv2.MARKER_CROSS, 16, 2)
            if "paw" not in n and ("left" in n or "right" in n) and "eye" not in n and "ear" not in n:
                cv2.putText(im, n.split("_")[-1], (at[0] + 9, at[1] - 6), 0, .42, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(im, n.split("_")[-1], (at[0] + 9, at[1] - 6), 0, .42, c, 1, cv2.LINE_AA)
        step = 10 if k > 5 else 20 if k > 2.4 else 50
        for x in range(int(np.ceil(l / step)) * step, int(l + W / k), step):
            X = int((x - l) * k)
            for y0, y1 in ((0, 9), (H - 9, H)):
                cv2.line(im, (X, y0), (X, y1), (0, 255, 255), 1)
            if (x // step) % 2 == 0:
                cv2.putText(im, str(x), (X - 12, H - 12), 0, .42, (0, 255, 255), 1, cv2.LINE_AA)
        for y in range(int(np.ceil(u / step)) * step, int(u + H / k), step):
            Y = int((y - u) * k)
            for x0, x1 in ((0, 9), (W - 9, W)):
                cv2.line(im, (x0, Y), (x1, Y), (0, 255, 255), 1)
            if (y // step) % 2 == 0:
                cv2.putText(im, str(y), (11, Y + 4), 0, .42, (0, 255, 255), 1, cv2.LINE_AA)
        for c, w in (((0, 0, 0), 5), ((80, 220, 255), 2)):
            cv2.putText(im, "frame %d" % t, (50, 34), 0, .9, c, w, cv2.LINE_AA)
        tiles.append(im)
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    if tiles:
        cv2.imwrite(out, np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return out


def joints(project, out=None):
    """The joints in the mesh, before anything else is made with them: from its left, its right, the front and above. And which of them lie outside of the skin."""
    from scipy.spatial import cKDTree
    from izanagi.bundle import Reader
    from mesh import normals, lighter
    m, s = Reader(project, "mesh"), json.load(open(os.path.join(project, "skeleton.json"), encoding="utf-8"))
    V, F = np.array(m.array("points")).reshape(-1, 3).astype(float), np.array(m.array("faces")).reshape(-1, 3)
    at = {j["name"]: np.array(j["position"], float) for j in s["joints"]}
    size, N = np.ptp(V, 0).max(), normals(V, F)
    if ((V - V.mean(0)) * N).sum(1).mean() < 0:
        N = -N
    ends = [n for n in at if "head" in n]
    f = at.get("head", V.mean(0)) - at.get("pelvis", V.mean(0)) if ends else np.array([0, 0, 1.])
    f = f * [1, 0, 1]
    f = f / np.linalg.norm(f) if np.linalg.norm(f) > 1e-6 else np.array([0, 0, 1.])
    left, up = np.cross([0, 1., 0], f), np.array([0, 1., 0])
    X, G = lighter(V, F, 30000)
    n = normals(X, G)
    tiles, W, H = [], 760, 640
    for name, eye, top in (("from its left", left, up), ("from its right", -left, up), ("from the front", f, up), ("from above", up, f)):
        side = np.cross(top, eye)
        k, c = .9 * min(W / max(np.ptp(X @ side), 1e-6), H / max(np.ptp(X @ top), 1e-6)), (X.min(0) + X.max(0)) / 2
        pr = lambda q: np.stack([W / 2 + (q - c) @ side * k, H / 2 - (q - c) @ top * k], -1)
        im, U, shade = np.full((H, W, 3), 36, np.uint8), np.round(pr(X) * 8).astype(np.int32), np.abs(n[G].mean(1) @ eye)
        for i in np.argsort((X @ eye)[G].mean(1)):
            cv2.fillConvexPoly(im, U[G[i]], ([60 + 85 * float(shade[i])] * 3), cv2.LINE_8, 3)
        for j in s["joints"]:
            q, col = pr(at[j["name"]]), SIDE.get(j["name"][:2], (225, 225, 225))
            if j["parent"] in at:
                cv2.line(im, tuple(map(int, pr(at[j["parent"]]))), tuple(map(int, q)), col, 2, cv2.LINE_AA)
            cv2.circle(im, tuple(map(int, q)), 4, col, -1, cv2.LINE_AA)
        cv2.putText(im, name, (12, 28), 0, .75, (80, 220, 255), 2, cv2.LINE_AA)
        tiles.append(im)
    out = out or os.path.join(project, "joints.jpg")
    cv2.imwrite(out, np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    skin, bad = cKDTree(V), []
    for name, p in at.items():
        far, near = skin.query(p, k=12)
        if not name.endswith("_end") and far[0] > .015 * size and ((p - V[near]) * N[near]).sum(1).mean() > 0:
            bad.append((name, 100 * far[0] / size))
    return out, bad


def marks_of(project, path=None):
    path = path or os.path.join(os.path.dirname(os.path.abspath(project)), "poses", "marks.json")
    if not os.path.isfile(path):
        return {}
    data = json.load(open(path, encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--joints", action="store_true", help="joints.jpg: the joints in the mesh, from four sides, and which of them lie outside of it")
    ap.add_argument("--frames", default="", help="8,20,31 or 70-80 or 0-144:12, counted from 0")
    ap.add_argument("--marks", help="FOLDER/poses/marks.json without this")
    ap.add_argument("--columns", type=int, default=2, help="1 is the largest")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.joints:
        told, bad = joints(a.project, a.out)
        print(told.replace("\\", "/"))
        for n, far in bad:
            print("%s lies outside of the skin, by %.1f%% of the animal" % (n, far))
        return
    if not a.frames:
        ap.error("--frames 8,20,31, or --joints")
    import doctor
    b, frames = doctor.Patient(a.project), []
    for w in a.frames.split(","):
        w, step = (w.split(":") + ["1"])[:2]
        f, l = (w.split("-") + [w])[:2] if "-" in w else (w, w)
        frames += range(int(f), int(l) + 1, int(step))
    frames = [t for t in frames if 0 <= t < b.T][:24]
    if not frames:
        raise SystemExit("The shot has the frames 0 to %d" % (b.T - 1))
    if not b.shot:
        raise SystemExit("This project has no video under it yet: footage.py rig, or match_footage.py")
    print(draw(b, frames, a.out or os.path.join(a.project, "bones.jpg"), marks_of(a.project, a.marks), max(1, a.columns)).replace("\\", "/"))


if __name__ == "__main__":
    main()
