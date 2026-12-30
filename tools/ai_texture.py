"""A more realistic texture from an image model, painted over the one from the footage.

    python ai_texture.py sheet --project P [--subject "dog"] [--wish "..."]   the textured mesh from all sides on one picture
    python ai_texture.py ask   --project P --service google|openai --model M   sends them, with one frame of the footage
    python ai_texture.py paint --project P [--picture FILE] [--colors .5]      puts the answer back on the mesh

The key is read from the environment (IZANAGI_KEY) and is never written or printed. `ask` can be skipped: make the
picture anywhere from ai_sheet.png, ai_frame.jpg and ai_prompt.txt, then `paint --picture`."""
import argparse
import base64
import json
import os
import sys
import urllib.error
import urllib.request
import uuid

import cv2
import pictures  # noqa: F401, E402  (folders with accents)
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import splu

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from izanagi.bundle import Reader
from texture import cover, fan, graph, parts, sample

W, H = 3840, 2160


class View:
    """One cell of the sheet: where the mesh is seen from, and which stretch of the body (0 nose, 1 tail end)."""

    def __init__(self, name, around, up, cell, head, stretch=None):
        self.name, self.around, self.up, self.cell, self.head, self.stretch = name, around, up, cell, head, stretch


def layout(kind, size, flat=False):
    """The sheet for this body. A face is one drawing, never a mix, so each view has its say (head) in it:
    a person's or a cat's flat face comes from the front, one with a muzzle from its two profiles."""
    wide, high, deep = size
    if kind == "serpent":  # straight and cut in four, else it is a thread in the middle of the picture
        out, row = [], H // 8
        for j, (name, around, up, head) in enumerate((("left side", 90, 0, 1.), ("right side", -90, 0, 1.), ("from above", 90, 90, .4), ("from below", 90, -90, .3))):
            for i in range(4):
                n = 3 - i if name == "right side" else i  # there the head is on the right
                out.append(View("%s, %s" % (name, ("head and neck", "front half", "back half", "tail")[n]), around, up,
                                (W // 2 * (i % 2), row * (2 * j + i // 2), W // 2, row), head, (n / 4 - .015, (n + 1) / 4 + .015)))
        return out
    if deep > 3.6 * high:  # long and low: a lizard
        a, b = 480, 840
        return [View("left side", 90, 0, (0, 0, W // 2, a), 1.), View("right side", -90, 0, (W // 2, 0, W // 2, a), 1.),
                View("from above", 90, 90, (0, a, W // 2, b), .3), View("from below", 90, -90, (W // 2, a, W // 2, b), .05),
                View("front", 0, 4, (0, a + b, W // 3, b), .5), View("back", 180, 8, (W // 3, a + b, W // 3, b), .3),
                View("three quarters, from above", 35, 48, (2 * W // 3, a + b, W // 3, b), .004)]
    if kind == "dinosaur":  # the tail is half of it: the body gets large pictures, the tail its own strips
        w, h, r = W // 3, H // 2, H // 8
        body, tail = (0., .53), (.49, 1.)
        return [View("left side, head and body", 90, 0, (0, 0, w, h), 1., body), View("right side, head and body", -90, 0, (w, 0, w, h), 1., body), View("front", 0, 4, (2 * w, 0, w, h), .02),
                View("left side, tail", 90, 0, (0, h, w, r), 1., tail), View("right side, tail", -90, 0, (0, h + r, w, r), 1., tail),
                View("from above", 90, 90, (0, h + 2 * r, w, r), .1), View("from below", 90, -90, (0, h + 3 * r, w, r), .02),
                View("back", 180, 8, (w, h, w, h), .1), View("three quarters, from above", 35, 48, (2 * w, h, w, h), .004)]
    head = (.12, .12, 1., .6, .004, .004) if kind == "biped" or flat else (1., 1., .02, .3, .004, .004)
    six = (("left side", 90, 0), ("right side", -90, 0), ("front", 0, 4), ("back", 180, 8), ("three quarters, from above", 35, 48), ("from below", 90, -62))
    return [View(n, a, u, (1280 * (k % 3), 1080 * (k // 3), 1280, 1080), head[k]) for k, (n, a, u) in enumerate(six)]


GOOGLE = "https://generativelanguage.googleapis.com/v1/models/%s:generateContent"
OPENAI = "https://api.openai.com/v1/images/edits"

PROMPT = """Image 1 is a model sheet: {layout}. It is a low resolution texture on a 3D model. Image 2 is the real {subject}, a frame of the footage.
Turn image 1 into sharp, photorealistic pictures of the {subject} of image 2: real {surface}, clean natural eyes and face, the same colours and markings as in image 2. Repair what is smeared, patchy or blurred, and invent plausible detail where image 1 has none. All views show one and the same {subject}.
This picture will be projected back onto the 3D model, so nothing may move: keep the grid, and in every view exactly the same outline, pose, size and position, and every eye, ear, spot and fold where it is.
Flat, even light from everywhere, no cast shadows, no highlights. Keep the plain background of image 1 exactly as it is. No text, no lines, no borders."""


def through_limbs(x, data):
    """For points on legs and arms: the same spot on the other side of that limb's own bones. And which points those are."""
    at = np.array([j["position"] for j in data["joints"]])
    parent = [j["parent"] for j in data["joints"]]
    of = np.full(len(at), -1)
    for i, l in enumerate(data["limbs"]):
        of[l["joints"]] = i
    for j, p in enumerate(parent):
        if p >= 0 and of[j] < 0 and of[p] >= 0:
            of[j] = of[p]
    best, bone_x, limb = np.full(len(x), np.inf), np.zeros(len(x)), np.full(len(x), -1)
    for j, p in enumerate(parent):
        if p < 0:
            continue
        a, u = at[p], at[j] - at[p]
        t = np.clip(((x - a) @ u) / max(u @ u, 1e-9), 0, 1)
        d = np.linalg.norm(x - a - t[:, None] * u, axis=1)
        near = d < best
        best[near], bone_x[near] = d[near], (a[0] + t * u[0])[near]
        limb[near] = of[p] if of[p] == of[j] else -1
    out = x.copy()
    out[:, 0] = 2 * bone_x - x[:, 0]
    return out, limb >= 0


def flat_face(x, joints):
    """A cat, not a horse: from the skull to the nose is short next to the width of the head."""
    at = {j["name"]: np.array(j["position"]) for j in joints}
    if "head" not in at or "head_end" not in at:
        return False
    a, b = at["head"], at["head_end"]
    long = np.linalg.norm(b - a)
    near = (x[:, 2] > a[2] - .2 * long) & (x[:, 2] < b[2] + .1 * long) & (np.abs(x[:, 1] - (a[1] + b[1]) / 2) < .8 * long)
    return near.sum() > 30 and long < .85 * np.ptp(np.percentile(x[near, 0], (3, 97)))


class Mesh:
    def __init__(self, project):
        d = Reader(project, "texture_mesh")
        g = lambda k: np.array(d.array(k))
        self.F, self.G = fan(g("counts"), g("ids"), g("uv_ids"))
        self.uv, self.rest = np.stack([g("u"), g("v")], 1), g("rest").reshape(-1, 3).astype(float)
        self.kind = Reader(project, "standing")["type"]
        self.views = layout(self.kind, np.ptp(self.rest, 0), flat_face(self.rest, Reader(project, "standing")["joints"]))
        z = self.rest[:, 2]  # the nose is at the front
        self.along = (z.max() - z) / np.ptp(z)

    def faces(self, k):
        s = self.views[k].stretch
        if s is None:
            return np.arange(len(self.F))
        a = self.along[self.F].mean(1)
        return np.flatnonzero((a > s[0] - .02) & (a < s[1] + .02))

    def view(self, k):
        """The vertices in one cell of the sheet: x, y in pixels and depth, and how much each faces the view."""
        v = self.views[k]
        a, e, (w, h) = np.radians(v.around), np.radians(v.up), v.cell[2:]
        spin = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
        tilt = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
        x = self.rest @ (tilt @ spin).T
        shown = x[np.unique(self.F[self.faces(k)])]
        lo, hi = shown.min(0), shown.max(0)
        room = lambda q: .9 * min(w / np.ptp(q[:, 0]), h / np.ptp(q[:, 1]))
        s = room(shown)
        if v.stretch is not None and self.kind == "serpent":  # the four lengths of one side at one scale
            s = min(room(x[np.unique(self.F[self.faces(i)])]) for i, o in enumerate(self.views) if (o.around, o.up) == (v.around, v.up))
        p = np.stack([w / 2 + s * (x[:, 0] - (lo[0] + hi[0]) / 2), h / 2 - s * (x[:, 1] - (lo[1] + hi[1]) / 2), -s * x[:, 2]], 1)
        n = np.cross(x[self.F[:, 1]] - x[self.F[:, 0]], x[self.F[:, 2]] - x[self.F[:, 0]])
        N = np.stack([sum(np.bincount(self.F[:, j], n[:, c], len(x)) for j in range(3)) for c in range(3)], 1)
        return p, N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)

    def draw(self, k, tex, ground, ss=2):
        """One cell: the texture with a touch of shape."""
        p, N = self.view(k)
        size, mine = self.views[k].cell[2:], self.faces(k)
        w, h = size[0] * ss, size[1] * ss
        tri, x, y, b = cover(p[:, :2] * ss - .5, self.F[mine], w, h)
        tri = mine[tri]
        s = self.views[k].stretch
        if s is not None:  # a clean cut
            a = (b * self.along[self.F[tri]]).sum(1)
            q = (a > s[0]) & (a < s[1])
            tri, x, y, b = tri[q], x[q], y[q], b[q]
        z = (b * p[:, 2][self.F[tri]]).sum(1)
        o = np.lexsort((-z, y * w + x))
        at = (y * w + x)[o]
        o = o[np.r_[at[1:] != at[:-1], True]]
        uv = (self.uv[self.G[tri[o]]] * b[o][..., None]).sum(1)
        S = tex.shape[0]
        c = sample(tex, np.stack([uv[:, 0] * S - .5, (1 - uv[:, 1]) * S - .5], 1)).astype(np.float32)
        c *= (.86 + .14 * (N[self.F[tri[o]]][..., 2] * b[o]).sum(1).clip(0, 1))[:, None]
        im, m = np.full((h * w, 3), ground, np.uint8), np.zeros(h * w, np.uint8)
        im[y[o] * w + x[o]], m[y[o] * w + x[o]] = c.clip(0, 255), 255
        small = lambda a: cv2.resize(a, size, interpolation=cv2.INTER_AREA)
        return small(im.reshape(h, w, 3)), small(m.reshape(h, w))


def background(tex, mesh):
    """The grey that is furthest from the colours of the skin."""
    S = tex.shape[0]
    c = sample(tex, np.stack([mesh.uv[:, 0] * S, (1 - mesh.uv[:, 1]) * S], 1)).astype(float)
    return max((40, 128, 225), key=lambda g: np.percentile(np.abs(c - g).max(1), 8))


def described(mesh):
    """The layout in words, for the prompt."""
    names = [v.name for v in mesh.views]
    if mesh.kind == "serpent":
        return ("the same {subject}, laid out straight and cut into four lengths that fit together, in 8 rows of 2 pictures: rows 1 and 2 its left side, from head to tail; "
                "rows 3 and 4 its right side, from tail to head; rows 5 and 6 from above, from head to tail; rows 7 and 8 its belly from below, from head to tail")
    if mesh.kind == "dinosaur":
        return ("the same {subject} in 9 pictures: top row its left side and its right side, both cut off behind the hips, and its front; bottom left four strips, "
                "the tail from the left, the tail from the right, the whole animal from above and its belly from below; bottom middle its back; bottom right three quarters, from above")
    if len(names) == 6:
        return "the same {subject} seen from six sides in a 3 x 2 grid (%s)" % ", ".join(names)
    return "the same {subject} seen from seven sides: top row %s; middle row %s; bottom row %s" % (", ".join(names[:2]), ", ".join(names[2:4]), ", ".join(names[4:]))


def make_sheet(args):
    mesh, tex = Mesh(args.project), cv2.imread(os.path.join(args.project, "texture.png"))
    kind = Reader(args.project, "standing")["type"]
    ground = background(tex, mesh)
    sheet = np.full((H, W, 3), ground, np.uint8)
    for k, v in enumerate(mesh.views):
        x, y, w, h = v.cell
        sheet[y:y + h, x:x + w] = mesh.draw(k, tex, ground)[0]
    cv2.imwrite(os.path.join(args.project, "ai_sheet.png"), sheet)
    # The frame where the subject is large and sharp.
    cut, best = np.load(os.path.join(args.project, "cut.npz"))["bits"], (-1, None)
    camera, moved = Reader(args.project, "camera"), Reader(args.project, "texture_mesh")
    stand = np.array(moved.array("rest")).reshape(-1, 3)
    every = np.array(moved.array("points"), np.float32).reshape(moved["frames"], -1, 3)
    w, h = camera["width"], camera["height"]
    for t in range(0, len(cut), max(1, len(cut) // 30)):
        im = cv2.imread(os.path.join(args.project, "plate", "plate.%04d.jpg" % (t + 1)))
        m = np.unpackbits(cut[t])[:h * w].reshape(h, w)
        if m.sum() < 500:
            continue
        inside = cv2.erode(m, np.ones((7, 7), np.uint8)) > 0
        a, b = stand - stand.mean(0), every[t] - every[t].mean(0)
        u, _, v = np.linalg.svd(a.T @ b)
        upright = max(.02, (u @ np.diag([1, 1, np.sign(np.linalg.det(u @ v))]) @ v)[1, 1]) ** 3
        score = upright * np.abs(cv2.Laplacian(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.CV_32F))[inside].mean() * m.sum() ** .5
        if score > best[0]:
            ys, xs = np.nonzero(m)
            pad = int(.08 * max(np.ptp(xs), np.ptp(ys)))
            best = (score, im[max(0, ys.min() - pad):ys.max() + pad, max(0, xs.min() - pad):xs.max() + pad])
    cv2.imwrite(os.path.join(args.project, "ai_frame.jpg"), best[1], [cv2.IMWRITE_JPEG_QUALITY, 97])
    subject = args.subject or dict(biped="person", bird="bird", quadruped="animal", serpent="snake").get(kind, "creature")
    scaly = kind == "serpent" or any(w in subject.lower() for w in ("lizard", "snake", "reptile", "crocodile", "dragon", "raptor", "dinosaur", "turtle", "gecko", "iguana"))
    surface = "scales, their size and direction right for every part of the body" if scaly else dict(biped="skin, hair and cloth", bird="feathers").get(kind, "fur and skin")
    prompt = PROMPT.format(subject=subject, surface=surface, layout=described(mesh).format(subject=subject))
    if args.wish:
        prompt += "\nAlso: " + args.wish
    with open(os.path.join(args.project, "ai_prompt.txt"), "w", encoding="utf-8") as f:
        f.write(prompt)
    print("sheet of %d views, frame and prompt written: ai_sheet.png, ai_frame.jpg, ai_prompt.txt in %s" % (len(mesh.views), args.project))


# ------------------------------------------------------------------ the services

def google(model, key, prompt, pictures, url=None):
    parts = [dict(text=prompt)] + [dict(inline_data=dict(mime_type=m, data=base64.b64encode(b).decode())) for _, m, b in pictures]
    body = dict(contents=[dict(parts=parts)], generationConfig=dict(responseModalities=["TEXT", "IMAGE"],
                imageConfig=dict(aspectRatio="16:9", imageSize="4K")))
    return urllib.request.Request(url or GOOGLE % model, json.dumps(body).encode(), {"x-goog-api-key": key, "Content-Type": "application/json"})


def openai(model, key, prompt, pictures, url=None):
    edge = uuid.uuid4().hex
    out = b""
    for name, value in (("model", model), ("prompt", prompt), ("size", "%dx%d" % (W, H)), ("quality", "high"), ("output_format", "png")):
        out += ("--%s\r\nContent-Disposition: form-data; name=\"%s\"\r\n\r\n%s\r\n" % (edge, name, value)).encode()
    for name, mime, data in pictures:
        out += ("--%s\r\nContent-Disposition: form-data; name=\"image[]\"; filename=\"%s\"\r\nContent-Type: %s\r\n\r\n" % (edge, name, mime)).encode() + data + b"\r\n"
    out += ("--%s--\r\n" % edge).encode()
    return urllib.request.Request(url or OPENAI, out, {"Authorization": "Bearer " + key, "Content-Type": "multipart/form-data; boundary=" + edge})


def picture_of(answer):
    """The picture in the answer of either service."""
    for item in answer.get("data") or []:
        if item.get("b64_json"):
            return base64.b64decode(item["b64_json"])
    said = []
    for one in answer.get("candidates") or []:
        for part in (one.get("content") or {}).get("parts") or []:
            data = part.get("inlineData") or part.get("inline_data")
            if data and not part.get("thought"):
                return base64.b64decode(data["data"])
            said.append(part.get("text") or "")
        said.append(str(one.get("finishReason") or ""))
    raise SystemExit("No picture in the answer. " + " ".join(s for s in said if s)[:400])


def ask(args):
    key = os.environ.get("IZANAGI_KEY", "").strip()
    if not key:
        raise SystemExit("No API key.")
    at = lambda n: os.path.join(args.project, n)
    with open(at("ai_prompt.txt"), encoding="utf-8") as f:
        prompt = f.read()
    pictures = [("sheet.png", "image/png", open(at("ai_sheet.png"), "rb").read()), ("frame.jpg", "image/jpeg", open(at("ai_frame.jpg"), "rb").read())]
    request = dict(google=google, openai=openai)[args.service](args.model, key, prompt, pictures, args.url)
    print("sent to %s (%s); this takes one to four minutes" % (args.service, args.model), flush=True)
    try:
        with urllib.request.urlopen(request, timeout=600) as r:
            answer = json.loads(r.read())
    except urllib.error.HTTPError as error:
        text = error.read().decode("utf-8", "replace")
        try:
            text = json.loads(text)["error"]["message"]
        except Exception:
            pass
        if error.code == 429 and "free_tier" in text:  # Google gives no pictures to a key without billing
            raise SystemExit("This key is on Google's free plan, and that one has no picture models. Nothing was billed. Turn on billing for the key, or make "
                             "the picture without a key: give ai_sheet.png, ai_frame.jpg and the text of ai_prompt.txt to Gemini, ChatGPT or another picture AI, and load its answer.")
        raise SystemExit("The service answered %d: %s" % (error.code, text.replace(key, "...")[:500]))
    except urllib.error.URLError as error:
        raise SystemExit("No connection to the service: %s" % error.reason)
    with open(at("ai_answer.png"), "wb") as f:
        f.write(picture_of(answer))
    print("the picture is in ai_answer.png")


# ------------------------------------------------------------------ back onto the mesh

def register(ours, mask, theirs, ground, pale=False):
    """Moves their view onto ours: first as a whole, then locally by the contours. Returns (picture, its cut-out, overlap before and after)."""
    CELL = mask.shape[::-1]
    small = (CELL[0] // 4, CELL[1] // 4)
    edge = np.concatenate([theirs[:12].reshape(-1, 3), theirs[-12:].reshape(-1, 3)])
    their_ground = np.median(edge, 0)
    away = np.abs(theirs.astype(np.float32) - their_ground).max(2)
    away = cv2.GaussianBlur(away, (0, 0), 1.5)
    m = (away > (7 if pale else max(24, 3 * np.percentile(np.abs(edge - their_ground).max(1), 90)))).astype(np.uint8)  # pale: white on grey
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, stat, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    m = (lab == 1 + stat[1:, 4].argmax()).astype(np.uint8)
    hole = cv2.connectedComponentsWithStats(1 - m)  # dark spots inside belong to the body
    for i in range(1, hole[0]):
        if hole[2][i, 4] < (.05 if pale else .002) * m.size:
            m[hole[1] == i] = 1
    ours_m = mask > 127
    same = lambda q: (ours_m & (q > 0)).sum() / max(1, (ours_m | (q > 0)).sum())
    f = lambda a: cv2.GaussianBlur(cv2.resize(a.astype(np.float32), small, interpolation=cv2.INTER_AREA), (0, 0), 3)
    move = lambda a, A, how: cv2.warpAffine(a, A, CELL, flags=how | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    # As drawn, by its box, or by its outline: whichever lies best.
    box = lambda q: cv2.boundingRect(q.astype(np.uint8))
    (x0, y0, w0, h0), (x1, y1, w1, h1) = box(ours_m), box(m)
    tries = [np.eye(2, 3, dtype=np.float32), np.float32([[w1 / w0, 0, x1 - x0 * w1 / w0], [0, h1 / h0, y1 - y0 * h1 / h0]])]
    for start in list(tries):
        A = start.copy()
        A[:, 2] /= 4
        try:
            _, A = cv2.findTransformECC(f(mask / 255.), f(m), A, cv2.MOTION_AFFINE, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-7), None, 3)
            A[:, 2] *= 4
            tries.append(A)
        except cv2.error:
            pass
    A = max(tries, key=lambda A: same(move(m, A, cv2.INTER_NEAREST)))
    theirs, m = move(theirs, A, cv2.INTER_CUBIC), move(m, A, cv2.INTER_NEAREST)
    overlap = same(m)
    # Then the outline is pulled onto ours, softly, and what lies inside goes with it.
    level = lambda q: np.clip(cv2.distanceTransform(q.astype(np.uint8), cv2.DIST_L2, 5) - cv2.distanceTransform((~q).astype(np.uint8), cv2.DIST_L2, 5), -60, 60)
    La, Lb = level(ours_m), level(m > 0)
    yy, xx = np.mgrid[0:CELL[1], 0:CELL[0]].astype(np.float32)
    flow = np.zeros(La.shape + (2,), np.float32)
    for step in range(30):
        now = cv2.remap(Lb, xx + flow[..., 0], yy + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        gx, gy = cv2.Sobel(now, cv2.CV_32F, 1, 0, ksize=3) / 8, cv2.Sobel(now, cv2.CV_32F, 0, 1, ksize=3) / 8
        near = np.exp(-(La / 14) ** 2)
        d = near * (La - now) / (gx * gx + gy * gy + .1)
        push = cv2.GaussianBlur(np.dstack([d * gx, d * gy]), (0, 0), 14) / np.maximum(cv2.GaussianBlur(near, (0, 0), 14), .05)[..., None]
        flow = cv2.GaussianBlur(flow + .7 * push, (0, 0), 6)
    theirs = cv2.remap(theirs, xx + flow[..., 0], yy + flow[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    m = cv2.remap(m, xx + flow[..., 0], yy + flow[..., 1], cv2.INTER_NEAREST)
    return theirs, m, overlap, same(m)


def patterned(mesh, old, corner, b, ring):
    """Which share of the skin has stripes or spots in the footage: these must stay where they are."""
    n = len(mesh.rest)
    top = corner[np.arange(len(corner)), b.argmax(1)]
    k = np.bincount(top, minlength=n).astype(float)
    v = np.stack([np.bincount(top, old[:, c], n) for c in range(3)], 1)
    for _ in range(25):
        v, k = v + ring @ v / 6, k + ring @ k / 6
        v, k = v / k.max(), k / k.max()
    return float((np.abs(old - (v / np.maximum(k, 1e-9)[:, None])[top]).max(1) > 30).mean())


def pattern(ours, theirs, on):
    """The stripes of their picture pulled onto the stripes of the footage, softly, and only where both show the same ones."""
    h, w = on.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    k, soft = on.astype(np.float32), lambda a, s: cv2.GaussianBlur(a, (0, 0), s)

    def even(im):  # light and shade away, only the pattern is left
        a = soft(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32), 2)
        n = soft(k, 28) + 1e-3
        mean = soft(a * k, 28) / n
        return ((a - mean) / np.sqrt(np.maximum(soft((a - mean) ** 2 * k, 28) / n, 16)) * 42 * k + 128).clip(0, 255).astype(np.uint8)

    def same(a, b):
        a, b = a.astype(np.float32) - 128, b.astype(np.float32) - 128
        return soft(a * b * k, 14) / np.sqrt((soft(a * a * k, 14) + 60) * (soft(b * b * k, 14) + 60))
    pull = lambda im, f, how=cv2.INTER_LINEAR: cv2.remap(im, xx + f[..., 0], yy + f[..., 1], how, borderMode=cv2.BORDER_REPLICATE)
    look = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    look.setFinestScale(1)
    look.setPatchSize(12)
    a, flow = even(ours), np.zeros((h, w, 2), np.float32)
    first = best = float(same(a, even(theirs))[on].mean())
    for wide, far in ((40, 40), (28, 24), (20, 14), (16, 8), (14, 6)):
        now = even(pull(theirs, flow))
        d = look.calc(a, now, None)
        sure = ((same(a, pull(now, d)) - .35) / .4).clip(0, 1) * k * (np.linalg.norm(d, axis=2) < far)
        sure = cv2.erode(sure.astype(np.float32), np.ones((5, 5)))
        n = soft(sure, wide) + .02
        more = flow + np.dstack([soft(d[..., c] * sure, wide) / n for c in (0, 1)])
        score = float(same(a, even(pull(theirs, more)))[on].mean())
        if score > best:
            flow, best = more, score
    return pull(theirs, flow, cv2.INTER_CUBIC), first, best


def paint(args):
    at = lambda n: os.path.join(args.project, n)
    mesh, tex = Mesh(args.project), cv2.imread(at("texture.png"))
    S = max(4096, tex.shape[0])
    ground = background(tex, mesh)
    answer = cv2.imread(args.picture or at("ai_answer.png"))
    if answer is None:
        raise SystemExit("Cannot read the picture.")
    if abs(answer.shape[1] / answer.shape[0] - W / H) > .04:
        raise SystemExit("The picture must keep the 16:9 shape of ai_sheet.png; this one is %d x %d." % (answer.shape[1], answer.shape[0]))
    answer = cv2.resize(answer, (W, H), interpolation=cv2.INTER_AREA if answer.shape[1] > W else cv2.INTER_CUBIC)
    P = np.stack([mesh.uv[:, 0] * S, (1 - mesh.uv[:, 1]) * S], 1) - .5
    tri, x, y, b = cover(P, mesh.G, S, S, grow=.7)
    _, keep = np.unique(y * S + x, return_index=True)
    tri, x, y, b = tri[keep], x[keep], y[keep], b[keep]
    corner = mesh.F[tri]
    total, weight = np.zeros((len(tri), 3), np.float32), np.zeros(len(tri), np.float32)
    joints = Reader(args.project, "standing")["joints"]
    part = parts(args.project, mesh.rest)
    head = np.array([joints[i]["name"] == "head" for i in part], float)
    ring = graph(mesh.F, len(mesh.rest))
    for _ in range(6):
        head = .5 * head + .5 * (ring @ head) / np.asarray(ring.sum(1)).ravel()
    on_head = (head[corner] * b).sum(1)
    old = sample(tex, np.stack([(x + .5) * tex.shape[1] / S - .5, (y + .5) * tex.shape[0] / S - .5], 1)).astype(np.float32)
    busy = patterned(mesh, old, corner, b, ring)
    print("pattern on %.0f%% of the skin" % (100 * busy))
    used, grey = 0, np.zeros(len(tri), np.float32)
    for k, v in enumerate(mesh.views):
        CELL = v.cell[2:]
        their = answer[v.cell[1]:v.cell[1] + CELL[1], v.cell[0]:v.cell[0] + CELL[0]]
        ours, mask = mesh.draw(k, tex, ground, ss=1)
        found = register(ours, mask, their, ground)
        if found is None or found[2] < (.8 if len(mesh.views) == 7 else .86):
            print("%s: left out, the outline moved too much (%.0f%% the same)" % (v.name, 100 * (found[2] if found else 0)))
            continue
        their, m, overlap, moved = found
        if busy > .3:
            their, was, now = pattern(ours, their, (mask > 127) & (m > 0))
            print("%s: the pattern lies on the footage, %.2f before and %.2f after" % (v.name, was, now))
        print("%s: outline %.1f%% the same, %.1f%% after pulling it onto the mesh" % (v.name, 100 * overlap, 100 * moved))
        used += 1
        p, N = mesh.view(k)
        mine = mesh.faces(k)
        t2, x2, y2, b2 = cover(p[:, :2] - .5, mesh.F[mine], *CELL)
        t2 = mine[t2]
        z = np.full(CELL[0] * CELL[1], np.inf)
        np.minimum.at(z, y2 * CELL[0] + x2, (b2 * p[:, 2][mesh.F[t2]]).sum(1))
        q = (p[corner] * b[..., None]).sum(1)
        i = np.round(q[:, :2] - .5).astype(int).clip(0, [CELL[0] - 1, CELL[1] - 1])
        near = q[:, 2] < z[i[:, 1] * CELL[0] + i[:, 0]] + 10
        inside = cv2.distanceTransform(((m > 0) & (mask > 127)).astype(np.uint8), cv2.DIST_L2, 5)[i[:, 1], i[:, 0]]
        # beside a jump in depth the picture shows another part of the body
        zz = np.where(np.isfinite(z), z, 1e5).reshape(CELL[1], CELL[0]).astype(np.float32)
        jump = cv2.dilate(zz, np.ones((9, 9))) - cv2.erode(zz, np.ones((9, 9))) > 45
        clear = cv2.distanceTransform((~jump).astype(np.uint8), cv2.DIST_L2, 5)[i[:, 1], i[:, 0]]
        face = (N[corner][..., 2] * b).sum(1)
        w = near * np.clip((face - .22 + .14 * on_head) / .78, 0, 1) ** 3 * np.clip((inside - 4) / 9, 0, 1) * np.clip((clear + 1) / 10, 0, 1)
        # Along the outline their background shows between feathers or fingers.
        behind = np.median(np.concatenate([their[:12].reshape(-1, 3), their[-12:].reshape(-1, 3)]), 0)
        apart = np.abs(cv2.GaussianBlur(their, (0, 0), 2).astype(np.float32) - behind).max(2)
        # (a white mark on a face has the same grey, but does not touch the outline)
        _, lab = cv2.connectedComponents(((apart < 28) | (m == 0)).astype(np.uint8))
        shows = np.isin(lab, np.unique(lab[m == 0])) & (lab > 0)
        # between toes and claws it is mixed into the pixels beside it
        firm = cv2.erode((apart > 45).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
        apart = np.where(firm, apart, 0)
        apart = np.where(shows[i[:, 1], i[:, 0]] | (on_head < .5), apart[i[:, 1], i[:, 0]], 255)
        if busy > .3:  # the white of a stripe that runs to the outline is as pale as their background; between dark hair it is the background
            apart = np.where((inside > 45) | ((inside > 7) & (old.mean(1) > 105)), 255, apart)
        # further in, only where the footage is not pale as well: a gap drawn between tail and leg
        w = w * np.where((inside < 60) | (np.abs(old - behind).max(1) > 60), np.clip((apart - 14) / 14, 0, 1), 1)
        w = w * (1 - on_head * (1 - v.head))
        shape = .86 + .14 * face.clip(0, 1)
        total += sample(their.astype(np.float32), q[:, :2] - .5, cv2.INTER_CUBIC) / shape[:, None] * w[:, None]
        weight += w.astype(np.float32)
        grey += (w * (np.abs(sample(their.astype(np.float32), q[:, :2] - .5) - behind).max(1) < 48)).astype(np.float32)
    if not used:
        raise SystemExit("No view fits the mesh any more. Ask again.")
    new = total / np.maximum(weight, 1e-6)[:, None]
    share = np.clip(weight / .08, 0, 1)[:, None]
    # The colours of the footage stay as far as asked: compare both, blurred over the skin.
    n = len(mesh.rest)
    on = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros(n)
    top = corner[np.arange(len(corner)), b.argmax(1)]
    ok = share[:, 0] > .5
    for c in range(3):
        on[0][:, c] = np.bincount(top[ok], old[ok, c], n)
        on[1][:, c] = np.bincount(top[ok], new[ok, c], n)
    on[2][:] = np.bincount(top[ok], minlength=n)
    A = graph(mesh.F, n)
    a, c, d = on
    for _ in range(40):
        a, c, d = a + A @ a / 6, c + A @ c / 6, d + A @ d / 6
        k = d.max()
        a, c, d = a / k, c / k, d / k
    ratio = ((a + 1e-4 * d[:, None] + 1e-9) / (c + 1e-4 * d[:, None] + 1e-9)).clip(.5, 2)
    # One shift of colour for the whole body, and only softly another here or there: where the two disagree
    # more than that, the footage carried some of its background (beside hair, tails, feet).
    away = np.log(ratio)
    some = on[2] > 0
    whole = np.median(away[some], 0)
    here = away - whole
    ratio = np.exp(whole + here / (1 + (np.abs(here).max(1, keepdims=True) / .16) ** 2))
    keep_old = (ratio[corner] * b[..., None]).sum(1) ** (1 - args.colors)
    new *= keep_old
    # A mark that stands out from the skin around it, where the footage shows plain skin, is a slip of the drawing.
    at_v = np.zeros((n, 3))
    some = np.bincount(top[ok], minlength=n).astype(float)
    for q in range(3):
        at_v[:, q] = np.bincount(top[ok], new[ok, q], n)
    for _ in range(25):
        at_v, some = at_v + A @ at_v / 6, some + A @ some / 6
        at_v, some = at_v / some.max(), some / some.max()
    around = (at_v / np.maximum(some, 1e-9)[:, None])[corner[np.arange(len(corner)), b.argmax(1)]]
    odd = (np.abs(new - around).max(1) > 52) & (np.abs(old - around).max(1) < 62) & (on_head < .25)
    if busy > .3:  # stripes or spots all over: there the white between them is no slip
        odd[:] = False
    spot = np.zeros((S, S), np.uint8)
    spot[y[odd], x[odd]] = 255
    spot = cv2.morphologyEx(spot, cv2.MORPH_OPEN, np.ones((3, 3)))
    # One such mark is a slip, many beside each other are the pattern of the skin: scales, spots, stripes.
    n_, lab, _, mid = cv2.connectedComponentsWithStats(spot)
    many = np.zeros((S // 8, S // 8), np.float32)
    at_ = (mid[1:] / 8).astype(int).clip(0, S // 8 - 1)
    np.add.at(many, (at_[:, 1], at_[:, 0]), 1)
    many = cv2.boxFilter(many, -1, (33, 33), normalize=False)
    # (a gap with their background in it is always a slip)
    gap = np.zeros((S, S), np.float32)
    gap[y, x] = grey / np.maximum(weight, 1e-6)
    gap = np.bincount(lab.ravel(), gap.ravel(), n_) / np.maximum(np.bincount(lab.ravel(), minlength=n_), 1)
    alone = np.r_[False, (many[at_[:, 1], at_[:, 0]] < 4.5) | (gap[1:] > .3)]
    spot = cv2.dilate(np.where(alone[lab], spot, 0).astype(np.uint8), np.ones((25, 25)))
    share = share * (1 - cv2.GaussianBlur(spot, (0, 0), 5)[y, x].astype(np.float32)[:, None] / 255)
    ok = share[:, 0] > .5
    print("%.1f%% of the skin cleaned of stray marks" % (100 * (spot[y, x] > 0).mean()))
    if args.fill == "new":  # what no view shows takes the new colours around it, not the old texture
        at_v = np.zeros((n, 3))
        for q in range(3):
            at_v[:, q] = np.bincount(top[ok], new[ok, q], n)
        some = np.bincount(top[ok], minlength=n)
        has = some > 0
        at_v[has] /= some[has][:, None]
        hole, known = np.flatnonzero(~has), np.flatnonzero(has)
        if len(hole):
            K = (diags(np.asarray(A.sum(1)).ravel()) - A).tocsr()
            at_v[hole] = splu((K[hole][:, hole] + diags(np.full(len(hole), 1e-6))).tocsc()).solve(-K[hole][:, known] @ at_v[known])
        for _ in range(3):
            at_v[hole] = (.5 * at_v + .5 * (A @ at_v) / np.asarray(A.sum(1)))[hole]
        old = (at_v[corner] * b[..., None]).sum(1).astype(np.float32)
        # The inside of a leg hides behind the other one: it takes the drawing of the leg's own outside, straight through the bone.
        P_ = (mesh.rest[corner] * b[..., None]).sum(1)
        over, own = through_limbs(P_, Reader(args.project, "standing"))
        own &= mesh.kind != "biped"  # (arms held out, and shoes, have no such inside)
        lack, good = own & (share[:, 0] < .6), np.flatnonzero(share[:, 0] > .9)
        if lack.any() and len(good):
            from scipy.spatial import cKDTree
            size = np.ptp(mesh.rest, axis=0).max()
            good = good[own[good]]
            if len(good) > 400000:
                good = good[np.random.default_rng(0).choice(len(good), 400000, replace=False)]
            far, k = cKDTree(P_[good]).query(over[lack], k=1, distance_upper_bound=.02 * size)
            k = np.minimum(k, len(good) - 1)
            far = np.minimum(far, .02 * size)
            sure = np.clip(1.5 - far / (.012 * size), 0, 1)[:, None]
            old[lack] = old[lack] * (1 - sure) + new[good[k]] * sure
            print("%.1f%% of the skin drawn from the other side of the same limb" % (100 * (sure > .5).sum() / len(P_)))
    keep_old = 1.
    out = np.zeros((S * S, 3), np.uint8)
    here = y * S + x
    out[here] = (old * (1 - share) + new * keep_old * share).clip(0, 255).round()
    empty = np.ones(S * S, np.uint8)
    empty[here] = 0
    _, lab = cv2.distanceTransformWithLabels(empty.reshape(S, S), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    of = np.zeros(lab.max() + 1, np.int64)
    of[lab.ravel()[here]] = here
    cv2.imwrite(at("texture_ai.png"), out[of[lab.ravel()]].reshape(S, S, 3))
    print("texture_ai.png: %.0f%% of the skin from the new picture, the rest from the footage" % (100 * (share[:, 0] > .5).mean()))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    for name, run in (("sheet", make_sheet), ("ask", ask), ("paint", paint)):
        p = sub.add_parser(name)
        p.set_defaults(run=run)
        p.add_argument("--project", required=True)
        if name == "sheet":
            p.add_argument("--subject", default="")
            p.add_argument("--wish", default="")
        elif name == "ask":
            p.add_argument("--service", choices=("google", "openai"), required=True)
            p.add_argument("--model", required=True)
            p.add_argument("--url", help=argparse.SUPPRESS)
        else:
            p.add_argument("--picture")
            p.add_argument("--fill", choices=("new", "footage"), default="new", help="what the six views miss: the new colours around it, or the texture from the footage")
            p.add_argument("--colors", type=float, default=.5, help="0: the colours of the footage, 1: those of the new picture")
    args = ap.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
