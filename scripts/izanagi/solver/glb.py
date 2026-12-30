"""Animated GLB reader (numpy only): glTF skins and morph targets, any joint hierarchy."""
import json
import os
import struct

import numpy as np

_DT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_W = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT3": 9, "MAT4": 16}


class AnimatedMesh:
    """rest (V,3), faces (F,3), uv (V,2)|None, fps, num_frames, frames(ids, verts) -> (T,V,3)."""

    def __init__(self, rest, faces, uv, fps, num_frames, evaluate, image=None):
        self.rest, self.faces, self.uv, self.fps = rest, faces, uv, fps
        self.num_frames, self._evaluate, self.image = num_frames, evaluate, image

    def frames(self, frame_ids, vertex_ids=None):
        vertex_ids = np.arange(len(self.rest)) if vertex_ids is None else vertex_ids
        return np.stack([self._evaluate(int(t), vertex_ids) for t in frame_ids]).astype(np.float32)


def quat_to_mat(q):
    q = np.asarray(q, float)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    x, y, z, w = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def _unpack(path):
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] != b"glTF":
        raise ValueError("%s is not a binary glTF (.glb) file" % path)
    offset, gltf, binary = 12, None, b""
    while offset + 8 <= len(data):
        length, kind = struct.unpack_from("<II", data, offset)
        chunk = data[offset + 8: offset + 8 + length]
        if kind == 0x4E4F534A:
            gltf = json.loads(chunk.decode("utf-8"))
        elif kind == 0x004E4942:
            binary = chunk
        offset += 8 + length
    return gltf, binary


def load_animated_glb(path, clip=None, still=0):
    """still: accept a model without animation, as so many equal frames."""
    if path.lower().endswith(".npz"):  # what tools/proportions.py writes
        with np.load(path) as z:
            z = {k: z[k] for k in z.files}
        return AnimatedMesh(z["rest"], z["faces"], z.get("uv"), float(z["fps"]), len(z["frames"]), lambda t, ids: z["frames"][t][ids],
                            (str(z["kind"]), z["image"].tobytes()) if "image" in z else None)
    gltf, binary = _unpack(path)
    if gltf.get("extensionsRequired"):
        raise ValueError("GLB needs unsupported extensions: %s" % gltf["extensionsRequired"])

    def read(index):
        acc = gltf["accessors"][index]
        if "sparse" in acc:
            raise ValueError("sparse accessors are not supported")
        view = gltf["bufferViews"][acc["bufferView"]]
        dt, w = np.dtype(_DT[acc["componentType"]]), _W[acc["type"]]
        start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        stride = view.get("byteStride") or dt.itemsize * w
        out = np.ndarray((acc["count"], w), dt, binary, start, (stride, dt.itemsize)).copy()
        if acc.get("normalized"):
            out = out.astype(np.float32) / np.iinfo(dt).max
        return out

    animations = gltf.get("animations") or []
    if not animations and not still:
        raise ValueError("This GLB holds no animation. IZANAGI needs ActionMesh's animated.glb.")
    nodes = gltf["nodes"]
    mesh_nodes = [i for i, n in enumerate(nodes) if "mesh" in n]
    if len(mesh_nodes) != 1 or len(gltf["meshes"][nodes[mesh_nodes[0]]["mesh"]]["primitives"]) != 1:
        raise ValueError("Expected one mesh with one material (what ActionMesh writes).")
    mesh_node = mesh_nodes[0]
    mesh = gltf["meshes"][nodes[mesh_node]["mesh"]]
    prim = mesh["primitives"][0]
    if prim.get("mode", 4) != 4:
        raise ValueError("Only triangle meshes are supported.")
    attr = prim["attributes"]
    base = read(attr["POSITION"]).astype(np.float64)
    faces = read(prim["indices"]).reshape(-1, 3).astype(np.int64) if "indices" in prim else np.arange(len(base)).reshape(-1, 3)
    uv = read(attr["TEXCOORD_0"]).astype(np.float32) if "TEXCOORD_0" in attr else None
    image = _base_color(gltf, binary, prim, os.path.dirname(os.path.abspath(path)))

    if not animations:
        place = np.eye(4)
        parents = {c: p for p, n in enumerate(nodes) for c in n.get("children", [])}
        n = mesh_node
        while n is not None:
            node, own = nodes[n], np.eye(4)
            if "matrix" in node:
                own = np.asarray(node["matrix"], float).reshape(4, 4).T
            else:
                own[:3, :3] = quat_to_mat(np.array([node.get("rotation", [0, 0, 0, 1])], float))[0] * np.asarray(node.get("scale", [1, 1, 1]), float)
                own[:3, 3] = node.get("translation", [0, 0, 0])
            place, n = own @ place, parents.get(n)
        base = base @ place[:3, :3].T + place[:3, 3]
        return AnimatedMesh(base.copy(), faces, uv, 24., still, lambda frame, ids: base[ids].copy(), image)

    names = [a.get("name", "") for a in animations]
    if clip in (None, ""):
        anim = animations[0]
    elif clip in names:
        anim = animations[names.index(clip)]
    elif str(clip).isdigit() and int(clip) < len(names):
        anim = animations[int(clip)]
    else:
        raise ValueError("No animation '%s' in this file. It has: %s" % (clip, ", ".join(names)))
    tracks, times = {}, np.zeros(1)
    for ch in anim["channels"]:
        s = anim["samplers"][ch["sampler"]]
        t, v = read(s["input"])[:, 0].astype(float), read(s["output"]).astype(float)
        if s.get("interpolation") == "CUBICSPLINE":
            v = v.reshape(len(t), 3, -1)[:, 1]
        tracks[(ch["target"].get("node"), ch["target"]["path"])] = (t, v)
        if len(t) > len(times):
            times = t
    num = len(times)
    fps = float((num - 1) / (times[-1] - times[0])) if num > 1 else 24.0
    fps = float(round(fps)) if abs(fps - round(fps)) < .01 else fps  # 24.0000009 would fall between Maya's frames

    def sample(node, path, default):
        if (node, path) not in tracks:
            return np.tile(np.asarray(default, float), (num, 1))
        t, v = tracks[(node, path)]
        if len(t) == num and np.allclose(t, times):
            return v
        return np.stack([np.interp(times, t, v[:, c]) for c in range(v.shape[1])], 1)

    if "targets" in prim:
        deltas = [read(t["POSITION"]).astype(np.float32) for t in prim["targets"]]
        t, v = tracks[(mesh_node, "weights")]
        weights = v.reshape(len(t), len(deltas))

        def evaluate(frame, ids):
            out = base[ids].copy()
            for k in np.nonzero(np.abs(weights[frame]) > 1e-6)[0]:
                out += weights[frame, k] * deltas[k][ids]
            return out
        return AnimatedMesh(evaluate(0, np.arange(len(base))), faces, uv, fps, num, evaluate, image)

    if "skins" not in gltf or "JOINTS_0" not in attr:
        raise ValueError("The animation is neither a skin nor morph targets.")
    skin = gltf["skins"][nodes[mesh_node].get("skin", 0)]
    groups = sorted(k for k in attr if k.startswith("JOINTS_"))
    joints = np.concatenate([read(attr[g]) for g in groups], 1).astype(np.int64)
    weights = np.concatenate([read(attr[g.replace("JOINTS", "WEIGHTS")]) for g in groups], 1).astype(np.float64)
    weights /= np.maximum(weights.sum(1, keepdims=True), 1e-12)
    if "inverseBindMatrices" in skin:
        ibm = read(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1).astype(float)
    else:
        ibm = np.tile(np.eye(4), (len(skin["joints"]), 1, 1))
    parents = {c: p for p, n in enumerate(nodes) for c in n.get("children", [])}
    needed, order = set(), []

    def visit(n):
        if n in needed:
            return
        if n in parents:
            visit(parents[n])
        needed.add(n)
        order.append(n)
    for j in skin["joints"]:
        visit(j)
    world = {}
    for n in order:
        node, local = nodes[n], np.tile(np.eye(4), (num, 1, 1))
        if "matrix" in node and not any((n, p) in tracks for p in ("translation", "rotation", "scale")):
            local[:] = np.asarray(node["matrix"], float).reshape(4, 4).T
        else:
            local[:, :3, :3] = quat_to_mat(sample(n, "rotation", node.get("rotation", [0, 0, 0, 1])))
            local[:, :3, :3] *= sample(n, "scale", node.get("scale", [1, 1, 1]))[:, None, :]
            local[:, :3, 3] = sample(n, "translation", node.get("translation", [0, 0, 0]))
        world[n] = world[parents[n]] @ local if n in parents else local
    mats = np.stack([world[j] for j in skin["joints"]], 1) @ ibm

    def evaluate(frame, ids):
        blended = np.einsum("vk,vkab->vab", weights[ids], mats[frame][joints[ids]])
        return np.einsum("vab,vb->va", blended[:, :3, :3], base[ids]) + blended[:, :3, 3]
    # Frame 0 is the bind pose of the rig: identical to the mesh for ActionMesh files.
    return AnimatedMesh(evaluate(0, np.arange(len(base))), faces, uv, fps, num, evaluate, image)


def _base_color(gltf, binary, prim, folder):
    """(extension, bytes) of the base colour texture, or None."""
    try:
        tex = gltf["materials"][prim["material"]]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
        tex = gltf["textures"][tex]
        image = gltf["images"][tex["source"]]
    except (KeyError, IndexError):
        return None
    if "bufferView" not in image:
        return None
    view = gltf["bufferViews"][image["bufferView"]]
    start = view.get("byteOffset", 0)
    ext = {"image/png": "png", "image/jpeg": "jpg"}.get(image.get("mimeType"), "png")
    return ext, bytes(binary[start: start + view["byteLength"]])
