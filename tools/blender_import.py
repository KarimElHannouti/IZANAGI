"""IZANAGI importer for Blender (3.6, 4.x, and 5.x).

Imports a solved IZANAGI project folder: mesh, UVs, texture, skeleton,
skin weights, animation, optional IK controls, shot camera, background plate,
and optional roto shape keys.

Install as a Blender add-on:
    Edit > Preferences > Add-ons > Install from Disk... -> tools/blender_import.py
    Then use File > Import > IZANAGI Project.

Run from the command line:
    blender --background --python tools/blender_import.py -- --project FOLDER --out rig.blend
"""

bl_info = {
    "name": "IZANAGI Importer",
    "author": "IZANAGI contributors",
    "version": (0, 20, 1),
    "blender": (3, 6, 0),
    "location": "File > Import > IZANAGI Project",
    "description": "Import a solved IZANAGI character rig, animation, camera, and plate",
    "category": "Import-Export",
}

import argparse
import array
import json
import math
import os
import sys

import bpy
from bpy.props import BoolProperty, FloatProperty, IntProperty, StringProperty
from bpy_extras.io_utils import ImportHelper
from mathutils import Euler, Matrix, Vector

# Maya right-handed Y-up (cm) -> Blender right-handed Z-up (m): Rx(+90 deg).
_C = Matrix((
    (1.0, 0.0, 0.0),
    (0.0, 0.0, -1.0),
    (0.0, 1.0, 0.0),
))
_C_T = _C.transposed()

_MAIN_CHILD_ORDER = ("spine_01", "spine_02", "chest", "neck", "neck_01", "head")
_SIDE_PALETTE = {"L": "THEME04", "R": "THEME01", "M": "THEME09"}


# ------------------------------------------------------------------ bundle reader

class _Reader:
    """Self-contained reader for IZANAGI JSON + little-endian binary bundles."""

    def __init__(self, folder, name):
        self.folder = folder
        with open(os.path.join(folder, name + ".json"), encoding="utf-8") as f:
            self.data = json.load(f)
        self.path = os.path.join(folder, name + ".bin")

    def __getitem__(self, key):
        return self.data[key]

    def __contains__(self, key):
        return key in self.data

    def get(self, key, default=None):
        return self.data.get(key, default)

    def array(self, key):
        info = self.data["arrays"][key]
        out = array.array(info["code"])
        with open(self.path, "rb") as f:
            f.seek(info["offset"])
            out.frombytes(f.read(info["count"] * out.itemsize))
        if sys.byteorder == "big":
            out.byteswap()
        return out


# ------------------------------------------------------------------ math helpers

def _maya_point(p, scale):
    return Vector((p[0] * scale, -p[2] * scale, p[1] * scale))


def _maya_dir(v):
    return Vector((v[0], -v[2], v[1]))


def _maya_rot(R):
    return _C @ R @ _C_T


def _euler_xyz_mat(deg):
    """Matches rig.py euler_matrix: R = Rz @ Ry @ Rx."""
    return Euler((math.radians(deg[0]), math.radians(deg[1]), math.radians(deg[2])), "XYZ").to_matrix()


def _even(step):
    """Snap frame ratio close to 1, 2, or 0.5 (matches scripts/izanagi/build.py)."""
    for whole in (1.0, 2.0, 0.5):
        if abs(step / whole - 1.0) < 0.02:
            return whole
    return step


def _side(name):
    return name[0] if len(name) >= 2 and name[:2] in ("L_", "R_") else "M"


def _main_child(children, names, j):
    kids = children[j]
    if not kids:
        return None
    for preferred in _MAIN_CHILD_ORDER:
        for c in kids:
            if names[c] == preferred:
                return c
    return None


# ------------------------------------------------------------------ Blender version compat

def _action_fcurves(id_block, action_name):
    """Return fcurves collection for Blender 3.6/4.x and Blender 5.0+ Slotted Actions."""
    ad = id_block.animation_data_create()
    act = bpy.data.actions.new(action_name)
    ad.action = act
    if hasattr(act, "fcurves"):
        return act.fcurves
    slot = act.slots.new(id_type=id_block.id_type, name=id_block.name)
    ad.action_slot = slot
    layer = act.layers.new("Layer")
    strip = layer.strips.new(type="KEYFRAME")
    bag = strip.channelbag(slot, ensure=True)
    return bag.fcurves


def _write_fcurve(fcurves, data_path, index, times, values, interpolation="BEZIER"):
    fc = fcurves.new(data_path=data_path, index=index)
    n = len(times)
    fc.keyframe_points.add(n)
    flat = [0.0] * (2 * n)
    flat[0::2] = times
    flat[1::2] = values
    fc.keyframe_points.foreach_set("co", flat)
    if interpolation != "BEZIER":
        for kp in fc.keyframe_points:
            kp.interpolation = interpolation
    fc.update()
    return fc


def _set_material_nodes(mat):
    if bpy.app.version < (5, 0, 0) and hasattr(mat, "use_nodes"):
        mat.use_nodes = True


def _get_or_create_bone_collection(arm, name):
    if not hasattr(arm, "collections"):
        return None
    col = arm.collections.get(name)
    if col is None:
        col = arm.collections.new(name)
    return col


def _assign_bone_color(bone, side):
    if hasattr(bone, "color"):
        bone.color.palette = _SIDE_PALETTE.get(side, "THEME09")


# ------------------------------------------------------------------ built handle

class Built:
    """Handles on an imported IZANAGI rig."""

    def __init__(self, arm, mesh, camera, project, scale, start_frame, step, pose_mode, ik_bones=None):
        self.arm = arm
        self.mesh = mesh
        self.camera = camera
        self.project = project
        self.scale = scale
        self.start_frame = start_frame
        self.step = step
        self.pose_mode = pose_mode
        self.ik_bones = ik_bones or {}


# ------------------------------------------------------------------ mesh & material

def _create_material(project, name, texture_rel):
    mat = bpy.data.materials.new(name=name + "_mat")
    _set_material_nodes(mat)
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf is None:
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.6

    tex_path = os.path.join(project, texture_rel) if texture_rel else None
    if tex_path and os.path.isfile(tex_path):
        tex_node = nt.nodes.new("ShaderNodeTexImage")
        img = bpy.data.images.load(tex_path, check_existing=True)
        tex_node.image = img
        nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = (0.55, 0.62, 0.66, 1.0)
    return mat


def _create_mesh(project, name, scale, use_standing_points, stand_reader):
    mesh_info = _Reader(project, "mesh")
    if use_standing_points and stand_reader is not None and "points" in stand_reader["arrays"]:
        xyz = stand_reader.array("points")
    else:
        xyz = mesh_info.array("points")

    faces_raw = mesh_info.array("faces")
    num_verts = len(xyz) // 3
    num_faces = len(faces_raw) // 3

    verts = [_maya_point(xyz[3 * i:3 * i + 3], scale) for i in range(num_verts)]
    faces = [(faces_raw[3 * i], faces_raw[3 * i + 1], faces_raw[3 * i + 2]) for i in range(num_faces)]

    me = bpy.data.meshes.new(name + "_mesh")
    me.from_pydata(verts, [], faces)

    if mesh_info.get("uvs") and "uv" in mesh_info["arrays"] and "uv_faces" in mesh_info["arrays"]:
        uv_raw = mesh_info.array("uv")
        uv_faces = mesh_info.array("uv_faces")
        uv_layer = me.uv_layers.new(name="UVMap")
        loop_uvs = [0.0] * (len(uv_faces) * 2)
        for i, uv_idx in enumerate(uv_faces):
            u = uv_raw[2 * uv_idx]
            v = 1.0 - uv_raw[2 * uv_idx + 1]
            loop_uvs[2 * i] = u
            loop_uvs[2 * i + 1] = v
        if len(loop_uvs) == len(me.loops) * 2:
            uv_layer.data.foreach_set("uv", loop_uvs)

    if len(me.polygons) > 0:
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.update()

    obj = bpy.data.objects.new(name + "_geo", me)
    bpy.context.collection.objects.link(obj)

    mat = _create_material(project, name, mesh_info.get("texture"))
    me.materials.append(mat)
    return obj, mesh_info


# ------------------------------------------------------------------ motion loading

def _load_rig_motion(rig_reader):
    """Reconstruct per-frame world (R_j(t), P_j(t)) from rig.json curves."""
    joints = rig_reader["joints"]
    num_joints = len(joints)
    num_frames = rig_reader["frames"]

    parents = [j["parent"] for j in joints]
    names = [j["name"] for j in joints]
    pos = [Vector(j["position"]) for j in joints]
    axes = [Matrix(j["axes"]).transposed() for j in joints]  # O_j columns

    arrays = rig_reader["arrays"]
    cog_t = rig_reader.array("curve:cog:t") if "curve:cog:t" in arrays else None
    cog_r = rig_reader.array("curve:cog:r") if "curve:cog:r" in arrays else None
    fk_r = {}
    for name in names:
        key = "curve:fk:%s:r" % name
        if key in arrays:
            fk_r[name] = rig_reader.array(key)

    rest_rel = [Matrix.Identity(3) for _ in range(num_joints)]
    for j, p in enumerate(parents):
        if p >= 0:
            rest_rel[j] = axes[p].transposed() @ axes[j]

    R_frames = []
    P_frames = []
    for t in range(num_frames):
        R = [Matrix.Identity(3) for _ in range(num_joints)]
        A = [Matrix.Identity(3) for _ in range(num_joints)]
        P = [Vector((0.0, 0.0, 0.0)) for _ in range(num_joints)]
        base = 3 * t
        for j, p in enumerate(parents):
            if p < 0:
                if cog_r is not None:
                    R[j] = _euler_xyz_mat(cog_r[base:base + 3])
                if cog_t is not None:
                    P[j] = pos[j] + Vector(cog_t[base:base + 3])
                else:
                    P[j] = pos[j].copy()
                A[j] = R[j] @ axes[j]
            else:
                name = names[j]
                if name in fk_r:
                    local_m = _euler_xyz_mat(fk_r[name][base:base + 3])
                    A[j] = A[p] @ rest_rel[j] @ local_m
                    R[j] = A[j] @ axes[j].transposed()
                else:
                    R[j] = R[p]
                    A[j] = R[j] @ axes[j]
                P[j] = P[p] + R[p] @ (pos[j] - pos[p])
        R_frames.append(R)
        P_frames.append(P)
    return R_frames, P_frames


def _load_standing_motion(stand_reader):
    """Extract per-frame world (R_j(t), P_j(t)) from standing.json motion matrices."""
    joints = stand_reader["joints"]
    num_joints = len(joints)
    num_frames = stand_reader["frames"]
    pos = [Vector(j["position"]) for j in joints]
    raw = stand_reader.array("motion")

    R_frames = []
    P_frames = []
    stride = 16 * num_joints
    for t in range(num_frames):
        R = []
        P = []
        ft = t * stride
        for j in range(num_joints):
            off = ft + 16 * j
            row_r = Matrix((
                (raw[off], raw[off + 1], raw[off + 2]),
                (raw[off + 4], raw[off + 5], raw[off + 6]),
                (raw[off + 8], raw[off + 9], raw[off + 10]),
            ))
            # Row-vector Maya matrix -> column-vector rotation matrix
            R_j = row_r.transposed()
            t_j = Vector((raw[off + 12], raw[off + 13], raw[off + 14]))
            P_j = R_j @ pos[j] + t_j
            R.append(R_j)
            P.append(P_j)
        R_frames.append(R)
        P_frames.append(P)
    return R_frames, P_frames


# ------------------------------------------------------------------ IK helpers

def _load_poles(mode, rig_reader, stand_reader, limbs, num_frames):
    """Return (rest_poles_maya, pole_paths_maya) indexed by limb index."""
    rest_poles = []
    pole_paths = []
    if mode == "STANDING" and stand_reader is not None and "poles" in stand_reader["arrays"]:
        raw = stand_reader.array("poles")
        num_limbs = len(limbs)
        for k in range(num_limbs):
            path = []
            for t in range(num_frames):
                off = 3 * (t * num_limbs + k)
                path.append(Vector((raw[off], raw[off + 1], raw[off + 2])))
            rest_poles.append(path[0].copy() if path else Vector((0.0, 0.0, 0.0)))
            pole_paths.append(path)
    else:
        arrays = rig_reader["arrays"]
        for limb in limbs:
            rest_p = Vector(limb.get("pole", (0.0, 0.0, 0.0)))
            key = "curve:pole:%s:t" % limb["name"]
            if key in arrays:
                raw = rig_reader.array(key)
                path = [rest_p + Vector(raw[3 * t:3 * t + 3]) for t in range(num_frames)]
            else:
                path = [rest_p.copy() for _ in range(num_frames)]
            rest_poles.append(rest_p)
            pole_paths.append(path)
    return rest_poles, pole_paths


def _compute_pole_angle(rest_mat_a, head_a, head_b, head_c, pole_rest_b):
    """Compute Blender IK pole_angle so the rest bending plane matches pole_rest_b."""
    y_a = head_b - head_a
    if y_a.length < 1e-8:
        return 0.0
    pole_normal = (head_c - head_a).cross(pole_rest_b - head_a)
    if pole_normal.length < 1e-8:
        return 0.0
    projected_pole_axis = pole_normal.cross(y_a)
    if projected_pole_axis.length < 1e-8:
        return 0.0
    x_a = rest_mat_a.col[0].to_3d()
    angle = x_a.angle(projected_pole_axis)
    if x_a.cross(projected_pole_axis).dot(y_a) >= 0.0:
        angle = -angle
    return angle


def _add_influence_driver(constraint, arm_obj, ik_bone_name):
    drv = constraint.driver_add("influence").driver
    drv.type = "AVERAGE"
    var = drv.variables.new()
    var.name = "fk_ik"
    var.type = "SINGLE_PROP"
    target = var.targets[0]
    target.id_type = "OBJECT"
    target.id = arm_obj
    target.data_path = 'pose.bones["%s"]["fk_ik"]' % ik_bone_name


# ------------------------------------------------------------------ roto shapes

def _apply_roto_shapes(project, mesh_obj, arm_obj, scale, start_frame, step, preroll=0):
    json_path = os.path.join(project, "roto_shapes.json")
    bin_path = os.path.join(project, "roto_shapes.bin")
    if not (os.path.isfile(json_path) and os.path.isfile(bin_path)):
        return False

    with open(json_path, encoding="utf-8") as f:
        info = json.load(f)

    me = mesh_obj.data
    count = len(me.vertices)
    frames = info["frames"]
    if count != info["vertices"]:
        print("[IZANAGI] Skipping roto_shapes: vertex count mismatch (%d vs %d)" % (count, info["vertices"]))
        return False

    arm_obj["rotoShapes"] = 1.0
    if hasattr(arm_obj, "id_properties_ui"):
        arm_obj.id_properties_ui("rotoShapes").update(
            min=0.0,
            max=1.0,
            soft_min=0.0,
            soft_max=1.0,
            description="1: match footage with roto shapes, 0: plain rig",
        )

    move = array.array("f")
    with open(bin_path, "rb") as f:
        move.fromfile(f, 3 * count * frames)
    if sys.byteorder == "big":
        move.byteswap()

    basis = mesh_obj.shape_key_add(name="Basis", from_mix=False)
    sk_data = me.shape_keys
    fcurves = _action_fcurves(sk_data, mesh_obj.name + "_roto")

    base_co = [0.0] * (3 * count)
    basis.data.foreach_get("co", base_co)

    for k in range(frames):
        at = 3 * count * k
        key = mesh_obj.shape_key_add(name="frame_%d" % (start_frame + k), from_mix=False)
        co = list(base_co)
        for v in range(count):
            dx, dy, dz = move[at + 3 * v], move[at + 3 * v + 1], move[at + 3 * v + 2]
            if dx * dx + dy * dy + dz * dz > 1e-8:
                co[3 * v] += dx * scale
                co[3 * v + 1] += -dz * scale
                co[3 * v + 2] += dy * scale
        key.data.foreach_set("co", co)
        key.value = 0.0

        # Drive mute = 1 - rotoShapes using a built-in generator modifier (no scripted expressions).
        drv_fc = key.driver_add("mute")
        drv = drv_fc.driver
        drv.type = "SUM"
        var = drv.variables.new()
        var.name = "roto_shapes"
        var.type = "SINGLE_PROP"
        target = var.targets[0]
        target.id_type = "OBJECT"
        target.id = arm_obj
        target.data_path = '["rotoShapes"]'
        for old_mod in list(drv_fc.modifiers):
            drv_fc.modifiers.remove(old_mod)
        mod = drv_fc.modifiers.new(type="GENERATOR")
        mod.mode = "POLYNOMIAL"
        mod.poly_order = 1
        mod.coefficients = (1.0, -1.0)

        t = start_frame + k * step
        times = []
        vals = []
        if k > 0:
            times.append(t - step)
            vals.append(0.0)
        elif preroll > 0:
            times.append(start_frame - preroll * step)
            vals.append(0.0)
        elif start_frame > 1:
            times.append(t - step)
            vals.append(0.0)
        times.append(t)
        vals.append(1.0)
        if k < frames - 1:
            times.append(t + step)
            vals.append(0.0)
        _write_fcurve(fcurves, 'key_blocks["%s"].value' % key.name, 0, times, vals, interpolation="LINEAR")

    return True


# ------------------------------------------------------------------ camera & plate

def _create_camera(project, name, scale, start_frame, step, import_plate, set_timeline):
    cam_json = os.path.join(project, "camera.json")
    if not os.path.isfile(cam_json):
        return None

    data = _Reader(project, "camera")
    m = data.array("matrix")
    num_frames = data["frames"]
    width = int(data["width"])
    height = int(data["height"])
    focal = float(data["focal"])

    cam_data = bpy.data.cameras.new(name + "_shotCam")
    cam_data.sensor_width = 36.0
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.lens = focal / width * 36.0
    cam_data.clip_start = 0.01
    cam_data.clip_end = 1000.0

    cam_obj = bpy.data.objects.new(name + "_shotCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    cam_obj.rotation_mode = "XYZ"

    times = [start_frame + f * step for f in range(num_frames)]
    locs = [[], [], []]
    rots = [[], [], []]
    prev_euler = None

    for f in range(num_frames):
        off = 16 * f
        row_r = Matrix((
            (m[off], m[off + 1], m[off + 2]),
            (m[off + 4], m[off + 5], m[off + 6]),
            (m[off + 8], m[off + 9], m[off + 10]),
        ))
        r_cam_col = row_r.transposed()
        t_cam = Vector((m[off + 12], m[off + 13], m[off + 14]))
        m_cam_b = Matrix.Translation(_maya_point(t_cam, scale)) @ (_C @ r_cam_col).to_4x4()
        loc, quat, _ = m_cam_b.decompose()
        eul = quat.to_euler("XYZ", prev_euler) if prev_euler is not None else quat.to_euler("XYZ")
        prev_euler = eul
        for a in range(3):
            locs[a].append(loc[a])
            rots[a].append(eul[a])

    fcurves = _action_fcurves(cam_obj, name + "_shotCam_action")
    for a in range(3):
        _write_fcurve(fcurves, "location", a, times, locs[a])
        _write_fcurve(fcurves, "rotation_euler", a, times, rots[a])

    if import_plate:
        plate_path = None
        for ext in ("jpg", "png"):
            candidate = os.path.join(project, "plate", "plate.0001." + ext)
            if os.path.isfile(candidate):
                plate_path = candidate
                break
        if plate_path:
            img = bpy.data.images.load(plate_path, check_existing=True)
            img.source = "SEQUENCE"
            cam_data.show_background_images = True
            bg = cam_data.background_images.new()
            bg.image = img
            bg.display_depth = "BACK"
            bg.image_user.frame_duration = num_frames
            bg.image_user.frame_start = start_frame
            bg.image_user.frame_offset = 0
            bg.image_user.use_auto_refresh = True

    scene = bpy.context.scene
    scene.camera = cam_obj
    if set_timeline:
        scene.render.resolution_x = width
        scene.render.resolution_y = height
        scene.render.resolution_percentage = 100
    return cam_obj


# ------------------------------------------------------------------ main importer

def import_project(
    project,
    name=None,
    pose_mode="AUTO",
    create_ik=False,
    scale=0.01,
    start_frame=1,
    preroll=0,
    import_camera=True,
    import_plate=True,
    set_timeline=True,
    import_roto=True,
):
    """Import an IZANAGI project folder into the active Blender scene."""
    project = os.path.abspath(project)
    if not os.path.isdir(project):
        raise FileNotFoundError("IZANAGI project folder not found: %s" % project)

    if name is None:
        base = os.path.basename(project)
        name = base[len("izanagi_"):] if base.startswith("izanagi_") and len(base) > 8 else base

    rig_reader = _Reader(project, "rig")
    stand_path = os.path.join(project, "standing.json")
    stand_reader = _Reader(project, "standing") if os.path.isfile(stand_path) else None

    if pose_mode == "AUTO":
        mode = "STANDING" if stand_reader is not None else "REST"
    elif pose_mode == "STANDING":
        if stand_reader is None:
            raise FileNotFoundError("standing.json not found in %s (use pose_mode='REST')" % project)
        mode = "STANDING"
    else:
        mode = "REST"

    if mode == "STANDING":
        joints = stand_reader["joints"]
        limbs = stand_reader.get("limbs", [])
        num_frames = int(stand_reader["frames"])
        source_fps = float(stand_reader["fps"])
        size = float(stand_reader["size"])
        R_frames, P_frames = _load_standing_motion(stand_reader)
    else:
        joints = rig_reader["joints"]
        limbs = rig_reader.get("limbs", [])
        num_frames = int(rig_reader["frames"])
        source_fps = float(rig_reader["fps"])
        size = float(rig_reader["size"])
        R_frames, P_frames = _load_rig_motion(rig_reader)

    # Skin weights source (dinosaur standing.json overrides rig.json weights)
    if mode == "STANDING" and stand_reader is not None and "weight_joints" in stand_reader["arrays"]:
        w_reader = stand_reader
        influences = int(stand_reader["influences"])
    else:
        w_reader = rig_reader
        influences = int(rig_reader["influences"])

    names = [j["name"] for j in joints]
    parents = [j["parent"] for j in joints]
    deform = [bool(j["deform"]) for j in joints]
    num_joints = len(joints)
    children = [[c for c in range(num_joints) if parents[c] == j] for j in range(num_joints)]

    # Axes hints from rig.json (indexed by joint name) for bone roll alignment
    rig_axes = {j["name"]: Matrix(j["axes"]).transposed() for j in rig_reader["joints"] if "axes" in j}

    # Ensure we are in Object Mode before creating objects
    if bpy.context.active_object is not None and bpy.context.active_object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")

    # Mesh & material
    mesh_obj, _ = _create_mesh(project, name, scale, mode == "STANDING", stand_reader)

    # Armature
    arm = bpy.data.armatures.new(name + "_armature")
    arm_obj = bpy.data.objects.new(name + "_rig", arm)
    bpy.context.collection.objects.link(arm_obj)
    arm_obj.show_in_front = True

    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    edit_bones = arm.edit_bones
    heads_b = [_maya_point(j["position"], scale) for j in joints]
    default_len = max(0.02 * size * scale, 1e-3)

    col_deform = _get_or_create_bone_collection(arm, "Deform")
    col_end = _get_or_create_bone_collection(arm, "End")
    col_ik = _get_or_create_bone_collection(arm, "IK") if (create_ik and limbs) else None

    eb_list = []
    rest_mats = [None] * num_joints

    for j in range(num_joints):
        eb = edit_bones.new(names[j])
        eb.head = heads_b[j]
        eb.use_connect = False
        eb.use_deform = deform[j]

        p = parents[j]
        kids = children[j]
        target_child = _main_child(children, names, j)
        if target_child is None and kids:
            target_child = max(kids, key=lambda c: (heads_b[c] - heads_b[j]).length)

        if target_child is not None and (heads_b[target_child] - heads_b[j]).length > 1e-5:
            eb.tail = heads_b[target_child]
        elif p >= 0 and (heads_b[j] - heads_b[p]).length > 1e-5:
            pvec = heads_b[j] - heads_b[p]
            eb.tail = heads_b[j] + pvec.normalized() * max(0.4 * pvec.length, default_len)
        else:
            eb.tail = heads_b[j] + Vector((0.0, 0.0, default_len))

        if names[j] in rig_axes:
            z_hint = _maya_dir(rig_axes[names[j]].col[2])
            if z_hint.length > 1e-6:
                eb.align_roll(z_hint)

        if p >= 0:
            eb.parent = eb_list[p]

        target_col = col_deform if deform[j] else col_end
        if target_col is not None:
            target_col.assign(eb)

        eb_list.append(eb)

    # Capture rest matrices before leaving edit mode
    for j, eb in enumerate(eb_list):
        rest_mats[j] = eb.matrix.copy()

    # Optional IK control bones
    ik_defs = []
    rest_poles_m, pole_paths_m = ([], [])
    if create_ik and limbs:
        rest_poles_m, pole_paths_m = _load_poles(mode, rig_reader, stand_reader, limbs, num_frames)
        for k, limb in enumerate(limbs):
            ids = limb["joints"]
            if len(ids) < 3:
                continue
            a, b, c = ids[0], ids[1], ids[2]
            end = ids[-1]
            l_name = limb["name"]
            side = limb.get("side", _side(l_name))

            ik_name = l_name + "_IK"
            eb_ik = edit_bones.new(ik_name)
            ik_len = max(0.05 * size * scale, default_len)
            eb_ik.head = heads_b[end]
            eb_ik.tail = heads_b[end] + rest_mats[end].col[1].to_3d().normalized() * ik_len
            eb_ik.align_roll(rest_mats[end].col[2].to_3d())
            eb_ik.use_deform = False
            if col_ik is not None:
                col_ik.assign(eb_ik)

            heel_name = None
            heel_rest = None
            if end != c:
                heel_name = l_name + "_Heel"
                eb_heel = edit_bones.new(heel_name)
                eb_heel.head = heads_b[c]
                eb_heel.tail = heads_b[c] + rest_mats[c].col[1].to_3d().normalized() * (0.8 * ik_len)
                eb_heel.align_roll(rest_mats[c].col[2].to_3d())
                eb_heel.parent = eb_ik
                eb_heel.use_deform = False
                if col_ik is not None:
                    col_ik.assign(eb_heel)
                heel_rest = eb_heel.matrix.copy()

            pole_name = l_name + "_Pole"
            if mode == "STANDING":
                # In standing mode, pole_paths_m are animated world positions,
                # so derive the edit-time pole direction from the standing rest leg.
                l1 = (heads_b[b] - heads_b[a]).length
                l2 = (heads_b[c] - heads_b[b]).length
                chord = heads_b[c] - heads_b[a]
                if chord.length > 1e-6:
                    chord.normalize()
                    out = (heads_b[b] - heads_b[a]) - chord * (heads_b[b] - heads_b[a]).dot(chord)
                else:
                    out = Vector((0.0, 0.0, 0.0))
                if out.length > 1e-5:
                    pole_pos_b = heads_b[b] + out.normalized() * max(0.7 * (l1 + l2), default_len)
                else:
                    pole_pos_b = _maya_point(rest_poles_m[k], scale)
            else:
                pole_pos_b = _maya_point(rest_poles_m[k], scale)
            eb_pole = edit_bones.new(pole_name)
            eb_pole.head = pole_pos_b
            eb_pole.tail = pole_pos_b + Vector((0.0, 0.0, max(0.03 * size * scale, default_len)))
            eb_pole.use_deform = False
            if col_ik is not None:
                col_ik.assign(eb_pole)

            ik_defs.append({
                "limb_idx": k,
                "name": l_name,
                "type": limb.get("type", "leg"),
                "side": side,
                "ids": ids,
                "ik_name": ik_name,
                "ik_rest": eb_ik.matrix.copy(),
                "heel_name": heel_name,
                "heel_rest": heel_rest,
                "pole_name": pole_name,
                "pole_rest": eb_pole.matrix.copy(),
                "pole_pos_b": pole_pos_b,
            })

    bpy.ops.object.mode_set(mode="OBJECT")

    # Bone colors (must be set on pose/data bones after edit mode)
    for j in range(num_joints):
        _assign_bone_color(arm.bones[names[j]], _side(names[j]))
    for info in ik_defs:
        _assign_bone_color(arm.bones[info["ik_name"]], info["side"])
        _assign_bone_color(arm.bones[info["pole_name"]], info["side"])
        if info["heel_name"]:
            _assign_bone_color(arm.bones[info["heel_name"]], info["side"])

    # Vertex groups & skinning
    vgroups = {}
    for j in range(num_joints):
        if deform[j]:
            vgroups[j] = mesh_obj.vertex_groups.new(name=names[j])

    w_ids = w_reader.array("weight_joints")
    w_vals = w_reader.array("weights")
    w_vert_count = len(w_ids) // influences
    mesh_vert_count = len(mesh_obj.data.vertices)
    limit = min(w_vert_count, mesh_vert_count)
    for v in range(limit):
        base = v * influences
        for i in range(influences):
            wt = w_vals[base + i]
            if wt > 0.0:
                j_idx = w_ids[base + i]
                vg = vgroups.get(j_idx)
                if vg is not None:
                    vg.add([v], float(wt), "ADD")

    mesh_obj.parent = arm_obj
    mod = mesh_obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = arm_obj

    # Precompute rest relative inverses
    rest_inv = [m.inverted() for m in rest_mats]
    rest_3x3 = [m.to_3x3() for m in rest_mats]
    rest_rel_inv = [Matrix.Identity(4) for _ in range(num_joints)]
    for j, p in enumerate(parents):
        if p >= 0:
            rest_rel_inv[j] = (rest_inv[p] @ rest_mats[j]).inverted()

    # Timing
    scene = bpy.context.scene
    scene_fps = scene.render.fps / scene.render.fps_base if scene.render.fps_base else scene.render.fps
    step = 1.0 if set_timeline else _even(scene_fps / source_fps)
    times = [start_frame + t * step for t in range(num_frames)]
    preroll = max(0, int(preroll))
    anim_times = ([start_frame - preroll * step] + times) if preroll > 0 else times
    pad = (lambda vals: [0.0] + vals) if preroll > 0 else (lambda vals: vals)

    # Compute pose matrices and animate FK bones
    pb_list = [arm_obj.pose.bones[n] for n in names]
    for pb in pb_list:
        pb.rotation_mode = "XYZ"

    fk_locs = [[[], [], []] for _ in range(num_joints)]
    fk_rots = [[[], [], []] for _ in range(num_joints)]
    prev_eulers = [None] * num_joints
    m_pose_frames = []

    for t in range(num_frames):
        R_t = R_frames[t]
        P_t = P_frames[t]
        m_pose = [None] * num_joints
        for j, p in enumerate(parents):
            r_b = _maya_rot(R_t[j]) @ rest_3x3[j]
            m_pose[j] = Matrix.Translation(_maya_point(P_t[j], scale)) @ r_b.to_4x4()
            if p < 0:
                local_m = rest_inv[j] @ m_pose[j]
            else:
                local_m = rest_rel_inv[j] @ m_pose[p].inverted() @ m_pose[j]
            loc, quat, _ = local_m.decompose()
            eul = quat.to_euler("XYZ", prev_eulers[j]) if prev_eulers[j] is not None else quat.to_euler("XYZ")
            prev_eulers[j] = eul
            for a in range(3):
                fk_locs[j][a].append(loc[a])
                fk_rots[j][a].append(eul[a])
        m_pose_frames.append(m_pose)

    fcurves = _action_fcurves(arm_obj, name + "_action")
    for j in range(num_joints):
        data_base = 'pose.bones["%s"]' % names[j]
        if parents[j] < 0 or any(max(abs(v) for v in fk_locs[j][a]) > 1e-5 for a in range(3)):
            for a in range(3):
                _write_fcurve(fcurves, data_base + ".location", a, anim_times, pad(fk_locs[j][a]))
        for a in range(3):
            if any(abs(v) > 1e-6 for v in fk_rots[j][a]):
                _write_fcurve(fcurves, data_base + ".rotation_euler", a, anim_times, pad(fk_rots[j][a]))

    # Animate & constrain optional IK controls
    ik_bones = {}
    for info in ik_defs:
        a_idx, b_idx, c_idx = info["ids"][0], info["ids"][1], info["ids"][2]
        end_idx = info["ids"][-1]
        ik_name = info["ik_name"]
        heel_name = info["heel_name"]
        pole_name = info["pole_name"]

        pb_ik = arm_obj.pose.bones[ik_name]
        pb_pole = arm_obj.pose.bones[pole_name]
        pb_ik.rotation_mode = "XYZ"
        pb_pole.rotation_mode = "XYZ"
        pb_ik["fk_ik"] = 1.0 if info["type"] != "arm" else 0.0
        if hasattr(pb_ik, "id_properties_ui"):
            pb_ik.id_properties_ui("fk_ik").update(
                min=0.0,
                max=1.0,
                soft_min=0.0,
                soft_max=1.0,
                description="0: FK, 1: IK",
            )

        ik_rest_inv = info["ik_rest"].inverted()
        ik_locs, ik_rots = [[], [], []], [[], [], []]
        heel_locs, heel_rots = [[], [], []], [[], [], []]
        pole_locs = [[], [], []]
        prev_ik, prev_heel = None, None
        pole_rest_inv = info["pole_rest"].inverted()
        heel_rel_inv = None
        if heel_name:
            pb_heel = arm_obj.pose.bones[heel_name]
            pb_heel.rotation_mode = "XYZ"
            heel_rel_inv = (ik_rest_inv @ info["heel_rest"]).inverted()

        for t in range(num_frames):
            m_ik = m_pose_frames[t][end_idx]
            l_ik = ik_rest_inv @ m_ik
            loc, quat, _ = l_ik.decompose()
            eul = quat.to_euler("XYZ", prev_ik) if prev_ik is not None else quat.to_euler("XYZ")
            prev_ik = eul
            for ax in range(3):
                ik_locs[ax].append(loc[ax])
                ik_rots[ax].append(eul[ax])

            if heel_name:
                m_heel = m_pose_frames[t][c_idx]
                l_heel = heel_rel_inv @ m_ik.inverted() @ m_heel
                h_loc, h_quat, _ = l_heel.decompose()
                h_eul = h_quat.to_euler("XYZ", prev_heel) if prev_heel is not None else h_quat.to_euler("XYZ")
                prev_heel = h_eul
                for ax in range(3):
                    heel_locs[ax].append(h_loc[ax])
                    heel_rots[ax].append(h_eul[ax])

            p_world = _maya_point(pole_paths_m[info["limb_idx"]][t], scale)
            p_local = pole_rest_inv @ p_world
            for ax in range(3):
                pole_locs[ax].append(p_local[ax])

        for ax in range(3):
            _write_fcurve(fcurves, 'pose.bones["%s"].location' % ik_name, ax, anim_times, pad(ik_locs[ax]))
            _write_fcurve(fcurves, 'pose.bones["%s"].rotation_euler' % ik_name, ax, anim_times, pad(ik_rots[ax]))
            _write_fcurve(fcurves, 'pose.bones["%s"].location' % pole_name, ax, anim_times, pad(pole_locs[ax]))
            if heel_name:
                _write_fcurve(fcurves, 'pose.bones["%s"].location' % heel_name, ax, anim_times, pad(heel_locs[ax]))
                _write_fcurve(fcurves, 'pose.bones["%s"].rotation_euler' % heel_name, ax, anim_times, pad(heel_rots[ax]))

        ik_target_name = heel_name if heel_name else ik_name
        con_ik = pb_list[b_idx].constraints.new(type="IK")
        con_ik.name = info["name"] + "_IK"
        con_ik.target = arm_obj
        con_ik.subtarget = ik_target_name
        con_ik.chain_count = 2
        con_ik.pole_target = arm_obj
        con_ik.pole_subtarget = pole_name
        con_ik.pole_angle = _compute_pole_angle(
            rest_mats[a_idx], heads_b[a_idx], heads_b[b_idx], heads_b[c_idx], info["pole_pos_b"]
        )
        _add_influence_driver(con_ik, arm_obj, ik_name)

        con_c = pb_list[c_idx].constraints.new(type="COPY_ROTATION")
        con_c.name = info["name"] + "_IK_rot"
        con_c.target = arm_obj
        con_c.subtarget = ik_target_name
        con_c.target_space = "WORLD"
        con_c.owner_space = "WORLD"
        _add_influence_driver(con_c, arm_obj, ik_name)

        if end_idx != c_idx:
            con_end = pb_list[end_idx].constraints.new(type="COPY_ROTATION")
            con_end.name = info["name"] + "_IK_end_rot"
            con_end.target = arm_obj
            con_end.subtarget = ik_name
            con_end.target_space = "WORLD"
            con_end.owner_space = "WORLD"
            _add_influence_driver(con_end, arm_obj, ik_name)

        ik_bones[info["name"]] = {"ik": ik_name, "heel": heel_name, "pole": pole_name}

    # Optional roto shapes
    if import_roto:
        _apply_roto_shapes(project, mesh_obj, arm_obj, scale, start_frame, step, preroll=preroll)

    # Timeline
    if set_timeline:
        fps_int = max(1, round(source_fps))
        scene.render.fps = fps_int
        scene.render.fps_base = fps_int / source_fps
        scene.frame_start = int(round(start_frame - preroll * step))
        scene.frame_end = int(round(start_frame + (num_frames - 1) * step))

    # Camera & plate
    cam_obj = None
    if import_camera:
        cam_obj = _create_camera(project, name, scale, start_frame, step, import_plate, set_timeline)

    scene.frame_set(start_frame)
    return Built(arm_obj, mesh_obj, cam_obj, project, scale, start_frame, step, mode, ik_bones)


# ------------------------------------------------------------------ verification

def check_rig(built, tolerance=0.002):
    """Compare deformed Blender mesh against rig.json check_points."""
    data = _Reader(built.project, "rig")
    ids = data.array("check_vertices")
    expected = data.array("check_points")
    frames = data["check_frames"]
    size = float(data["size"])

    scene = bpy.context.scene
    now = scene.frame_current
    worst_m = 0.0
    try:
        for f_idx, frame in enumerate(frames):
            scene.frame_set(int(round(built.start_frame + frame * built.step)))
            depsgraph = bpy.context.evaluated_depsgraph_get()
            eval_obj = built.mesh.evaluated_get(depsgraph)
            eval_mesh = eval_obj.to_mesh()
            mat_w = eval_obj.matrix_world
            try:
                for i, v_idx in enumerate(ids):
                    k = 3 * (f_idx * len(ids) + i)
                    goal = _maya_point(expected[k:k + 3], built.scale)
                    actual = mat_w @ eval_mesh.vertices[v_idx].co
                    worst_m = max(worst_m, (actual - goal).length)
            finally:
                eval_obj.to_mesh_clear()
    finally:
        scene.frame_set(now)

    worst_cm = worst_m / built.scale
    ratio = worst_cm / size if size > 0 else 0.0
    return {
        "worst_m": worst_m,
        "worst_cm": worst_cm,
        "ratio": ratio,
        "passed": worst_cm < tolerance * size,
    }


# ------------------------------------------------------------------ Blender add-on UI

class IMPORT_SCENE_OT_izanagi(bpy.types.Operator, ImportHelper):
    """Import a solved IZANAGI project folder"""

    bl_idname = "import_scene.izanagi"
    bl_label = "IZANAGI Project"
    bl_options = {"REGISTER", "UNDO"}

    filter_glob: StringProperty(
        default="rig.json;standing.json;mesh.json",
        options={"HIDDEN"},
    )
    use_rest_pose: BoolProperty(
        name="Use Solver Rest Pose",
        description="Use rig.json rest pose instead of standing.json when both exist",
        default=False,
    )
    create_ik: BoolProperty(
        name="Create IK Controls",
        description="Add IK/pole/heel control bones with FK/IK switch drivers",
        default=False,
    )
    import_camera: BoolProperty(
        name="Import Camera",
        description="Import solved camera from camera.json if present",
        default=True,
    )
    import_plate: BoolProperty(
        name="Import Background Plate",
        description="Attach plate image sequence to the imported camera",
        default=True,
    )
    set_timeline: BoolProperty(
        name="Set Timeline & FPS",
        description="Set scene frame range, FPS, and resolution from the project",
        default=True,
    )
    import_roto: BoolProperty(
        name="Import Roto Shapes",
        description="Import roto_shapes.json as animated shape keys if present",
        default=True,
    )
    scale: FloatProperty(
        name="Scale",
        description="Scale factor from Maya centimetres to Blender metres",
        default=0.01,
        min=0.0001,
        max=100.0,
    )
    start_frame: IntProperty(
        name="Start Frame",
        description="First frame number in Blender",
        default=1,
    )
    preroll: IntProperty(
        name="Pre-roll Frames",
        description="Frames before start frame easing from neutral rest pose into shot start",
        default=0,
        min=0,
        max=200,
    )

    def execute(self, context):
        path = self.filepath
        project = path if os.path.isdir(path) else os.path.dirname(path)
        mode = "REST" if self.use_rest_pose else "AUTO"
        try:
            built = import_project(
                project=project,
                pose_mode=mode,
                create_ik=self.create_ik,
                scale=self.scale,
                start_frame=self.start_frame,
                preroll=self.preroll,
                import_camera=self.import_camera,
                import_plate=self.import_plate,
                set_timeline=self.set_timeline,
                import_roto=self.import_roto,
            )
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, "Imported IZANAGI rig '%s' (%s mode)" % (built.arm.name, built.pose_mode))
        return {"FINISHED"}


def _menu_func_import(self, context):
    self.layout.operator(IMPORT_SCENE_OT_izanagi.bl_idname, text="IZANAGI Project")


def register():
    bpy.utils.register_class(IMPORT_SCENE_OT_izanagi)
    bpy.types.TOPBAR_MT_file_import.append(_menu_func_import)


def unregister():
    bpy.types.TOPBAR_MT_file_import.remove(_menu_func_import)
    bpy.utils.unregister_class(IMPORT_SCENE_OT_izanagi)


# ------------------------------------------------------------------ CLI entry point

def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Import a solved IZANAGI project into Blender")
    parser.add_argument("--project", required=True, help="Path to solved IZANAGI project folder")
    parser.add_argument("--out", default=None, help="Output .blend file path")
    parser.add_argument("--name", default=None, help="Character name prefix")
    parser.add_argument("--rest-pose", action="store_true", help="Use rig.json rest pose instead of standing.json")
    parser.add_argument("--ik", action="store_true", help="Create IK/pole/heel controls with FK/IK drivers")
    parser.add_argument("--scale", type=float, default=0.01, help="Scale from Maya cm to Blender m (default: 0.01)")
    parser.add_argument("--start", type=int, default=1, help="Start frame (default: 1)")
    parser.add_argument("--preroll", type=int, default=0, help="Pre-roll frames from neutral pose (default: 0)")
    parser.add_argument("--no-camera", action="store_true", help="Do not import camera.json")
    parser.add_argument("--no-plate", action="store_true", help="Do not attach plate image sequence")
    parser.add_argument("--no-timeline", action="store_true", help="Do not change scene timeline/FPS")
    parser.add_argument("--no-roto", action="store_true", help="Do not import roto_shapes")
    parser.add_argument("--check", action="store_true", help="Verify deformed mesh against rig.json check_points")
    args = parser.parse_args(argv)

    built = import_project(
        project=args.project,
        name=args.name,
        pose_mode="REST" if args.rest_pose else "AUTO",
        create_ik=args.ik,
        scale=args.scale,
        start_frame=args.start,
        preroll=args.preroll,
        import_camera=not args.no_camera,
        import_plate=not args.no_plate,
        set_timeline=not args.no_timeline,
        import_roto=not args.no_roto,
    )
    print(
        "[IZANAGI] Imported '%s' (%s mode, %d bones)"
        % (built.arm.name, built.pose_mode, len(built.arm.data.bones))
    )

    if args.check:
        res = check_rig(built)
        print(
            "[IZANAGI] Check: worst %.4f cm (%.4f%% of size) - %s"
            % (res["worst_cm"], 100.0 * res["ratio"], "PASS" if res["passed"] else "FAIL")
        )
        if not res["passed"]:
            sys.exit(1)

    if args.out:
        out_path = os.path.abspath(args.out)
        out_dir = os.path.dirname(out_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=out_path)
        print("[IZANAGI] Saved %s" % out_path)


if __name__ == "__main__":
    main()
