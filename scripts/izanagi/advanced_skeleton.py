"""Builds the character with Advanced Skeleton (AS): IZANAGI finds the joints, the skin weights
and the motion in the video; AS makes the control rig.

AS itself is not part of IZANAGI: it is used where the artist installed it. Its rigs are built
from one side, so everything starts from the symmetric standing pose of the solver."""
import glob
import json
import math
import os
import re

import maya.api.OpenMaya as om
import maya.api.OpenMayaAnim as oma
import maya.cmds as cmds
import maya.mel as mel

from . import build, production, teach, texture, topology
from .bundle import Reader, Writer

OPTION, MEMORY = "izanagi_as_folder", "izanagi"
TEMPLATES = {"quadruped": "cat.ma", "biped": "biped.ma", "bird": "bird.ma", "serpent": "fish.ma", "dinosaur": "dinosaur.ma", "spider": "bug.ma", "octopus": "bug.ma"}
QUADRUPED = {"pelvis": "Root", "chest": "Chest", "head": "Head", "head_end": "HeadEnd",
             "hip": "Hip", "knee": "Knee", "hock": "Ankle", "paw": "Toes1", "paw_end": "Toes2",
             "scapula": "Scapula", "front_shoulder": "Shoulder", "front_elbow": "Elbow", "front_wrist": "Wrist",
             "front_paw": "Fingers1", "front_paw_end": "Fingers2"}
BIPED = {"pelvis": "Root", "chest": "Chest", "head": "Head", "head_end": "HeadEnd",
         "hip": "Hip", "knee": "Knee", "ankle": "Ankle", "ball": "Toes", "toe_end": "ToesEnd",
         "clavicle": "Scapula", "shoulder": "Shoulder", "elbow": "Elbow", "wrist": "Wrist"}
BIRD = dict(BIPED, wing_shoulder="Shoulder", wing_elbow="Elbow", wing_wrist="Wrist", wing_tip="IndexFinger1", wing_end="IndexFinger2")
# A raptor's leg in riggers' words (solver/dinosaur.py): rump, hip, knee, ankle, toes.
DINOSAUR = dict(BIPED, rump="Rump", hand="MiddleFinger1", hand_end="MiddleFinger2")
# A spider or an insect: AS's bug has three pairs of legs, and takes any number of them. Coxa, femur, tibia, metatarsus and
# tarsus are 1 to 5 of every leg, its tip is 6; the labels are those of a cat's front leg, which hangs on one more bone as well.
PAIRS = {3: ("Front", "Middle", "Back"), 4: ("Front", "Second", "Third", "Back")}
SEGMENTS = {"coxa": (1, "LegAim"), "hip": (2, "Hip"), "knee": (3, ""), "hock": (4, "Foot"), "paw": (5, "QToes"), "paw_end": (6, "ToesEnd")}
# Pivots of the feet: (fit joint, foot joint, offset along x and z as fractions of the foot)
PIVOTS = {"quadruped": [("backHeel", "paw", 0, -.35), ("backFootSideInner", "paw", .45, .3), ("backFootSideOuter", "paw", -.45, .3),
                        ("frontHeel", "front_paw", 0, -.35), ("frontFootSideInner", "front_paw", .45, .3), ("frontFootSideOuter", "front_paw", -.45, .3)],
          "biped": [("Heel", "ankle", 0, -.3), ("FootSideInner", "ball", .4, 0), ("FootSideOuter", "ball", -.4, 0)],
          "bird": [("Heel", "ankle", 0, -.3)], "serpent": [], "spider": [], "octopus": [],
          "dinosaur": [("Heel", "ankle", 0, -.3), ("FootSideInner", "ball", .3, 0), ("FootSideOuter", "ball", -.3, 0)]}
FEET = ("biped", "bird", "dinosaur")  # IK at the ankle, the toes bend in front of it


# ------------------------------------------------------------------ installation

def find():
    """Path of AdvancedSkeleton.mel, or None."""
    folders = []
    if cmds.optionVar(exists=OPTION):
        folders.append(cmds.optionVar(query=OPTION))
    if mel.eval('exists "asGetScriptLocation"'):
        try:
            folders.append(mel.eval("asGetScriptLocation"))
        except RuntimeError:
            pass
    home = os.path.expanduser("~")
    for base in (home, os.path.join(home, "Documents"), os.path.join(home, "Downloads"), os.path.join(home, "Documents", "maya"),
                 os.path.join(home, "Documents", "maya", "scripts"), cmds.internalVar(userScriptDir=True)):
        folders += [base, os.path.join(base, "AdvancedSkeleton"), os.path.join(base, "AdvancedSkeleton6"), os.path.join(base, "AdvancedSkeleton5")]
    for folder in folders:
        path = os.path.join(folder, "AdvancedSkeleton.mel")
        if os.path.isfile(path):
            return path.replace("\\", "/")
    return None


def open_as():
    path = find()
    if not path:
        raise RuntimeError("Advanced Skeleton not found: choose the folder of AdvancedSkeleton.mel.")
    cmds.optionVar(stringValue=(OPTION, os.path.dirname(path)))
    if not mel.eval('exists "asReBuildAdvancedSkeleton"') or not cmds.optionMenu("asFitFiles", exists=True):
        mel.eval('source "%s"' % path)
        mel.eval("AdvancedSkeleton")
    return path


# ------------------------------------------------------------------ fit skeleton

def _camel(name):
    return "".join(w[:1].upper() + w[1:] for w in re.split(r"[_\W]+", name) if w)


def _pairs(joints):
    """The words for the pairs of legs of a spider or an insect, from front to back."""
    return PAIRS[max(int(m.group(1)) for m in (re.match(r"[LR]_leg(\d)_", j["name"]) for j in joints) if m)]


def _many(joints):
    """{solver joint: (AS name, AS label)} of those legs."""
    out, pairs = {}, None
    for j in joints:
        m = re.match(r"[LR]_leg(\d)_(\w+)$", j["name"])
        if m:
            pairs = pairs or _pairs(joints)
            number, label = SEGMENTS[m.group(2)]
            pair = pairs[int(m.group(1)) - 1]
            out[j["name"]] = "%sLeg%d" % (pair, number), label and label + pair
    return out


def foot_controls(data, limb):
    """The controls of one limb in AS's names: hand or foot, toes, pole vector, and the roll of the joint above the paw."""
    kind, side, what = data["type"], limb["side"], limb["type"]
    if kind in FEET:
        if what not in ("leg", "arm"):
            return None
        return ("IKLeg_" + side, "IKToes_" + side, "PoleLeg_" + side, None) if what == "leg" else ("IKArm_" + side, None, "PoleArm_" + side, None)
    if kind == "spider":
        pair = _pairs(data["joints"])[int(re.search(r"leg(\d)", limb["name"]).group(1)) - 1]
        return "IKLeg%s_%s" % (pair, side), "IK%sLeg5_%s" % (pair, side), "PoleLeg%s_%s" % (pair, side), "Roll%sLeg5_%s" % (pair, side)
    if what == "front_leg":
        return "IKLegFront_" + side, "IKFingers1_" + side, "PoleLegFront_" + side, "RollFingers1_" + side
    if what == "leg":
        return "IKLegBack_" + side, "IKToes1_" + side, "PoleLegBack_" + side, "RollToes1_" + side
    return None


def names_for(joints, kind):
    """{solver joint: AS name without side}. Joints that AS has no part for (ears, extra legs,
    tentacles, tails) become plain FK joints."""
    table, out, many = {"quadruped": QUADRUPED, "bird": BIRD, "dinosaur": DINOSAUR}.get(kind, BIPED), {}, _many(joints) if kind == "spider" else {}
    for j in joints:
        n = j["name"]
        side, plain = (n[:1], n[2:]) if n[:2] in ("L_", "R_") else ("", n)
        m = re.match(r"(spine|neck)_?(\d*)$", plain)
        arm = re.match(r"arm(\d)_(\w+)$", plain) if kind == "octopus" else None
        if n in many:
            out[n] = many[n][0]
        elif arm:  # TentacleA in front, TentacleD behind
            out[n] = "Tentacle%s%s" % ("ABCDEF"[int(arm.group(1)) - 1], "End" if arm.group(2) == "end" else int(arm.group(2)))
        elif m and not side:
            k = int(m.group(2) or 1)
            out[n] = "Spine%d" % k if m.group(1) == "spine" else ("Neck" if k == 1 and kind != "dinosaur" else "Neck%d" % (k - 1))
        else:
            out[n] = table.get(plain) or _camel(plain)
    return out


def _fit(name):
    found = [n for n in cmds.ls(name, long=True, type="joint") if "|FitSkeleton|" in n]
    return found[0] if found else None


def _move(node, p):
    kids = cmds.listRelatives(node, children=True, type="joint", fullPath=True) or []
    keep = [(k, cmds.xform(k, query=True, worldSpace=True, translation=True)) for k in kids]
    cmds.xform(node, worldSpace=True, translation=p)
    for k, q in keep:
        cmds.xform(k, worldSpace=True, translation=q)


def fit(project):
    """AS's template for this kind of animal, reshaped to the character. Returns the names."""
    data = Reader(project, "standing")
    kind, joints = data["type"], data["joints"]
    if kind not in TEMPLATES:
        raise RuntimeError("Advanced Skeleton has no template for this body (%s): use the IZANAGI rig." % kind)
    open_as()
    for node in ("Group", "FitSkeleton"):
        if cmds.objExists(node):
            raise RuntimeError("This scene already has an Advanced Skeleton rig: AS allows one per scene. Start in a new scene.")
    cmds.optionMenu("asFitFiles", edit=True, value=TEMPLATES[kind])
    mel.eval("asFitSkeletonImport")
    names = names_for(joints, kind)
    by_name = {j["name"]: j for j in joints}
    # AS is built from its right side (-X).
    wanted = {names[j["name"]]: j for j in joints if not j["name"].startswith("L_")}
    pivots = {p[0] for p in PIVOTS[kind]}
    # Parts of the template that this character does not have, or that the video cannot show.
    for node in reversed(sorted(cmds.listRelatives("FitSkeleton", allDescendents=True, type="joint", fullPath=True), key=len)):
        name = node.split("|")[-1]
        if name in wanted or name in pivots or not cmds.objExists(node):
            continue
        parent = cmds.listRelatives(node, parent=True, fullPath=True)[0]
        keep = [k for k in cmds.listRelatives(node, allDescendents=True, type="joint", fullPath=True) or [] if k.split("|")[-1] in wanted]
        if keep:
            for k in cmds.listRelatives(node, children=True, type="joint", fullPath=True):
                cmds.parent(k, parent)
        cmds.delete(node)
    done, todo = set(), [j for j in joints if not j["name"].startswith("L_")]
    for j in todo:  # parents come first
        name, p = names[j["name"]], list(j["position"])
        parent = names[joints[j["parent"]]["name"]] if j["parent"] >= 0 else None
        if kind != "spider" and j["name"].endswith(("paw_end", "toe_end")):  # toes point forward
            q = joints[j["parent"]]["position"]
            reach = max(sum((a - b) ** 2 for a, b in zip(p, q)) ** .5, .02 * data["size"])
            if p[2] - q[2] < .35 * reach:
                p = [q[0], max(q[1] - .4 * reach, j["lowest"]), q[2] + .9 * reach]
        if j["name"].startswith("R_"):  # AS stops at a joint of the right side that lies on the left
            p[0] = min(p[0], -.003 * data["size"])
        node = _fit(name)
        if node is None:
            cmds.select(_fit(parent))
            node = cmds.ls(cmds.joint(name=name), long=True)[0]
        elif parent and node.split("|")[-2] != parent:
            node = cmds.ls(cmds.parent(node, _fit(parent)), long=True)[0]
        _move(node, p)
        done.add(name)
    if kind == "spider":
        for name, label in {v for n, v in _many(joints).items() if n.startswith("R_")}:
            node = _fit(name)
            cmds.setAttr(node + ".side", 2)
            cmds.setAttr(node + ".type", 18 if label else 0)
            cmds.setAttr(node + ".otherType", label, type="string")
            cmds.setAttr(node + ".drawLabel", bool(label))  # AS reads only the labels that are shown
    foot = {}
    for limb in data["limbs"]:
        if limb["side"] == "R":
            for i in limb["joints"]:
                foot[joints[i]["name"][2:]] = joints[i]
    foot.update((j["name"][2:], j) for j in joints if kind == "dinosaur" and j["name"] == "R_ball")
    for name, on, x, z in PIVOTS[kind]:
        node, j = _fit(name), foot.get(on)
        if node is None and j and name.startswith("FootSide"):  # the foot rocks over its sides
            cmds.select(_fit(names[j["name"]]))
            node = cmds.ls(cmds.joint(name=name), long=True)[0]
            cmds.setAttr(node + ".side", 2)
            cmds.setAttr(node + ".type", 18)
            cmds.setAttr(node + ".otherType", "BigToe" if name.endswith("Inner") else "PinkyToe", type="string")
        if not node or not j:
            if node:
                cmds.delete(node)
            continue
        end = next((k for k in joints if k["parent"] >= 0 and joints[k["parent"]] is j), None)
        reach = max(sum((a - b) ** 2 for a, b in zip(end["position"], j["position"])) ** .5 if end else 0, .04 * data["size"])
        cmds.xform(node, worldSpace=True, translation=(min(j["position"][0] + x * reach, -.002 * data["size"]), j["lowest"], j["position"][2] + z * reach))
    # AS sizes its controls with "fat", the radius of the body at every joint.
    if "radius" in data.data:
        radius = {names[j["name"]]: r for j, r in zip(joints, data["radius"]) if not j["name"].startswith("L_")}
    else:
        radius = {names[j["name"]]: j["radius"] for j in Reader(project, "rig")["joints"] if not j["name"].startswith("L_")}
    for node in cmds.listRelatives("FitSkeleton", allDescendents=True, type="joint", fullPath=True):
        fat = max(radius.get(node.split("|")[-1], 0), .018 * data["size"])
        if cmds.attributeQuery("fat", node=node, exists=True):
            cmds.setAttr(node + ".fat", 1.15 * fat)
    # One AS joint for each joint with weights: in-between joints would share out the turning of the spine and neck.
    for node in cmds.listRelatives("FitSkeleton", allDescendents=True, type="joint", fullPath=True):
        for attribute in ("inbetweenJoints", "twistJoints"):
            if cmds.attributeQuery(attribute, node=node, exists=True):
                cmds.setAttr("%s.%s" % (node, attribute), 0)
    _spline_tail()
    if kind == "octopus":
        for letter in sorted({v[8] for v in names.values() if v.startswith("Tentacle")}):
            _spline(r"Tentacle%s\d+$" % letter, "0Tentacle" + letter, 2)
    if kind == "dinosaur":
        _spline(r"Tail(\d+|End)$", "0Tail")
        _spline(r"(Neck[1-9]|Head)$", "0Neck")
    return names


def _spline(pattern, first, side=0):
    """The labels of AS's dinosaur: four spline controls spread over the chain, the joints between them marked as such.
    AS reads only the labels that are shown."""
    chain = sorted((n for n in cmds.listRelatives("FitSkeleton", allDescendents=True, type="joint", fullPath=True)
                    if re.match(pattern, n.split("|")[-1])), key=len)
    if len(chain) < 5:
        return
    at = {round(i * (len(chain) - 1) / 3.): label for i, label in enumerate((first, "1", "2", "3"))}
    for i, node in enumerate(chain):
        cmds.setAttr(node + ".side", side)
        cmds.setAttr(node + ".type", 18)
        cmds.setAttr(node + ".otherType", at.get(i, str(30 - i % 3)), type="string")
        cmds.setAttr(node + ".drawLabel", True)


def _spline_tail():
    """A long tail gets AS's spline IK next to its FK controls, as in production quadrupeds: AS
    reads it from the labels 0, 1, 2... of the joints."""
    tail = sorted((n for n in cmds.listRelatives("FitSkeleton", allDescendents=True, type="joint", fullPath=True)
                   if re.match(r"Tail(\d+|End)$", n.split("|")[-1])), key=len)
    if len(tail) < 5:
        return
    for i, node in enumerate(tail):
        cmds.setAttr(node + ".side", 0)
        cmds.setAttr(node + ".type", 18)
        cmds.setAttr(node + ".otherType", str(i), type="string")
        cmds.setAttr(node + ".drawLabel", True)


# ------------------------------------------------------------------ rig

class Built:
    def __init__(self, mesh, joints, start, step, project, frames, source):
        self.mesh, self.joints, self.start, self.step = mesh, joints, start, step
        self.project, self.frames, self.source = project, frames, source


def _joint_of(name, as_name):
    side = "_L" if name.startswith("L_") else "_R" if name.startswith("R_") else "_M"
    node = as_name + side
    return node if cmds.objExists(node) else None


def build_rig(project, name="izanagi", start=None, log=print, quads=10000, preroll=20):
    """Fit, build, skin and animate, in the current scene. quads: faces of the clean mesh, 0 for the mesh as solved.
    preroll: frames before the action, from the neutral pose."""
    data = Reader(project, "standing")
    joints = data["joints"]
    unit = cmds.currentUnit(query=True, linear=True)
    if unit != "cm":
        cmds.currentUnit(linear="cm")
    log("Advanced Skeleton: %s template fitted to the character" % TEMPLATES.get(data["type"], "no"))
    names = fit(project)
    # The mesh first: AS sizes its controls from what it finds.
    mesh, solved = _mesh(project, data, name + "_geo"), None
    rig = data if "influences" in data.data else Reader(project, "rig")
    k, weights = rig["influences"], (rig.array("weight_joints"), rig.array("weights"))
    if quads:
        wide = data.array("open") if "open" in data["arrays"] else None
        mesh, solved = topology.clean(mesh, quads, log, None if data.data.get("drawn") == "open" else wide)  # drawn there already
        if solved:
            if wide is not None:
                texture.uvs(mesh, log)  # easier to unfold too
            weights = topology.carry(solved, mesh, weights[0], weights[1], k, data["size"], log, data.array("points") if wide is not None else None)
            cmds.delete(solved)
            if wide is None:
                texture.uvs(mesh, log)
        else:
            if wide is not None:
                topology._move(mesh, data.array("points"))
            texture.uvs(mesh, log, quick=True)  # it can have its texture all the same
    cmds.select(clear=True)
    log("Advanced Skeleton is building")
    mel.eval("asReBuildAdvancedSkeleton")
    if not cmds.objExists("Main") or not cmds.objExists("Root_M"):
        raise RuntimeError("Advanced Skeleton did not finish its build: see the Script Editor.")
    if cmds.objExists("Geometry"):
        mesh = cmds.ls(cmds.parent(mesh, "Geometry"), long=True)[0]
    nodes = [_joint_of(j["name"], names[j["name"]]) for j in joints]
    cluster = _skin(mesh, data, nodes, name, k, weights)
    _flesh(mesh, cluster, name, .5 if data["type"] == "bird" else .7, 10 if solved else 25, log)
    _style(project, data, names, nodes)
    log("Motion on the controls")
    start = cmds.playbackOptions(query=True, minTime=True) if start is None else start
    step = build.even(om.MTime(1., om.MTime.kSeconds).asUnits(om.MTime.uiUnit()) / data["fps"])
    built = Built(mesh, nodes, start, step, project, data["frames"], names)
    built.weights = (k,) + tuple(weights) if solved else None
    teach.remember(project, nodes, cluster)
    if solved:  # to check the rig again in a scene that is opened later
        keep = Writer(project, "clean")
        keep.data = dict(influences=k, vertices=cmds.polyEvaluate(mesh, vertex=True))
        keep.add("weight_joints", [int(v) for v in weights[0]], "i")
        keep.add("weights", [float(v) for v in weights[1]], "f")
        keep.save()
    _animate(data, names, nodes, start, step)
    built.camera = None
    if os.path.isfile(os.path.join(project, "camera.json")):  # matched to footage: see tools/match_footage.py
        log("Camera of the shot, with the footage behind the rig")
        plates = sorted(glob.glob(os.path.join(project, "plate", "*.jpg")))
        built.camera = build.create_camera(project, start, step, plates[0].replace("\\", "/") if plates else None)
        cmds.camera(built.camera, edit=True, lockTransform=True)  # orbiting in it would lose the footage
    production.finish(built, log, preroll)
    built.preroll = preroll
    remember(built)
    teach.remember_motion(built)
    return built


# ------------------------------------------------------------------ the same rig, later

def remember(built):
    """Written on Main, so that a scene that is opened again still knows its project."""
    if not cmds.attributeQuery(MEMORY, node="Main", exists=True):
        cmds.addAttr("Main", longName=MEMORY, dataType="string")
    cmds.setAttr("Main." + MEMORY, json.dumps(dict(project=built.project, mesh=cmds.ls(built.mesh, uuid=True)[0], start=built.start, step=built.step,
                                                   frames=built.frames, preroll=built.preroll)), type="string")


def adopt():
    """The rig of the open scene, built earlier by IZANAGI, or None."""
    if not cmds.objExists("Main") or not cmds.attributeQuery(MEMORY, node="Main", exists=True):
        return None
    was = json.loads(cmds.getAttr("Main." + MEMORY))
    mesh = cmds.ls(was["mesh"], long=True)
    if not mesh or not os.path.isfile(os.path.join(was["project"], "standing.json")):
        return None
    data = Reader(was["project"], "standing")
    names = names_for(data["joints"], data["type"])
    built = Built(mesh[0], [_joint_of(j["name"], names[j["name"]]) for j in data["joints"]], was["start"], was["step"], was["project"], was["frames"], names)
    built.weights, built.preroll = None, was["preroll"]
    if os.path.isfile(os.path.join(was["project"], "clean.json")):
        kept = Reader(was["project"], "clean")
        if kept["vertices"] == cmds.polyEvaluate(built.mesh, vertex=True):
            built.weights = kept["influences"], kept.array("weight_joints"), kept.array("weights")
    built.camera = next(iter(cmds.ls("izanagi_shotCam*", type="transform", long=True)), None)
    return built


def update_motion(built, log=print):
    """New motion from the solver on the rig that is there: mesh, skin, UVs, texture, rotation orders and what was
    keyed on the tweak layer stay. Keys that were changed below the tweak layer are replaced."""
    data = Reader(built.project, "standing")
    if not data.get("same_body") or data["frames"] != built.frames:
        raise RuntimeError("The neutral pose or the length changed: build the rig again.")
    now = cmds.currentTime(query=True)
    with build._scene():
        tweaks = production.keep_tweaks()
        blends = {s + ".FKIKBlend": cmds.getAttr(s + ".FKIKBlend") for s in cmds.ls("FKIK*_M", "FKIK*_L", "FKIK*_R", type="transform") or []
                  if cmds.attributeQuery("FKIKBlend", node=s, exists=True)}
        place = {"Main." + a: cmds.getAttr("Main." + a) for a in production.CHANNELS if not cmds.listConnections("Main." + a, source=True, destination=False)}
        for plug in place:
            if cmds.getAttr(plug, settable=True):
                cmds.setAttr(plug, 0)
        production.bare()
        _animate(data, built.source, built.joints, built.start, built.step)
        production.finish(built, log, built.preroll, again=True)
        teach.remember_motion(built)
        for plug, value in list(blends.items()) + list(place.items()):
            if cmds.getAttr(plug, settable=True):
                cmds.setAttr(plug, value)
        n = production.give_tweaks(tweaks)
        if n:
            log("Your own keys on the tweak layer are back: %d channels" % n)
    cmds.currentTime(now)
    log("New motion on the same rig")


def _mesh(project, data, name):
    """The mesh in the standing pose, frozen, with its material."""
    node = build.create_mesh(project, build._group("izanagi_import#"), name)
    fn = om.MFnMesh(build._dag(node).extendToShape())
    p = data.array("open" if data.data.get("drawn") == "open" else "points")
    fn.setPoints(om.MPointArray([om.MPoint(p[i], p[i + 1], p[i + 2]) for i in range(0, len(p), 3)]), om.MSpace.kObject)
    fn.updateSurface()
    old = cmds.listRelatives(node, parent=True, fullPath=True)[0]
    node = cmds.ls(cmds.parent(node, world=True), long=True)[0]
    cmds.delete(old)
    cmds.polySoftEdge(node, angle=80, constructionHistory=False)
    return node


def _skin(mesh, data, nodes, name, k, weights):
    joints = data["joints"]

    def owner(i):
        while i >= 0:
            if nodes[i] and joints[i]["deform"]:
                return nodes[i]
            i = joints[i]["parent"]
        return "Root_M"
    of = [owner(i) for i in range(len(joints))]
    bones = sorted({of[i] for i, j in enumerate(joints) if j["deform"]})
    cluster = cmds.skinCluster(bones, mesh, toSelectedBones=True, bindMethod=0, skinMethod=0, normalizeWeights=1,
                               maximumInfluences=k, obeyMaxInfluences=False, name=name + "_skinCluster")[0]
    fn = oma.MFnSkinCluster(om.MSelectionList().add(cluster).getDependNode(0))
    order = {p.partialPathName(): i for i, p in enumerate(fn.influenceObjects())}
    (ids, values), n = weights, len(bones)
    count = len(ids) // k
    column = [order[b] for b in of]
    full = om.MDoubleArray([0.] * (count * n))
    for i, joint in enumerate(ids):
        if values[i] > 0:
            full[(i // k) * n + column[joint]] += values[i]
    component = om.MFnSingleIndexedComponent()
    vertices = component.create(om.MFn.kMeshVertComponent)
    component.setCompleteData(count)
    fn.setWeights(build._dag(mesh).extendToShape(), vertices, om.MIntArray(list(range(n))), full, False)
    return cluster


def _flesh(mesh, cluster, name, volume, rounds, log):
    """What riggers add on top of weights: bends that keep their volume, and a delta mush that takes out the
    creases. smoothSkin on Main turns the second one down, for speed."""
    path = build._dag(mesh).extendToShape()
    fn = oma.MFnSkinCluster(om.MSelectionList().add(cluster).getDependNode(0))
    count = om.MFnMesh(path).numVertices
    component = om.MFnSingleIndexedComponent()
    vertices = component.create(om.MFn.kMeshVertComponent)
    component.setCompleteData(count)
    cmds.setAttr(cluster + ".skinningMethod", 2)
    fn.setBlendWeights(path, vertices, om.MDoubleArray([volume] * count))
    if cmds.attributeQuery("dqsSupportNonRigid", node=cluster, exists=True):
        cmds.setAttr(cluster + ".dqsSupportNonRigid", True)
        for a in "XYZ":
            cmds.connectAttr("Main.scale" + a, cluster + ".dqsScale" + a, force=True)
    mush = cmds.deltaMush(mesh, smoothingIterations=rounds, smoothingStep=.5, pinBorderVertices=True, name=name + "_skinSmooth")[0]
    for a in "XYZ":
        if cmds.attributeQuery("scale" + a, node=mush, exists=True):
            cmds.connectAttr("Main.scale" + a, mush + ".scale" + a, force=True)
    if not cmds.attributeQuery("smoothSkin", node="Main", exists=True):
        cmds.addAttr("Main", longName="smoothSkin", attributeType="float", minValue=0, maxValue=1, defaultValue=1)
        cmds.setAttr("Main.smoothSkin", edit=True, channelBox=True)
    cmds.connectAttr("Main.smoothSkin", mush + ".envelope", force=True)
    log("Skin: bends keep their volume, and a delta mush takes out the creases (smoothSkin on Main)")


# ------------------------------------------------------------------ look of the controls

YELLOW, BLUE, RED, WHITE = (1, .95, .25), (.08, .25, 1), (1, .1, .12), (.9, .9, .9)


def _side_color(name):
    return BLUE if name.endswith("_L") else RED if name.endswith("_R") else YELLOW


def _draw(control, lines, color, width=1.6):
    """Replaces the shape of a control. lines: [(points in world space, kind)], kind: True for a
    smooth closed curve, "arc" for a smooth open one, False for straight lines."""
    if not cmds.objExists(control):
        return
    space = om.MMatrix(cmds.xform(control, query=True, worldSpace=True, matrix=True)).inverse()
    old = [s for s in cmds.listRelatives(control, shapes=True, fullPath=True) or [] if cmds.nodeType(s) == "nurbsCurve"]
    drive = None  # what AS uses to show and hide it
    for s in old:
        drive = drive or (cmds.listConnections(s + ".visibility", plugs=True, source=True, destination=False) or [None])[0]
    new = []
    for points, kind in lines:
        p = [tuple(om.MPoint(*q) * space)[:3] for q in points]
        if kind == "arc":
            curve = cmds.curve(degree=3, point=p)
        elif kind:
            p = p + p[:3]
            curve = cmds.curve(degree=3, periodic=True, point=p, knot=list(range(-2, len(p))))
        else:
            curve = cmds.curve(degree=1, point=p)
        shape = cmds.listRelatives(curve, shapes=True, fullPath=True)[0]
        shape = cmds.parent(shape, control, shape=True, relative=True)[0]
        new.append(cmds.rename(shape, control.split("|")[-1] + "Shape#"))
        cmds.delete(curve)
    if old:
        cmds.delete(old)
    for s in new:
        cmds.setAttr(s + ".overrideEnabled", True)
        cmds.setAttr(s + ".overrideRGBColors", True)
        cmds.setAttr(s + ".overrideColorRGB", *color, type="double3")
        cmds.setAttr(s + ".lineWidth", width)
        if drive:
            cmds.connectAttr(drive, s + ".visibility", force=True)


def _circle(centre, u, v, r, n=16):
    return [[centre[k] + r * (math.cos(2 * math.pi * i / n) * u[k] + math.sin(2 * math.pi * i / n) * v[k]) for k in range(3)] for i in range(n)]


def _box(lo, hi):
    c = lambda i: [hi[0] if i & 1 else lo[0], hi[1] if i & 2 else lo[1], hi[2] if i & 4 else lo[2]]
    return [([c(i) for i in (0, 1, 3, 2, 0, 4, 5, 7, 6, 4)], False), ([c(1), c(5)], False), ([c(3), c(7)], False), ([c(2), c(6)], False)]


def _cube(c, r):
    return _box([x - r for x in c], [x + r for x in c])


def _cross(c, r):
    """Four arrows seen from the side of the body."""
    w, h, b = .13 * r, .34 * r, .62 * r
    one = [(w, w), (w, b), (h, b), (0, r), (-h, b), (-w, b), (-w, w)]
    pts, turn = [], [(1, 0, 0, 1), (0, -1, 1, 0), (-1, 0, 0, -1), (0, 1, -1, 0)]
    for m in turn:
        pts += [(m[0] * a + m[1] * q, m[2] * a + m[3] * q) for a, q in one]
    pts.append(pts[0])
    return [([[c[0], c[1] + q, c[2] + a] for a, q in pts], False)]


def _pair(c, r):
    """Two triangles pointing away from each other: the target of a knee or an elbow."""
    return [([[c[0], c[1] + y, c[2] + s * z] for y, z in ((.8 * r, .25 * r), (0, 1.5 * r), (-.8 * r, .25 * r), (.8 * r, .25 * r))], False) for s in (1, -1)]


def _arrows(c, r):
    """A flat double arrow across the body."""
    w, h = .16 * r, .42 * r
    half = [(-.45 * r, w), (.45 * r, w), (.45 * r, h), (r, 0), (.45 * r, -h), (.45 * r, -w), (-.45 * r, -w), (-.45 * r, -h), (-r, 0), (-.45 * r, h), (-.45 * r, w)]
    return [([[c[0] + x, c[1], c[2] + z] for x, z in half], False)]


def _over(ring, grow, spread):
    """The part of a ring that passes over the back, a little above the skin."""
    n = len(ring)
    c = [sum(p[k] for p in ring) / n for k in range(3)]
    top = max(ring, key=lambda p: p[1])
    up = [0, top[1] - c[1], top[2] - c[2]]
    l = max(math.sqrt(sum(x * x for x in up)), 1e-9)
    up = [x / l for x in up]
    polar = sorted((math.atan2(p[0] - c[0], sum((p[k] - c[k]) * up[k] for k in range(3))), math.sqrt(sum((p[k] - c[k]) ** 2 for k in range(3)))) for p in ring)
    polar = [(polar[-1][0] - 2 * math.pi, polar[-1][1])] + polar + [(polar[0][0] + 2 * math.pi, polar[0][1])]

    def reach(a):
        for (a0, r0), (a1, r1) in zip(polar, polar[1:]):
            if a0 <= a <= a1:
                return r0 + (r1 - r0) * (a - a0) / max(a1 - a0, 1e-9)
        return polar[0][1]
    out = []
    for i in range(15):
        a = math.radians(spread) * (i / 7. - 1)
        r = reach(a) * grow
        out.append([c[k] + r * (math.sin(a) * (k == 0) + math.cos(a) * up[k]) for k in range(3)])
    return [(out, "arc")]


def _style(project, data, names, nodes):
    """The controls of a production quadruped: cubes on hips, chest and head, arcs over back and
    neck, rings on the tail, arrows on the shoulders, bands and boxes on the legs. Each one is
    measured on the body, not sized by one number for the whole rig."""
    size, joints = data["size"], data["joints"]
    quadruped = data["type"] == "quadruped"
    many, soft = data["type"] == "spider", data["type"] == "octopus"
    level = quadruped or many or data["type"] == "dinosaur"  # a body along the ground
    if many:  # controls for its body, not for the reach of its legs
        ends = [j["position"] for j in joints if j["name"] in ("head_end", "tail_end")]
        size = min(size, 1.3 * (max(p[2] for p in ends) - min([p[2] for p in ends] + [joints[0]["position"][2]])) + .1 * size)
    if data["type"] == "serpent":  # controls as thick as the body, not as long
        size = min(size, 26 * max((j["radius"] for j in Reader(project, "rig")["joints"]), default=size))
    if soft:  # as large as the body asks for, not its arms
        size *= .4
    rings = {}
    for key in data["rings"]:
        q = data.array("ring:" + key)
        rings[key] = [list(q[i:i + 3]) for i in range(0, len(q), 3)]
    # The skin that belongs to every joint.
    rig = data if "influences" in data.data else Reader(project, "rig")
    k, first, flat = rig["influences"], rig.array("weight_joints"), data.array("points")
    skin = {}
    for i in range(len(flat) // 3):
        skin.setdefault(first[i * k], []).append(flat[3 * i:3 * i + 3])
    index = {j["name"]: i for i, j in enumerate(joints)}

    def bounds(name, margin, cut=.004):
        p = skin.get(index.get(name, -1)) or rings.get(name)
        if not p:
            return None
        out = []
        for a in range(3):
            v = sorted(q[a] for q in p)
            e = int(cut * len(v))
            out.append((v[e] - margin, v[-1 - e] + margin))
        return [a for a, b in out], [b for a, b in out]
    place = lambda node: cmds.xform(node, query=True, worldSpace=True, translation=True)
    member = set(cmds.sets("ControlSet", query=True) or [])
    for node in member:  # second controls inside the first: kept, not shown
        if "Extra" in node:
            for s in cmds.listRelatives(node, shapes=True, fullPath=True) or []:
                if not cmds.listConnections(s + ".visibility", source=True, destination=False):
                    cmds.setAttr(s + ".visibility", False)
    side_x = max(abs(p[0]) for p in rings.get("chest", [[.1 * size, 0, 0]]))
    for i, j in enumerate(joints):
        node, name = nodes[i], j["name"]
        ring = rings.get(name)
        if not node or not ring:
            continue
        color = _side_color(node)
        kid = next((q for q in joints if q["parent"] == i), None)
        if name[2:] in ("scapula", "clavicle") and kid:
            a, b = j["position"], kid["position"]
            x = (1 if node.endswith("_L") else -1) * (side_x + .02 * size)
            _draw("FK" + node, _cross([x, .45 * a[1] + .55 * b[1], .45 * a[2] + .55 * b[2]], .042 * size), color)
        elif name == "head":
            lo, hi = bounds("head", .012 * size)
            _draw("FK" + node, _box(lo, hi), YELLOW, 1.8)
        elif name == "chest":
            lo, hi = [min(p[a] for p in ring) for a in range(3)], [max(p[a] for p in ring) for a in range(3)]
            m, z = .018 * size, (lo[2] + hi[2]) / 2
            _draw("FK" + node, _box([lo[0] - m, lo[1] - m, z - .06 * size], [hi[0] + m, hi[1] + m, z + .06 * size]), YELLOW, 1.8)
        elif name.startswith(("spine", "neck")) and level:
            _draw("FK" + node, _over(ring, 1.16, 78), YELLOW, 1.8)
        elif name.startswith("tail") and kid:
            a, b = j["position"], kid["position"]
            d = [b[q] - a[q] for q in range(3)]
            l = max(math.sqrt(sum(x * x for x in d)), 1e-9)
            d = [x / l for x in d]
            far = []
            for p in skin.get(i, []):
                v = [p[q] - a[q] for q in range(3)]
                t = sum(x * y for x, y in zip(v, d))
                if 0 <= t <= l:
                    far.append(math.sqrt(max(sum(x * x for x in v) - t * t, 0)))
            r = 1.35 * (sorted(far)[int(.6 * len(far))] if far else .02 * size)
            u = [0, d[2], -d[1]]
            m = max(math.sqrt(sum(x * x for x in u)), 1e-9)
            u = [x / m for x in u]
            v = [d[1] * u[2] - d[2] * u[1], d[2] * u[0] - d[0] * u[2], d[0] * u[1] - d[1] * u[0]]
            at = [a[q] + .35 * l * d[q] for q in range(3)]
            _draw("FK" + node, [(_circle(at, u, v, r), True)], YELLOW)
        else:
            _draw("FK" + node, [(ring, True)], color, 1.8)
    hips = rings.get("pelvis")
    if hips and soft:  # a ring around the place where the arms meet
        c, r = joints[0]["position"], 1.25 * max(max(abs(p[0]), abs(p[2] - joints[0]["position"][2])) for p in hips)
        _draw("RootX_M", [(_circle(c, [1, 0, 0], [0, 0, 1], r), True)], YELLOW, 2.4)
        _draw("HipSwinger_M", _arrows([0, c[1] + .5 * r, c[2] + r], .06 * size), YELLOW)
    elif hips:  # the body's main control
        lo, hi = [min(p[a] for p in hips) for a in range(3)], [max(p[a] for p in hips) for a in range(3)]
        m, z = .022 * size, (lo[2] + hi[2]) / 2
        _draw("RootX_M", _box([lo[0] - m, lo[1] - m, z - .075 * size], [hi[0] + m, hi[1] + m, z + .075 * size]), YELLOW, 2)
        _draw("HipSwinger_M", _arrows([0, hi[1] + .05 * size, z], .06 * size), YELLOW)
    z = [j["position"][2] for j in joints if not j["name"].startswith("tail")] or [0]
    x = [abs(j["position"][0]) for j in joints]
    c, half = [0, 0, (min(z) + max(z)) / 2], (max(z) - min(z)) / 2
    wide = max(max(x) * 2.6, .55 * half) if level else max(max(x) * 1.1, half * 1.5)
    long = half * 1.35 if level else wide
    if many:
        wide, long = max(x) * 1.18, half * 1.18
    if soft:  # as in most octopus rigs: around the body, the arms reach over it
        wide = long = .62 * max(x)
    _draw("Main", [([[wide * math.cos(2 * math.pi * i / 32), 0, c[2] + long * math.sin(2 * math.pi * i / 32)] for i in range(32)], True)], YELLOW, 2)
    group = None
    for limb in data["limbs"]:
        ids, side = limb["joints"], limb["side"]
        front = limb["type"] == "front_leg"
        biped = data["type"] in FEET
        color = BLUE if side == "L" else RED
        end = joints[ids[-1]]["name"]
        foot = rings.get("foot:" + end)
        controls = foot_controls(data, limb)
        if not controls:
            continue
        hand, toes, pole, band = controls
        if foot:  # a box around the paw
            box = bounds(end, .009 * size)
            lo = [min(min(p[0] for p in foot), box[0][0]), 0, min(min(p[2] for p in foot), box[0][2])]
            hi = [max(max(p[0] for p in foot), box[1][0]), max(box[1][1], .05 * size), max(max(p[2] for p in foot), box[1][2])]
            _draw(hand, _box(lo, hi), color, 2)
            tip = [(lo[0] + hi[0]) / 2, .013 * size, hi[2] + .02 * size]
            if many:  # legs go out to all sides: past the tip
                a, b = [joints[ids[-1]]["position"], next(j["position"] for j in joints if j["parent"] == ids[-1])]
                l = max(math.hypot(b[0] - a[0], b[2] - a[2]), 1e-6)
                tip = [b[0] + .05 * size * (b[0] - a[0]) / l, .013 * size, b[2] + .05 * size * (b[2] - a[2]) / l]
            if toes:  # a hand has none
                _draw(toes, _cube(tip, .011 * size), color)
        elif biped and limb["type"] == "arm" and rings.get(end):
            r = rings[end]
            m = .012 * size
            _draw(hand, _box([min(p[a] for p in r) - m for a in range(3)], [max(p[a] for p in r) + m for a in range(3)]), color, 2)
        bone = rings.get(joints[ids[2]]["name"])
        if (quadruped or many) and bone:  # wrist or hock
            lo, hi = [min(p[a] for p in bone) for a in range(3)], [max(p[a] for p in bone) for a in range(3)]
            m, y = .01 * size, joints[ids[2]]["position"][1]
            _draw(band, _box([lo[0] - m, y - .012 * size, lo[2] - m], [hi[0] + m, y + .012 * size, hi[2] + m]), color)
        for roll in cmds.ls(("Roll%s*_" % band[4:-3] if many else "Roll*_") + side, type="transform") or []:
            if "Extra" not in roll and roll in member and roll != band:
                at = place(roll)
                _draw(roll, _cube([at[0], max(at[1], .006 * size), at[2]], .006 * size), color, 1)
        if cmds.objExists(pole):
            _draw(pole, _pair(place(pole), .018 * size), color, 1.8)
            knee = nodes[ids[1]]  # a line shows which knee or elbow it aims
            group = group or build._group("izanagi_guides_lines", cmds.ls("MainSystem", long=True)[0] if cmds.objExists("MainSystem") else None)
            cmds.setAttr(group + ".inheritsTransform", False)
            line = cmds.parent(cmds.curve(degree=1, point=[(0, 0, 0), (0, 0, 1)], name=pole + "_line"), group)[0]
            shape = cmds.listRelatives(line, shapes=True, fullPath=True)[0]
            for q, node in enumerate((pole, knee)):
                at = cmds.createNode("decomposeMatrix", name="%s_line%d" % (pole, q))
                cmds.connectAttr(node + ".worldMatrix[0]", at + ".inputMatrix")
                cmds.connectAttr(at + ".outputTranslate", "%s.controlPoints[%d]" % (shape, q))
            cmds.setAttr(shape + ".overrideEnabled", True)
            cmds.setAttr(shape + ".overrideDisplayType", 2)
            up = cmds.listConnections((cmds.listRelatives(pole, shapes=True, fullPath=True) or [pole])[0] + ".visibility", plugs=True, source=True, destination=False)
            if up:
                cmds.connectAttr(up[0], shape + ".visibility", force=True)
    for switch in cmds.ls("FKIK*_L", "FKIK*_R", "FKIK*_M", type="transform") or []:
        if cmds.attributeQuery("FKIKBlend", node=switch, exists=True):
            c, r = place(switch), .011 * size
            star = [[c[0], c[1] + a * r, c[2] + b * r] for a, b in ((1, 0), (.25, .25), (0, 1), (-.25, .25), (-1, 0), (-.25, -.25), (0, -1), (.25, -.25), (1, 0))]
            _draw(switch, [(star, False)], WHITE, 1)
    cmds.select(clear=True)


# ------------------------------------------------------------------ motion

FOLLOW = {"toesAim": 0, "liftRoll": 0, "legAim": 0}  # AS's automatic feet: the video already has it


def _matrix(values, at):
    return om.MMatrix([values[at + 4 * r:at + 4 * r + 4] for r in range(4)])


def _animate(data, names, nodes, start, step):
    joints, frames, n = data["joints"], data["frames"], len(data["joints"])
    motion, poles, level = data.array("motion"), data.array("poles"), data.array("level")
    times = [start + f * step for f in range(frames)]
    rest_time = start - 10
    top = build._group("izanagi_motion")
    index = {j["name"]: i for i, j in enumerate(joints)}
    source = {}

    def key(node, time, position, rotation=None):
        for axis in range(3):
            cmds.setKeyframe(node, attribute="translate" + "XYZ"[axis], time=time, value=position[axis])
            if rotation:
                cmds.setKeyframe(node, attribute="rotate" + "XYZ"[axis], time=time, value=om.MAngle(rotation[axis]).asDegrees())
    cmds.currentTime(rest_time)
    # What every AS joint has to do.
    for i, node in enumerate(nodes):
        if not node:
            continue
        rest = om.MMatrix(cmds.xform(node, query=True, worldSpace=True, matrix=True))
        source[i] = build._group("src_" + node, top)
        last = None
        for f in range(-1, frames):
            m = rest if f < 0 else rest * _matrix(motion, 16 * (f * n + i))
            t = om.MTransformationMatrix(m)
            e = t.rotation()
            if last:
                e = e.closestSolution(last)
            last = e
            key(source[i], rest_time if f < 0 else times[f], t.translation(om.MSpace.kWorld), (e.x, e.y, e.z))
    cmds.currentTime(rest_time)
    # FK everywhere, then the feet in IK on top.
    blends = {}
    for switch in cmds.ls("FKIK*_M", "FKIK*_L", "FKIK*_R", type="transform") or []:
        if cmds.attributeQuery("FKIKBlend", node=switch, exists=True):
            leg = "Leg" in switch
            blends[switch] = 10 if leg else 0
            cmds.setAttr(switch + ".FKIKBlend", 10 if leg else 0)
    baked, constraints = [], []

    def follow(control, i, position, rotation=True):
        if i not in source or not cmds.objExists(control):
            return False
        if position:
            constraints.append(cmds.pointConstraint(source[i], control, maintainOffset=True)[0])
        if rotation:
            locked = [a for a in "xyz" if cmds.getAttr("%s.r%s" % (control, a), lock=True)]
            if len(locked) == 3:
                return False
            constraints.append(cmds.orientConstraint(source[i], control, maintainOffset=True, skip=locked or "none")[0])
        baked.append(control)
        return True
    follow("RootX_M", 0, True)
    for i, j in enumerate(joints):
        if i and nodes[i] and j["deform"]:
            # The model may stand bent to a side: then the root of its tail does not lie where a straight one has it, and a turn alone cannot bring it there.
            loose = j["name"] == "tail_01" and not any(cmds.getAttr("FK%s.t%s" % (nodes[i], a), lock=True) for a in "xyz")
            follow("FK" + nodes[i], i, loose)
    for k, limb in enumerate(data["limbs"]):
        ids, side, controls = limb["joints"], limb["side"], foot_controls(data, limb)
        if not controls or not cmds.objExists(controls[0]):
            continue
        hand, toes, pole, roll = controls
        for a, v in FOLLOW.items():
            if cmds.attributeQuery(a, node=hand, exists=True):
                cmds.setAttr("%s.%s" % (hand, a), v)
        if data["type"] in ("quadruped", "spider"):  # the control sits on the paw and turns with it
            flat = build._group("src_" + hand, top)
            fix = om.MMatrix([list(level[9 * k + 3 * r:9 * k + 3 * r + 3]) + [0] for r in range(3)] + [[0, 0, 0, 1]])
            last = None
            for f in range(-1, frames):  # flat on the ground when the paw is
                m = om.MMatrix() if f < 0 else fix * _matrix(motion, 16 * (f * n + ids[3]))
                e = om.MTransformationMatrix(m).rotation()
                last = e = e.closestSolution(last) if last else e
                key(flat, rest_time if f < 0 else times[f], (0, 0, 0), (e.x, e.y, e.z))
            constraints.append(cmds.pointConstraint(source[ids[3]], hand, maintainOffset=True)[0])
            constraints.append(cmds.orientConstraint(flat, hand, maintainOffset=True)[0])
            baked.append(hand)
            # The hock above it is carried by AS's roll control.
            follow(roll, ids[2], False)
            follow(toes, ids[3], False)
        else:
            follow(hand, ids[2], True)
            ball = index.get(side + "_ball")  # the leg of a human or a bird ends at the ankle, the toes come after it
            if toes and ball is not None:
                follow(toes, ball, False)
        if cmds.objExists(pole):
            aim = build._group("src_" + pole, top)
            for f in range(frames):
                at = 3 * (f * len(data["limbs"]) + k)
                key(aim, times[f], poles[at:at + 3])
            constraints.append(cmds.pointConstraint(aim, pole, maintainOffset=False)[0])
            if cmds.attributeQuery("follow", node=pole, exists=True):
                cmds.setAttr(pole + ".follow", 0)
            baked.append(pole)
    end = times[-1]
    cmds.playbackOptions(minTime=start, animationStartTime=start, maxTime=end, animationEndTime=end)
    channels = ["tx", "ty", "tz", "rx", "ry", "rz"]
    baked = list(dict.fromkeys(baked))
    cmds.refresh(suspend=True)
    try:
        cmds.bakeResults(baked, time=(start, end + .01 * step), sampleBy=step, attribute=channels, simulation=True, preserveOutsideKeys=False,
                         disableImplicitControl=True, minimizeRotation=True, sparseAnimCurveBake=False)
    finally:
        cmds.refresh(suspend=False)
    left = [c for c in constraints if cmds.objExists(c)]
    if left:
        cmds.delete(left)
    cmds.delete(top)
    cmds.currentTime(start)


# ------------------------------------------------------------------ check

def _goals(built, data, frames, count=400):
    """Where the solver wants some vertices of the clean mesh, from its weights and the solved motion."""
    k, joints, values = built.weights
    motion, n = data.array("motion"), len(data["joints"])
    now = cmds.currentTime(query=True)
    shape = build._dag(built.mesh).extendToShape()
    rest = [s for s in cmds.listRelatives(built.mesh, shapes=True, fullPath=True) if cmds.getAttr(s + ".intermediateObject")]
    points = om.MFnMesh(build._dag(rest[0]) if rest else shape).getPoints(om.MSpace.kObject)
    ids = list(range(0, len(points), max(1, len(points) // count)))
    goal = []
    for f in frames:
        matrix = [_matrix(motion, 16 * (f * n + j)) for j in range(n)]
        for v in ids:
            x = om.MVector()
            for a in range(k * v, k * v + k):
                if values[a] > 0:
                    x += om.MVector(points[v] * matrix[joints[a]]) * values[a]
            goal += [x.x, x.y, x.z]
    cmds.currentTime(now)
    return ids, goal


def check_rig(built, tolerance=.02):
    """AS rig against the solver, in IK and in FK: worst and mean distance of the skin, in cm."""
    data = Reader(built.project, "standing")
    rig = Reader(built.project, "rig")
    ids, goal, frames = rig.array("check_vertices"), rig.array("check_points"), rig["check_frames"]
    if getattr(built, "weights", None):  # a clean mesh has vertices of its own
        ids, goal = _goals(built, data, frames)
    elif max(ids) >= cmds.polyEvaluate(built.mesh, vertex=True):
        return []
    legs = [s for s in cmds.ls("FKIKLeg*", type="transform") if cmds.attributeQuery("FKIKBlend", node=s, exists=True)]
    now, before, out = cmds.currentTime(query=True), {s: cmds.getAttr(s + ".FKIKBlend") for s in legs}, []
    # The solver knows plain weights: the controls are compared without what goes on top.
    clusters = [c for c in cmds.listHistory(built.mesh, pruneDagObjects=True) or [] if cmds.nodeType(c) == "skinCluster"]
    kind, smooth = {c: cmds.getAttr(c + ".skinningMethod") for c in clusters}, cmds.attributeQuery("smoothSkin", node="Main", exists=True) and cmds.getAttr("Main.smoothSkin")
    for c in clusters:
        cmds.setAttr(c + ".skinningMethod", 0)
    if smooth:
        cmds.setAttr("Main.smoothSkin", 0)
    for label, value in (("IK", 10), ("FK", 0)):
        for s in legs:
            cmds.setAttr(s + ".FKIKBlend", value)
        worst, total, count = 0., 0., 0
        for f, frame in enumerate(frames):
            cmds.currentTime(built.start + frame * built.step)
            points = om.MFnMesh(build._dag(built.mesh).extendToShape()).getPoints(om.MSpace.kWorld)
            for i, v in enumerate(ids):
                k = 3 * (f * len(ids) + i)
                d = points[v].distanceTo(om.MPoint(goal[k], goal[k + 1], goal[k + 2]))
                worst, total, count = max(worst, d), total + d, count + 1
        out.append((label, worst, total / count, total / count < tolerance * data["size"]))
    for s, v in before.items():
        cmds.setAttr(s + ".FKIKBlend", v)
    for c, v in kind.items():
        cmds.setAttr(c + ".skinningMethod", v)
    if smooth:
        cmds.setAttr("Main.smoothSkin", smooth)
    cmds.currentTime(now)
    return out
