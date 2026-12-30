"""What an animator needs around the finished Advanced Skeleton rig: a layer to change the motion
without touching it, fewer keys on demand, quick selections, a skin that cannot be grabbed by
accident, and an audit of the rig."""
import math
import re

import maya.api.OpenMaya as om
import maya.api.OpenMayaAnim as oma
import maya.cmds as cmds

from . import build
from .bundle import Reader

LAYER, SETS = "tweaks", "izanagi_selections"
CHANNELS = ("translateX", "translateY", "translateZ", "rotateX", "rotateY", "rotateZ")
EXTRA = ("swivel", "roll", "rock", "stretchy", "antiPop")


def controls():
    """The rig's controls, without the switches and AS's hidden second controls."""
    return [c for c in cmds.sets("ControlSet", query=True) or [] if "Extra" not in c and not c.startswith("FKIK")
            and cmds.objectType(c, isAType="transform")]


def _free(node, names):
    out = []
    for a in names:
        plug = "%s.%s" % (node, a)
        if cmds.attributeQuery(a, node=node, exists=True) and cmds.getAttr(plug, keyable=True) and not cmds.getAttr(plug, lock=True):
            driver = cmds.listConnections(plug, source=True, destination=False) or []
            if all(cmds.objectType(d, isAType="animCurve") for d in driver):
                out.append(plug)
    return out


def tweak_layer():
    """An empty additive layer over the motion from the video, for changes that must stay easy to
    undo: mute or delete it and the original is back. The motion itself stays editable below."""
    if cmds.animLayer(LAYER, query=True, exists=True):
        cmds.delete(LAYER)
    plugs = [p for c in controls() for p in _free(c, CHANNELS + EXTRA)]
    layer = cmds.animLayer(LAYER, override=False)
    for p in plugs:
        cmds.animLayer(layer, edit=True, attribute=p)
    root = cmds.animLayer(query=True, root=True)
    cmds.animLayer(layer, edit=True, selected=False, preferred=False)
    cmds.animLayer(root, edit=True, lock=False, selected=True, preferred=True)
    return layer, len(plugs)


def keep_tweaks():
    """Copies of the curves on the tweak layer, which is taken away: {plug: copy}."""
    out = {}
    if not cmds.animLayer(LAYER, query=True, exists=True):
        return out
    for plug in cmds.animLayer(LAYER, query=True, attribute=True) or []:
        found = cmds.animLayer(LAYER, query=True, findCurveForPlug=plug) or []
        if found and cmds.keyframe(found[0], query=True, keyframeCount=True):
            out[plug] = cmds.duplicate(found[0], name="izanagi_kept#")[0]
    out["weight"], out["mute"] = cmds.animLayer(LAYER, query=True, weight=True), cmds.animLayer(LAYER, query=True, mute=True)
    cmds.delete(LAYER)
    return out


def give_tweaks(kept):
    """Puts them back on the new, empty tweak layer. Returns how many channels."""
    kept, n = dict(kept), 0
    weight, mute = kept.pop("weight", 1.), kept.pop("mute", False)
    for plug, copy in kept.items():
        first = cmds.keyframe(copy, query=True, timeChange=True)[0]
        cmds.setKeyframe(plug, animLayer=LAYER, time=first)
        found = cmds.animLayer(LAYER, query=True, findCurveForPlug=plug) or []
        if found:
            cmds.copyKey(copy)
            cmds.pasteKey(found[0], option="replaceCompletely")
            n += 1
        cmds.delete(copy)
    if n:
        cmds.animLayer(LAYER, edit=True, weight=weight)
        cmds.animLayer(LAYER, edit=True, mute=mute)
    return n


def bare():
    """Every control back to its neutral pose, without keys."""
    for c in controls():
        if c == "Main":
            continue
        for a in CHANNELS + EXTRA:
            plug = "%s.%s" % (c, a)
            if not cmds.attributeQuery(a, node=c, exists=True):
                continue
            if cmds.keyframe(plug, query=True, keyframeCount=True):
                cmds.cutKey(c, attribute=a, clear=True)
            if a in CHANNELS and cmds.getAttr(plug, settable=True):
                cmds.setAttr(plug, 0)


def base_curves():
    """Curves of the motion from the video, under any layer."""
    found = []
    for c in controls():
        for a in CHANNELS + EXTRA:
            if not cmds.attributeQuery(a, node=c, exists=True):
                continue
            plug = "%s.%s" % (c, a)
            while True:
                source = (cmds.listConnections(plug, source=True, destination=False, plugs=True, skipConversionNodes=True) or [None])[0]
                if not source:
                    break
                node, out = source.split(".", 1)
                if cmds.objectType(node, isAType="animCurve"):
                    found.append(node)
                    break
                if not cmds.nodeType(node).startswith("animBlendNode"):
                    break
                plug = "%s.inputA%s" % (node, out[-1] if out[-1] in "XYZ" and out != "output" else "")
    return sorted(set(found))


def _needed(times, values, kind, tolerance):
    """Indices of the keys that, joined by spline tangents, stay within `tolerance` of all of them.
    Maya's own keyReducer filter is not used: it moved whole poses."""
    n = len(times)
    keep = [0, n - 1]
    node = om.MFnDependencyNode().create("animCurveT" + kind)
    try:
        while True:
            curve = oma.MFnAnimCurve(node)
            for i in range(curve.numKeys - 1, -1, -1):
                curve.remove(i)
            for i in keep:
                curve.addKey(times[i], values[i], oma.MFnAnimCurve.kTangentSmooth, oma.MFnAnimCurve.kTangentSmooth)
            off = [abs(curve.evaluate(t) - v) for t, v in zip(times, values)]
            worst = max(range(n), key=off.__getitem__)
            if off[worst] <= tolerance or worst in keep:
                return keep
            keep = sorted(keep + [worst])
    finally:
        cmds.delete(om.MFnDependencyNode(node).name())


def reduce_keys(size, start, end, softness=1.):
    """Drops the keys the motion can do without: every curve stays within .1 % of the character's
    size and a third of a degree, times `softness`. Returns the number of keys before and after."""
    root = cmds.animLayer(query=True, root=True)
    locked = root and cmds.animLayer(root, query=True, lock=True)
    if locked:
        cmds.animLayer(root, edit=True, lock=False)
    before = after = 0
    for name in base_curves():
        kind = cmds.nodeType(name)[-1]
        curve = oma.MFnAnimCurve(om.MGlobal.getSelectionListByName(name).getDependNode(0))
        ids = [i for i in range(curve.numKeys) if start - 1e-3 <= curve.input(i).asUnits(om.MTime.uiUnit()) <= end + 1e-3]
        before += len(ids)
        if len(ids) < 3 or kind not in "LA":
            after += len(ids)
            continue
        times, values = [curve.input(i) for i in ids], [curve.value(i) for i in ids]
        keep = set(_needed(times, values, kind, (.001 * size if kind == "L" else math.radians(.33)) * softness))
        for k in range(len(ids) - 1, -1, -1):
            if k not in keep:
                cmds.cutKey(name, index=(ids[k], ids[k]), clear=True)
        cmds.keyTangent(name, time=(start, end), inTangentType="spline", outTangentType="spline")
        after += len(keep)
    if locked:
        cmds.animLayer(root, edit=True, lock=True)
    return before, after


# ------------------------------------------------------------------ rotation orders

ORDERS = ("xyz", "yzx", "zxy", "xzy", "yxz", "zyx")
MIDDLE = tuple("xyz".index(o[1]) for o in ORDERS)  # the axis that locks at 90 degrees


def _curve(plug):
    """The curve of the motion on one channel, under any layer."""
    while True:
        source = (cmds.listConnections(plug, source=True, destination=False, plugs=True, skipConversionNodes=True) or [None])[0]
        if not source:
            return None
        node, out = source.split(".", 1)
        if cmds.objectType(node, isAType="animCurve"):
            return node
        if not cmds.nodeType(node).startswith("animBlendNode"):
            return None
        plug = "%s.inputA%s" % (node, out[-1] if out[-1] in "XYZ" and out != "output" else "")


def _turns(node):
    """Times and rotations of a control, as keyed: every time where one of its axes has a key."""
    curves = [_curve("%s.rotate%s" % (node, a)) for a in "XYZ"]
    order = cmds.getAttr(node + ".rotateOrder")
    if not any(curves):
        return curves, [], [om.MEulerRotation([math.radians(cmds.getAttr("%s.rotate%s" % (node, a))) for a in "XYZ"], order)]
    fns = [oma.MFnAnimCurve(om.MGlobal.getSelectionListByName(c).getDependNode(0)) if c else None for c in curves]
    times = sorted({f.input(i).asUnits(om.MTime.kSeconds) for f in fns if f for i in range(f.numKeys)})
    still = [0. if f else math.radians(cmds.getAttr("%s.rotate%s" % (node, a))) for f, a in zip(fns, "XYZ")]
    out = []
    for t in times:
        at = om.MTime(t, om.MTime.kSeconds)
        out.append(om.MEulerRotation([f.evaluate(at) if f else s for f, s in zip(fns, still)], order))
    return curves, times, out


def _every_frame(node, times=None):
    """(times, rotations) of a control on every frame of its keys, or at the given times."""
    curves = [_curve("%s.rotate%s" % (node, a)) for a in "XYZ"]
    if not all(curves):
        return [], []
    fns = [oma.MFnAnimCurve(om.MGlobal.getSelectionListByName(c).getDependNode(0)) for c in curves]
    if times is None:
        ends = [f.input(i).asUnits(om.MTime.kSeconds) for f in fns for i in (0, f.numKeys - 1)]
        one = om.MTime(1, om.MTime.uiUnit()).asUnits(om.MTime.kSeconds)
        times = [min(ends) + i * one for i in range(int(round((max(ends) - min(ends)) / one)) + 1)]
    order = cmds.getAttr(node + ".rotateOrder")
    return times, [om.MEulerRotation([f.evaluate(om.MTime(t, om.MTime.kSeconds)) for f in fns], order) for t in times]


def _hold_between(node, times, was, limit=.05):
    """Keys where the motion between the keys would come out differently in the new order."""
    for _ in range(8):
        now = _every_frame(node, times)[1]
        if not now:
            return
        off = [math.degrees(2 * math.acos(min(1., abs((a.asQuaternion().inverse() * b.asQuaternion()).w)))) for a, b in zip(was, now)]
        put = [i for i, d in enumerate(off) if d > limit and d >= max(off[max(0, i - 1):i + 2])]
        if not put:
            return
        for k, a in enumerate("XYZ"):
            fn = oma.MFnAnimCurve(om.MGlobal.getSelectionListByName(_curve("%s.rotate%s" % (node, a))).getDependNode(0))
            for i in put:
                e = was[i].reorder(now[i].order).closestSolution(now[i])
                at = om.MTime(times[i], om.MTime.kSeconds)
                old = fn.find(at)
                if old is None:
                    fn.addKey(at, e[k], oma.MFnAnimCurve.kTangentAuto, oma.MFnAnimCurve.kTangentAuto)
                else:
                    fn.setValue(old, e[k])


def _in_order(turns, order):
    out = []
    for e in turns:
        e = e.reorder(order)
        out.append(e.closestSolution(out[-1]) if out else e)
    return out


def _lock(turns, order):
    """How close this order comes to gimbal lock: 90 when its middle axis lines the two others up."""
    return max(math.degrees(math.asin(min(1., abs(math.sin(e[MIDDLE[order]]))))) for e in turns)


def _can_reorder(node):
    if cmds.getAttr(node + ".rotateOrder", lock=True) or cmds.listConnections(node + ".rotateOrder", source=True, destination=False):
        return False
    if any(cmds.getAttr("%s.rotate%s" % (node, a), lock=True) for a in "XYZ"):
        return False
    for a in ("rotate", "rotateX", "rotateY", "rotateZ"):  # AS reads some rotations as plain numbers
        for user in cmds.listConnections("%s.%s" % (node, a), source=False, destination=True) or []:
            if not cmds.objectType(user, isAType="constraint") and not cmds.nodeType(user).startswith("animBlendNode") and cmds.nodeType(user) != "animLayer":
                return False
    return True


def set_order(node, order):
    """Another rotation order for a control, with its keys converted: the motion does not change."""
    order = ORDERS.index(order) if isinstance(order, str) else order
    if order == cmds.getAttr(node + ".rotateOrder"):
        return False
    if not _can_reorder(node):
        raise RuntimeError("%s: Advanced Skeleton drives other parts with these rotations, its order must stay." % node)
    if cmds.animLayer(LAYER, query=True, exists=True):
        own = set(cmds.animLayer(LAYER, query=True, animCurves=True) or [])
        for a in "XYZ":
            c = cmds.keyframe("%s.rotate%s" % (node, a), query=True, name=True) or []
            if own & set(c):
                raise RuntimeError("%s has rotation keys on the '%s' layer: choose its order before tweaking it." % (node, LAYER))
    root = cmds.animLayer(query=True, root=True)
    locked = root and cmds.animLayer(root, query=True, lock=True)
    if locked:
        cmds.animLayer(root, edit=True, lock=False)
    try:
        curves, times, turns = _turns(node)
        frames, was = _every_frame(node)
        turns = _in_order(turns, order)
        cmds.setAttr(node + ".rotateOrder", order)
        for k, a in enumerate("XYZ"):
            if curves[k]:
                fn = oma.MFnAnimCurve(om.MGlobal.getSelectionListByName(curves[k]).getDependNode(0))
                for i in range(fn.numKeys - 1, -1, -1):
                    fn.remove(i)
                for t, e in zip(times, turns):
                    fn.addKey(om.MTime(t, om.MTime.kSeconds), e[k], oma.MFnAnimCurve.kTangentAuto, oma.MFnAnimCurve.kTangentAuto)
            elif not times:
                cmds.setAttr("%s.rotate%s" % (node, a), math.degrees(turns[0][k]))
            elif any(abs(e[k] - turns[0][k]) > 1e-6 for e in turns) or abs(turns[0][k]) > 1e-6:
                for t, e in zip(times, turns):
                    cmds.setKeyframe("%s.rotate%s" % (node, a), time=(om.MTime(t, om.MTime.kSeconds).asUnits(om.MTime.uiUnit()),) * 2, value=math.degrees(e[k]))
        if frames:
            _hold_between(node, frames, was)
    finally:
        if locked:
            cmds.animLayer(root, edit=True, lock=True)
    return True


def _usual(node):
    """The order animators expect: what turns the most stays free, the middle axis is the rare one."""
    if node.startswith(("RootX", "Main")):
        return 2  # zxy: heading over pitch over roll
    if node.startswith("IK"):
        return 3  # xzy: a foot pitches a lot, heads anywhere, and rolls little
    if node.startswith("FK"):  # twist inside, the main bend outside
        joint = node[2:]
        kid = (cmds.listRelatives(joint, children=True, type="joint") or [None])[0] if cmds.objExists(joint) else None
        if kid:
            m = om.MMatrix(cmds.xform(node, query=True, worldSpace=True, matrix=True)).inverse()
            a, b = [om.MPoint(*cmds.xform(n, query=True, worldSpace=True, translation=True)) for n in (joint, kid)]
            d = (b - a) * m
            twist = max(range(3), key=lambda i: abs(d[i]))
            return {0: 0, 1: 1, 2: 2}[twist]  # xyz, yzx, zxy
    return 0


def rotation_orders(log=print):
    """Gives every control a rotation order that suits it, away from gimbal lock on this motion."""
    changed, worst = 0, (0., "")
    for c in controls():
        try:
            cmds.setAttr(c + ".rotateOrder", channelBox=True)
        except RuntimeError:
            pass
        if not _can_reorder(c):
            continue
        turns = _turns(c)[2]
        best = _usual(c)
        lock = _lock(_in_order(turns, best), best)
        if lock > 60:
            other = min(range(6), key=lambda o: _lock(_in_order(turns, o), o))
            free = _lock(_in_order(turns, other), other)
            if free < lock - 15 or lock > 75 and free < lock - 2:
                best, lock = other, free
        changed += set_order(c, best)
        worst = max(worst, (lock, c))
    log("Rotation orders: %d controls set, shown in the Channel Box; closest to gimbal lock: %s at %.0f of 90 degrees" % (changed, worst[1], worst[0]))


def selections():
    """Sets to pick the body, a leg or the whole animal in one click."""
    if cmds.objExists(SETS):
        cmds.delete([s for s in cmds.sets(SETS, query=True) or []] + [SETS])
    groups = {"sel_all": controls()}
    many = any(re.match(r"FKFrontLeg\d", c) for c in groups["sel_all"])  # a spider or an insect
    for c in groups["sel_all"]:
        side = c.rsplit("_", 1)[-1]
        limb = any(k in c for k in ("Leg", "Arm", "Toes", "Fingers", "Hip_", "Knee", "Ankle", "Shoulder", "Elbow", "Wrist", "Scapula"))
        if c == "Main":
            continue
        pair = re.search(r"(Front|Second|Third|Middle|Back)Leg\d|Leg(Front|Second|Third|Middle|Back)", c) if many else None
        arm = re.search(r"Tentacle[A-F]", c)
        if arm and side in "LR":
            groups.setdefault("sel_%s_%s_%s" % (side, arm.group(0), "FK" if c.startswith("FK") else "IK"), []).append(c)
        elif pair and side in "LR":
            groups.setdefault("sel_%s_%s_%s" % (side, (pair.group(1) or pair.group(2)).lower(), "FK" if c.startswith("FK") else "IK"), []).append(c)
        elif limb and side in "LR":
            front = any(k in c for k in ("Front", "Arm", "Fingers", "Shoulder", "Elbow", "Wrist", "Scapula"))
            groups.setdefault("sel_%s_%s_%s" % (side, "front" if front else "back", "FK" if c.startswith("FK") else "IK"), []).append(c)
        elif side == "M":
            groups.setdefault("sel_body", []).append(c)
    top = cmds.sets(name=SETS, empty=True)
    for name, members in sorted(groups.items()):
        cmds.sets(cmds.sets(members, name=name), include=top)
    return sorted(groups)


def _unflip(node):
    """The same rotations, each key written in the way closest to the key before it. Returns how many changed."""
    curves = [_curve("%s.rotate%s" % (node, a)) for a in "XYZ"]
    if not all(curves):
        return 0
    fns = [oma.MFnAnimCurve(om.MGlobal.getSelectionListByName(c).getDependNode(0)) for c in curves]
    n = fns[0].numKeys
    if n < 2 or any(f.numKeys != n for f in fns):
        return 0
    order, last, changed = cmds.getAttr(node + ".rotateOrder"), None, 0
    for i in range(n):
        now = om.MEulerRotation([f.value(i) for f in fns], order)
        if last is not None:
            best = now.closestSolution(last)
            if max(abs(best[k] - now[k]) for k in range(3)) > 1e-4:
                for k, f in enumerate(fns):
                    f.setValue(i, best[k])
                now, changed = best, changed + 1
        last = now
    return changed


def _towards_zero(node):
    """The same rotations, written so that the first one is as close to zero as it can be: the way from the neutral
    pose is then the short one. Adding whole turns, or the twin solution, moves nothing, between the keys either."""
    curves = [_curve("%s.rotate%s" % (node, a)) for a in "XYZ"]
    if not all(curves):
        return
    fns = [oma.MFnAnimCurve(om.MGlobal.getSelectionListByName(c).getDependNode(0)) for c in curves]
    order = cmds.getAttr(node + ".rotateOrder")
    first = om.MEulerRotation([f.evaluate(f.input(0)) for f in fns], order)
    twin, middle = [first[k] for k in range(3)], MIDDLE[order]
    twin = [math.pi - v if k == middle else v + math.pi for k, v in enumerate(twin)]
    near = lambda v: (v + math.pi) % (2 * math.pi) - math.pi
    use = sum(near(v) ** 2 for v in twin) < sum(near(first[k]) ** 2 for k in range(3)) - 1e-6
    for k, c in enumerate(curves):
        if use and k == middle:
            cmds.scaleKey(c, valueScale=-1, valuePivot=0)
        start = twin[k] if use else first[k]
        shift = near(start) - (-first[k] if use and k == middle else first[k])
        if abs(shift) > 1e-6:
            cmds.keyframe(c, edit=True, relative=True, valueChange=math.degrees(shift))


def preroll(built, frames=20, hold=4, log=print):
    """The neutral pose before the action, a T-pose for a person, and a way from there into the first frame:
    cloth, hair and muscles need somewhere to start. The action itself stays as it is, to the key."""
    if not frames:
        return
    begin, still, start = built.start - frames * built.step, built.start - (frames - min(hold, frames - 1)) * built.step, built.start
    for c in controls():
        _towards_zero(c)
        for a in CHANNELS:
            curve = _curve("%s.%s" % (c, a))
            if not curve:
                continue
            at = dict(time=(start, start))
            if not cmds.keyframe(curve, query=True, **at):
                cmds.setKeyframe(curve, time=start, insert=True)
            angle = cmds.keyTangent(curve, query=True, outAngle=True, **at)[0]
            cmds.keyTangent(curve, edit=True, lock=False, **at)
            cmds.keyTangent(curve, edit=True, inTangentType="fixed", outTangentType="fixed", **at)
            for t in (begin, still):
                cmds.setKeyframe(curve, time=t, value=0)
                cmds.keyTangent(curve, edit=True, time=(t, t), inTangentType="flat", outTangentType="flat")
            cmds.keyTangent(curve, edit=True, inAngle=angle, outAngle=angle, **at)
    cmds.playbackOptions(animationStartTime=begin)
    cmds.currentTime(start)
    log("Pre-roll: neutral pose on frame %g, into the action by frame %g" % (begin, start))


def finish(built, log=print, before=20, again=False):
    """again: new motion on a rig that was finished before; its rotation orders stay."""
    for c in controls():
        _unflip(c)
    if not again:
        rotation_orders(log)
    size = Reader(built.project, "standing")["size"]
    many, few = reduce_keys(size, built.start, built.start + (built.frames - 1) * built.step)
    log("Editable curves: %d keys instead of %d, on the poses that matter" % (few, many))
    layer = "izanagi_skin"
    if not cmds.objExists(layer):
        cmds.createDisplayLayer(name=layer, empty=True)
    cmds.editDisplayLayerMembers(layer, built.mesh, noRecurse=True)
    cmds.setAttr(layer + ".displayType", 2)  # visible and shaded, not selectable
    if not again:
        log("Quick selections: %s" % ", ".join(selections()))
    preroll(built, before, log=log)
    name, n = tweak_layer()
    log("Edit the curves directly, or key on the empty layer '%s' (%d channels) to keep the original below." % (name, n))
    cmds.select(clear=True)


# ------------------------------------------------------------------ audit

def _points(mesh):
    return om.MFnMesh(build._dag(mesh).extendToShape()).getPoints(om.MSpace.kWorld)


def _apart(a, b, step=7):
    return max(a[i].distanceTo(b[i]) for i in range(0, len(a), step))


def audit(built, size, log=print):
    """Is this rig safe to hand over? Every line is a test done on the rig itself, and undone."""
    results, now = [], cmds.currentTime(query=True)

    def say(name, ok, text):
        results.append((name, bool(ok), text))
        log("%s  %s: %s" % ("PASS" if ok else "FAIL", name, text))
    ctrls = controls()
    cluster = [n for n in cmds.listHistory(built.mesh, pruneDagObjects=True) or [] if cmds.nodeType(n) == "skinCluster"][0]

    cycles = cmds.cycleCheck(all=True, list=True) if cmds.cycleCheck(all=True) else []
    say("No cycles", not cycles, "%d nodes in a loop" % len(cycles or []))

    # Every control does something, and the layer can be thrown away.
    cmds.currentTime(built.start)
    cmds.dgdirty(allPlugs=True)  # not the points the viewport drew last
    keep = _points(built.mesh)
    layer = cmds.animLayer(LAYER, query=True, exists=True)
    moved, dead = 0, []
    if layer:
        root = cmds.animLayer(query=True, root=True)
        cmds.animLayer(root, edit=True, lock=True)  # only the layer is keyed here
        for c in ctrls:
            plugs = _free_in_layer(c)
            if not plugs:
                continue
            old = [cmds.getAttr(p) for p in plugs]
            for p, v in zip(plugs, old):
                turn = "rotate" in p.rsplit(".", 1)[-1]
                cmds.setKeyframe(p, animLayer=LAYER, time=built.start, value=v + (12. if turn else .03 * size))
            cmds.dgdirty(allPlugs=True)
            d = _apart(keep, _points(built.mesh))
            moved += d > .002 * size
            if d <= .0002 * size and not _hidden(c):
                dead.append(c)
            for p in plugs:  # an offset stays when its curve is deleted: first back to nothing, on the curve itself
                for curve in cmds.animLayer(LAYER, query=True, findCurveForPlug=p) or []:
                    cmds.keyframe(curve, edit=True, valueChange=1. if ".scale" in p else 0.)
        cmds.animLayer(root, edit=True, lock=False)
        cmds.delete(LAYER)
        cmds.dgdirty(allPlugs=True)
        off = _apart(keep, _points(built.mesh))
        say("Tweak layer", off < 1e-3 * size, "deleting it gives the original motion back (%.4f cm)" % off)
        say("Controls", not dead, "%d of %d move the skin%s" % (moved, len(ctrls), "" if not dead else "; without effect in this mode: " + ", ".join(dead[:12])))
        tweak_layer()
        keep = _points(built.mesh)

    # Rotation orders: no gimbal lock on this motion, and switching one leaves the motion alone.
    lock, name, tested, off, close = 0., "", 0, 0., []
    frames = [built.start + f * built.step for f in sorted({0, built.frames // 3, built.frames // 2, 3 * built.frames // 4, built.frames - 1})]
    for c in ctrls:
        if _can_reorder(c):
            o = cmds.getAttr(c + ".rotateOrder")
            turns = _turns(c)[2]
            near = sum(_lock([e], o) > 80 for e in turns)
            if near:
                close.append("%s on %d of %d poses" % (c, near, len(turns)))
            lock, name = max((lock, name), (_lock(turns, o), c))
    for c in [c for c in ("RootX_M", "FKHead_M", "FKChest_M", "IKLegFront_L", "IKLegBack_R", "IKLeg_R") if cmds.objExists(c) and _can_reorder(c)]:
        o, before = cmds.getAttr(c + ".rotateOrder"), []
        for t in frames:
            cmds.currentTime(t)
            before.append(_points(built.mesh))
        set_order(c, (o + 1) % 6)
        for t, p in zip(frames, before):
            cmds.currentTime(t)
            off = max(off, _apart(p, _points(built.mesh)))
        set_order(c, o)
        tested += 1
    cmds.currentTime(built.start)
    say("Rotation orders", lock < 80 and off < .002 * size, "closest to gimbal lock at %.0f of 90 degrees (%s); switching the order of %d controls moves the skin %.4f cm%s" % (
        lock, name, tested, off, "; no order avoids it: " + ", ".join(close) if close else ""))

    # The whole rig scales: size changes happen late in every production.
    axes = [a for a in ("sx", "sy", "sz") if not cmds.getAttr("Main." + a, lock=True)]
    if len(axes) == 3:
        old = cmds.getAttr("Main.scale")[0]
        for a in axes:
            cmds.setAttr("Main." + a, 2.)
        o = om.MPoint(cmds.xform("Main", query=True, worldSpace=True, rotatePivot=True))
        big = _points(built.mesh)
        off = max((big[i] - o - 2. * (keep[i] - o)).length() for i in range(0, len(keep), 7))
        for a, v in zip(axes, old):
            cmds.setAttr("Main." + a, v)
        say("Global scale", off < .01 * size, "at 200%% the skin is within %.3f cm" % off)

    weights = cmds.getAttr(cluster + ".maxInfluences"), cmds.getAttr(cluster + ".normalizeWeights")
    say("Skin", weights[0] <= 8 and weights[1] == 1, "%d influences at most, normalised" % weights[0])
    named = [n for n in cmds.ls(cmds.listRelatives("Main", allDescendents=True, fullPath=True) or [], shortNames=True) if "|" in n]
    say("Unique names", len(named) < 1, "%d nodes share a name" % len(named))
    timer = cmds.timerX()
    for f in range(built.frames):
        cmds.currentTime(built.start + f * built.step)
    fps = built.frames / max(cmds.timerX(startTime=timer), 1e-6)
    say("Speed", fps > 12, "%.0f frames a second while scrubbing" % fps)
    cmds.currentTime(now)
    return results


def _hidden(node):
    while node:
        if not cmds.getAttr(node + ".visibility"):
            return True
        shapes = cmds.listRelatives(node, shapes=True, fullPath=True) or []
        if shapes and not any(cmds.getAttr(s + ".visibility") for s in shapes):
            return True
        node = (cmds.listRelatives(node, parent=True, fullPath=True) or [None])[0]
    return False


def _free_in_layer(node):
    members = set(cmds.animLayer(LAYER, query=True, attribute=True) or [])
    return [p for p in ("%s.%s" % (node, a) for a in CHANNELS) if p in members]
