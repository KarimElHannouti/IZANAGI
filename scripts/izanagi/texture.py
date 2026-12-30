"""The footage painted on the clean mesh: UVs, what the baker needs to know, and the finished texture in Maya."""
import os
import maya.cmds as cmds
import maya.api.OpenMaya as om
from . import build
from .bundle import Reader, Writer


def uvs(mesh, log=print, quick=False):
    """UVs cut along the limbs, unfolded and packed. The mesh must not be skinned yet. quick: from six sides, for a mesh
    that stayed as it was solved, with far too many faces to unfold."""
    size, note = 1024, ""
    faces, points = mesh + ".f[*]", mesh + ".map[*]"
    was = [(p.x, p.y, p.z) for p in _points(mesh)]
    try:
        if quick:
            raise RuntimeError("the mesh was not made of clean quads")
        if not cmds.pluginInfo("Unfold3D", query=True, loaded=True):
            cmds.loadPlugin("Unfold3D", quiet=True)
        for rounds in (0, 2, 5, 15):
            try:
                if rounds:  # crumpled skin, a folded wing or a torn tail, stops it: unfold it a little smoother, the UVs fit all the same
                    _smooth(mesh, rounds, was)
                note = _unfold(mesh, faces, points, size)
                break
            except RuntimeError:
                if rounds == 15:
                    raise
            finally:
                cmds.delete(mesh, constructionHistory=True)
                if rounds:
                    _put(mesh, was)
        how = "unfolded"
    except Exception as error:
        cmds.polyAutoProjection(faces, layoutMethod=0, planes=6, optimize=1, percentageSpace=.2, constructionHistory=False)
        how, note = "projected", " (%s)" % str(error).strip()
    cmds.delete(mesh, constructionHistory=True)
    log("UVs %s: %d pieces%s" % (how, cmds.polyEvaluate(mesh, uvShell=True) or 0, note))


def _unfold(mesh, faces, points, size):
    cmds.polyProjection(faces, type="Planar", mapDirection="z", constructionHistory=False)
    cmds.u3dAutoSeam(faces, splitShells=.35, cutPipes=1)
    cmds.u3dUnfold(points, iterations=2, pack=False, borderintersection=True, triangleflip=True, mapsize=size, roomspace=2)
    lost, note = _collapsed(mesh), ""
    if lost:  # the unfold can crush a foot or a hand to a point
        cmds.polyAutoProjection(lost, layoutMethod=0, planes=6, optimize=1, percentageSpace=.2, constructionHistory=False)
        note = "; %d faces unfolded a second time" % len(lost)
    _unpinch(mesh)
    cmds.u3dLayout(points, resolution=512, preScaleMode=1, shellSpacing=.004, tileMargin=.004, packBox=(0, 1, 0, 1))
    if _collapsed(mesh):
        raise RuntimeError("the unfold crushed a part")
    return note


def _unpinch(mesh):
    """Pieces of the texture that hang together in a single point, or three at one edge, come apart: the layout asks for it."""
    fn = om.MFnMesh(build._dag(mesh).extendToShape())
    u, v = (list(x) for x in fn.getUVs())
    counts, ids = (list(x) for x in fn.getAssignedUVs())
    edge, corners, at = {}, {}, 0
    for f, c in enumerate(counts):
        for k in range(c):
            a, b = ids[at + k], ids[at + (k + 1) % c]
            edge.setdefault((min(a, b), max(a, b)), []).append(f)
            corners.setdefault(a, []).append((f, at + k, ids[at + k - 1 if k else at + c - 1], b))
        at += c
    more = []
    for x, faces in corners.items():
        top = {f: f for f, _, _, _ in faces}

        def find(f):
            while top[f] != f:
                f = top[f]
            return f
        for f, _, a, b in faces:
            for y in (a, b):
                both = edge[min(x, y), max(x, y)]
                if len(both) == 2:
                    top[find(both[0])] = find(both[1])
        fans = {}
        for f, slot, _, _ in faces:
            fans.setdefault(find(f), []).append(slot)
        for slots in sorted(fans.values(), key=len)[:-1]:
            for slot in slots:
                ids[slot] = len(u) + len(more)
            more.append(x)
    if more:
        cmds.delete(mesh, constructionHistory=True)
        fn = om.MFnMesh(build._dag(mesh).extendToShape())
        fn.setUVs(u + [u[i] for i in more], v + [v[i] for i in more])
        fn.assignUVs(counts, ids)


def _points(mesh):
    kept = om.MFnMesh(build._dag(mesh).extendToShape()).getPoints(om.MSpace.kObject)
    return [om.MPoint(p) for p in kept]


def _put(mesh, xyz):
    fn = om.MFnMesh(build._dag(mesh).extendToShape())
    fn.setPoints(om.MPointArray([om.MPoint(*p) for p in xyz]), om.MSpace.kObject)
    fn.updateSurface()


def _smooth(mesh, rounds, xyz):
    counts, ids = om.MFnMesh(build._dag(mesh).extendToShape()).getVertices()
    ring, at = [set() for _ in xyz], 0
    for c in counts:
        f = [ids[k] for k in range(at, at + c)]
        for k, v in enumerate(f):
            ring[v] |= {f[k - 1], f[(k + 1) % c]}
        at += c
    for _ in range(rounds):
        xyz = [tuple(.5 * p[a] + .5 * sum(xyz[j][a] for j in r) / len(r) for a in range(3)) if r else p for p, r in zip(xyz, ring)]
    _put(mesh, xyz)


def _collapsed(mesh):
    """Faces with next to no room in the texture for their size, and the ones around them."""
    it, share = om.MItMeshPolygon(build._dag(mesh).extendToShape()), []
    while not it.isDone():
        share.append(it.getUVArea() / max(it.getArea(), 1e-12))
        it.next()
    usual = sorted(share)[len(share) // 2]
    bad = {i for i, v in enumerate(share) if v < .04 * usual}
    if len(bad) <= .002 * len(share):
        return []
    names = ["%s.f[%d]" % (mesh, i) for i in sorted(bad)]
    for _ in range(2):
        names = cmds.polyListComponentConversion(cmds.polyListComponentConversion(names, toVertex=True), toFace=True)
    return cmds.ls(names, flatten=True)


def export(built):
    """The skinned mesh on every frame, its UVs and its standing pose, for tools/texture.py."""
    shape = build._dag(built.mesh).extendToShape()
    fn, now = om.MFnMesh(shape), cmds.currentTime(query=True)
    rest = [s for s in cmds.listRelatives(built.mesh, shapes=True, fullPath=True) if cmds.getAttr(s + ".intermediateObject")]
    counts, ids = fn.getVertices()
    _, uv_ids = fn.getAssignedUVs()
    u, v = fn.getUVs()
    flat = lambda pts: [c for p in pts for c in (p.x, p.y, p.z)]
    points = []
    for f in range(built.frames):
        cmds.currentTime(built.start + f * built.step)
        points += flat(om.MFnMesh(shape).getPoints(om.MSpace.kWorld))
    cmds.currentTime(now)
    out = Writer(built.project, "texture_mesh")
    out.add("rest", flat((om.MFnMesh(build._dag(rest[0])) if rest else fn).getPoints(om.MSpace.kObject)), "f")
    out.add("points", points, "f")
    for name, values in (("counts", counts), ("ids", ids), ("uv_ids", uv_ids)):
        out.add(name, list(values), "i")
    out.add("u", list(u), "f")
    out.add("v", list(v), "f")
    out.data = dict(version=1, frames=built.frames, shapes=bool([n for n in cmds.ls(type="blendShape") or [] if n.startswith("izanagi_roto")]))
    out.save()


def apply(mesh, image, name="izanagi"):
    """The painted texture on the mesh. Half of it glows, so that it looks right in any light of the viewport."""
    shader = cmds.shadingNode("lambert", asShader=True, name=name + "_painted")
    group = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=shader + "SG")
    cmds.connectAttr(shader + ".outColor", group + ".surfaceShader")
    node = cmds.shadingNode("file", asTexture=True, isColorManaged=True, name=name + "_paint")
    place = cmds.shadingNode("place2dTexture", asUtility=True, name=name + "_paintUV")
    for a in ("coverage", "translateFrame", "rotateFrame", "mirrorU", "mirrorV", "stagger", "wrapU", "wrapV", "repeatUV", "offset", "rotateUV", "noiseUV"):
        cmds.connectAttr(place + "." + a, node + "." + a)
    cmds.connectAttr(place + ".outUV", node + ".uv")
    cmds.connectAttr(place + ".outUvFilterSize", node + ".uvFilterSize")
    cmds.setAttr(node + ".fileTextureName", image.replace("\\", "/"), type="string")
    glow = cmds.shadingNode("multiplyDivide", asUtility=True, name=name + "_paintGlow")
    cmds.setAttr(glow + ".input2", .5, .5, .5, type="double3")
    cmds.setAttr(shader + ".diffuse", .55)
    cmds.connectAttr(node + ".outColor", shader + ".color")
    cmds.connectAttr(node + ".outColor", glow + ".input1")
    cmds.connectAttr(glow + ".output", shader + ".incandescence")
    cmds.sets(mesh, edit=True, forceElement=group)
    for panel in cmds.getPanel(type="modelPanel") or []:
        cmds.modelEditor(panel, edit=True, displayTextures=True)
    return shader


def _file(mesh):
    groups = cmds.listConnections(cmds.listRelatives(mesh, shapes=True, fullPath=True), type="shadingEngine") or []
    return next((n for g in groups for n in cmds.listHistory(g) if cmds.nodeType(n) == "file"), None)


def shown(mesh):
    node = _file(mesh)
    return cmds.getAttr(node + ".fileTextureName") if node else ""


def show(mesh, image):
    """Another picture on a mesh that is already painted."""
    node = _file(mesh)
    if not node:
        return apply(mesh, image)
    cmds.setAttr(node + ".fileTextureName", image.replace("\\", "/"), type="string")
