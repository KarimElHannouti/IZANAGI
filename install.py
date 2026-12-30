"""Drag this file into a Maya viewport to install IZANAGI. Developed by Karim El Hannouti."""
import os
import sys


def onMayaDroppedPythonFile(*_):
    import maya.cmds as cmds
    import maya.mel as mel
    root = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
    scripts = root + "/scripts"
    if not os.path.isdir(scripts + "/izanagi"):
        cmds.error("Unzip the whole IZANAGI folder first, then drag install.py from inside it.")
    with open(scripts + "/izanagi/__init__.py", encoding="utf-8") as f:
        version = f.read().split('__version__ = "')[1].split('"')[0]
    modules = os.path.join(cmds.internalVar(userAppDir=True), "modules")
    os.makedirs(modules, exist_ok=True)
    with open(os.path.join(modules, "izanagi.mod"), "w", encoding="utf-8") as f:
        f.write("+ IZANAGI %s %s\n" % (version, root))
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    for name in [m for m in sys.modules if m == "izanagi" or m.startswith("izanagi.")]:
        del sys.modules[name]
    shelf = mel.eval("$izanagi_tmp = $gShelfTopLevel")
    tab = cmds.tabLayout(shelf, query=True, selectTab=True)
    for button in cmds.shelfLayout(tab, query=True, childArray=True) or []:
        if cmds.objectTypeUI(button) == "shelfButton" and cmds.shelfButton(button, query=True, label=True) == "IZANAGI":
            cmds.deleteUI(button)
    cmds.shelfButton(parent=tab, label="IZANAGI", annotation="Video to rig", image="kinJoint.png", imageOverlayLabel="IZNG",
                     sourceType="python", command="import sys; sys.path.insert(0, %s); import izanagi; izanagi.show()" % ascii(scripts))  # finds it in any folder
    import izanagi
    izanagi.show()
