---
name: izanagi
description: Turns a video of an animal, a person or a creature into a rigged, animated character in Maya with IZANAGI (cut-out, moving mesh, skeleton, skin, motion locked to the footage, clean quads, texture, Advanced Skeleton rig). Use it when someone wants a rig from a video, or wants a mesh from ActionMesh repaired or rebuilt.
---
# IZANAGI

1. **Find it.** The file `izanagi.mod` in the person's Maya folder names its place: `+ IZANAGI <version> <folder>`. On Windows: `Documents/maya/modules/izanagi.mod`. Not there? Then it is not installed: the person unzips IZANAGI, drags `install.py` into Maya and presses **Get IZANAGI ready**.
2. **Read `AGENTS.md` in that folder, all of it.** It is the manual for you: the helper command, the routes, the checks.
3. **Run `tools/agent.py` from that folder** with any Python. It says what is installed and what is missing.
4. **Look at the video** with `tools/agent.py look VIDEO`, choose a route, say why, and go.
5. After every step, open the picture that it made and judge it yourself. Build in Maya with `tools/agent.py build PROJECT`, compare `in_maya.jpg` with the video on eight frames or more, correct, build again.
6. Say honestly which frames still need the person's hand.

Never upload the video or pay for anything without asking. Never touch a scene that the person has open.
