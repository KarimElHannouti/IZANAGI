# IZANAGI

**0.20.1 beta · Windows · Maya 2023 or later**<br>
**Developed by Karim El Hannouti** · [karimelhannouti.com](https://karimelhannouti.com)

IZANAGI turns a video of an animal or a person into a rigged, animated character in Maya. You get a skeleton, skin weights, a clean quad mesh, a texture and normal Advanced Skeleton controls, already playing the motion of your video. Every key can be changed.

![A video becomes a mesh, a skeleton and a rig](docs/izanagi.webp)

## How it works
![Your video, ActionMesh V2, IZANAGI, Maya](docs/how_it_works.jpg)

[ActionMesh V2](https://github.com/facebookresearch/ActionMeshV2) by Meta turns the video into a moving mesh. That mesh has no skeleton and no controls. IZANAGI does the rest:

- cuts the animal out of the video and solves the camera
- finds the joints and paints the skin weights
- copies the motion and locks it to your footage. For animals on four legs it uses everything at once: how ActionMesh moved each joint, the outline of the video, SuperAnimal, Depth Anything, TAPNext++ and the feet on the ground
- checks the rig from the front, the side and the top, where no camera was
- makes a clean quad mesh with UVs, and paints it with the colours of the video
- builds the Advanced Skeleton rig, with IK and FK and editable curves
- on request, lays the rig on your footage frame by frame, as tight as a roto
- learns from the rigs that you correct

## What comes out
A zebra, one AI-generated clip of six seconds. The gold line is the real outline of the zebra in the video. This is the first version of the rig, with no repairs:

![The video, the mesh of ActionMesh V2, IZANAGI, and the rig in Maya](docs/zebra.webp)

The same rig with its controls, in Maya 2025:

![The controls of the rig, over the video](docs/zebra_rig.webp)

How much of the animal in the video is covered, on average over every frame:

| | Mesh of ActionMesh V2 | IZANAGI, no repairs |
|---|---|---|
| Zebra, walking | 77.3% | **85.9%** |
| Dog, running and rolling over | 76.4% | **86.7%** |

Measured on these two clips only, so it is not a promise for every video. An agent had cleaned the cut-outs before, and smoothed the stripes out of the mesh of the zebra. Take the first rig as a strong start and not as a finished shot: some feet and the side that the camera never saw still need you, or your agent.

**Known weak spot:** an animal that turns right round, or a camera that travels along with it. 0.20.1 does this much better, on the one real clip we tried, a tiger that turns right round: the rig follows the turn, stands on its feet and covers 86% of the animal. Some paws still need you or your agent there. If you do not need the rig on your footage, choose **I already have a moving mesh (.glb)** in step 1: then it keeps the motion of ActionMesh as it is.

### A clean mesh, by itself
You do not have to do the retopology. Every rig gets a mesh of its own, all quads, about 10,000 of them, with loops that run around the legs, the neck and the tail, and UVs:

![Above the triangles of ActionMesh V2, below the quads of IZANAGI](docs/zebra_retopo.webp)

### As tight as a roto, new in 0.20
For paint or effects on your footage, two more steps lay the rig on the picture, frame by frame. White is the first rig, gold is the same zebra after these steps:

![Above the first rig, below the matched one](docs/zebra_roto.webp)

The video, the matched rig in Maya 2025, and its skin, painted with a picture from an AI. The stripes of the AI lie on the real ones:

![The video, the rig, and the zebra in Maya with its AI texture](docs/zebra_matched.webp)

The rig now covers 96% of the zebra in the video, 94% on its worst frame, and its outline lies about one pixel off. A horse that turns on the spot went from 85% to 96%. These are the two animals that it was tried on. The switch `rotoShapes` turns the small shapes of every frame off, and then you have the plain rig. It is made for animals on four legs and for a camera that stands or turns in place. The side that the camera never saw still needs a look.

## Get it
Download `IZANAGI_0.20.1_Full_Pack.zip` (325 MB) under **Releases**, on the right of this page. In it are the tool, the breakdown film and the beginner tutorial.

Take the zip, not the green **Code** button: two sample meshes are only in the zip.

## Install
1. Unzip it, and put the folder `IZANAGI` anywhere you like. Did you move it later? Drag `install.py` into Maya once more.
2. Drag `install.py` into a Maya viewport. A shelf button and the window appear.
3. Press **Get IZANAGI ready**, once. It downloads about 3 GB of libraries and AI models. Maya's own Python is not touched.

You also need [Advanced Skeleton](https://animationstudios.com.au), and access to ActionMesh V2.

## Use
Five steps. The gold button is always the next one to press.

![The window](docs/window.png)

1. **Video**: choose a sharp clip of 3 to 6 seconds, with one animal or one person.
2. **Mesh**: make the moving mesh with ActionMesh V2, and look at it from four sides. Sign in at Hugging Face first: without it, a long clip only says "Error".
3. **Rig**: press **Make my rig**. The six seconds of the zebra took 36 minutes on a PC with an RTX 4060.
4. **Check**: play it, and fix what jumps.
5. **Skin**: try the controls, and teach IZANAGI what you corrected.

### Optional: two videos, one rig
One video is enough. For a better shape and a better skin you can give it a second one, where the camera goes **around** the animal while it stands still. That one gives the body and its colours, your shot gives the motion. In step 2, press **No, repair it**, **Give it a new body**, **Use a 360 video of it**.

The beginner tutorial in the full pack shows both ways: with an AI agent, and by hand with every click. Everything else is in the [manual](MANUAL.md).

## It works very well with an AI agent
You can use IZANAGI alone. With an AI agent next to it, such as Claude Code or Codex, it gets a lot stronger, because an agent can look at pictures and judge them.

The best example is a torn mesh. ActionMesh V2 sometimes melts a face. Here an agent looked at the spider, modelled a new front, and kept its own legs and its walk:

![Left: the mesh of ActionMesh V2. Right: rebuilt by an agent](docs/agent.webp)

**Press one button, paste one text.** In the IZANAGI window, press **Work with an AI agent** and paste what it copied into your agent. It gets the whole mission: look at the video, choose the way, use every tool, judge its own pictures, build the rig in your open Maya, and say honestly what is not perfect yet. [`START_WITH_AN_AGENT.md`](START_WITH_AN_AGENT.md) is the guide, one page. The agent itself reads [`AGENTS.md`](AGENTS.md).

**Then tweak it.** Tell your agent in your own words what is still wrong, and it changes the rig. [The clean animation tutorial](TUTORIAL_CLEAN_ANIMATION.md) shows how: paws that slide, wrists that break, legs that cross.

## What it has been tested on
- **Real footage:** dogs and a bear.
- **AI-generated clips:** another dog, a cat, a duck, a person, a horse, a zebra, a snake, a monitor lizard, a raptor and a tarantula.
- Built and tested in Maya 2027 and Maya 2025 with Advanced Skeleton 6.580.

## Good to know
- The motion comes from ActionMesh V2. A sharp video gives good motion. Motion blur gives weak motion.
- No fingers, face or cloth joints yet.
- One character in each video, with nothing in front of it. For longer shots with turns, jumps or somebody in front, an AI agent can use the new key poses (`tools/poses.py`, animals on four legs).
- Best with animals on four legs. People, birds, dinosaurs, snakes and spiders get a rig too, but not the step that uses everything at once.
- A hoof or a paw can still go into the ground on some frames, by up to about 10 cm on the zebra.
- A spider needs a camera that stands still and looks down on it, with all its legs apart on the first frame. An octopus was only tried on a synthetic test.

## Updates
IZANAGI is a beta, and it will be updated over time: more animals, better meshes, better motion. See the [changelog](CHANGELOG.md).

Feedback is welcome. Open an issue here, and add your clip and what went wrong.

## Licence
**IZANAGI is free for non-commercial use.** Its own code and guides are under the [PolyForm Noncommercial License 1.0.0](LICENSE.md): use it, change it and share it, for yourself, for study and for research. The source is open to read, but this is not an "open source" licence, because paid work is not included.

Some parts come from others and keep their own rules, and some of these are stricter:
- **ActionMesh V2** (Meta) is for non-commercial research. So are the sample meshes and the bodies in this repository, which were made with it.
- **SuperAnimal** (Mathis Lab, EPFL) is for academic, non-commercial use.
- **Advanced Skeleton** is free for private use. Work use needs its own licence. None of its code is in here.
- **TAPNext++** (Google DeepMind) and **Depth Anything V2 Small** are under Apache 2.0, **Instant Meshes** under BSD.

The whole list is in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). For paid work with IZANAGI's own code, write to me: [karimelhannouti.com](https://karimelhannouti.com). The parts of others need their own permission.

IZANAGI © 2026 Karim El Hannouti
