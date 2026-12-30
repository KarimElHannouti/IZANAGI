# Tutorial: clean paws, wrists and legs with an AI agent

Developed by Karim El Hannouti, [karimelhannouti.com](https://karimelhannouti.com)

The first rig is a draft. This page takes it to clean animation: paws that stand still, wrists that do not break, legs that do not cross, a head that looks where it should. It is for animals on four legs.

New here? Read [START_WITH_AN_AGENT.md](START_WITH_AN_AGENT.md) first. It covers what you need and how the agent works. The agent itself reads [AGENTS.md](AGENTS.md).

## The one rule

**Repair the project, then build again. Never hide a fault with keys in Maya.** The next build loses them.

So each round is: examine, look, repair, examine again. Three to six rounds are normal.

## Step 1: Get the first rig

1. Open IZANAGI in Maya and choose your video.
2. Press **Work with an AI agent** and paste the mission into your agent.
3. Answer its questions until the first rig is there.

A sharp clip with the whole animal in the picture, starting with its legs apart, saves the most work later.

## Step 2: Send the clean animation prompt

Write your own folders into it.

```text
The first rig is there. Now make the animation clean.

My video: C:/path/to/my_video.mp4
IZANAGI: C:/path/to/IZANAGI
The rig's project: C:/path/to/my_video_izanagi/izanagi_animated

Read "Repair the motion" in AGENTS.md again before you start. My video is the truth. Repair the project with the tools, never with keys in Maya. Do not smooth the whole shot to hide a bad frame.

Work in rounds: run the doctor, look at doctor.jpg and at the video on those frames, repair one fault, run the doctor again. Keep a repair only when it is better.

Take the faults in this order:
1. BODY: the place and the turn of the body, then chest and hips. A leg is often wrong only because the hips are.
2. HEAD: it looks where the head in the video looks, on every frame of a turn, and it does not lean to one side.
3. LEGS: they do not cross, go through each other or go into the belly. Left and right are the animal's own. Follow one leg through ten frames before you name it. The legs that my camera does not see count as much as the others.
4. WRISTS AND HOCKS: no corner at a right angle, and no paw folded into the leg. In a run or a swing they do fold, so compare with the video first.
5. PAWS: a paw that carries weight stands still. It does not slide, float, sink in, or stand on its tip. Take the first and the last frame on which it carries from the video, not from the rig.
6. SKIN: no spikes, and no skin pulled from the elbow to the belly. Repair the pose of the joint above it first.

Then build the rig in Maya and look at in_maya.jpg: the video, the rig on it, the front, the side and above.

You are done when the doctor reaches the numbers in AGENTS.md AND you see no fault yourself in compare.mp4. A clean list from the doctor is not enough.

Show me compare.mp4. Tell me what you repaired, what is still not clean and on which frames. Be honest about it.
```

## Step 3: Look at it yourself

Play `compare.mp4`, then go through it frame by frame. Look at one thing at a time:

- [ ] Paws on the ground do not slide, float or sink in
- [ ] Wrists and hocks bend in a curve, not in a corner
- [ ] Legs do not cross, also from the front and from above
- [ ] Nothing jumps from one frame to the next
- [ ] The head looks the same way as in the video
- [ ] The skin at the elbow and the belly stays smooth

Agents confuse left and right legs. Look twice where the legs pass each other.

## Step 4: Say what is still wrong

One part and one place in time. No technique needed:

```text
The front paw closest to the camera folds too much, around frame 85.
Repair only that, and show me before and after.
```

More examples:

- The back paws slide in the middle.
- The head does not turn far enough at the end.
- The skin under the elbow stretches when the leg goes back.

## What the agent does about it

| You see | It looks at first |
|---|---|
| A paw slides, floats or sinks in | `stands` on the first and the last frame that carry weight, with the paw marked on both |
| A wrist or a hock is a corner | Marks on that joint and on the paw, on two or three of the frames |
| Every wrist is a corner | The skin, not the motion: a new body has softer weights |
| Legs cross | Left and right swapped, then both paws marked on these frames |
| The head looks elsewhere | Nose, both ears and an eye, every second frame of the turn |
| Feet or head tremble | `still` on those frames, and fewer, better marks |
| Skin pulls or spikes | The joint above it, then the mesh |

The details and the commands are in [AGENTS.md](AGENTS.md).

## Without an agent

In step 4 of the window, press **Fix it for me**, or **Fix it by hand** to drag a paw, a wrist or the head to its place with pins. [MANUAL.md](MANUAL.md) explains both.

## The same result as somebody else

Take the same video, the same `animated.glb`, the same height and the same version of IZANAGI. If you can, also take their `marks.json`. The result comes very close, but it is not identical.

## When it is right

Press **This rig is right** in step 5. The next rig starts from there.

ActionMesh V2 is for non-commercial research, and other parts have their own licences. Read the licences in [MANUAL.md](MANUAL.md) before any paid work.
