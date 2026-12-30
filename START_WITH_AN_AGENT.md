# IZANAGI with an AI agent

IZANAGI works on its own. With an AI agent next to it you get more out of it, because the agent looks at every picture, sees what is wrong, and knows all the tools behind the buttons.

## What you need
- An agent that **runs on your computer** and can **look at pictures**: Claude Code, Codex, or one like them. A chat in the browser cannot do it.
- IZANAGI installed, and **Get IZANAGI ready** pressed once.
- Maya with Advanced Skeleton.
- A video: one animal or one person.

## Four steps
1. **Open IZANAGI in Maya** and choose your video.
2. Press **Work with an AI agent**, at the bottom of the window. The mission is copied, with the right folders in it, wherever you put IZANAGI.
3. **Paste it** to your agent and press Enter. That was the last button.
4. **Answer its questions.** They are simple, and there is always a picture with them:
   - At the start, everything it needs, in one message. Usually one thing is left for you: give a file to the website of ActionMesh V2, and save the result where the agent says.
   - *Is the mesh good? If not, tell me where: face, ears, body, legs, feet or tail.*
   - *Does it move like your video? If not, tell me where, and when.*

<img src="docs/agent_button.png" width="440" alt="The button at the bottom of the window">

The agent looks at the rig from the front, the side and above, on every frame, and repairs what it finds: legs that cross or go through each other, feet that slide or sink, bent wrists, a head or a chest that is turned the wrong way. Then it builds the rig in Maya and tells you what to check.

## How to answer
Speak to it like to an artist next to you. No technique, only what you see and where:
- *The face looks melted, the ears are fine.*
- *The left back paw slides in the middle.*
- *The head looks too far to the right at the end.*
- *The wrists bend too sharply.*
- Or just *yes*, or *do what you think is best.*

## Help it to a better result
- **A shot with turns, jumps or blur**, of an animal on four legs, is fine. Say: *use key poses.*
- **Short clips.** 3 to 6 seconds is best. Every round of repair takes a few minutes for a short clip, and about a quarter of an hour for 9 seconds.
- **You decide when it is good.** The first rig is a draft, the good one comes after two or three rounds. Then the agent asks you. Is only a small thing left? Say *build it now*, and set those keys yourself.
- When a rig is right, press **This rig is right** in step 5. The next one starts from there.
- **For paint or effects on your footage**, say at the end: *make it match the footage like a roto.* The rig then lies on the picture on every frame.
- **Optional: a 360 video.** Your shot is all that IZANAGI needs. If you also have a video where the camera goes around the same animal while it stands still, give it to the agent: the shape and the skin get better.

## Honest limits
- Agents confuse left and right legs. Watch the legs when they cross.
- Very fast parts and hidden parts are a guess. Expect to set some keys yourself.
- ActionMesh V2 runs on the website of Meta, so you do that step yourself. It is for non-commercial research only.
- Your agent uses your own plan or account, and this is a long job with many pictures.
- The agent may only ask Maya for one thing: build this rig. It does that in a new scene, never over one that is not saved.

## Without the button
Copy this as it is. Your agent finds IZANAGI by itself, in Downloads, in Documents or on another drive.

```
You are my rigging partner. Turn my video into a rigged, animated character in Maya with IZANAGI. You do the work, I only want to answer simple questions.

My video: ask me which one, if I did not name it.
IZANAGI: find its folder yourself. The file izanagi.mod names it. It is in my Documents folder, in maya/modules (look in OneDrive too). Is it not there, or is the folder gone? Then IZANAGI is not installed, or it was moved: tell me to drag install.py from the IZANAGI folder into Maya.

1. Read AGENTS.md in the IZANAGI folder, from the first line to the last, before you start anything.
2. Run the helper: tools/agent.py in that folder. It says what is installed and what is missing.
3. Look at my video, cut my animal out of it, and check that cut. Then write me ONE message: what you see, which route you take, everything that you need from me, and roughly how long it will take, all at once. Is my clip longer than 6 seconds? Then offer me to start with its best 3 to 6 seconds: that is a lot faster. After that, work alone.
4. After every step, open the picture that the step made, at full size, and judge it yourself. A step is done when the picture is right, not when the program has ended. Is it wrong? Say what is wrong, correct it with the tools, look again.
5. Show me the mesh, large, and ask me: "Is the mesh good? If not, tell me where: face, ears, body, legs, feet or tail." Say first what you see yourself. I answer in my own words, you find out how to repair it.
6. Make the rig. Then run the doctor on it, and repair what it finds, worst first, one after the other: legs that cross or go through each other, feet that slide, sink or stand on their tip, bent wrists, the head and the chest in the wrong place or turned the wrong way, torn skin. Look at every fault in its picture before you touch it. Look at its film first from the front, from above and from the side that my video hides: one camera cannot see how far away a leg is, so repair what is wrong there before you polish what the camera sees. Run the doctor again after every repair. Do not stop at the first rig, but stop for me after three rounds, or after an hour, whichever comes first, even if small faults are left.
7. Show me the film with my video next to the rig, and ask me: "Does it move like your video? If not, tell me where, and when." Say with it what is still wrong, on which frames, and how long another round takes. I decide whether you go on or stop.
8. Open Maya yourself and build it there as soon as I have seen the film, also when you go on repairing after that: then I have a rig in my hands already, and you build it again at the end. Compare its pictures with my video, from the front, the side and above.
9. At the end tell me where the scene is, what I should check with my own eyes and how, and which frames still need my hand. Be honest about it.

When it is my turn, tell me exactly what to do, step by step: which file, which button, and what I will see then. Never ask me about a technique. Never ask twice.
Do not upload my video, and do not pay for anything, without asking me first. Do not touch a scene that I have open in Maya.
```

## If you use it often
Copy the folder `skills/izanagi` to the skills of your agent, for Claude Code that is `.claude/skills` in your user folder. From then on *rig this video with IZANAGI* is enough, in any folder.
