<!-- esasim: cover -->
![Holodeck](assets/cover.jpg)
<!-- /esasim: cover -->

<div align="center">

<!-- Banner: the project's cover shows above; to use another picture, upload banner.png under Data › Readme pictures. -->

# Holodeck

**Build your own 3D worlds with your AI Assistant, then invite your friends to explore them with you: from the browser, with a VR headset, or with a mouse, 3D mouse or gamepad.**

![type](https://img.shields.io/badge/type-VR%20%26%203D%20worlds-blue) ![language](https://img.shields.io/badge/language-JavaScript%20%C2%B7%20Python-3776AB) ![runs on](https://img.shields.io/badge/runs%20on-browser%20%28WebGL%20%C2%B7%20WebXR%29%20%7C%20worker-6f42c1) ![physics](https://img.shields.io/badge/physics-WebGPU-orange) [![made with](https://img.shields.io/badge/made%20with-EsaSim-0b7285)](https://esacode.com/)

</div>

## Overview

The Holodeck is one engine (the view block **Holodeck VR world**, `ws-holodeck-vr-world`) and any number of worlds. You open the flow's **View**, pick a world from the cards of your worlds, and walk in. Your AI Assistant is there with you: drop a pin, tell it what to build, and the model appears a few seconds later. When the world is ready, send an invite link and your friends join you to explore it. Everyone in the room sees everyone else, hears them, and sees the world change live: a file changed in the project's assets reaches every page within seconds, with no reload.

| World | What it is |
|---|---|
| **world-1 · The Desert Apples** | A Moorish hall in the desert at sunset, with a fountain, a chandelier and an apple garden. A portal leads to the caves. |
| **world-2 · The caves** | A cave lit by 20 torches, with wet rock, dripping water and echoes. Portals lead back, and on to the empty world. |
| **world-3 · Empty world** | A black, open space, ready for whatever you build next. A portal leads back to the caves. |

What it shows:

- **Building with your AI Assistant.** Drop a pin, say *"an arch 3 m tall at P1"*, and the model appears a few seconds later. You can grab, scale and throw it, and physics runs on the graphics card.
- **Exploring with friends.** Guests join from an invite link, without an account. They choose their body when they arrive, follow you from world to world, talk over their microphone and write in the chat.
- **An assistant in the room.** The AI Assistant follows you from world to world in its own body and voice, sees where you are and what you point at, and answers in the chat and out loud.

## Flows

- **Holodeck** (309): the Holodeck itself. Open its **View** to enter. It has two blocks:
  - **Holodeck VR world**, the engine, in your browser;
  - **World host**, on a worker: your presence and pins for the AI Assistant (the log it reads), and the behaviour scripts.

## What you need

- **A browser:** Chrome or Edge on a PC with a decent graphics card (a recent dedicated GPU or a good integrated one, 8 GB of memory, a fast connection).
- **For VR:** a headset with an OpenXR runtime (Quest Link, Rift, SteamVR). Open the page on the PC the headset is connected to, or in the headset's own browser.
- **Optional inputs:**
  - a gamepad (it must be paired with the computer first);
  - a 3D mouse (3Dconnexion);
  - a microphone for voice chat.
- **A worker for the World host** (Project › Compute), so the AI Assistant can see where you are.

## How to run it

1. Under **Compute**, check that a worker is available for the World host.
2. Open **Holodeck** and switch to **View**.
3. The first time, choose your body (arrows, then **Enter**); after that the Holodeck remembers it (change it any time under **Settings › Your body**). Then pick a world from the cards of your worlds, or start a new one; the globe button (top right) brings the cards back from any world. With a headset, press **Enter VR**.
4. Press **Start session** (or the wrist panel's button in VR). The AI Assistant can then see where you are, look and point.
5. To build, drop a pin and tell the AI Assistant what to make there, in the chat's **AI Assistant** tab.
6. To invite friends, open the **People** panel (left edge) and press **Invite guest**. The guest opens the link, picks a name and a body, and appears next to you.

### Controls

| | |
|---|---|
| **VR** | Grip: grab, or with both hands move, turn and **scale** · trigger: press a menu button, drop a pin, remove a pin · A/X: static ↔ physical · B/Y: ping the AI Assistant · left stick: walk, click for the wrist panel · right stick: snap turn, push or pull a far-grabbed object, click for a test cube |
| **Gamepad** | Left stick: walk (press: run) · right stick: look · LT/RT: down/up · A: pin · B: remove pin · RB: grab · X: static ↔ physical · Y: ping the AI Assistant · LB: test cube · Start: save · Back: worlds |
| **3D mouse** | Press **3D mouse** once to connect it · push or pull the cap: walk · lift or press: up and down · twist: turn · tilt: look · left button: pin · right button: grab |
| **Mouse and keys** | Drag: look · WASD: walk · Space: jump · click: pin · drag an object: move it (Shift: height, wheel: turn) · **V**: first person ↔ camera (director) view · **G**: editor ↔ player mode · right-click: menu (pins, **Materials…**) |

## The engine

**Rendering.** three.js with WebGL and WebXR, with glow (bloom), light shafts, reflection probes and shadows, floors that mirror the room, and a second renderer for the director camera.

**Physics.** Each model is sampled into spheres that hug its surface. WebGPU compute shaders handle contacts and move the bodies; where WebGPU is missing, the same solver runs on the processor. An object you hold follows your hand with no lag.

**Live files.** A world's files are watched. A changed `scene.json`, `lighting.json`, `claude.json` or `world.js` takes over on every page within seconds.

**Walking.** Every world is walked in:

- the surfaces of the objects in `walk.collide` are the ground and the walls;
- steps up to 45 cm are climbed, and ledges from 40 cm to 1.3 m are climbed over;
- you can jump and fall, and come back at `respawn`.

**Editor mode** (G) flies you through walls; **player mode** walks. The AI Assistant walks with motion-captured steps, foot by foot, on the floor and on stairs.

**Bodies** (`avatars/`). You choose your body the first time you come in, and the Holodeck keeps it for the next times; change it under **Settings › Your body**. Guests choose theirs each time they join. Skeletons are matched to Mixamo's bone names: Mixamo, Character Creator and plainly named rigs all work. `avatars/avatars.json` gives each body its name, credit, materials and style of motion.

**The AI Assistant.** Each world's `worlds/<world>/claude.json` describes it there:

- `"name"`: the name shown over its head and in the chat (default *AI Assistant*);
- `"avatar"`: a body from the project's files (default the robot, `models/AI Assistant.glb`);
- `"voice"`: `"F1"` to `"F5"` or `"M1"` to `"M5"` for a neural voice made in the browser (`TTS/`), or a browser voice;
- `"say"`: a line to say out loud, into the chat and over its head.

In **Settings › Assistant** its voice can be turned off, so it only writes in the chat.

## What lives where

| Path | What it holds |
|---|---|
| `worlds/<world>/scene.json` | What is in a world, its pins, its director camera and where you arrive |
| `worlds/<world>/lighting.json` | Sun, sky, glow, light shafts, echo and music |
| `worlds/<world>/world.js` | A world's own behaviour (torches, water, the cave painting...) |
| `worlds/<world>/claude.json` | The AI Assistant in that world |
| `models/*.model.json` | Models made of parts; `materials/` and `textures/` are their surfaces |
| `avatars/`, `animations/` | People's bodies and their movements |
| `holodeck/motion/` | The motion-capture data the walking uses |
| `TTS/` | The neural voices |
| `behaviours/*.py` | Optional scripts the World host runs during a session |

## The worlds

### world-1 · The Desert Apples

A marble hall with glass domes in the desert at sunset: a tiered Moorish fountain, a crystal chandelier, columns, glazed urns and two round planters with apple trees. Sun shafts come through the windows, the hall echoes, and soft music plays. The portal outside the main door leads to the caves.

### world-2 · The caves

A cave lit by 20 flickering torches, with wet rock that shines, dripping water, echoes and the esacode logo painted on the great wall. Fall into the pit and you are brought back up to the deck after a while. One portal leads back to The Desert Apples, another to the empty world.

### world-3 · Empty world

A black, open space with a floor to stand on and a portal back to the caves: a blank page for the next world you build with your AI Assistant.

## What you get

- **On the View page:** the Holodeck itself, the cards of your worlds (each with a picture), and your guests' links.
- **In the assets:** saved worlds (`worlds/`) and the session's files in `holodeck/` (chat, photos and looks for the AI Assistant).

## Credits and licences

- three.js, FBXLoader and fflate: MIT.
- **Motion clips** (`animations/`): Mixamo (Adobe), used under the Mixamo terms, in projects only.
- **Walking motion** (`holodeck/motion/`): the 100STYLE dataset (Mason et al., 2022), CC BY 4.0.
- **AI Assistant:** its body, "R.E.P.O 'Realistic' Character" by Tijmen Zwaneveld, CC BY 4.0.
- **People's bodies:**
  - the soldier and the robot by DJMaesen, CC BY 4.0;
  - the bot and the cyber girl by OSCAR CREATIVO, CC BY 4.0;
  - the anime girl by agra_aoe, CC BY 4.0;
  - the zombie by Mehdi Shahsavan, CC BY 4.0;
  - every body's own credit: `avatars/avatars.json`.

  All from Sketchfab, slimmed and, where needed, rigged with Mixamo.
- **Models:** the cave by Exima113 (Sketchfab).
- **Sounds and pictures:**
  - footsteps recorded by Erdie (freesound.org/s/41579), CC BY 3.0;
  - background music of The Desert Apples: `soundtracks/Track_39_65BPM_G-major.mp3`;
  - stone textures: `textures/stone/stone-credits.json`;
  - camel paintings: generated (`paintings/generation.json`).

## Notes

**Known issues**

- **The first seconds after loading** can have a few pauses while shaders and models are built for the first time.
- **Weak machines** load slowly and drop frames.
- **The gamepad** works once the computer sees it. A Bluetooth pad must be paired in Windows first.

**Troubleshooting**

| Symptom | What to do |
|---|---|
| The AI Assistant does not react to where you are | Press **Start session**, and check that a worker is available under **Compute** |
| A guest sees only the loading spinner | Send a fresh invite from the **People** panel |
| A guest's scene looks dark | Ask them to reload the page |
| No music in The Desert Apples | Turn on the music button (top right) |

---

<sub>Built with EsaSim · three.js · WebXR · Build worlds with your AI Assistant, explore them with your friends</sub>

<!-- esasim: files of the project -->

---

An [EsaSim](https://esacode.com/) project of the workspace Gianluca De Novi's workspace (vr).

### Blueprints in this repository

- [Holodeck](blueprints/holodeck.json) · 2 blocks · version 12

### Workspace blocks it uses

- [Holodeck world host](blocks/ws-holodeck-world-host) · version 2
- [Holodeck VR world](blocks/ws-holodeck-vr-world) · version 13

### Assets

The files the project's views draw with (3D models, textures, sounds), in [assets/](assets/); the large ones are files of the release `esasim-files`:

- [TTS/F1.json](assets/TTS/F1.json) · 285 KB
- [TTS/F2.json](assets/TTS/F2.json) · 286 KB
- [TTS/F3.json](assets/TTS/F3.json) · 284 KB
- [TTS/F4.json](assets/TTS/F4.json) · 285 KB
- [TTS/F5.json](assets/TTS/F5.json) · 285 KB
- [TTS/M1.json](assets/TTS/M1.json) · 285 KB
- [TTS/M2.json](assets/TTS/M2.json) · 285 KB
- [TTS/M3.json](assets/TTS/M3.json) · 283 KB
- [TTS/M4.json](assets/TTS/M4.json) · 285 KB
- [TTS/M5.json](assets/TTS/M5.json) · 285 KB
- [TTS/duration_predictor.onnx](assets/TTS/duration_predictor.onnx) · 3.5 MB
- `TTS/text_encoder.onnx` (release file asset--TTS--text_encoder.onnx) · 35 MB
- [TTS/tts.json](assets/TTS/tts.json) · 8.1 KB
- [TTS/unicode_indexer.json](assets/TTS/unicode_indexer.json) · 271 KB
- `TTS/vector_estimator.onnx.part1` (release file asset--TTS--vector_estimator.onnx.part1) · 95 MB
- `TTS/vector_estimator.onnx.part2` (release file asset--TTS--vector_estimator.onnx.part2) · 95 MB
- `TTS/vector_estimator.onnx.part3` (release file asset--TTS--vector_estimator.onnx.part3) · 55 MB
- `TTS/vocoder.onnx` (release file asset--TTS--vocoder.onnx) · 97 MB
- [animations/Ascending Stairs.fbx](assets/animations/Ascending%20Stairs.fbx) · 407 KB
- [animations/Breathing Idle.fbx](assets/animations/Breathing%20Idle.fbx) · 1.1 MB
- [animations/Clapping.fbx](assets/animations/Clapping.fbx) · 310 KB
- [animations/Climbing.fbx](assets/animations/Climbing.fbx) · 483 KB
- [animations/Cross Punch.fbx](assets/animations/Cross%20Punch.fbx) · 373 KB
- [animations/Crouch Idle.fbx](assets/animations/Crouch%20Idle.fbx) · 359 KB
- [animations/Crouched Walking.fbx](assets/animations/Crouched%20Walking.fbx) · 303 KB
- [animations/Descending Stairs.fbx](assets/animations/Descending%20Stairs.fbx) · 357 KB
- [animations/Falling Idle.fbx](assets/animations/Falling%20Idle.fbx) · 326 KB
- [animations/Falling To Landing.fbx](assets/animations/Falling%20To%20Landing.fbx) · 359 KB
- [animations/Jump.fbx](assets/animations/Jump.fbx) · 544 KB
- [animations/Kicking.fbx](assets/animations/Kicking.fbx) · 383 KB
- [animations/Left Strafe Walk.fbx](assets/animations/Left%20Strafe%20Walk.fbx) · 359 KB
- [animations/Left Turn 90.fbx](assets/animations/Left%20Turn%2090.fbx) · 357 KB
- [animations/Pushing.fbx](assets/animations/Pushing.fbx) · 583 KB
- [animations/Right Strafe Walk.fbx](assets/animations/Right%20Strafe%20Walk.fbx) · 359 KB
- [animations/Right Turn.fbx](assets/animations/Right%20Turn.fbx) · 317 KB
- [animations/Running.fbx](assets/animations/Running.fbx) · 332 KB
- [animations/Sit To Stand.fbx](assets/animations/Sit%20To%20Stand.fbx) · 450 KB
- [animations/Sitting Idle.fbx](assets/animations/Sitting%20Idle.fbx) · 471 KB
- [animations/Stand To Sit.fbx](assets/animations/Stand%20To%20Sit.fbx) · 444 KB
- [animations/Talking.fbx](assets/animations/Talking.fbx) · 628 KB
- [animations/Talking1.fbx](assets/animations/Talking1.fbx) · 688 KB
- [animations/Talking2.fbx](assets/animations/Talking2.fbx) · 573 KB
- [animations/Walking Backwards.fbx](assets/animations/Walking%20Backwards.fbx) · 375 KB
- [animations/Walking.fbx](assets/animations/Walking.fbx) · 363 KB
- [animations/WalkingM.fbx](assets/animations/WalkingM.fbx) · 368 KB
- [animations/Waving.fbx](assets/animations/Waving.fbx) · 7.6 MB
- [avatars/avatars.json](assets/avatars/avatars.json) · 8.8 KB
- [avatars/becca.glb](assets/avatars/becca.glb) · 3.6 MB
- [avatars/btw_for_mixamo.fbx](assets/avatars/btw_for_mixamo.fbx) · 3.8 MB
- [avatars/chrome_man.glb](assets/avatars/chrome_man.glb) · 2.7 MB
- [avatars/cy_for_mixamo.fbx](assets/avatars/cy_for_mixamo.fbx) · 7.6 MB
- [avatars/cyborg_g8.glb](assets/avatars/cyborg_g8.glb) · 3.5 MB
- [avatars/eidos.glb](assets/avatars/eidos.glb) · 3.3 MB
- [avatars/freddy.glb](assets/avatars/freddy.glb) · 1.7 MB
- [avatars/girl.glb](assets/avatars/girl.glb) · 6.8 MB
- [avatars/hb_for_mixamo.fbx](assets/avatars/hb_for_mixamo.fbx) · 6.3 MB
- [avatars/jason.glb](assets/avatars/jason.glb) · 3.0 MB
- [avatars/maldraven.glb](assets/avatars/maldraven.glb) · 3.4 MB
- [avatars/nexmora.glb](assets/avatars/nexmora.glb) · 2.1 MB
- [avatars/rita.glb](assets/avatars/rita.glb) · 3.3 MB
- and 145 more

Keys pasted in blocks (secret settings) are not saved here, nor are the team and the results of runs.
