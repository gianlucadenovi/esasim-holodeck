# Holodeck VR world

Step into an empty world with a VR headset (WebXR: Oculus Rift, Quest Link, SteamVR) or mouse and keys: grab, move, scale and throw what Claude builds, WebGPU physics in the browser, pins, a director

Press Enter VR (Chrome or Edge on the PC the headset is connected to) or explore with the mouse. Press Start session so Claude can see where you are, look and point (the World host block logs it). What is in the world comes from the project's assets: world/scene.json (objects, pins, director), models/*.model.json (models made of parts), world/claude.json (Claude's avatar), behaviours/*.py (scripts for the World host). Changes to those files appear within a few seconds, without reloading. Press ? in the view for the controls.

An [EsaSim](https://esacode.com/) blueprint block: a view that draws in the browser, in JavaScript (`frontend.js`, `function render(ctx)`).

| | |
|---|---|
| Block | `ws-holodeck-vr-world` · version 13 |
| Workspace | Gianluca De Novi's workspace |
| Author | Gianluca De Novi |

## Inputs

| Port | Type | Description |
|---|---|---|
| `live` Live (from the World host) | Stream | The World host's live telemetry: its commands on channel cmd Optional. |

## Settings

| Key | Type | Default | Description |
|---|---|---|---|
| `physics` Physics | select | `"auto"` | auto: on the graphics card with WebGPU, else on the processor |
| `substeps` Physics substeps per frame | number | `8` |  |
| `spacing` Collision particle spacing (m) | number | `0.08` | Smaller: more precise contacts, more work |
| `presence_hz` Presence updates per second | number | `4` |  |
| `refresh_s` Look for new assets every (s) | number | `3` |  |
| `move_speed` Walking speed (m/s) | number | `2` |  |
| `snap_turn_deg` Snap turn (deg) | number | `30` |  |
| `floor_size` Floor size (m) | number | `200` |  |
| `two_hand_scale` Scale with two hands | bool | `true` |  |
| `scene_file` Scene file | text | `"world/scene.json"` |  |
| `claude_file` Claude's avatar file | text | `"world/claude.json"` |  |

## Use it in EsaSim

In a workspace, open **Projects > Blocks > New block**, choose this kind of block, copy the ports and settings above and paste the code; or ask an AI assistant connected to EsaSim (MCP) to create it from this folder.
