# Holodeck world host

Runs beside the Holodeck VR world while you are in it: logs where you are for the AI Assistant and runs the behaviour scripts

Wire its Live telemetry into the Holodeck VR world's Live input. The log lines PRESENCE, EVENT, PINS and WORLD are what the AI Assistant reads to know where you are and what you point at. Behaviour scripts are the project's behaviours/*.py assets (the view sends them when they change): def tick(world, dt), def on_event(world, ev), def setup(world); world.push / velocity / move / color / set_static / say / pin / unpin / director.

An [EsaSim](https://esacode.com/) blueprint block: it runs on a worker, in Python (`backend.py`, `def run(ctx)`).

| | |
|---|---|
| Block | `ws-holodeck-world-host` · version 2 |
| Workspace | Gianluca De Novi's workspace |
| Author | Gianluca De Novi |
| Runs on | Any worker |

## Outputs

| Port | Type | Description |
|---|---|---|
| `session` Session | Files (json) | The last presence, objects and pins when the session ends |

## Settings

| Key | Type | Default | Description |
|---|---|---|---|
| `max_minutes` Session length (minutes) | number | `240` |  |
| `tick_hz` Behaviour ticks per second | number | `20` |  |
| `log_every_s` Log your presence every (s) | number | `2` |  |

## Use it in EsaSim

In a workspace, open **Projects > Blocks > New block**, choose this kind of block, copy the ports and settings above and paste the code; or ask an AI assistant connected to EsaSim (MCP) to create it from this folder.
