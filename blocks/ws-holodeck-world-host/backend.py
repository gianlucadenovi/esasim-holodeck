# ── EsaSim block ──────────────────────────────────────────────────────
# Holodeck world host (ws-holodeck-world-host) · version 2 · worker block, Python: def run(ctx)
# Runs beside the Holodeck VR world while you are in it: logs where you are for the AI Assistant and runs the behaviour scripts
# Workspace: Gianluca De Novi's workspace · Author: Gianluca De Novi
# Saved: 2026-12-28
#
# Inputs   ctx.inputs["id"] is a list of files: .path .name .size .read_text() .read_json()
#   (none)
# Outputs  ctx.output("id", "name.ext") is the path to write; ctx.write_json / ctx.write_text
#   session     Files (json)              Session · The last presence, objects and pins when the session ends
#   telemetry   Live telemetry            ctx.telemetry("channel", data) while it runs
# Settings ctx.params["key"]
#   max_minutes number    Session length (minutes) = 240
#   tick_hz     number    Behaviour ticks per second = 20
#   log_every_s number    Log your presence every (s) = 2
# Runs on  Any worker. Return a dict to fill the "result" output.
# EsaSim rewrites these lines from the block's definition each time it is saved: change the definition, not them.
# ── end of EsaSim block header ────────────────────────────────────────

"""World host of the VR build space.

Runs on a worker while you are in the world. The view (your headset or browser) sends it, a few times a second,
where you are, where you look and point, your hands, the pins and the objects' poses; it keeps the latest of each,
prints them to the run's log (where the AI Assistant reads them: lines that start with PRESENCE, EVENT, PINS, WORLD) and runs
the behaviour scripts of the project (behaviours/*.py, sent by the view whenever they change), whose commands go back
to the view on the live telemetry channel "cmd".

A behaviour script:

    def setup(world): ...                 # once, when the script is (re)loaded
    def tick(world, dt): ...              # tick_hz times a second
    def on_event(world, ev): ...          # a pin, a grab, a release, a ping...

world.objects   {id: Obj(id, model, base, yaw_deg, q, scale, dynamic, held, moving, tags)}
world.user      the latest presence (head, hands, looking_at, ...), or {}
world.pins      {label: [x, y, z]}
world.t         seconds since the session started
world.memory    a dict the script keeps between ticks
world.push(id, [dvx, dvy, dvz])    adds velocity to a physical object
world.velocity(id, v, w=None)      sets its velocity (and spin)
world.move(id, [x, y, z], yaw=None)   puts its base there
world.color(id, "#rrggbb")         repaints it
world.set_static(id, True|False)   static or physical
world.say(text)                    a line on your status panel
world.pin(label, [x, y, z]) / world.unpin(label)
world.director(mode=..., target=..., pos=..., ...)   the director camera
"""
import json
import time
import traceback


class Obj(dict):
    __getattr__ = dict.get


def _r(v, n=2):
    if isinstance(v, (list, tuple)):
        return [_r(x, n) for x in v]
    if isinstance(v, float):
        return round(v, n)
    if isinstance(v, dict):
        return {k: _r(x, n) for k, x in v.items()}
    return v


def run(ctx):
    max_min = float(ctx.params.get("max_minutes") or 240)
    hz = max(1.0, float(ctx.params.get("tick_hz") or 20))
    log_every = max(0.5, float(ctx.params.get("log_every_s") or 2))
    t0 = time.time()
    seq = [0]
    ops = []
    state = {"presence": {}, "objects": {}, "pins": {}, "events": 0, "last_ping": None}
    scripts = {}          # name -> {"code", "ns", "error", "memory"}

    def emit():
        if not ops:
            return
        seq[0] += 1
        ctx.telemetry("cmd", {"seq": seq[0], "ops": list(ops)})
        ops.clear()

    class World:
        def __init__(self):
            self.dt = 1.0 / hz
            self.memory = {}

        @property
        def t(self):
            return time.time() - t0

        @property
        def objects(self):
            return state["objects"]

        @property
        def user(self):
            return state["presence"]

        @property
        def pins(self):
            return state["pins"]

        def push(self, id, dv):
            ops.append({"op": "impulse", "id": id, "v": list(dv)})

        def velocity(self, id, v, w=None):
            o = {"op": "velocity", "id": id, "v": list(v)}
            if w is not None:
                o["w"] = list(w)
            ops.append(o)

        def move(self, id, pos, yaw=None):
            o = {"op": "move", "id": id, "pos": list(pos)}
            if yaw is not None:
                o["yaw"] = yaw
            ops.append(o)

        def color(self, id, color):
            ops.append({"op": "color", "id": id, "color": color})

        def set_static(self, id, static=True):
            ops.append({"op": "static" if static else "dynamic", "id": id})

        def say(self, text):
            ops.append({"op": "say", "text": str(text)[:200]})

        def pin(self, label, pos):
            ops.append({"op": "pin", "label": label, "pos": list(pos)})

        def unpin(self, label):
            ops.append({"op": "unpin", "label": label})

        def director(self, **kw):
            kw["op"] = "director"
            ops.append(kw)

    def world_for(name):
        w = World()
        w.memory = scripts[name]["memory"]
        return w

    def load_scripts(files):
        for name in list(scripts):
            if name not in files:
                del scripts[name]
                print("SCRIPT removed", name)
        for name, code in files.items():
            if name in scripts and scripts[name]["code"] == code:
                continue
            entry = {"code": code, "ns": {}, "error": None, "memory": {}}
            scripts[name] = entry
            try:
                exec(compile(code, name, "exec"), entry["ns"])
                if callable(entry["ns"].get("setup")):
                    entry["ns"]["setup"](world_for(name))
                print("SCRIPT loaded", name)
            except Exception:
                entry["error"] = traceback.format_exc(limit=3)
                print("SCRIPT error", name, entry["error"])
                ops.append({"op": "say", "text": "Script %s: %s" % (name, entry["error"].strip().splitlines()[-1][:120])})

    def call(name, fn, *args):
        entry = scripts[name]
        if entry["error"] or not callable(entry["ns"].get(fn)):
            return
        try:
            entry["ns"][fn](world_for(name), *args)
        except Exception:
            entry["error"] = traceback.format_exc(limit=3)
            print("SCRIPT error", name, entry["error"])
            ops.append({"op": "say", "text": "Script %s stopped: %s" % (name, entry["error"].strip().splitlines()[-1][:120])})

    def presence_line(p):
        if not p:
            return None
        hands = p.get("hands") or {}
        short = {
            "world": p.get("world"),
            "menu": p.get("menu"),
            "mode": p.get("mode"),
            "head": (p.get("head") or {}).get("pos"),
            "yaw": (p.get("head") or {}).get("yaw_deg"),
            "pitch": (p.get("head") or {}).get("pitch_deg"),
            "looking_at": p.get("looking_at"),
            "left": hands.get("left"),
            "right": hands.get("right"),
            "mouse_on": p.get("mouse_on"),
            "director": p.get("director"),
            "claude": p.get("claude"),
        }
        return json.dumps(_r(short), separators=(",", ":"))

    ctx.telemetry("cmd", {"seq": 0, "ops": []})
    ops.append({"op": "say", "text": "World host connected: the AI Assistant can see where you are"})
    emit()
    print("SESSION started; waiting for the view")
    ctx.progress(1, "waiting for the view")

    last_log = 0.0
    last_line = None
    last_world_line = None
    last_tick = time.time()
    n_pres = 0
    while time.time() - t0 < max_min * 60:
        for m in ctx.messages("scripts"):
            load_scripts(m.get("data") or {})
        for m in ctx.messages("presence"):
            state["presence"] = m.get("data") or {}
            n_pres += 1
        for m in ctx.messages("markers"):
            pins = {p["label"]: p["pos"] for p in (m.get("data") or []) if isinstance(p, dict) and p.get("label")}
            if pins != state["pins"]:
                state["pins"] = pins
                print("PINS " + json.dumps(_r(pins), separators=(",", ":")))
        for m in ctx.messages("world"):
            d = m.get("data") or {}
            state["objects"] = {o["id"]: Obj(o) for o in d.get("objects", []) if isinstance(o, dict) and o.get("id")}
            line = json.dumps([[o["id"], _r(o.get("base")), o.get("yaw_deg"), o.get("scale"), "physical" if o.get("dynamic") else "static"] + (["held"] if o.get("held") else []) for o in d.get("objects", [])], separators=(",", ":"))
            if line != last_world_line:
                last_world_line = line
                print("WORLD " + str(d.get("world") or "lobby") + " " + line)
        for m in ctx.messages("event"):
            ev = m.get("data") or {}
            state["events"] += 1
            if ev.get("type") == "ping":
                state["last_ping"] = ev
            print("EVENT " + json.dumps(_r(ev), separators=(",", ":")))
            for name in list(scripts):
                call(name, "on_event", ev)

        now = time.time()
        dt = now - last_tick
        last_tick = now
        for name in list(scripts):
            call(name, "tick", dt)
        emit()

        if now - last_log >= log_every:
            line = presence_line(state["presence"])
            if line and line != last_line:
                print("PRESENCE " + line)
                last_line = line
                last_log = now
            ctx.progress(min(99, (now - t0) / (max_min * 60) * 100), "%d objects · %d pins · %d updates from you" % (len(state["objects"]), len(state["pins"]), n_pres))
        time.sleep(max(0.0, 1.0 / hz - (time.time() - now)))

    print("SESSION ended after %.0f minutes" % ((time.time() - t0) / 60))
    ctx.write_json("session", "session.json", {"presence": state["presence"], "objects": state["objects"], "pins": state["pins"], "events": state["events"]})
    return {"minutes": round((time.time() - t0) / 60, 1), "events": state["events"], "objects": len(state["objects"]), "pins": len(state["pins"])}

