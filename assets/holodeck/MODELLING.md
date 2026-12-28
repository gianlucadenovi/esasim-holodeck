# Holodeck modelling kit

Models are `models/<name>.model.json` (kind `esasim.parts/1`). Each one is a list of **parts** (shapes) and **operators** (which repeat, move, mirror or combine parts). The browser builds the model and works out its collision shape from the same description.

## Settings and formulas
- `params`: the model's settings, with their defaults, for example `{"w": 4, "n": 5}`. A scene object can change them: `{"id": "arch-1", "model": "models/arch.model.json", "params": {"w": 6}}`.
- `vars`: values worked out from the params, in order, for example `{"half": "=w/2"}`.
- A formula is a string that starts with `=`, for example `"=w/2 + 0.1"` or `"=i%2 ? 0.3 : 0.5"`. Inside a path string, use `{...}`, for example `"M 0 0 L {w} 0"`.
- What a formula can use:
  - The operators `+ - * / % ^`, comparisons, `&& || !` and `?:`.
  - The functions `sin cos tan dsin dcos atan2 sqrt abs min max floor ceil round pow clamp lerp rad deg rand(seed)`, and the constant `pi`.
  - Inside operators, the loop values `i j k n t a r`.

## Shapes
Every shape takes `pos`, `rot` (degrees), `scale` (a number or `[x, y, z]`, where a negative value mirrors), `material` or `color` and friends, `collide` (true or false), `visible` (true or false), `shadows` (true or false), `light` (to make it a lamp) and `sound` (a looping sound from that spot: `"water"`, or `{"kind": "water", "volume": 1, "ref": 2.5, "rolloff": 1.5}`; it gets louder as you come near, and needs no file).

| shape | fields |
|---|---|
| box | `size`, `bevel` (rounds the edges) |
| sphere | `radius` |
| cylinder, cone | `radius`, `radiusTop`, `radiusBottom`, `height` |
| capsule | `radius`, `height` |
| torus | `radius`, `tube`, `arc` (degrees) |
| extrude | `outline` (2D), `holes` (a list of 2D shapes), `depth`, `bevel` |
| lathe | `profile` (2D: [r, y] points), `start`, `arc` (degrees) |
| sweep | `path` (3D) with `smooth` and `closed`, plus `radius` or `section` (2D) |
| csg | `base`, `union`, `subtract`, `intersect`: each a list of parts or operators, placed in the csg's own frame |
| terrain | `size` [w, d], `res`, `amp`, `scale_m`, `octaves`, `seed`, `flat` (a flat radius at the centre), or `heights` (a grid) |
| mesh | `v`, `f` |

### 2D shapes
Used for an outline, holes, a profile or a section:
- A list of points: `[[x, y], ...]`.
- An SVG path: `"M x y L x y H x V y Q cx cy x y C c1x c1y c2x c2y x y A rx ry rot large sweep x y Z"` (lower case means relative).
- `{"rect": [w, h], "radius": r, "center": [x, y]}`
- `{"circle": r, "center", "segments"}`
- `{"ngon": n, "r"}`
- `{"star": n, "r", "r2"}`
- `{"arch": [w, totalHeight], "center": [x, baseY]}`

### 3D paths
Used for a sweep or for `along`:
- A list of points: `[[x, y, z], ...]`, with `smooth` and `closed`.
- `{"circle": r, "center"}`, in the XZ plane.
- `{"helix": r, "pitch", "turns"}`
- `{"arc": r, "from": deg, "to": deg}`, in the XY plane.

## Operators
An entry with `op` instead of `shape`. Its children go in `items`.

| op | fields | loop values |
|---|---|---|
| group | `pos`, `rot`, `scale` | |
| array | `count`, `step` [x,y,z], `rot_step` [deg], `center` | `i`, `n`, `t` = i/(n-1) |
| grid | `count` [nx,ny,nz], `step`, `center` | `i`, `j`, `k` |
| radial | `count`, `radius`, `axis` (x, y or z), `start`, `arc` | `i`, `n`, `a` (degrees) |
| mirror | `axis` ('x', or a list such as ['x','z']), `keep` (whether to keep the original) | |
| along | `path`, `smooth`, `closed`, `count` or `spacing`, `align` | `i`, `t` |
| scatter | `count`, `area` [w,d] or `radius`, `seed`, `yaw`, `scale` [min,max], `min_dist` | `i`, `r` |
| use | `model` (another model), `params`, `pos`, `rot`, `scale` | |
| if | `test`, `items`, `else` | |

A model can carry its own materials in `"materials": {"id": {...}}`. These are used unless the project library has a material with the same id.

Static models with many parts are merged into one mesh per material, which keeps the frame rate high in VR. To turn this off, set `"merge": false`.

## Moving water
A material with `"flow": {"a": [u, v], "b": [u, v], "scale2": 1.4}` makes its normal map slide (a and b: texture tiles per second), so water ripples, streams or falls. Use it with a generator that makes a normal map, such as `ripples`.
