# Holodeck material library

One file per material: `materials/<id>.material.json`, kind `esasim.material/1`. A model part uses it with `"material": "<id>"`. The part's `color` tints the material, unless the material has `own: true`; then `tint` is used.

Every world in this project can use every material here. When a file changes, objects already in the world pick up the change.

## Fields
- `name`: a human name for the material.
- `generator`: a procedural pattern, drawn in the browser. Choose one of `marble`, `tiles`, `glazed`, `brushed`, `noise`, `fibres`, `blades`, `leaf` or `ripples`.
  - `params`: settings for the generator. Colours are `#hex` values.
  - `marble`: `base`, `vein`, `veins`, `sharpness`, `seed`, `rough_min`.
  - `tiles`: `count`, `joint`, `joint_color`, `alternate`, `variation`, `bevel`, plus `face` and `face_params`, which give the generator for the tile faces.
  - `glazed`: `color`, `wobble`, `crackle`, `rough`.
  - `brushed`: `color`, `streaks`, `rough`.
  - `noise`: `a`, `b`, `scale`, `fine`, `stretch`, `rough`.
  - `fibres`: `a`, `b`, `rings`, `rough`.
  - `blades`: `a`, `b`, `rough`.
- `maps`: pictures to use instead of a generator, as asset paths. Keys are `color`, `normal`, `roughness` and `metalness`, for example `textures/oak_color.jpg`.
- `size`: how many metres one repeat of the texture covers in the world.
- `resolution`: the texture size in pixels for generators, up to 2048.
- `bump`: the strength of the generated normal map.
- `normalScale`: the strength of a picture normal map.
- Shading: `color`, `roughness`, `metalness`, `clearcoat`, `clearcoatRoughness`, `sheen`, `sheenColor`, `transmission`, `thickness`, `ior`, `opacity`, `emissive`, `emissiveIntensity`, `envMapIntensity`, `depthWrite`, `shadows` (true or false) and `side` ("front" or "double").
- `glsl`: shader code that runs per pixel after lighting inputs are set. It can change `diffuseColor`, `roughnessFactor`, `metalnessFactor` and `totalEmissiveRadiance`. It can read `holoUv` (the texture coordinates) and `holoTime` (seconds).

A part can also set `"light": {"color", "intensity", "distance"}`, which makes it a lamp.
