// The Desert Apples: this world's own logic. It runs only while someone is in this world, and a change to this
// file takes over live (no reload). Everything else about the world is data: scene.json (what is where),
// lighting.json (sun, sky, glow, light shafts, echo in the hall, music).
//
// w: THREE, scene, world {slug, name}, object(id), objects(), rig, head(), time, note(text),
//    lighting(), light(patch), state, add(object3d), remove(object3d)
return {
  enter: function (w) {
    w.state.inHall = null;
  },
  frame: function (dt, w) {
    // (nothing yet: the hall's echo and the music are handled by lighting.json)
  },
  leave: function (w) {
  }
};
