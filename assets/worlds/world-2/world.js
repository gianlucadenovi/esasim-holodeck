// The caves: this world's own logic. It runs only while someone is in this world; a change to this file takes over
// live. Walking, walls and gravity come from scene.json ("walk"); this file adds what is special to the cave:
//  - the cave's surfaces take light (the model comes with its light painted in: it stays, and lights add to it),
//    with relief (lumps and grain) up close, and wet patches and streaks that shine and mirror the cave
//  - a flame on each of the torches, and the nearest of them light the walls, flickering
//  - the portals' light, the cave's only real light besides the torches: the nearer portal casts shadows
//  - the esacode logo painted big on the great wall of the hall, in white, by hand, long ago (where and how big:
//    painting.json, read live)
//  - your footsteps (the Holodeck's own, in every world) echoing in the cave, and water dripping here and there
//  - falling to the bottom of the pit: after a while you are brought back up to the deck
var S = 0.5;                                   // the cave's scale in scene.json (its coordinates below are already scaled)
var BOTTOM_Y = -42.5, WAIT_S = 6, DECK = [2.5, -5.57, -2.2];
var TORCHES = [[-6.942, -5.109, 9.555], [-4.522, -5.109, 10.813], [-2.546, 3.555, -7.425], [-0.017, -5.036, -6.928], [0.466, -5.036, -0.421],
  [0.976, 3.598, -5.271], [2.602, 3.542, -12.2], [4.322, 3.597, -4.144], [4.547, -5.036, -10.358], [4.73, 3.597, -0.928], [6.646, 3.56, -10.458],
  [7.75, 3.598, -5.65], [7.81, 3.542, -15.982], [9.113, 3.618, -11.471], [10.069, -5.036, -6.753], [10.202, -5.036, -12.776], [11.825, -5.036, -10.331],
  [12.68, -5.036, -18.084], [12.76, 3.616, -9.455], [14.564, -5.036, -9.246]];
var NLIGHTS = 6;                               // torches that light the walls at once: the nearest to you
// the painting: its place and size come from painting.json (these until it is read): centred where a look from
// FROM along DIR meets the cave wall; WIDTH in metres (its height follows); DEPTH: how far the rock may bulge or
// recede under it
var PAINT_FILE = 'worlds/world-2/painting.json';
var PAINT = { from: [31.0, 3.6, -11.69], dir: [1.0, 0.0, 0.0104], width: 6.0, depth: 2.2 };

// ---------------------------------------------------------------- the cave's surfaces: lit, with fine detail
var DETAIL_GLSL = [
  'varying vec3 vDW; varying vec3 vDN;',
  'uniform float uDS; uniform float uWet;',
  'float dh(vec3 p) { return fract(sin(dot(p, vec3(127.1, 311.7, 74.7))) * 43758.5453); }',
  'float dn(vec3 p) { vec3 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);',
  '  return mix(mix(mix(dh(i), dh(i + vec3(1,0,0)), f.x), mix(dh(i + vec3(0,1,0)), dh(i + vec3(1,1,0)), f.x), f.y),',
  '             mix(mix(dh(i + vec3(0,0,1)), dh(i + vec3(1,0,1)), f.x), mix(dh(i + vec3(0,1,1)), dh(i + vec3(1,1,1)), f.x), f.y), f.z); }',
  'float dfbm(vec3 p) { return dn(p) * 0.55 + dn(p * 2.13 + 7.1) * 0.3 + dn(p * 4.7 + 3.3) * 0.15; }',
  // the surface's relief at two sizes: lumps (about 30 cm) and grain (about 5 cm)
  'float relief(vec3 w) { return dfbm(w * 3.2) * 0.65 + dfbm(w * 17.0 + 11.0) * 0.35; }',
  // where it is wet: big damp patches, streaks running down the walls, wetter in the dark hollows
  'float wetness(vec3 w, vec3 n, float lum) {',
  '  float big = dn(w * 0.55 + 3.0) * 0.65 + dn(w * 1.3 + 9.0) * 0.35;',
  '  float wall = 1.0 - smoothstep(0.35, 0.8, abs(n.y));',
  '  float streak = dn(vec3(w.x * 3.5, w.y * 0.35, w.z * 3.5) + 5.0) * 0.7 + dn(vec3(w.x * 9.0, w.y * 0.8, w.z * 9.0)) * 0.3;',
  '  float floorPool = smoothstep(0.85, 0.97, n.y) * smoothstep(0.55, 0.75, dn(w * 0.9 + 21.0));',
  '  float wv = smoothstep(0.42, 0.68, big) * 0.75 + smoothstep(0.5, 0.75, streak) * wall * 0.9 + floorPool * 0.8;',
  '  return clamp(wv * mix(1.25, 0.6, lum) * uWet, 0.0, 1.0); }'
].join('\n');
function detailed(old, T, env) {
  var m = new T.MeshStandardMaterial({
    map: old.map || null, color: old.color ? old.color.clone() : new T.Color(1, 1, 1),
    emissive: new T.Color(1, 1, 1), emissiveMap: old.map || null, emissiveIntensity: old.map ? 0.78 : 0.4,   // (its painted light)
    roughness: 0.9, metalness: 0, envMap: env || null, envMapIntensity: 1.0,
    side: old.side, transparent: old.transparent, opacity: old.opacity, alphaTest: old.alphaTest || 0
  });
  if (!old.map) m.emissive.copy(m.color);
  m.userData.caveDetail = true;
  m.onBeforeCompile = function (sh) {
    sh.uniforms.uDS = { value: 0.55 };         // how deep the relief looks
    sh.uniforms.uWet = { value: 1.0 };          // how much of the cave is wet
    sh.vertexShader = 'varying vec3 vDW; varying vec3 vDN;\n' + sh.vertexShader.replace('#include <project_vertex>',
      '#include <project_vertex>\n  vDW = (modelMatrix * vec4(transformed, 1.0)).xyz; vDN = normalize(mat3(modelMatrix) * objectNormal);');
    sh.fragmentShader = DETAIL_GLSL + '\n' + sh.fragmentShader
      .replace('void main() {', 'void main() {\n  float dDetail = 0.5; float dWet = 0.0; float dRelief = 1.0;')
      .replace('#include <roughnessmap_fragment>', [
        '#include <roughnessmap_fragment>',
        '  { float lum = dot(diffuseColor.rgb, vec3(0.3, 0.59, 0.11)); vec3 wn = normalize(vDN); if (!gl_FrontFacing) wn = -wn;',
        '    dWet = wetness(vDW, wn, lum);',
        '    roughnessFactor = mix(roughnessFactor, 0.1, dWet);',             // (wet: glossy)
        '    diffuseColor.rgb *= mix(1.0, 0.62, dWet); }'                    // (and darker, as wet stone is)
      ].join('\n'))
      .replace('#include <normal_fragment_maps>', [
        '#include <normal_fragment_maps>',
        '  { vec3 nG = normal; float e = 0.012; float h0 = relief(vDW);',
        '    vec3 gr = vec3(relief(vDW + vec3(e, 0.0, 0.0)) - h0, relief(vDW + vec3(0.0, e, 0.0)) - h0, relief(vDW + vec3(0.0, 0.0, e)) - h0) / e;',
        '    vec3 gv = (viewMatrix * vec4(gr, 0.0)).xyz;',
        '    float fade = 1.0 - smoothstep(7.0, 22.0, length(vViewPosition));',      // (far away it would only shimmer)
        '    float k = uDS * fade * mix(1.0, 0.3, dWet) / 9.0;',                    // (water smooths it a little)
        '    normal = normalize(normal - k * (gv - dot(gv, normal) * normal));',
        '    vec3 upV = normalize((viewMatrix * vec4(0.0, 1.0, 0.0, 0.0)).xyz);',
        '    dRelief = clamp(1.0 + 1.6 * dot(normal - nG, upV) + 0.25 * (dot(normal, nG) - 1.0), 0.5, 1.4);',   // (the painted light follows the relief too)
        '    dDetail = mix(0.5, h0, fade); }'
      ].join('\n'))
      .replace('#include <emissivemap_fragment>', '#include <emissivemap_fragment>\n  { float dk = mix(0.72, 1.12, smoothstep(0.3, 0.7, dDetail)) * dRelief * mix(1.0, 0.7, dWet); totalEmissiveRadiance *= dk; }')
      .replace('#include <lights_fragment_maps>', '#include <lights_fragment_maps>\n  radiance *= mix(0.05, 0.95, dWet);');   // (reflections: in the wet, hardly on dry rock)
  };
  m.customProgramCacheKey = function () { return 'cave-detail-2'; };
  return m;
}
// the cave model's triangles each have their own flat normal, so the rock looks cut into facets. Smooth normals:
// at each corner, the average of the faces meeting there that turn less than CREASE from it (rock: smooth; the
// edges of planks and beams: still sharp)
var CREASE = 55;
function smoothed(geo, T) {
  if (geo.userData.caveSmooth) return geo;
  var g = geo.index ? geo.toNonIndexed() : geo.clone(), P = g.attributes.position, n = P.count, nf = n / 3;
  var fn = new Float32Array(nf * 3), a = new T.Vector3(), b = new T.Vector3(), c = new T.Vector3(), e1 = new T.Vector3(), e2 = new T.Vector3();
  for (var f = 0; f < nf; f++) {                 // each face's normal, as long as its area (big faces count more)
    a.fromBufferAttribute(P, f * 3); b.fromBufferAttribute(P, f * 3 + 1); c.fromBufferAttribute(P, f * 3 + 2);
    e1.subVectors(b, a); e2.subVectors(c, a); e1.cross(e2); fn[f * 3] = e1.x; fn[f * 3 + 1] = e1.y; fn[f * 3 + 2] = e1.z;
  }
  var byPos = {}, q = 1e4;
  for (var i = 0; i < n; i++) { var k = Math.round(P.getX(i) * q) + ',' + Math.round(P.getY(i) * q) + ',' + Math.round(P.getZ(i) * q); (byPos[k] || (byPos[k] = [])).push(i); }
  var out = new Float32Array(n * 3), cosT = Math.cos(CREASE * Math.PI / 180);
  Object.keys(byPos).forEach(function (k) {
    var vs = byPos[k];
    vs.forEach(function (i) {
      var f0 = (i / 3) | 0, x0 = fn[f0 * 3], y0 = fn[f0 * 3 + 1], z0 = fn[f0 * 3 + 2], l0 = Math.hypot(x0, y0, z0) || 1, sx = 0, sy = 0, sz = 0;
      vs.forEach(function (j) {
        var f1 = (j / 3) | 0, x1 = fn[f1 * 3], y1 = fn[f1 * 3 + 1], z1 = fn[f1 * 3 + 2], l1 = Math.hypot(x1, y1, z1) || 1;
        var d = (x0 * x1 + y0 * y1 + z0 * z1) / (l0 * l1);
        if (Math.abs(d) >= cosT) { var sg = d < 0 ? -1 : 1; sx += x1 * sg; sy += y1 * sg; sz += z1 * sg; }   // (a face wound the other way still counts)
      });
      var L = Math.hypot(sx, sy, sz) || 1, on = g.attributes.normal, keep = on ? (on.getX(i) * sx + on.getY(i) * sy + on.getZ(i) * sz < 0 ? -1 : 1) : 1;
      out[i * 3] = sx / L * keep; out[i * 3 + 1] = sy / L * keep; out[i * 3 + 2] = sz / L * keep;   // (facing the way the model's own normal did)
    });
  });
  g.setAttribute('normal', new T.BufferAttribute(out, 3));
  g.userData.caveSmooth = true; g.computeBoundingSphere(); g.computeBoundingBox();
  return g;
}
function lightUp(root, st, T) {
  st.swapped = [];
  root.traverse(function (o) {
    if (!o.isMesh || !o.material || Array.isArray(o.material) || o.material.userData.caveDetail) return;
    var nm = detailed(o.material, T, st.env ? st.env.texture : null), og = o.geometry, ng = og;
    try { ng = smoothed(og, T); } catch (e) { ng = og; }
    st.swapped.push([o, o.material, nm, og, ng]); o.material = nm; o.geometry = ng;
    o.castShadow = true; o.receiveShadow = true;
  });
  st.caveRoot = root;
}
function putBack(st) {
  (st.swapped || []).forEach(function (x) { if (x[0].material === x[2]) x[0].material = x[1]; x[2].dispose(); if (x[4] !== x[3] && x[0].geometry === x[4]) { x[0].geometry = x[3]; x[4].dispose(); } });
  st.swapped = []; st.caveRoot = null;
}

// ---------------------------------------------------------------- the painting: the esacode logo, put on the rock by
// hand in white paint long ago. Its picture is painted here, stroke by stroke: each stroke a brush of bristles whose
// paint runs out along it, its line wandering, its width breathing; the hexagon's six sides each a stroke of their
// own (corners that overshoot or fall short), the bars dabbed in; then the paint flaked with age, and a few drips
function paintLogo(seed) {
  var S2 = 2, PAD = 70, W = 449 * S2 + PAD * 2, H = 512 * S2 + PAD * 2;
  var cv = document.createElement('canvas'); cv.width = W; cv.height = H;
  var g = cv.getContext('2d');
  var rs = seed || 7; function rnd() { rs = (rs * 16807) % 2147483647; return (rs - 1) / 2147483646; }
  function wob(amp, freq) { var ph = [rnd() * 6.3, rnd() * 6.3, rnd() * 6.3], f = [freq, freq * 2.3, freq * 5.1];
    return function (s) { return amp * (Math.sin(s * f[0] + ph[0]) * 0.6 + Math.sin(s * f[1] + ph[1]) * 0.3 + Math.sin(s * f[2] + ph[2]) * 0.1); }; }
  var P = function (x, y) { return [PAD + x * S2, PAD + y * S2]; };
  function stroke(pts, width, opt) {
    opt = opt || {};
    var path = [], L = 0;
    for (var i = 0; i < pts.length - 1; i++) {
      var a = pts[i], b = pts[i + 1], d = Math.hypot(b[0] - a[0], b[1] - a[1]), n = Math.max(1, Math.ceil(d / 1.5));
      for (var k = 0; k < n; k++) { var t = k / n; path.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, L + d * t]); }
      L += d;
    }
    path.push([pts[pts.length - 1][0], pts[pts.length - 1][1], L]);
    var drift = wob(opt.drift == null ? 5 : opt.drift, 0.012), wdt = wob(0.16, 0.02), nb = Math.round(width / 2.2);
    var load = [], dry = [], j;
    for (j = 0; j < nb; j++) { load.push(0.75 + rnd() * 0.35); dry.push(0.25 + rnd() * 0.9); }
    for (var p = 0; p < path.length; p++) {
      var c = path[p], q = path[Math.min(path.length - 1, p + 1)], r = path[Math.max(0, p - 1)];
      var tx = q[0] - r[0], ty = q[1] - r[1], tl = Math.hypot(tx, ty) || 1; tx /= tl; ty /= tl;
      var nx = -ty, ny = tx, u = c[2] / Math.max(L, 1);
      var taper = Math.min(1, (c[2] + 6) / 22, (L - c[2] + 6) / 26);
      var w = width * (1 + wdt(c[2])) * (0.55 + 0.45 * taper), off = drift(c[2]);
      for (j = 0; j < nb; j++) {
        var f = (j + 0.5) / nb - 0.5, lv = load[j] * (1 - u * dry[j] * (opt.dryness || 0.6));
        if (rnd() > lv) continue;
        var x = c[0] + nx * (f * w + off) + (rnd() - 0.5) * 1.6, y = c[1] + ny * (f * w + off) + (rnd() - 0.5) * 1.6;
        g.globalAlpha = 0.18 + 0.3 * lv; g.beginPath(); g.arc(x, y, 1.3 + rnd() * 1.4, 0, 6.2832); g.fill();
      }
    }
  }
  g.fillStyle = '#f1ebdc';
  var R = 196, cx = 224.5, cy = 256, hex = [], i;
  for (i = 0; i < 6; i++) { var an = -Math.PI / 2 + i * Math.PI / 3; hex.push([cx + Math.cos(an) * R * 1.02, cy + Math.sin(an) * R * 1.165]); }
  for (i = 0; i < 6; i++) {
    var a = hex[i], b = hex[(i + 1) % 6], dx = b[0] - a[0], dy = b[1] - a[1];
    var e0 = (rnd() - 0.35) * 0.06, e1 = (rnd() - 0.35) * 0.06;
    var A = [a[0] - dx * e0, a[1] - dy * e0], B = [b[0] + dx * e1, b[1] + dy * e1];
    var mid = [(A[0] + B[0]) / 2 + (rnd() - 0.5) * 6, (A[1] + B[1]) / 2 + (rnd() - 0.5) * 6];
    stroke([P(A[0], A[1]), P(mid[0], mid[1]), P(B[0], B[1])], 31 * S2, { drift: 4 * S2, dryness: 0.55 });
    stroke([P(A[0], A[1]), P(mid[0], mid[1]), P(B[0], B[1])], 27 * S2, { drift: 3 * S2, dryness: 0.8 });
  }
  var bars = [[80, 214, 185], [235, 371, 185], [80, 214, 256], [235, 316, 256], [80, 214, 329], [235, 371, 329]];
  bars.forEach(function (bb) {
    var x0 = bb[0] + (rnd() - 0.5) * 5, x1 = bb[1] + (rnd() - 0.5) * 5, y = bb[2] + (rnd() - 0.5) * 3, tilt = (rnd() - 0.5) * 5;
    for (var k = 0; k < 3; k++) {
      var yy = y + (k - 1) * 12 + (rnd() - 0.5) * 3;
      stroke([P(x0 + 6 + rnd() * 4, yy - tilt / 2), P((x0 + x1) / 2, yy + (rnd() - 0.5) * 3), P(x1 - 6 - rnd() * 4, yy + tilt / 2)], 22 * S2, { drift: 2.5 * S2, dryness: 0.5 });
    }
  });
  var im = g.getImageData(0, 0, W, H), d = im.data;
  var grid = 48, cols = Math.ceil(W / grid) + 2, rows = Math.ceil(H / grid) + 2, lat = [];
  for (i = 0; i < cols * rows; i++) lat.push(rnd());
  function vn(x, y) { var gx = x / grid, gy = y / grid, ix = Math.floor(gx), iy = Math.floor(gy), fx = gx - ix, fy = gy - iy;
    fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy);
    var v = function (a, b) { return lat[(b % rows) * cols + (a % cols)]; };
    return v(ix, iy) * (1 - fx) * (1 - fy) + v(ix + 1, iy) * fx * (1 - fy) + v(ix, iy + 1) * (1 - fx) * fy + v(ix + 1, iy + 1) * fx * fy; }
  for (var y2 = 0; y2 < H; y2++) for (var x2 = 0; x2 < W; x2++) {
    var o = (y2 * W + x2) * 4; if (!d[o + 3]) continue;
    var flake = vn(x2 * 0.8, y2 * 0.8) * 0.45 + vn(x2 * 2.7 + 50, y2 * 2.7 + 50) * 0.33 + vn(x2 * 8.3 + 90, y2 * 8.3 + 90) * 0.22;
    var keep = Math.min(1, Math.max(0, (flake - 0.33) * 9)) * (0.78 + rnd() * 0.22);   // (crisp flakes: the paint is there or it has come off)
    d[o + 3] = Math.round(d[o + 3] * keep);
    var tint = 0.9 + 0.1 * vn(x2 * 2 + 9, y2 * 2 + 9); d[o] *= tint; d[o + 1] *= tint; d[o + 2] *= tint * 0.97;
  }
  g.putImageData(im, 0, 0);
  g.fillStyle = '#ece4d2';
  for (i = 0; i < 7; i++) {
    var src = i < 3 ? bars[Math.floor(rnd() * 6)] : null, sx, sy;
    if (src) { sx = src[0] + rnd() * (src[1] - src[0]); sy = src[2] + 20; } else { var hv = hex[2 + Math.floor(rnd() * 3)]; sx = hv[0] + (rnd() - 0.5) * 60; sy = hv[1] + 10; }
    var len = 18 + rnd() * 55, wd = 3 + rnd() * 3, xx = sx;
    for (var s = 0; s < len; s += 1) { xx += (rnd() - 0.5) * 0.6; var t2 = s / len; g.globalAlpha = 0.55 * (1 - t2 * 0.6); var pp = P(xx, sy + s);
      g.beginPath(); g.arc(pp[0], pp[1], (wd * (1 - t2 * 0.7)) * S2 / 2, 0, 6.2832); g.fill(); }
    var pe = P(xx, sy + len); g.globalAlpha = 0.5; g.beginPath(); g.arc(pe[0], pe[1], wd * S2 * 0.45, 0, 6.2832); g.fill();
  }
  g.globalAlpha = 1;
  return cv;
}
// the painting laid on the rock itself: the cave's own triangles where it goes, lifted a hair off the stone and given
// the picture's coordinates, so the paint follows every bump of the wall
function placePainting(w, st, cave) {
  var T = w.THREE, C = st.paintCfg || PAINT;
  if (st.paint) { if (st.paint.parent) st.paint.parent.remove(st.paint); st.paint.geometry.dispose(); st.paint = null; }
  if (!st.paintTex) {
    var cv = paintLogo(7); st.paintTex = new T.CanvasTexture(cv); st.paintTex.colorSpace = T.SRGBColorSpace; st.paintTex.anisotropy = 8;
    st.paintAspect = cv.height / cv.width;
    st.paintMat = new T.MeshStandardMaterial({ map: st.paintTex, transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -4,
      roughness: 0.92, metalness: 0, emissive: new T.Color(1, 1, 1), emissiveMap: st.paintTex, emissiveIntensity: 0.32 });   // (as bright as the rock's own painted light, a little more: it is white)
  }
  cave.updateMatrixWorld(true);
  var rc = new T.Raycaster(new T.Vector3().fromArray(C.from), new T.Vector3().fromArray(C.dir).normalize(), 0, 40);
  var hit = rc.intersectObject(cave, true)[0]; if (!hit) { w.note('The painting found no wall'); return; }
  var n = hit.face.normal.clone().transformDirection(hit.object.matrixWorld); if (n.dot(rc.ray.direction) > 0) n.negate();
  n.y *= 0.3; n.normalize();                     // (upright on the wall, as a person paints)
  var right = new T.Vector3().crossVectors(new T.Vector3(0, 1, 0), n).normalize(), up = new T.Vector3().crossVectors(n, right).normalize();
  var Wd = +C.width || 3, Hd = Wd * st.paintAspect, c = hit.point, depth = +C.depth || 0.45, reach = Math.hypot(Wd, Hd) * 0.6 + depth;
  var pos = [], uvs = [], nor = [], v = [new T.Vector3(), new T.Vector3(), new T.Vector3()], nv = [new T.Vector3(), new T.Vector3(), new T.Vector3()], dd = new T.Vector3(), e1 = new T.Vector3(), e2 = new T.Vector3(), nm = new T.Matrix3();
  cave.traverse(function (o) {
    if (!o.isMesh || !o.geometry || !o.geometry.attributes.position) return;
    var g = o.geometry, Pa = g.attributes.position, Na = g.attributes.normal, I = g.index, cnt = I ? I.count : Pa.count;
    if (!g.boundingSphere) g.computeBoundingSphere();
    var bs = g.boundingSphere.clone().applyMatrix4(o.matrixWorld); if (bs.distanceToPoint(c) > reach) return;
    nm.getNormalMatrix(o.matrixWorld);
    for (var t = 0; t < cnt; t += 3) {
      var loc = [], near = true;
      for (var k = 0; k < 3; k++) {
        var vi = I ? I.getX(t + k) : t + k; v[k].fromBufferAttribute(Pa, vi).applyMatrix4(o.matrixWorld);
        if (Na) nv[k].fromBufferAttribute(Na, vi).applyMatrix3(nm).normalize();
        dd.subVectors(v[k], c); var lu = dd.dot(right), lv = dd.dot(up), ld = dd.dot(n);
        if (Math.abs(ld) > depth) near = false; loc.push([lu, lv]);
      }
      if (!near) continue;
      if (loc.every(function (l) { return l[0] < -Wd / 2; }) || loc.every(function (l) { return l[0] > Wd / 2; }) ||
          loc.every(function (l) { return l[1] < -Hd / 2; }) || loc.every(function (l) { return l[1] > Hd / 2; })) continue;
      e1.subVectors(v[1], v[0]); e2.subVectors(v[2], v[0]); e1.cross(e2); var fl = e1.length(); if (!fl || Math.abs(e1.dot(n)) < 0.25 * fl) continue;   // (only rock that faces the painter)
      for (k = 0; k < 3; k++) {
        var lift = Na ? nv[k] : n; var p = v[k].clone().addScaledVector(lift.dot(n) >= 0 ? lift : n, 0.006);
        pos.push(p.x, p.y, p.z); uvs.push(loc[k][0] / Wd + 0.5, loc[k][1] / Hd + 0.5);
        var nn = Na ? (nv[k].dot(n) >= 0 ? nv[k] : nv[k].clone().negate()) : n; nor.push(nn.x, nn.y, nn.z);
      }
    }
  });
  if (!pos.length) { w.note('The painting found no rock to lie on'); return; }
  var geo = new T.BufferGeometry();
  geo.setAttribute('position', new T.Float32BufferAttribute(pos, 3)); geo.setAttribute('uv', new T.Float32BufferAttribute(uvs, 2)); geo.setAttribute('normal', new T.Float32BufferAttribute(nor, 3));
  var mesh = new T.Mesh(geo, st.paintMat); mesh.name = 'cave painting'; mesh.receiveShadow = true; mesh.renderOrder = 1; mesh.raycast = function () { };
  w.add(mesh); st.paint = mesh; st.paintAt = c.clone();
}
// painting.json: read when it changes, and the painting moved there at once
function paintingFile(w, st) {
  if (!w.version || !w.json) return;
  var ver = w.version(PAINT_FILE); if (ver === st.paintVer) return; st.paintVer = ver;
  if (!ver) return;
  w.json(PAINT_FILE).then(function (d) {
    if (!d || typeof d !== 'object' || !Array.isArray(d.from) || !Array.isArray(d.dir)) return;
    st.paintCfg = d;
    if (st.caveRoot) { try { placePainting(w, st, st.caveRoot); } catch (e) { w.note('The painting: ' + (e.message || e)); } }
  });
}

// ---------------------------------------------------------------- torch flames: a flickering tongue of fire on each
var FLAME_V = [
  'uniform float uW; uniform float uH; varying vec2 vUv;',
  'void main() { vUv = uv;',
  '  vec4 c = modelViewMatrix * vec4(0.0, 0.0, 0.0, 1.0);',
  '  vec3 up = normalize((viewMatrix * vec4(0.0, 1.0, 0.0, 0.0)).xyz);',
  '  vec3 rt = normalize(cross(up, vec3(0.0, 0.0, 1.0)));',
  '  vec3 p = c.xyz + rt * position.x * uW + up * position.y * uH;',
  '  gl_Position = projectionMatrix * vec4(p, 1.0); }'
].join('\n');
var FLAME_F = [
  'uniform float uTime; uniform float uSeed; varying vec2 vUv;',
  'float h2(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }',
  'float n2(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f); return mix(mix(h2(i), h2(i + vec2(1, 0)), f.x), mix(h2(i + vec2(0, 1)), h2(i + vec2(1, 1)), f.x), f.y); }',
  'float fb(vec2 p) { return n2(p) * 0.6 + n2(p * 2.1 + 3.7) * 0.3 + n2(p * 4.3 + 1.1) * 0.1; }',
  'void main() {',
  '  float t = uTime + uSeed * 17.0;',
  '  vec2 q = vec2((vUv.x - 0.5) * 2.0, vUv.y);',
  '  float n = fb(vec2(q.x * 2.2 + uSeed, q.y * 3.0 - t * 3.4));',
  '  float x = q.x + (n - 0.5) * 0.55 * q.y + sin(t * 2.3 + q.y * 4.0) * 0.06 * q.y;',
  '  float wdt = max(0.002, 0.62 * pow(1.0 - q.y, 0.9) * (0.75 + 0.5 * n) * smoothstep(0.0, 0.22, q.y + 0.05));',
  '  float body = (1.0 - smoothstep(wdt * 0.25, wdt, abs(x))) * (1.0 - smoothstep(0.55, 1.0, q.y + (n - 0.5) * 0.35));',
  '  if (body < 0.003) discard;',
  '  vec3 col = mix(vec3(0.9, 0.18, 0.02), vec3(1.0, 0.55, 0.12), smoothstep(0.05, 0.5, body));',
  '  col = mix(col, vec3(1.0, 0.92, 0.7), smoothstep(0.6, 1.0, body) * (1.0 - q.y));',
  '  gl_FragColor = vec4(col * body * 2.6, body);',
  '}'
].join('\n');
function makeFlames(w, st) {
  var T = w.THREE, g = new T.Group(); g.name = 'torch flames';
  var geo = new T.PlaneGeometry(1, 1); geo.translate(0, 0.5, 0);
  st.flameMats = [];
  TORCHES.forEach(function (p, i) {
    var m = new T.ShaderMaterial({
      uniforms: { uTime: { value: 0 }, uSeed: { value: i * 0.37 + 0.11 }, uW: { value: 0.11 }, uH: { value: 0.24 } },
      vertexShader: FLAME_V, fragmentShader: FLAME_F, transparent: true, depthWrite: false, blending: T.AdditiveBlending, toneMapped: false
    });
    var f = new T.Mesh(geo, m); f.position.set(p[0], p[1] - 0.015, p[2]); f.frustumCulled = false; f.renderOrder = 5; f.raycast = function () { };
    g.add(f); st.flameMats.push(m);
  });
  w.add(g); st.flames = g;
}

// ---------------------------------------------------------------- the torches' light on the walls (the nearest few)
function makeLights(w, st) {
  var T = w.THREE; st.lights = [];
  for (var i = 0; i < NLIGHTS; i++) {
    var L = new T.PointLight(0xff8a3d, 0, 9, 2); L.layers.enableAll();
    if (i < 2) { L.castShadow = true; L.shadow.mapSize.set(512, 512); L.shadow.bias = -0.004; L.shadow.camera.near = 0.05; L.shadow.camera.far = 9; }
    w.add(L); st.lights.push({ L: L, torch: -1, k: 0, want: -1 });
  }
}
function noise1(x) { var i = Math.floor(x), f = x - i, a = Math.sin(i * 12.9898) * 43758.5453, b = Math.sin((i + 1) * 12.9898) * 43758.5453; a -= Math.floor(a); b -= Math.floor(b); f = f * f * (3 - 2 * f); return a + (b - a) * f; }
function updateLights(w, st, dt) {
  var h = w.head().pos, t = w.time;
  if (!st.pickT || t - st.pickT > 0.5) {         // which torches light the walls: the nearest to you
    st.pickT = t;
    var order = TORCHES.map(function (p, i) { var dx = p[0] - h.x, dy = p[1] - h.y, dz = p[2] - h.z; return [dx * dx + dy * dy * 2 + dz * dz, i]; }).sort(function (a, b) { return a[0] - b[0]; }).slice(0, NLIGHTS).map(function (x) { return x[1]; });
    var taken = {}; st.lights.forEach(function (s) { if (order.indexOf(s.torch) >= 0) taken[s.torch] = 1; });
    var free = order.filter(function (i) { return !taken[i]; });
    st.lights.forEach(function (s) { s.want = order.indexOf(s.torch) >= 0 ? s.torch : (free.length ? free.shift() : -1); });
  }
  st.lights.forEach(function (s, j) {
    if (s.want !== s.torch) { s.k = Math.max(0, s.k - dt * 3); if (s.k === 0) s.torch = s.want; }   // (fades out, moves, fades in)
    else if (s.torch >= 0) s.k = Math.min(1, s.k + dt * 3);
    if (s.torch < 0) { s.L.intensity = 0; return; }
    var p = TORCHES[s.torch], sd = s.torch * 7.3;
    var fl = 0.72 + 0.2 * noise1(t * 9 + sd) + 0.08 * noise1(t * 23 + sd * 2);                 // the flicker
    s.L.intensity = 3.2 * fl * s.k;
    s.L.position.set(p[0] + (noise1(t * 3.1 + sd) - 0.5) * 0.09, p[1] + 0.14 + (noise1(t * 4.3 + sd + 5) - 0.5) * 0.07, p[2] + (noise1(t * 2.7 + sd + 9) - 0.5) * 0.09);
  });
}

// ---------------------------------------------------------------- the cave's echo, for your footsteps (the Holodeck
// plays them, in every world: here they go through this echo) and for the drips
function caveEcho(cx) {
  var sr = cx.sampleRate, len = Math.floor(sr * 2.6), ir = cx.createBuffer(2, len, sr);
  for (var c = 0; c < 2; c++) {
    var d = ir.getChannelData(c);
    for (var i = 0; i < len; i++) { var tt = i / sr; d[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / len, 2.2) * Math.exp(-tt * 1.6) * (tt < 0.012 ? tt / 0.012 : 1); }
    [0.07, 0.13, 0.21, 0.34].forEach(function (e, k) { var at = Math.floor((e + c * 0.011) * sr); if (at < len) d[at] += 0.5 / (k + 1); });   // (the walls' first answers)
  }
  var conv = cx.createConvolver(); conv.buffer = ir; return conv;
}
function makeSteps(w, st) {
  var A = w.audio(); st.audio = A; if (!A) return;
  var cx = A.cx; st.bus = cx.createGain(); st.bus.gain.value = 1;
  var dry = cx.createGain(); dry.gain.value = 0.8; var wet = cx.createGain(); wet.gain.value = 0.5; st.echo = caveEcho(cx);
  st.bus.connect(dry); dry.connect(A.out); st.bus.connect(st.echo); st.echo.connect(wet); wet.connect(A.out);
  st.stepNodes = [st.bus, dry, wet, st.echo];
  if (w.steps) w.steps(st.bus);                  // (the Holodeck's footsteps, through the cave's echo)
}

// ---------------------------------------------------------------- water dripping somewhere in the cave: a drop now
// and then, from a different place around you each time (heard from where it falls), ringing in the cave's echo
function makeDrips(st) {
  var A = st.audio; if (!A) return;
  var cx = A.cx; st.dripBus = cx.createGain(); st.dripBus.gain.value = 1.8;
  var dry = cx.createGain(); dry.gain.value = 0.7;
  // their own echo: the cave's long ring, and clear repeats coming back off the far walls
  var ring = caveEcho(cx), ringG = cx.createGain(); ringG.gain.value = 1.3;
  var dl = cx.createDelay(2), fb = cx.createGain(), lp = cx.createBiquadFilter(), rep = cx.createGain();
  dl.delayTime.value = 0.38; fb.gain.value = 0.48; lp.type = 'lowpass'; lp.frequency.value = 2600; rep.gain.value = 0.75;
  st.dripBus.connect(dry); dry.connect(A.out);
  st.dripBus.connect(ring); ring.connect(ringG); ringG.connect(A.out);
  st.dripBus.connect(dl); dl.connect(lp); lp.connect(fb); fb.connect(dl); lp.connect(rep); rep.connect(A.out);
  st.stepNodes.push(st.dripBus, dry, ring, ringG, dl, fb, lp, rep);
  st.nextDrip = 2;
}
function drip(w, st, soft) {
  var A = st.audio; if (!A || !st.dripBus || A.cx.state !== 'running') return;
  var cx = A.cx, t0 = cx.currentTime + 0.01, h = w.head().pos, ang = Math.random() * Math.PI * 2, r = 2.5 + Math.random() * 10;
  var pan = cx.createPanner(); pan.panningModel = 'HRTF'; pan.distanceModel = 'inverse'; pan.refDistance = 3; pan.rolloffFactor = 0.8;
  var px = h.x + Math.cos(ang) * r, py = h.y - 0.5 + Math.random() * 3.5, pz = h.z + Math.sin(ang) * r;
  if (pan.positionX) { pan.positionX.value = px; pan.positionY.value = py; pan.positionZ.value = pz; } else pan.setPosition(px, py, pz);
  pan.connect(st.dripBus);
  var v = (soft ? 0.45 : 1) * (0.6 + Math.random() * 0.4), f0 = 700 + Math.random() * 1500;
  // the drop into water: a short tone that rises as the bubble closes
  var o = cx.createOscillator(), g = cx.createGain(); o.type = 'sine';
  o.frequency.setValueAtTime(f0, t0); o.frequency.exponentialRampToValueAtTime(f0 * (1.8 + Math.random() * 0.8), t0 + 0.05);
  g.gain.setValueAtTime(0.0001, t0); g.gain.exponentialRampToValueAtTime(0.4 * v, t0 + 0.004); g.gain.exponentialRampToValueAtTime(0.0001, t0 + 0.11);
  o.connect(g); g.connect(pan); o.start(t0); o.stop(t0 + 0.14);
  // and its tiny splash
  if (!st.noise) { var n = Math.floor(cx.sampleRate * 0.25), nb = cx.createBuffer(1, n, cx.sampleRate), nd = nb.getChannelData(0); for (var i = 0; i < n; i++) nd[i] = Math.random() * 2 - 1; st.noise = nb; }
  var s = cx.createBufferSource(), bp = cx.createBiquadFilter(), sg = cx.createGain(); s.buffer = st.noise;
  bp.type = 'bandpass'; bp.frequency.value = 2500 + Math.random() * 2500; bp.Q.value = 1.4;
  sg.gain.setValueAtTime(0.0001, t0); sg.gain.exponentialRampToValueAtTime(0.06 * v, t0 + 0.002); sg.gain.exponentialRampToValueAtTime(0.0001, t0 + 0.035);
  s.connect(bp); bp.connect(sg); sg.connect(pan); s.start(t0, Math.random() * 0.1); s.stop(t0 + 0.05);
  o.onended = function () { try { pan.disconnect(); } catch (e) { } };
}
function updateDrips(w, st) {
  if (!st.dripBus || w.time < st.nextDrip) return;
  drip(w, st, false);
  if (Math.random() < 0.15) { var t1 = 120 + Math.random() * 250; setTimeout(function () { if (st.dripBus) drip(w, st, true); }, t1); }   // (sometimes a second, smaller drop)
  var q = Math.random(); st.nextDrip = w.time + 3 + q * q * 7;   // (one every 3 to 10 seconds)
}

// ---------------------------------------------------------------- reflections: the cave seen from where you are,
// for the wet surfaces to mirror. Taken three times as you arrive (2.5, 6 and 15 s after the cave is lit: the
// portal's white-out gone, every picture of the cave in), then again when you have moved on a good way. The camera
// sees what the director sees (the cave, the torches, people), never the white-out of a portal or its sign
var EARLY = [2.5, 6, 15];
function reflect(w, st) {
  var T = w.THREE, r = w.renderer, h = w.head().pos;
  if (!st.cubeRT) {
    st.cubeRT = new T.WebGLCubeRenderTarget(256, { type: T.HalfFloatType, generateMipmaps: false });
    st.cubeCam = new T.CubeCamera(0.05, 120, st.cubeRT);
    st.cubeCam.layers.set(0); st.cubeCam.layers.enable(5);   // (the world and people: layer 6 is the white-out, the sign, the director's camera)
    st.pmrem = new T.PMREMGenerator(r);
  }
  st.cubeCam.position.copy(h);
  var sau = r.shadowMap.autoUpdate; r.shadowMap.autoUpdate = false;
  try { st.cubeCam.update(r, w.scene); } finally { r.shadowMap.autoUpdate = sau; }
  var old = st.env; st.env = st.pmrem.fromCubemap(st.cubeRT.texture);
  (st.swapped || []).forEach(function (x) { var had = !!x[2].envMap; x[2].envMap = st.env.texture; if (!had) x[2].needsUpdate = true; });
  if (old) old.dispose();
  st.envAt = h.clone(); st.envT = w.time; st.envN = (st.envN || 0) + 1;
}

// ---------------------------------------------------------------- the portals' light: in the dark of the cave it
// reaches much further, and throbs with the portal. The nearer portal's light casts shadows (people, rocks, beams
// between you and it throw their shadow away from it); only one at a time: a light's shadows are the cave drawn six
// times over, every frame
function portalLights(w, st) {
  st.portalL = [];
  ['portal', 'portal-base'].forEach(function (id) {
    var o = w.object(id); if (!o) return;
    var ls = [];
    o.traverse(function (x) {
      if (x.isPointLight) { x.distance = 18; x.decay = 1.7; x.shadow.mapSize.set(512, 512); x.shadow.bias = -0.004; x.shadow.normalBias = 0.02; x.shadow.camera.near = 0.15; x.shadow.camera.far = 18; ls.push(x); }
      else if (x.isMesh || x.isPoints) x.castShadow = false;            // (the portal's own glow does not block its light)
    });
    st.portalL.push({ id: id, root: o, lights: ls });
  });
  st.portalRoots = ['portal', 'portal-base'].map(function (id) { return w.object(id); });
}
function portalShadows(w, st) {
  var h = w.head().pos, best = null, bd = 1e9, p = new w.THREE.Vector3();
  st.portalL.forEach(function (P) { P.root.getWorldPosition(p); var d = p.distanceTo(h); if (d < bd) { bd = d; best = P; } });
  st.portalL.forEach(function (P) { var on = P === best && bd < 30; P.lights.forEach(function (L) { if (L.castShadow !== on) { L.castShadow = on; if (!on && L.shadow.map) { L.shadow.map.dispose(); L.shadow.map = null; } } }); });
}

return {
  enter: function (w) {
    w.state.bottom = 0; w.state.told = false; w.state.t0 = w.time; w.state.envN = 0; w.state.litT = w.time;
    makeFlames(w, w.state); makeLights(w, w.state); makeSteps(w, w.state); makeDrips(w.state);
  },
  frame: function (dt, w) {
    var st = w.state, T = w.THREE;
    var cave = w.object('cave');                   // (the cave's surfaces take light: again whenever the cave is rebuilt)
    if (cave && cave !== st.caveRoot) {
      putBack(st); lightUp(cave, st, T); st.litT = w.time; st.envN = 0;
      try { placePainting(w, st, cave); } catch (e) { w.note('The painting: ' + (e.message || e)); }
    }
    if (!st.pjT || w.time - st.pjT > 1) { st.pjT = w.time; paintingFile(w, st); }
    if (!st.portalRoots || st.portalRoots[0] !== w.object('portal') || st.portalRoots[1] !== w.object('portal-base')) portalLights(w, st);
    var pulse = 0.82 + 0.18 * Math.sin(w.time * Math.PI * 1.5);
    st.portalL.forEach(function (P) { P.lights.forEach(function (L) { L.intensity = 16 * pulse; }); });
    if (!st.shT || w.time - st.shT > 0.5) { st.shT = w.time; portalShadows(w, st); }
    var due = (st.envN || 0) < EARLY.length ? w.time - st.litT > EARLY[st.envN || 0] : (w.time - st.envT > 8 && w.head().pos.distanceTo(st.envAt) > 6);
    if (cave && st.swapped.length && due) { try { reflect(w, st); } catch (e) { w.note('Reflections: ' + (e.message || e)); st.envT = w.time; st.envAt = w.head().pos; st.envN = (st.envN || 0) + 1; } }
    st.flameMats.forEach(function (m) { m.uniforms.uTime.value = w.time; });
    updateLights(w, st, dt);
    updateDrips(w, st);
    // outside the cave (somewhere it could not be: an old place from before the cave changed size), or falling for
    // more than three seconds: back on the deck by the entrance portal, at once
    var rp = w.rig.position, out = rp.x < -18 || rp.x > 40 || rp.z < -26 || rp.z > 57 || rp.y < -56 || rp.y > 21;
    if (!w.ground()) st.falling = (st.falling || 0) + dt; else st.falling = 0;
    if (out || st.falling > 3) { rp.set(DECK[0], DECK[1], DECK[2]); st.falling = 0; st.bottom = 0; w.note(out ? 'You were outside the cave: back on the deck' : 'Back on the deck by the entrance portal'); }
    // fell to the bottom of the pit: back up on the deck after a while
    var y = w.rig.position.y;
    if (y < BOTTOM_Y) {
      st.bottom += dt;
      if (!st.told && st.bottom > 1.5) { w.note('You fell to the bottom of the cave. Climbing back up...'); st.told = true; }
      if (st.bottom > WAIT_S) { w.rig.position.set(DECK[0], DECK[1], DECK[2]); st.bottom = 0; st.told = false; w.note('Back on the deck by the entrance portal'); }
    } else { st.bottom = 0; st.told = false; }
  },
  leave: function (w) {
    var st = w.state; putBack(st);
    if (w.steps) w.steps(null);
    (st.flameMats || []).forEach(function (m) { m.dispose(); });
    (st.lights || []).forEach(function (s) { if (s.L.shadow && s.L.shadow.map) s.L.shadow.map.dispose(); });
    (st.portalL || []).forEach(function (P) { P.lights.forEach(function (L) { L.castShadow = false; if (L.shadow && L.shadow.map) { L.shadow.map.dispose(); L.shadow.map = null; } }); });
    if (st.paint) { if (st.paint.parent) st.paint.parent.remove(st.paint); st.paint.geometry.dispose(); }
    if (st.paintMat) st.paintMat.dispose(); if (st.paintTex) st.paintTex.dispose();
    st.dripBus = null; (st.stepNodes || []).forEach(function (n) { try { n.disconnect(); } catch (e) { } });
    if (st.env) st.env.dispose(); if (st.cubeRT) st.cubeRT.dispose(); if (st.pmrem) st.pmrem.dispose();
  }
};
