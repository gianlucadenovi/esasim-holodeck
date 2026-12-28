// ── EsaSim block ──────────────────────────────────────────────────────
// Holodeck VR world (ws-holodeck-vr-world) · version 23 · view, JavaScript: function render(ctx)
// Step into an empty world with a VR headset (WebXR: Oculus Rift, Quest Link, SteamVR) or mouse and keys: grab, move, scale and throw what Claude builds, WebGPU physics in the browser, pins, a director
// Workspace: Gianluca De Novi's workspace · Author: Gianluca De Novi
// Saved: 2026-12-28
//
// Inputs   ctx.input("id") gives { files, stream }; ctx.rows("id"), ctx.json("id"), ctx.text("id")
//   live        Stream                    Live (from the World host) · optional · The World host's live telemetry: its commands on channel cmd
// Settings ctx.params.key
//   physics     select    Physics = "auto" of auto | webgpu | cpu | off
//   substeps    number    Physics substeps per frame = 8
//   spacing     number    Collision particle spacing (m) = 0.08
//   presence_hz number    Presence updates per second = 4
//   refresh_s   number    Look for new assets every (s) = 3
//   move_speed  number    Walking speed (m/s) = 2
//   snap_turn_deg number    Snap turn (deg) = 30
//   floor_size  number    Floor size (m) = 200
//   two_hand_scale bool      Scale with two hands = true
//   scene_file  text      Scene file = "world/scene.json"
//   claude_file text      Claude's avatar file = "world/claude.json"
// EsaSim rewrites these lines from the block's definition each time it is saved: change the definition, not them.
// ── end of EsaSim block header ────────────────────────────────────────

// ============================================================================================================
// Holodeck (EsaSim) · core: models (esasim.parts/1), their collision particles, and the physics engine
// (particle-based rigid bodies: each body is a cloud of spheres hugging its surface; contacts are springs and
// dampers between spheres of different bodies and with the floor; bodies integrate forces and torques).
// The same algorithm runs on the graphics card with WebGPU compute shaders, or on the processor as a fallback.
// ============================================================================================================

var VRCORE = (function () {
  'use strict';
  var DEG = Math.PI / 180;

  // ---------------------------------------------------------------- small math
  function eulerToMat3(rx, ry, rz) {           // three.js Euler order 'XYZ': R = Rx · Ry · Rz (row-major 3x3)
    var a = Math.cos(rx), b = Math.sin(rx), c = Math.cos(ry), d = Math.sin(ry), e = Math.cos(rz), f = Math.sin(rz);
    var ae = a * e, af = a * f, be = b * e, bf = b * f;
    return [c * e, -c * f, d,
      af + be * d, ae - bf * d, -b * c,
      bf - ae * d, be + af * d, a * c];
  }
  function m3v(m, x, y, z) { return [m[0] * x + m[1] * y + m[2] * z, m[3] * x + m[4] * y + m[5] * z, m[6] * x + m[7] * y + m[8] * z]; }
  function m3tv(m, x, y, z) { return [m[0] * x + m[3] * y + m[6] * z, m[1] * x + m[4] * y + m[7] * z, m[2] * x + m[5] * y + m[8] * z]; }
  function inv3(m) {
    var a = m[0], b = m[1], c = m[2], d = m[3], e = m[4], f = m[5], g = m[6], h = m[7], i = m[8];
    var A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g, det = a * A + b * B + c * C;
    if (Math.abs(det) < 1e-12) return [0, 0, 0, 0, 0, 0, 0, 0, 0];
    var k = 1 / det;
    return [A * k, -(b * i - c * h) * k, (b * f - c * e) * k, B * k, (a * i - c * g) * k, -(a * f - c * d) * k, C * k, -(a * h - b * g) * k, (a * e - b * d) * k];
  }
  function qmul(a, b) {                           // [x,y,z,w]
    return [a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
      a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
      a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
      a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]];
  }
  function qrot(q, v) {
    var x = q[0], y = q[1], z = q[2], w = q[3];
    var tx = 2 * (y * v[2] - z * v[1]), ty = 2 * (z * v[0] - x * v[2]), tz = 2 * (x * v[1] - y * v[0]);
    return [v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx)];
  }
  function qToMat3(q) {
    var x = q[0], y = q[1], z = q[2], w = q[3];
    return [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
      2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
      2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)];
  }
  function qnorm(q) { var l = Math.hypot(q[0], q[1], q[2], q[3]) || 1; return [q[0] / l, q[1] / l, q[2] / l, q[3] / l]; }
  function qFromYaw(yaw) { return [0, Math.sin(yaw / 2), 0, Math.cos(yaw / 2)]; }

  // ---------------------------------------------------------------- 2D helpers (extrude, lathe profiles)
  function polySd(pts, x, y) {                    // signed distance to a closed polygon (negative inside)
    var d = Infinity, s = 1, n = pts.length;
    for (var i = 0, j = n - 1; i < n; j = i++) {
      var ax = pts[j][0], ay = pts[j][1], bx = pts[i][0], by = pts[i][1];
      var ex = bx - ax, ey = by - ay, wx = x - ax, wy = y - ay;
      var t = Math.max(0, Math.min(1, (wx * ex + wy * ey) / (ex * ex + ey * ey || 1)));
      var qx = wx - ex * t, qy = wy - ey * t; d = Math.min(d, qx * qx + qy * qy);
      var c1 = y >= ay, c2 = y < by, c3 = ex * wy > ey * wx;
      if ((c1 && c2 && c3) || (!c1 && !c2 && !c3)) s = -s;
    }
    return s * Math.sqrt(d);
  }
  function shapeSd(outer, holes, x, y) {
    var d = polySd(outer, x, y);
    (holes || []).forEach(function (h) { d = Math.max(d, -polySd(h, x, y)); });
    return d;
  }

  // ---------------------------------------------------------------- the modeller: formulas, 2D paths, 3D curves, operators
  // A model (esasim.parts/1) may have "params" (its settings, with defaults; a scene object can set them) and "vars"
  // (values worked out from them, in order). Any value may be a formula, a string that starts with "=":
  // "=w/2 + 0.1", "=i*step", "=i%2 ? 0.3 : 0.5", with + - * / % ^, comparisons, && || ! and ?:, the params and vars,
  // the loop values of an operator (i, j, k, n, t, a) and the functions of FN. See the README for the operators.
  var FN = {
    sin: Math.sin, cos: Math.cos, tan: Math.tan, asin: Math.asin, acos: Math.acos, atan: Math.atan, atan2: Math.atan2,
    sqrt: Math.sqrt, abs: Math.abs, min: Math.min, max: Math.max, floor: Math.floor, ceil: Math.ceil, round: Math.round,
    pow: Math.pow, exp: Math.exp, log: Math.log, sign: Math.sign, hypot: Math.hypot,
    dsin: function (d) { return Math.sin(d * DEG); }, dcos: function (d) { return Math.cos(d * DEG); },
    clamp: function (x, a, b) { return Math.max(a, Math.min(b, x)); }, lerp: function (a, b, t) { return a + (b - a) * t; },
    rad: function (d) { return d * DEG; }, deg: function (r) { return r / DEG; },
    rand: function (a, b) { var h = Math.sin((a || 0) * 12.9898 + (b || 0) * 78.233) * 43758.5453; return h - Math.floor(h); }   // 0..1 from seeds
  };
  var CONSTS = { pi: Math.PI, PI: Math.PI, tau: 2 * Math.PI };
  var BIN = {
    '||': [1, function (a, b) { return a || b; }], '&&': [2, function (a, b) { return a && b; }],
    '==': [3, function (a, b) { return a === b ? 1 : 0; }], '!=': [3, function (a, b) { return a !== b ? 1 : 0; }],
    '<': [4, function (a, b) { return a < b ? 1 : 0; }], '>': [4, function (a, b) { return a > b ? 1 : 0; }],
    '<=': [4, function (a, b) { return a <= b ? 1 : 0; }], '>=': [4, function (a, b) { return a >= b ? 1 : 0; }],
    '+': [5, function (a, b) { return a + b; }], '-': [5, function (a, b) { return a - b; }],
    '*': [6, function (a, b) { return a * b; }], '/': [6, function (a, b) { return a / b; }], '%': [6, function (a, b) { return a % b; }],
    '^': [8, Math.pow, true], '**': [8, Math.pow, true]
  };
  var exprCache = {};
  function formula(src) {
    if (exprCache[src]) return exprCache[src];
    var toks = [], re = /\s*([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?|[A-Za-z_][A-Za-z0-9_.]*|\*\*|==|!=|<=|>=|&&|\|\||[-+*\/%^()<>?:,!])/y, at = 0, m;
    while (at < src.length) {
      re.lastIndex = at; m = re.exec(src);
      if (!m) { if (/^\s*$/.test(src.slice(at))) break; throw new Error('formula "' + src + '": not understood near "' + src.slice(at, at + 10) + '"'); }
      toks.push(m[1]); at = re.lastIndex;
    }
    var k = 0;
    function peek() { return toks[k]; }
    function expect(t) { if (toks[k] !== t) throw new Error('formula "' + src + '": ' + t + ' expected'); k++; }
    function primary() {
      var t = toks[k++];
      if (t == null) throw new Error('formula "' + src + '" ends too soon');
      if (t === '(') { var e = ternary(); expect(')'); return e; }
      if (/^[0-9.]/.test(t)) { var v = +t; return function () { return v; }; }
      if (/^[A-Za-z_]/.test(t)) {
        if (peek() === '(') {
          k++; var args = [];
          if (peek() !== ')') { args.push(ternary()); while (peek() === ',') { k++; args.push(ternary()); } }
          expect(')');
          var f = FN[t]; if (!f) throw new Error('formula "' + src + '": no function ' + t);
          return function (env) { return f.apply(null, args.map(function (a) { return a(env); })); };
        }
        if (Object.prototype.hasOwnProperty.call(CONSTS, t)) { var c = CONSTS[t]; return function () { return c; }; }
        var path = t.split('.');
        return function (env) {
          var v = env[path[0]];
          for (var j = 1; j < path.length && v != null; j++) v = v[path[j]];
          if (v === undefined) throw new Error('formula "' + src + '": ' + t + ' is not known here');
          return v;
        };
      }
      throw new Error('formula "' + src + '": ' + t + ' not expected');
    }
    function unary() {
      var t = peek();
      if (t === '-') { k++; var a = unary(); return function (e) { return -a(e); }; }
      if (t === '+') { k++; return unary(); }
      if (t === '!') { k++; var b = unary(); return function (e) { return b(e) ? 0 : 1; }; }
      return primary();
    }
    function binary(minP) {
      var left = unary();
      for (;;) {
        var d = BIN[peek()]; if (!d || d[0] < minP) break; k++;
        var right = binary(d[2] ? d[0] : d[0] + 1);
        left = (function (l, r, f) { return function (e) { return f(l(e), r(e)); }; })(left, right, d[1]);
      }
      return left;
    }
    function ternary() {
      var c = binary(1);
      if (peek() === '?') { k++; var a = ternary(); expect(':'); var b = ternary(); return function (e) { return c(e) ? a(e) : b(e); }; }
      return c;
    }
    var fn = ternary();
    if (k < toks.length) throw new Error('formula "' + src + '": ' + toks[k] + ' not expected');
    return (exprCache[src] = fn);
  }
  var CHILD_KEYS = { items: 1, else: 1, base: 1, union: 1, subtract: 1, intersect: 1 };
  function resolve(v, env) {                      // formulas inside a value, all the way down (not into children)
    if (typeof v === 'string') {
      if (v.charAt(0) === '=') return formula(v.slice(1))(env);
      if (v.indexOf('{') >= 0) return v.replace(/\{([^{}]+)\}/g, function (m, e) { var x = formula(e)(env); return typeof x === 'number' ? +x.toFixed(5) : x; });   // "M {r} 0 L ..."
      return v;
    }
    if (Array.isArray(v)) return v.map(function (x) { return resolve(x, env); });
    if (v && typeof v === 'object') { var o = {}; for (var key in v) o[key] = CHILD_KEYS[key] ? v[key] : resolve(v[key], env); return o; }
    return v;
  }

  // 2D paths (outlines, holes, lathe profiles, sweep sections): a list of [x, y] points; or an SVG-style path
  // ("M 0 0 L 2 0 A 1 1 0 0 1 0 0 Z": M L H V Q C A Z, lower case = relative); or a shape:
  // {rect:[w,h], radius, center}, {circle:r, center, segments}, {ngon:n, r, center}, {star:n, r, r2, center},
  // {arch:[w,h], center} (an opening: straight sides, a round top; h = total height, base at y = center[1])
  function arcPoints(x1, y1, rx, ry, phi, large, sweep, x2, y2, n) {
    var out = [], cp = Math.cos(phi), sp = Math.sin(phi);
    var dx = (x1 - x2) / 2, dy = (y1 - y2) / 2, x1p = cp * dx + sp * dy, y1p = -sp * dx + cp * dy;
    rx = Math.abs(rx); ry = Math.abs(ry);
    var lam = x1p * x1p / (rx * rx) + y1p * y1p / (ry * ry); if (lam > 1) { var sl = Math.sqrt(lam); rx *= sl; ry *= sl; }
    var num = rx * rx * ry * ry - rx * rx * y1p * y1p - ry * ry * x1p * x1p, den = rx * rx * y1p * y1p + ry * ry * x1p * x1p;
    var co = (large === sweep ? -1 : 1) * Math.sqrt(Math.max(0, num / (den || 1e-12)));
    var cxp = co * rx * y1p / ry, cyp = -co * ry * x1p / rx;
    var cx = cp * cxp - sp * cyp + (x1 + x2) / 2, cy = sp * cxp + cp * cyp + (y1 + y2) / 2;
    function ang(ux, uy, vx, vy) { var a = Math.atan2(ux * vy - uy * vx, ux * vx + uy * vy); return a; }
    var t1 = ang(1, 0, (x1p - cxp) / rx, (y1p - cyp) / ry), dt = ang((x1p - cxp) / rx, (y1p - cyp) / ry, (-x1p - cxp) / rx, (-y1p - cyp) / ry);
    if (!sweep && dt > 0) dt -= 2 * Math.PI; else if (sweep && dt < 0) dt += 2 * Math.PI;
    var steps = Math.max(2, Math.ceil(n * Math.abs(dt) / Math.PI));
    for (var i = 1; i <= steps; i++) { var t = t1 + dt * i / steps, ex = rx * Math.cos(t), ey = ry * Math.sin(t); out.push([cp * ex - sp * ey + cx, sp * ex + cp * ey + cy]); }
    return out;
  }
  function path2d(spec, seg) {
    seg = seg || 16;
    if (spec == null) return null;
    if (Array.isArray(spec)) return spec.map(function (p) { return [+p[0], +p[1]]; });
    var c = spec.center || [0, 0], pts = [], i, n;
    if (typeof spec === 'object') {
      if (spec.rect) {
        var w = spec.rect[0] / 2, h = spec.rect[1] / 2, r = Math.min(+spec.radius || 0, w, h);
        if (r <= 0) return [[c[0] - w, c[1] - h], [c[0] + w, c[1] - h], [c[0] + w, c[1] + h], [c[0] - w, c[1] + h]];
        [[w - r, h - r, 0], [-w + r, h - r, 90], [-w + r, -h + r, 180], [w - r, -h + r, 270]].forEach(function (k) {
          for (var j = 0; j <= 6; j++) { var a = (k[2] + j * 15) * DEG; pts.push([c[0] + k[0] + r * Math.cos(a), c[1] + k[1] + r * Math.sin(a)]); }
        });
        return pts;
      }
      if (spec.circle != null) { n = spec.segments || 48; for (i = 0; i < n; i++) pts.push([c[0] + spec.circle * Math.cos(2 * Math.PI * i / n), c[1] + spec.circle * Math.sin(2 * Math.PI * i / n)]); return pts; }
      if (spec.ngon) { n = spec.ngon; for (i = 0; i < n; i++) { var a0 = Math.PI / 2 + 2 * Math.PI * i / n; pts.push([c[0] + spec.r * Math.cos(a0), c[1] + spec.r * Math.sin(a0)]); } return pts; }
      if (spec.star) { n = spec.star * 2; for (i = 0; i < n; i++) { var a1 = Math.PI / 2 + Math.PI * i / spec.star, rr = i % 2 ? (spec.r2 || spec.r / 2) : spec.r; pts.push([c[0] + rr * Math.cos(a1), c[1] + rr * Math.sin(a1)]); } return pts; }
      if (spec.arch) {
        var aw = spec.arch[0] / 2, ah = spec.arch[1] - aw;
        pts.push([c[0] - aw, c[1]], [c[0] + aw, c[1]], [c[0] + aw, c[1] + ah]);
        for (i = 1; i < seg; i++) pts.push([c[0] + aw * Math.cos(Math.PI * i / seg), c[1] + ah + aw * Math.sin(Math.PI * i / seg)]);
        pts.push([c[0] - aw, c[1] + ah]); return pts;
      }
      if (spec.points) return path2d(spec.points, seg);
      if (spec.path) return path2d(spec.path, seg);
      throw new Error('a 2D shape that is not known: ' + JSON.stringify(spec).slice(0, 60));
    }
    // an SVG-style path
    var tk = String(spec).match(/[MLHVQCAZmlhvqcaz]|-?[0-9]*\.?[0-9]+(?:e[-+]?[0-9]+)?/g) || [], at = 0, cmd = 'M', x = 0, y = 0, sx = 0, sy = 0;
    function num() { var v = +tk[at++]; if (!isFinite(v)) throw new Error('path "' + spec + '": a number expected'); return v; }
    while (at < tk.length) {
      if (/[A-Za-z]/.test(tk[at])) cmd = tk[at++];
      var rel = cmd === cmd.toLowerCase(), C = cmd.toUpperCase(), ox = rel ? x : 0, oy = rel ? y : 0;
      if (C === 'Z') { x = sx; y = sy; continue; }
      if (C === 'M') { x = ox + num(); y = oy + num(); sx = x; sy = y; if (pts.length) pts.push(null); pts.push([x, y]); cmd = rel ? 'l' : 'L'; continue; }
      if (C === 'L') { x = ox + num(); y = oy + num(); pts.push([x, y]); continue; }
      if (C === 'H') { x = ox + num(); pts.push([x, y]); continue; }
      if (C === 'V') { y = oy + num(); pts.push([x, y]); continue; }
      if (C === 'Q') {
        var qx = ox + num(), qy = oy + num(), ex = ox + num(), ey = oy + num();
        for (i = 1; i <= seg; i++) { var t = i / seg, u = 1 - t; pts.push([u * u * x + 2 * u * t * qx + t * t * ex, u * u * y + 2 * u * t * qy + t * t * ey]); }
        x = ex; y = ey; continue;
      }
      if (C === 'C') {
        var c1x = ox + num(), c1y = oy + num(), c2x = ox + num(), c2y = oy + num(), fx = ox + num(), fy = oy + num();
        for (i = 1; i <= seg; i++) { var s = i / seg, v = 1 - s; pts.push([v * v * v * x + 3 * v * v * s * c1x + 3 * v * s * s * c2x + s * s * s * fx, v * v * v * y + 3 * v * v * s * c1y + 3 * v * s * s * c2y + s * s * s * fy]); }
        x = fx; y = fy; continue;
      }
      if (C === 'A') {
        var rx = num(), ry = num(), rot = num() * DEG, lg = num() ? 1 : 0, sw = num() ? 1 : 0, ax = ox + num(), ay = oy + num();
        arcPoints(x, y, rx, ry, rot, lg, sw, ax, ay, seg).forEach(function (p) { pts.push(p); });
        x = ax; y = ay; continue;
      }
      throw new Error('path "' + spec + '": ' + cmd + ' is not a command');
    }
    pts = pts.filter(function (p) { return p; });                    // (one outline: sub-paths become one list)
    // drop a last point equal to the first (a closed path)
    if (pts.length > 2) { var f0 = pts[0], l0 = pts[pts.length - 1]; if (Math.abs(f0[0] - l0[0]) < 1e-9 && Math.abs(f0[1] - l0[1]) < 1e-9) pts.pop(); }
    return pts;
  }
  // 3D curves (sweep paths, "along"): a list of [x, y, z] points, straight or "smooth" (Catmull-Rom); or
  // {circle:r, center, segments} (in the XZ plane), {helix:r, pitch, turns, center}, {arc:r, from, to (deg), center}
  function path3d(spec, smooth, closed, seg) {
    seg = seg || 12;
    var c, pts = [], i, n;
    if (spec && !Array.isArray(spec) && typeof spec === 'object') {
      c = spec.center || [0, 0, 0];
      if (spec.circle != null) { n = spec.segments || 64; for (i = 0; i < n; i++) { var a = 2 * Math.PI * i / n; pts.push([c[0] + spec.circle * Math.cos(a), c[1], c[2] - spec.circle * Math.sin(a)]); } return { pts: pts, closed: true }; }
      if (spec.helix != null) { var turns = spec.turns || 1; n = Math.ceil((spec.segments || 32) * turns); for (i = 0; i <= n; i++) { var b = 2 * Math.PI * turns * i / n; pts.push([c[0] + spec.helix * Math.cos(b), c[1] + (spec.pitch || 1) * turns * i / n, c[2] - spec.helix * Math.sin(b)]); } return { pts: pts, closed: false }; }
      if (spec.arc != null) { var a0 = (spec.from || 0) * DEG, a1 = (spec.to != null ? spec.to : 180) * DEG; n = Math.max(2, Math.ceil(Math.abs(a1 - a0) / (Math.PI / 24))); for (i = 0; i <= n; i++) { var d = a0 + (a1 - a0) * i / n; pts.push([c[0] + spec.arc * Math.cos(d), c[1] + spec.arc * Math.sin(d), c[2]]); } return { pts: pts, closed: false }; }
      if (spec.points) return path3d(spec.points, spec.smooth != null ? spec.smooth : smooth, spec.closed != null ? spec.closed : closed, seg);
      throw new Error('a 3D path that is not known: ' + JSON.stringify(spec).slice(0, 60));
    }
    var P = (spec || []).map(function (p) { return [+p[0], +p[1], +(p[2] || 0)]; });
    if (!smooth || P.length < 3) return { pts: P, closed: !!closed };
    var m = P.length, segs = closed ? m : m - 1;
    function at(j) { return closed ? P[(j + m) % m] : P[Math.max(0, Math.min(m - 1, j))]; }
    for (i = 0; i < segs; i++) {
      var p0 = at(i - 1), p1 = at(i), p2 = at(i + 1), p3 = at(i + 2);
      for (var s = 0; s < seg; s++) {
        var t = s / seg, t2 = t * t, t3 = t2 * t, o = [];
        for (var k = 0; k < 3; k++) o.push(0.5 * (2 * p1[k] + (-p0[k] + p2[k]) * t + (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * t2 + (-p0[k] + 3 * p1[k] - 3 * p2[k] + p3[k]) * t3));
        pts.push(o);
      }
    }
    if (!closed) pts.push(P[m - 1]);
    return { pts: pts, closed: !!closed };
  }
  // frames along a polyline (rotation-minimising): the section's x goes along `side`, its y along `up`
  function curveFrames(pts, closed) {
    var n = pts.length, fr = [], i;
    function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
    function norm(v) { var l = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0] / l, v[1] / l, v[2] / l]; }
    function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
    function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
    for (i = 0; i < n; i++) {
      var prev = i > 0 ? pts[i - 1] : (closed ? pts[n - 1] : null), next = i < n - 1 ? pts[i + 1] : (closed ? pts[0] : null);
      var t = norm(prev && next ? sub(next, prev) : next ? sub(next, pts[i]) : sub(pts[i], prev));
      fr.push({ p: pts[i], t: t });
    }
    var up0 = Math.abs(fr[0].t[1]) > 0.95 ? [0, 0, -1] : [0, 1, 0];
    var side = norm(cross(up0, fr[0].t)); fr[0].side = side; fr[0].up = cross(fr[0].t, side);
    for (i = 1; i < n; i++) {                       // double reflection (Wang et al.)
      var v1 = sub(fr[i].p, fr[i - 1].p), c1 = dot(v1, v1) || 1e-12, rL = fr[i - 1].side, tL = fr[i - 1].t;
      var rLL = sub(rL, v1.map(function (x) { return x * 2 / c1 * dot(v1, rL); })), tLL = sub(tL, v1.map(function (x) { return x * 2 / c1 * dot(v1, tL); }));
      var v2 = sub(fr[i].t, tLL), c2 = dot(v2, v2) || 1e-12;
      var r = norm(sub(rLL, v2.map(function (x) { return x * 2 / c2 * dot(v2, rLL); })));
      fr[i].side = r; fr[i].up = cross(fr[i].t, r);
    }
    return fr;
  }

  // ---------------------------------------------------------------- operators: from a model to a flat list of parts
  // Each part comes out with pos (in the model), _R (its rotation, 3x3 row-major) and _S (its scale per axis, < 0 =
  // mirrored). Operators (an entry with "op" instead of "shape"), each with "items" (parts or operators):
  //   group   {pos, rot, scale}                        move, turn, scale the items together
  //   array   {count, step:[x,y,z], rot_step:[deg], center}   copies in a row; i = 0..n-1, t = i/(n-1)
  //   grid    {count:[nx,ny,nz], step:[x,y,z], center}  i, j, k
  //   radial  {count, radius, axis:'y', start, arc}     copies around an axis, each turned to face out; a = angle
  //   mirror  {axis:'x'|'y'|'z'|['x','z'], keep}        the items and their mirror image
  //   along   {path, smooth, closed, count | spacing, align}   along a curve; items face along it (their +x)
  //   scatter {count, area:[w,d] | radius, seed, yaw, scale:[min,max], min_dist}   random places; r = a random 0..1
  //   use     {model, params, pos, rot, scale}          another model of the project, with its own params
  //   if      {test, items, else}
  function m3mul(a, b) {
    var o = new Array(9);
    for (var r = 0; r < 3; r++) for (var c = 0; c < 3; c++) o[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
    return o;
  }
  var I3 = [1, 0, 0, 0, 1, 0, 0, 0, 1];
  function rotOf(r) { r = r || [0, 0, 0]; return eulerToMat3((+r[0] || 0) * DEG, (+r[1] || 0) * DEG, (+r[2] || 0) * DEG); }
  function axisRot(axis, a) {
    var c = Math.cos(a), s = Math.sin(a);
    if (axis === 'x') return [1, 0, 0, 0, c, -s, 0, s, c];
    if (axis === 'z') return [c, -s, 0, s, c, 0, 0, 0, 1];
    return [c, 0, s, 0, 1, 0, -s, 0, c];
  }
  function det3(m) { return m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]); }
  // a transform: x_parent = p + s · A · x (A: a rotation, maybe times a mirror; s: a uniform scale)
  function tCompose(T, pos, A, s) {
    var d = m3v(T.A, (pos[0] || 0) * T.s, (pos[1] || 0) * T.s, (pos[2] || 0) * T.s);
    return { p: [T.p[0] + d[0], T.p[1] + d[1], T.p[2] + d[2]], A: m3mul(T.A, A || I3), s: T.s * (s == null ? 1 : s) };
  }
  var TID = { p: [0, 0, 0], A: I3, s: 1 };
  function rng(seed) { var x = (seed | 0) || 1; return function () { x ^= x << 13; x ^= x >>> 17; x ^= x << 5; return ((x >>> 0) % 1000003) / 1000003; }; }
  function compile(def, opts) {
    opts = opts || {};
    var out = [], depth = opts.depth || 0, include = opts.include || {}, errors = opts.errors || [];
    if (depth > 6) throw new Error('models that use each other too deeply');
    var env = Object.create(null);
    var given = opts.params || {};
    Object.keys(def.params || {}).forEach(function (k) {
      var spec = def.params[k], dv = spec && typeof spec === 'object' && !Array.isArray(spec) && 'default' in spec ? spec.default : spec;
      env[k] = resolve(given[k] != null ? given[k] : dv, env);
    });
    Object.keys(given).forEach(function (k) { if (!(k in env)) env[k] = resolve(given[k], env); });
    (Array.isArray(def.vars) ? def.vars : Object.keys(def.vars || {}).map(function (k) { return [k, def.vars[k]]; })).forEach(function (kv) {
      try { env[kv[0]] = resolve(kv[1], env); } catch (e) { errors.push(String(e.message || e)); }
    });
    function sub(e, extra) { var o = Object.create(e); for (var k in extra) o[k] = extra[k]; return o; }
    function emit(raw, T, env) {
      var p = resolve(raw, env);
      if (p.outline) p.outline = path2d(p.outline, p.curve_segments);
      if (p.holes) {                               // one hole (points, a path, a shape) or a list of them
        var hl = p.holes, one = typeof hl === 'string' || (!Array.isArray(hl) && typeof hl === 'object') || (Array.isArray(hl) && Array.isArray(hl[0]) && typeof hl[0][0] === 'number');
        p.holes = (one ? [hl] : hl).map(function (h) { return path2d(h, p.curve_segments); });
      }
      if (p.profile) p.profile = path2d(p.profile, p.curve_segments);
      if (p.section) p.section = path2d(p.section, p.curve_segments);
      if (p.path && p.shape === 'sweep') { var pc = path3d(p.path, p.smooth, p.closed, p.curve_segments); p.path = pc.pts; p.closed = pc.closed; }
      var R = p.rot ? rotOf(p.rot) : I3, M = m3mul(T.A, R), sc = p.scale == null ? [1, 1, 1] : Array.isArray(p.scale) ? p.scale.map(Number) : [+p.scale, +p.scale, +p.scale];
      sc = sc.map(function (v) { return v * T.s; });
      if (det3(M) < 0) { M = m3mul(M, [-1, 0, 0, 0, 1, 0, 0, 0, 1]); sc[0] = -sc[0]; }   // a mirror: a proper turn and a negative scale
      var pos = p.pos || [0, 0, 0], d = m3v(T.A, pos[0] * T.s, pos[1] * T.s, pos[2] * T.s);
      p.pos = [T.p[0] + d[0], T.p[1] + d[1], T.p[2] + d[2]]; p._R = M; p._S = sc; delete p.rot; delete p.scale;
      if (p.shape === 'csg') {                     // its pieces, in its own frame
        var mine = sub(env, {});
        p._ops = [];
        ['base', 'union', 'subtract', 'intersect'].forEach(function (mode) {
          if (raw[mode] == null) return;
          var list = []; walk(Array.isArray(raw[mode]) ? raw[mode] : [raw[mode]], TID, mine, list);
          p._ops.push({ mode: mode, parts: list });
        });
        delete p.base; delete p.union; delete p.subtract; delete p.intersect;
      }
      return p;
    }
    function walk(list, T, env, into) {
      (list || []).forEach(function (raw) {
        if (!raw || typeof raw !== 'object') return;
        try {
          if (!raw.op) { into.push(emit(raw, T, env)); return; }
          var o = {}; for (var key in raw) if (!CHILD_KEYS[key]) o[key] = resolve(raw[key], env);
          var items = raw.items || [], n, i, T2;
          switch (String(o.op)) {
            case 'group': walk(items, tCompose(T, o.pos || [0, 0, 0], rotOf(o.rot), o.scale), env, into); break;
            case 'array':
              n = Math.max(0, Math.min(2000, o.count | 0)); var st = o.step || o.offset || [1, 0, 0], rs = o.rot_step || [0, 0, 0], c0 = o.center ? (n - 1) / 2 : 0;
              for (i = 0; i < n; i++) {
                var f = i - c0;
                T2 = tCompose(T, [st[0] * f, (st[1] || 0) * f, (st[2] || 0) * f], rotOf([rs[0] * f, rs[1] * f, rs[2] * f]), 1);
                walk(items, T2, sub(env, { i: i, n: n, t: n > 1 ? i / (n - 1) : 0 }), into);
              }
              break;
            case 'grid':
              var cn = o.count || [1, 1, 1], gs = o.step || [1, 1, 1], nx = cn[0] | 0 || 1, ny = cn[1] | 0 || 1, nz = cn[2] | 0 || 1;
              if (nx * ny * nz > 4000) throw new Error('grid: more than 4000 copies');
              for (var gx = 0; gx < nx; gx++) for (var gy = 0; gy < ny; gy++) for (var gz = 0; gz < nz; gz++) {
                var px = (gx - (o.center ? (nx - 1) / 2 : 0)) * gs[0], py = (gy - (o.center ? (ny - 1) / 2 : 0)) * gs[1], pz = (gz - (o.center ? (nz - 1) / 2 : 0)) * gs[2];
                walk(items, tCompose(T, [px, py, pz], I3, 1), sub(env, { i: gx, j: gy, k: gz }), into);
              }
              break;
            case 'radial':
              n = Math.max(0, Math.min(2000, o.count | 0)); var arc = (o.arc != null ? +o.arc : 360), full = Math.abs(arc) >= 360, ax = o.axis || 'y';
              for (i = 0; i < n; i++) {
                var ang = ((o.start || 0) + arc * i / (full ? n : Math.max(1, n - 1))) * DEG, Rr = axisRot(ax, ang);
                T2 = tCompose(T, [0, 0, 0], Rr, 1); T2 = tCompose(T2, ax === 'y' ? [o.radius || 0, 0, 0] : ax === 'x' ? [0, o.radius || 0, 0] : [o.radius || 0, 0, 0], I3, 1);
                walk(items, T2, sub(env, { i: i, n: n, t: n > 1 ? i / n : 0, a: ang / DEG }), into);
              }
              break;
            case 'mirror':
              if (o.keep !== false) walk(items, T, env, into);
              var axes = Array.isArray(o.axis) ? o.axis : [o.axis || 'x'];
              var Mx = [1, 0, 0, 0, 1, 0, 0, 0, 1]; axes.forEach(function (a) { var q = a === 'x' ? 0 : a === 'y' ? 4 : 8; Mx[q] = -Mx[q]; });
              walk(items, tCompose(T, [0, 0, 0], Mx, 1), sub(env, { mirrored: 1 }), into);
              break;
            case 'along':
              var cv = path3d(o.path, o.smooth, o.closed, 12), P = cv.pts, L = [0];
              for (i = 1; i < P.length; i++) L.push(L[i - 1] + Math.hypot(P[i][0] - P[i - 1][0], P[i][1] - P[i - 1][1], P[i][2] - P[i - 1][2]));
              var total = L[L.length - 1] + (cv.closed ? Math.hypot(P[0][0] - P[P.length - 1][0], P[0][1] - P[P.length - 1][1], P[0][2] - P[P.length - 1][2]) : 0);
              n = o.count != null ? Math.max(1, Math.min(2000, o.count | 0)) : Math.max(1, Math.min(2000, Math.floor(total / (+o.spacing || 1)) + (cv.closed ? 0 : 1)));
              var PP = cv.closed ? P.concat([P[0]]) : P, LL = cv.closed ? L.concat([total]) : L;
              for (i = 0; i < n; i++) {
                var dist = cv.closed ? total * i / n : (n > 1 ? total * i / (n - 1) : 0), sgi = 1;
                while (sgi < PP.length - 1 && LL[sgi] < dist) sgi++;
                var A0 = PP[sgi - 1], B0 = PP[sgi], fr = (dist - LL[sgi - 1]) / ((LL[sgi] - LL[sgi - 1]) || 1);
                var pt = [A0[0] + (B0[0] - A0[0]) * fr, A0[1] + (B0[1] - A0[1]) * fr, A0[2] + (B0[2] - A0[2]) * fr];
                var Ra = I3;
                if (o.align !== false) { var tx = B0[0] - A0[0], tz = B0[2] - A0[2], ty = B0[1] - A0[1], yaw = Math.atan2(-tz, tx), pitch = Math.atan2(ty, Math.hypot(tx, tz)); Ra = m3mul(axisRot('y', yaw), axisRot('z', pitch)); }
                walk(items, tCompose(T, pt, Ra, 1), sub(env, { i: i, n: n, t: n > 1 ? i / (n - 1) : 0 }), into);
              }
              break;
            case 'scatter':
              n = Math.max(0, Math.min(2000, o.count | 0)); var rand = rng(o.seed || 1), placed = [], md = +o.min_dist || 0, tries = 0;
              for (i = 0; i < n && tries < n * 30; tries++) {
                var sx, sz;
                if (o.radius != null) { var rr = o.radius * Math.sqrt(rand()), th = rand() * 2 * Math.PI; sx = rr * Math.cos(th); sz = rr * Math.sin(th); }
                else { var ar = o.area || [10, 10]; sx = (rand() - 0.5) * ar[0]; sz = (rand() - 0.5) * ar[1]; }
                if (md && placed.some(function (q) { return Math.hypot(q[0] - sx, q[1] - sz) < md; })) continue;
                placed.push([sx, sz]);
                var ss = o.scale ? o.scale[0] + (o.scale[1] - o.scale[0]) * rand() : 1, yw = o.yaw === false ? 0 : rand() * 2 * Math.PI;
                walk(items, tCompose(T, [sx, 0, sz], axisRot('y', yw), ss), sub(env, { i: i, n: n, r: rand() }), into);
                i++;
              }
              break;
            case 'use':
              var sub_ = include[o.model];
              if (!sub_) { errors.push('use: ' + o.model + ' is not loaded (yet)'); break; }
              var inner = compile(sub_, { params: o.params || {}, include: include, depth: depth + 1, errors: errors });
              var Tu = tCompose(T, o.pos || [0, 0, 0], rotOf(o.rot), o.scale);
              inner.forEach(function (q) { into.push(placePart(q, Tu)); });
              break;
            case 'if': walk(o.test ? items : raw.else || [], T, env, into); break;
            default: errors.push('no operator ' + o.op);
          }
        } catch (e) { errors.push(String(e.message || e)); }
      });
    }
    function placePart(q, T) {                    // a part already flat, put through one more transform
      var p = Object.assign({}, q), M = m3mul(T.A, q._R || I3), sc = (q._S || [1, 1, 1]).map(function (v) { return v * T.s; });
      if (det3(M) < 0) { M = m3mul(M, [-1, 0, 0, 0, 1, 0, 0, 0, 1]); sc[0] = -sc[0]; }
      var d = m3v(T.A, q.pos[0] * T.s, q.pos[1] * T.s, q.pos[2] * T.s);
      p.pos = [T.p[0] + d[0], T.p[1] + d[1], T.p[2] + d[2]]; p._R = M; p._S = sc;
      return p;
    }
    walk(def.parts || [], TID, env, out);
    if (!opts.errors && errors.length && typeof console !== 'undefined') console.warn('model: ' + errors.join('; '));
    out.errors = errors;
    return out;
  }
  // the flat parts of a model (worked out once per model and settings)
  function flatParts(def) {
    if (!def) return [];
    if (!def._flat) { var errs = []; def._flat = compile(def, { params: def._params, include: def._include, errors: errs }); def._errors = errs; }
    return def._flat;
  }

  // terrain heights: value noise (tileable not needed), fractal
  function vnoise(seed) {
    var h = function (x, z) { var n = Math.sin(x * 127.1 + z * 311.7 + seed * 74.7) * 43758.5453; return n - Math.floor(n); };
    return function (x, z) {
      var xi = Math.floor(x), zi = Math.floor(z), xf = x - xi, zf = z - zi, u = xf * xf * (3 - 2 * xf), v = zf * zf * (3 - 2 * zf);
      var a = h(xi, zi), b = h(xi + 1, zi), c = h(xi, zi + 1), d = h(xi + 1, zi + 1);
      return (a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v) * 2 - 1;
    };
  }
  function terrainGrid(q) {
    var w = q.size[0], d = q.size[1], res = Math.max(2, Math.min(256, q.res | 0 || 64)), H = new Float32Array((res + 1) * (res + 1));
    var hs = q.heights, nz = vnoise(q.seed || 1), amp = q.amp != null ? +q.amp : 1, scl = q.scale_m || 8, oct = q.octaves || 4, flat = q.flat || 0;
    for (var j = 0; j <= res; j++) for (var i = 0; i <= res; i++) {
      var x = -w / 2 + w * i / res, z = -d / 2 + d * j / res, y;
      if (hs) { var gi = Math.round(i / res * (hs[0].length - 1)), gj = Math.round(j / res * (hs.length - 1)); y = +hs[gj][gi] || 0; }
      else { y = 0; var a = 1, f = 1 / scl, tot = 0; for (var o = 0; o < oct; o++) { y += a * nz(x * f, z * f); tot += a; a *= 0.5; f *= 2; } y = y / tot * amp; }
      if (flat) { var r = Math.hypot(x, z), fade = Math.min(1, Math.max(0, (r - flat) / Math.max(0.01, flat * 0.6))); y *= fade * fade * (3 - 2 * fade); }
      H[j * (res + 1) + i] = y;
    }
    q._res = res; q._H = H;
    var lo = Infinity, hi = -Infinity; for (var k = 0; k < H.length; k++) { lo = Math.min(lo, H[k]); hi = Math.max(hi, H[k]); }
    q._hlo = Math.min(lo, 0) - (q.thickness || 0.5); q._hhi = hi;
  }
  function terrainH(q, x, z) {
    var res = q._res, w = q.size[0], d = q.size[1], fx = Math.max(0, Math.min(res, (x / w + 0.5) * res)), fz = Math.max(0, Math.min(res, (z / d + 0.5) * res));
    var i = Math.min(res - 1, Math.floor(fx)), j = Math.min(res - 1, Math.floor(fz)), u = fx - i, v = fz - j, H = q._H, r1 = res + 1;
    var a = H[j * r1 + i], b = H[j * r1 + i + 1], c = H[(j + 1) * r1 + i], e = H[(j + 1) * r1 + i + 1];
    return a + (b - a) * u + (c - a) * v + (a - b - c + e) * u * v;
  }

  // ---------------------------------------------------------------- parts: normalise, bounds, signed distance
  // A part: { shape, pos:[x,y,z], rot:[deg x,y,z], color, ... } and its size fields (see README).
  function normPart(p) {
    var q = Object.assign({}, p);
    q.shape = String(p.shape || 'box').toLowerCase();
    q.pos = (p.pos || [0, 0, 0]).map(Number);
    if (p._R) q.R = p._R; else { var r = (p.rot || [0, 0, 0]).map(Number); q.R = eulerToMat3(r[0] * DEG, r[1] * DEG, r[2] * DEG); }
    q.S = p._S || (p.scale != null ? (Array.isArray(p.scale) ? p.scale.map(Number) : [+p.scale, +p.scale, +p.scale]) : null);
    if (q.S && q.S[0] === 1 && q.S[1] === 1 && q.S[2] === 1) q.S = null;
    if (q.shape === 'box') { q.size = (p.size || [1, 1, 1]).map(Number); q.bevel = Math.min(+p.bevel || 0, q.size[0] / 2, q.size[1] / 2, q.size[2] / 2); }
    if (q.shape === 'csg') {
      q.ops = (p._ops || []).map(function (o) { return { mode: o.mode, parts: o.parts.map(normPart) }; });
      var lo0 = [Infinity, Infinity, Infinity], hi0 = [-Infinity, -Infinity, -Infinity];
      q.ops.forEach(function (o) { if (o.mode === 'subtract' || o.mode === 'intersect') return; var b0 = modelBounds(o.parts, false); for (var k0 = 0; k0 < 3; k0++) { lo0[k0] = Math.min(lo0[k0], b0[0][k0]); hi0[k0] = Math.max(hi0[k0], b0[1][k0]); } });
      if (!isFinite(lo0[0])) { lo0 = [0, 0, 0]; hi0 = [0, 0, 0]; }
      q.clo = lo0; q.chi = hi0;
    }
    if (q.shape === 'sweep') {
      q.path = p.path || [[0, 0, 0], [1, 0, 0]]; q.closed = !!p.closed; q.radius = p.section ? 0 : (+p.radius || 0.05);
      q.section = p.section || null; q.frames = curveFrames(q.path, q.closed);
      var ext = q.radius; if (q.section) q.section.forEach(function (s0) { ext = Math.max(ext, Math.hypot(s0[0], s0[1])); });
      q.ext = ext; var lo1 = [Infinity, Infinity, Infinity], hi1 = [-Infinity, -Infinity, -Infinity];
      q.path.forEach(function (pt) { for (var k1 = 0; k1 < 3; k1++) { lo1[k1] = Math.min(lo1[k1], pt[k1] - ext); hi1[k1] = Math.max(hi1[k1], pt[k1] + ext); } });
      q.slo = lo1; q.shi = hi1;
    }
    if (q.shape === 'terrain') { q.size = (p.size || [20, 20]).map(Number); terrainGrid(q); }
    if (q.shape === 'sphere') q.radius = +p.radius || 0.5;
    if (q.shape === 'cylinder' || q.shape === 'cone') {
      q.height = +p.height || 1;
      var rr = p.radius != null ? +p.radius : 0.5;
      q.radiusTop = q.shape === 'cone' ? 0 : (p.radiusTop != null ? +p.radiusTop : rr);
      q.radiusBottom = p.radiusBottom != null ? +p.radiusBottom : rr;
    }
    if (q.shape === 'capsule') { q.radius = +p.radius || 0.25; q.height = p.height != null ? +p.height : 1; }
    if (q.shape === 'torus') { q.radius = +p.radius || 1; q.tube = +p.tube || 0.2; q.arc = (p.arc != null ? +p.arc : 360) * DEG; }
    if (q.shape === 'extrude') {
      q.outline = p.outline || p.shape2d || [[-0.5, 0], [0.5, 0], [0.5, 1], [-0.5, 1]];
      q.holes = p.holes || []; q.depth = +p.depth || 0.2;
    }
    if (q.shape === 'lathe') { q.profile = p.profile || [[0.5, 0], [0.5, 1]]; }
    if (q.shape === 'mesh') {
      q.v = p.v || []; q.f = p.f || [];
      var lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
      for (var i = 0; i + 2 < q.v.length; i += 3) for (var k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], q.v[i + k]); hi[k] = Math.max(hi[k], q.v[i + k]); }
      if (!isFinite(lo[0])) { lo = [0, 0, 0]; hi = [0, 0, 0]; }
      q.mlo = lo; q.mhi = hi;
    }
    q.collide = p.collide !== false;
    return q;
  }
  function localBox(q) {                          // half extents / bounds in the part's own frame: [lo, hi]
    switch (q.shape) {
      case 'box': return [[-q.size[0] / 2, -q.size[1] / 2, -q.size[2] / 2], [q.size[0] / 2, q.size[1] / 2, q.size[2] / 2]];
      case 'sphere': return [[-q.radius, -q.radius, -q.radius], [q.radius, q.radius, q.radius]];
      case 'cylinder': case 'cone': var r = Math.max(q.radiusTop, q.radiusBottom); return [[-r, -q.height / 2, -r], [r, q.height / 2, r]];
      case 'capsule': return [[-q.radius, -q.height / 2 - q.radius, -q.radius], [q.radius, q.height / 2 + q.radius, q.radius]];
      case 'torus': var R = q.radius + q.tube; return [[-R, -R, -q.tube], [R, R, q.tube]];
      case 'extrude':
        var lo = [Infinity, Infinity, -q.depth / 2], hi = [-Infinity, -Infinity, q.depth / 2];
        q.outline.forEach(function (p) { lo[0] = Math.min(lo[0], p[0]); lo[1] = Math.min(lo[1], p[1]); hi[0] = Math.max(hi[0], p[0]); hi[1] = Math.max(hi[1], p[1]); });
        return [lo, hi];
      case 'lathe':
        var rm = 0, y0 = Infinity, y1 = -Infinity;
        q.profile.forEach(function (p) { rm = Math.max(rm, p[0]); y0 = Math.min(y0, p[1]); y1 = Math.max(y1, p[1]); });
        return [[-rm, y0, -rm], [rm, y1, rm]];
      case 'mesh': return [q.mlo, q.mhi];
      case 'csg': return [q.clo, q.chi];
      case 'sweep': return [q.slo, q.shi];
      case 'terrain': return [[-q.size[0] / 2, q._hlo, -q.size[1] / 2], [q.size[0] / 2, q._hhi, q.size[1] / 2]];
    }
    return [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]];
  }
  function sdBox(x, y, z, hx, hy, hz) {
    var qx = Math.abs(x) - hx, qy = Math.abs(y) - hy, qz = Math.abs(z) - hz;
    return Math.hypot(Math.max(qx, 0), Math.max(qy, 0), Math.max(qz, 0)) + Math.min(Math.max(qx, qy, qz), 0);
  }
  function partSd(q, x, y, z) {                   // x,y,z in the part's frame
    switch (q.shape) {
      case 'box': var bv = q.bevel || 0; return sdBox(x, y, z, q.size[0] / 2 - bv, q.size[1] / 2 - bv, q.size[2] / 2 - bv) - bv;
      case 'sphere': return Math.hypot(x, y, z) - q.radius;
      case 'csg':
        var dc = Infinity;
        for (var oi = 0; oi < q.ops.length; oi++) {
          var op = q.ops[oi], dd = modelSd(op.parts, x, y, z, true);
          if (op.mode === 'base' || op.mode === 'union') dc = Math.min(dc, dd);
          else if (op.mode === 'subtract') dc = Math.max(dc, -dd);
          else if (op.mode === 'intersect') dc = Math.max(dc, dd);
        }
        return dc;
      case 'sweep': return sweepSd(q, x, y, z);
      case 'terrain':
        var hy = terrainH(q, x, z);
        return Math.max(y - hy, q._hlo - y, Math.abs(x) - q.size[0] / 2, Math.abs(z) - q.size[1] / 2);
      case 'cylinder': case 'cone':
        var t = Math.max(0, Math.min(1, (y + q.height / 2) / q.height)), r = q.radiusBottom + (q.radiusTop - q.radiusBottom) * t;
        return Math.max(Math.hypot(x, z) - r, Math.abs(y) - q.height / 2);
      case 'capsule': var yy = Math.max(-q.height / 2, Math.min(q.height / 2, y)); return Math.hypot(x, y - yy, z) - q.radius;
      case 'torus':
        var a = Math.atan2(y, x); if (a < 0) a += 2 * Math.PI;
        if (q.arc >= 2 * Math.PI - 1e-6 || a <= q.arc) return Math.hypot(Math.hypot(x, y) - q.radius, z) - q.tube;
        var e0 = [q.radius, 0], e1 = [q.radius * Math.cos(q.arc), q.radius * Math.sin(q.arc)];
        return Math.min(Math.hypot(x - e0[0], y - e0[1], z), Math.hypot(x - e1[0], y - e1[1], z)) - q.tube;
      case 'extrude': var d2 = shapeSd(q.outline, q.holes, x, y), dz = Math.abs(z) - q.depth / 2; return Math.max(d2, dz);
      case 'lathe':
        var pr = q.profile, rr = Math.hypot(x, z);
        if (!q._poly) { q._poly = pr.slice(); q._poly.push([0, pr[pr.length - 1][1]]); q._poly.unshift([0, pr[0][1]]); }
        return polySd(q._poly, rr, y);
      case 'mesh':
        var c = [(q.mlo[0] + q.mhi[0]) / 2, (q.mlo[1] + q.mhi[1]) / 2, (q.mlo[2] + q.mhi[2]) / 2];
        return sdBox(x - c[0], y - c[1], z - c[2], (q.mhi[0] - q.mlo[0]) / 2, (q.mhi[1] - q.mlo[1]) / 2, (q.mhi[2] - q.mlo[2]) / 2);
    }
    return 1;
  }
  function sweepSd(q, x, y, z) {                  // distance to a section swept along a polyline
    var P = q.path, F = q.frames, n = P.length, best = Infinity, bi = 0, bt = 0;
    var segs = q.closed ? n : n - 1;
    for (var i = 0; i < segs; i++) {
      var a = P[i], b = P[(i + 1) % n], ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2], l2 = ux * ux + uy * uy + uz * uz || 1e-12;
      var t = Math.max(0, Math.min(1, ((x - a[0]) * ux + (y - a[1]) * uy + (z - a[2]) * uz) / l2));
      var dx = x - a[0] - ux * t, dy = y - a[1] - uy * t, dz = z - a[2] - uz * t, d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < best) { best = d2; bi = i; bt = t; }
    }
    var f = bt < 0.5 ? F[bi] : F[(bi + 1) % n], a0 = P[bi], b0 = P[(bi + 1) % n];
    var cx = a0[0] + (b0[0] - a0[0]) * bt, cy = a0[1] + (b0[1] - a0[1]) * bt, cz = a0[2] + (b0[2] - a0[2]) * bt;
    var rx = x - cx, ry = y - cy, rz = z - cz;
    var u = rx * f.side[0] + ry * f.side[1] + rz * f.side[2], v = rx * f.up[0] + ry * f.up[1] + rz * f.up[2];
    var along = rx * f.t[0] + ry * f.t[1] + rz * f.t[2];
    var d2d = q.section ? polySd(q.section, u, v) : Math.hypot(u, v) - q.radius;
    if (!q.closed && ((bi === 0 && bt === 0 && along < 0) || (bi === segs - 1 && bt === 1 && along > 0))) return Math.max(d2d, Math.abs(along));
    return d2d;
  }
  function modelParts(def) { return flatParts(def).map(normPart); }
  function modelSd(parts, x, y, z, all) {
    var d = Infinity;
    for (var i = 0; i < parts.length; i++) {
      var q = parts[i]; if (!all && !q.collide) continue;
      var l = m3tv(q.R, x - q.pos[0], y - q.pos[1], z - q.pos[2]), s;
      if (q.S) { var S = q.S, m = Math.min(Math.abs(S[0]), Math.abs(S[1]), Math.abs(S[2])) || 1e-6; s = partSd(q, l[0] / S[0], l[1] / S[1], l[2] / S[2]) * m; }
      else s = partSd(q, l[0], l[1], l[2]);
      if (s < d) d = s;
    }
    return d;
  }
  function modelBounds(parts, collideOnly) {
    var lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    parts.forEach(function (q) {
      if (collideOnly && !q.collide) return;
      var b = localBox(q), S = q.S || [1, 1, 1];
      for (var i = 0; i < 8; i++) {
        var p = m3v(q.R, b[i & 1][0] * S[0], b[(i >> 1) & 1][1] * S[1], b[(i >> 2) & 1][2] * S[2]);
        for (var k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], p[k] + q.pos[k]); hi[k] = Math.max(hi[k], p[k] + q.pos[k]); }
      }
    });
    if (!isFinite(lo[0])) return [[-0.05, 0, -0.05], [0.05, 0.1, 0.05]];
    return [lo, hi];
  }

  // ---------------------------------------------------------------- collision particles, mass, inertia
  // Samples a model (scaled by `scale`) on a lattice of spacing `s`: the points inside give the mass, centre of mass
  // and inertia (uniform density, or the mass the model asks for); the layer of points within one spacing of the
  // surface, pushed to sit one radius under it, becomes the collision particles (radius 0.6 x spacing).
  function sampleModel(def, scale, spacing, opts) {
    opts = opts || {};
    var parts = modelParts(def), sc = scale || 1;
    var b = modelBounds(parts, true);
    var lo = b[0].map(function (v) { return v * sc; }), hi = b[1].map(function (v) { return v * sc; });
    var size = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    var s = spacing, maxPts = opts.maxLattice || 600000;
    var cells = function (sp) { return Math.ceil(size[0] / sp + 1) * Math.ceil(size[1] / sp + 1) * Math.ceil(size[2] / sp + 1); };
    while (cells(s) > maxPts) s *= 1.25;
    var r = s * 0.6;   // overlapping spheres: a smoother surface
    var sd = function (x, y, z) { return modelSd(parts, x / sc, y / sc, z / sc) * sc; };
    var nx = Math.ceil(size[0] / s) + 1, ny = Math.ceil(size[1] / s) + 1, nz = Math.ceil(size[2] / s) + 1;
    var ox = (lo[0] + hi[0]) / 2 - (nx - 1) * s / 2, oy = (lo[1] + hi[1]) / 2 - (ny - 1) * s / 2, oz = (lo[2] + hi[2]) / 2 - (nz - 1) * s / 2;
    var inside = [], shell = [];
    for (var i = 0; i < nx; i++) for (var j = 0; j < ny; j++) for (var k = 0; k < nz; k++) {
      var x = ox + i * s, y = oy + j * s, z = oz + k * s, d = sd(x, y, z);
      if (d <= 0) { inside.push(x, y, z); if (d > -1.2 * s) shell.push(x, y, z, d); }
    }
    if (!inside.length) {                          // thinner than the spacing: points along its middle
      for (i = 0; i < nx; i++) for (j = 0; j < ny; j++) for (k = 0; k < nz; k++) {
        x = ox + i * s; y = oy + j * s; z = oz + k * s; d = sd(x, y, z);
        if (d <= s * 0.75) { inside.push(x, y, z); shell.push(x, y, z, d); }
      }
    }
    if (!inside.length) { inside.push((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2); shell.push(inside[0], inside[1], inside[2], -r); }
    var n = inside.length / 3, volume = n * s * s * s;
    var phys = def && def.physics || {};
    var mass = opts.mass || (phys.mass != null ? +phys.mass * sc * sc * sc : volume * (phys.density || 400));
    if (!(mass > 0)) mass = 1;
    var com = [0, 0, 0];
    for (i = 0; i < inside.length; i += 3) { com[0] += inside[i]; com[1] += inside[i + 1]; com[2] += inside[i + 2]; }
    com = com.map(function (v) { return v / n; });
    var mp = mass / n, I = [0, 0, 0, 0, 0, 0, 0, 0, 0], cube = mp * s * s / 6;
    for (i = 0; i < inside.length; i += 3) {
      var px = inside[i] - com[0], py = inside[i + 1] - com[1], pz = inside[i + 2] - com[2];
      I[0] += mp * (py * py + pz * pz) + cube; I[4] += mp * (px * px + pz * pz) + cube; I[8] += mp * (px * px + py * py) + cube;
      I[1] -= mp * px * py; I[2] -= mp * px * pz; I[5] -= mp * py * pz;
    }
    I[3] = I[1]; I[6] = I[2]; I[7] = I[5];
    // the shell, pushed so that each particle's sphere touches the surface from inside
    var pts = [], h = s * 0.25;
    for (i = 0; i < shell.length; i += 4) {
      x = shell[i]; y = shell[i + 1]; z = shell[i + 2]; d = shell[i + 3];
      var gx = sd(x + h, y, z) - sd(x - h, y, z), gy = sd(x, y + h, z) - sd(x, y - h, z), gz = sd(x, y, z + h) - sd(x, y, z - h);
      var gl = Math.hypot(gx, gy, gz);
      if (gl > 1e-9 && d > -r * 4) { var m = (d + r) / gl; x -= gx * m; y -= gy * m; z -= gz * m; }
      pts.push(x - com[0], y - com[1], z - com[2]);
    }
    var maxR = 0;
    for (i = 0; i < pts.length; i += 3) maxR = Math.max(maxR, Math.hypot(pts[i], pts[i + 1], pts[i + 2]) + r);
    return { points: new Float32Array(pts), count: pts.length / 3, radius: r, spacing: s, mass: mass, com: com, inertia: I, invInertia: inv3(I), boundR: maxR, lo: lo, hi: hi };
  }

  // ---------------------------------------------------------------- the engine (shared description)
  // A body: { pos:[3], q:[4], v:[3], w:[3], kinematic:bool, sample (from sampleModel), friction }
  // Layout on the graphics card: 8 vec4 per body
  //   0 pos.xyz, invMass | 1 q | 2 v.xyz, kinematic | 3 w.xyz, - | 4,5,6 inverse inertia (local) columns + pStart, pCount, - | 7 -
  var BODY_F = 32;

  var WGSL = [
    'struct Params { dt: f32, gravity: f32, cell: f32, nP: u32, nB: u32, nCells: u32, slots: u32, omega: f32,',
    '  zeta: f32, mu: f32, linDamp: f32, angDamp: f32, floorY: f32, maxV: f32, pad1: f32, pad2: f32 };',
    '@group(0) @binding(0) var<uniform> P: Params;',
    '@group(0) @binding(1) var<storage, read_write> bodies: array<vec4<f32>>;',
    '@group(0) @binding(2) var<storage, read> pLocal: array<vec4<f32>>;',
    '@group(0) @binding(3) var<storage, read_write> pPos: array<vec4<f32>>;',
    '@group(0) @binding(4) var<storage, read_write> pVel: array<vec4<f32>>;',
    '@group(0) @binding(5) var<storage, read_write> pForce: array<vec4<f32>>;',
    '@group(0) @binding(6) var<storage, read_write> cellCount: array<atomic<u32>>;',
    '@group(0) @binding(7) var<storage, read_write> cellSlots: array<u32>;',
    'fn qrot(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> { let t = 2.0 * cross(q.xyz, v); return v + q.w * t + cross(q.xyz, t); }',
    'fn cellOf(p: vec3<f32>) -> vec3<i32> { return vec3<i32>(floor(p / P.cell)); }',
    'fn hashCell(c: vec3<i32>) -> u32 { let h = (bitcast<u32>(c.x) * 73856093u) ^ (bitcast<u32>(c.y) * 19349663u) ^ (bitcast<u32>(c.z) * 83492791u); return h % P.nCells; }',
    'fn contact(n: vec3<f32>, pen: f32, vrel: vec3<f32>, meff: f32) -> vec3<f32> {',
    '  let k = meff * P.omega * P.omega; let c = 2.0 * P.zeta * meff * P.omega;',
    '  let vn = dot(vrel, n); let fn_ = max(k * pen - c * vn, 0.0);',
    '  let vt = vrel - vn * n; let vtl = length(vt);',
    '  var ft = vec3<f32>(0.0);',
    '  if (vtl > 1e-5) { ft = -vt / vtl * min(P.mu * fn_, meff * P.omega * vtl); }',
    '  return fn_ * n + ft;',
    '}',
    '@compute @workgroup_size(64) fn clearGrid(@builtin(global_invocation_id) id: vec3<u32>) { if (id.x < P.nCells) { atomicStore(&cellCount[id.x], 0u); } }',
    '@compute @workgroup_size(64) fn toWorld(@builtin(global_invocation_id) id: vec3<u32>) {',
    '  let i = id.x; if (i >= P.nP) { return; }',
    '  let a = pLocal[2u * i]; let b = pLocal[2u * i + 1u];',
    '  let bi = u32(a.w);',
    '  let pos = bodies[bi * 8u]; let q = bodies[bi * 8u + 1u]; let v = bodies[bi * 8u + 2u]; let w = bodies[bi * 8u + 3u];',
    '  let r = qrot(q, a.xyz); let wp = pos.xyz + r;',
    '  pPos[i] = vec4<f32>(wp, b.x);',
    '  pVel[i] = vec4<f32>(v.xyz + cross(w.xyz, r), a.w);',
    '  let h = hashCell(cellOf(wp));',
    '  let k = atomicAdd(&cellCount[h], 1u);',
    '  if (k < P.slots) { cellSlots[h * P.slots + k] = i; }',
    '}',
    '@compute @workgroup_size(64) fn collide(@builtin(global_invocation_id) id: vec3<u32>) {',
    '  let i = id.x; if (i >= P.nP) { return; }',
    '  let pi = pPos[i]; let vi = pVel[i]; let bi = u32(vi.w);',
    '  let mi = pLocal[2u * i + 1u].y; let kinI = bodies[bi * 8u + 2u].w;',
    '  var f = vec3<f32>(0.0);',
    '  if (kinI < 0.5) {',
    '    let c = cellOf(pi.xyz);',
    '    for (var dz = -1; dz <= 1; dz++) { for (var dy = -1; dy <= 1; dy++) { for (var dx = -1; dx <= 1; dx++) {',
    '      let h = hashCell(c + vec3<i32>(dx, dy, dz)); let n = min(atomicLoad(&cellCount[h]), P.slots);',
    '      for (var k = 0u; k < n; k++) {',
    '        let j = cellSlots[h * P.slots + k]; if (j == i) { continue; }',
    '        let vj = pVel[j]; let bj = u32(vj.w); if (bj == bi) { continue; }',
    '        let pj = pPos[j]; let d = pi.xyz - pj.xyz; let dist = length(d); let rs = pi.w + pj.w;',
    '        if (dist < rs && dist > 1e-6) {',
    '          let mj = pLocal[2u * j + 1u].y; let kinJ = bodies[bj * 8u + 2u].w;',
    '          var meff = mi * mj / (mi + mj); if (kinJ > 0.5) { meff = mi; }',
    '          f += contact(d / dist, rs - dist, vi.xyz - vj.xyz, meff);',
    '        }',
    '      }',
    '    } } }',
    '    let pen = pi.w - (pi.y - P.floorY);',
    '    if (pen > 0.0) { f += contact(vec3<f32>(0.0, 1.0, 0.0), pen, vi.xyz, mi); }',
    '  }',
    '  pForce[i] = vec4<f32>(f, 0.0);',
    '}',
    'fn qmul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {',
    '  return vec4<f32>(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));',
    '}',
    'fn qmat(q: vec4<f32>) -> mat3x3<f32> {',
    '  let x = q.x; let y = q.y; let z = q.z; let w = q.w;',
    '  return mat3x3<f32>(vec3<f32>(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + z * w), 2.0 * (x * z - y * w)),',
    '                     vec3<f32>(2.0 * (x * y - z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + x * w)),',
    '                     vec3<f32>(2.0 * (x * z + y * w), 2.0 * (y * z - x * w), 1.0 - 2.0 * (x * x + y * y)));',
    '}',
    '@compute @workgroup_size(64) fn integrate(@builtin(global_invocation_id) id: vec3<u32>) {',
    '  let bi = id.x; if (bi >= P.nB) { return; }',
    '  let o = bi * 8u;',
    '  var pos = bodies[o]; var q = bodies[o + 1u]; var v = bodies[o + 2u]; var w = bodies[o + 3u];',
    '  let c0 = bodies[o + 4u]; let c1 = bodies[o + 5u]; let c2 = bodies[o + 6u];',
    '  let dt = P.dt;',
    '  if (v.w < 0.5) {',
    '    let mass = 1.0 / max(pos.w, 1e-9);',
    '    var F = vec3<f32>(0.0, -P.gravity * mass, 0.0); var T = vec3<f32>(0.0);',
    '    let p0 = u32(c0.w); let pn = u32(c1.w);',
    '    for (var k = p0; k < p0 + pn; k++) { let f = pForce[k].xyz; F += f; T += cross(pPos[k].xyz - pos.xyz, f); }',
    '    let vn = (v.xyz + F * pos.w * dt) * max(0.0, 1.0 - P.linDamp * dt);',
    '    let R = qmat(q); let Il = mat3x3<f32>(c0.xyz, c1.xyz, c2.xyz);',
    '    var wn = (w.xyz + (R * (Il * (transpose(R) * T))) * dt) * max(0.0, 1.0 - P.angDamp * dt);',
    '    let wl = length(wn); if (wl > 60.0) { wn = wn * (60.0 / wl); }',
    '    var vv = vn; let vl = length(vv); if (vl > P.maxV) { vv = vv * (P.maxV / vl); }',
    '    v = vec4<f32>(vv, v.w); w = vec4<f32>(wn, w.w);',
    '  }',
    '  pos = vec4<f32>(pos.xyz + v.xyz * dt, pos.w);',
    '  q = normalize(q + qmul(vec4<f32>(w.xyz * (0.5 * dt), 0.0), q));',
    '  bodies[o] = pos; bodies[o + 1u] = q; bodies[o + 2u] = v; bodies[o + 3u] = w;',
    '}'
  ].join('\n');

  // ---------------------------------------------------------------- the world as arrays (shared by both engines)
  function pack(bodies) {
    var nB = bodies.length, nP = 0;
    bodies.forEach(function (b) { nP += b.sample.count; });
    var B = new Float32Array(Math.max(1, nB) * BODY_F), L = new Float32Array(Math.max(1, nP) * 8), p0 = 0, maxR = 0.01;
    bodies.forEach(function (b, i) {
      var o = i * BODY_F, s = b.sample, inv = s.invInertia;
      B[o] = b.pos[0]; B[o + 1] = b.pos[1]; B[o + 2] = b.pos[2]; B[o + 3] = 1 / s.mass;
      B[o + 4] = b.q[0]; B[o + 5] = b.q[1]; B[o + 6] = b.q[2]; B[o + 7] = b.q[3];
      B[o + 8] = b.v ? b.v[0] : 0; B[o + 9] = b.v ? b.v[1] : 0; B[o + 10] = b.v ? b.v[2] : 0; B[o + 11] = b.kinematic ? 1 : 0;
      B[o + 12] = b.w ? b.w[0] : 0; B[o + 13] = b.w ? b.w[1] : 0; B[o + 14] = b.w ? b.w[2] : 0;
      // columns of the inverse inertia (row-major inv[r*3+c]: column c is inv[c], inv[3+c], inv[6+c])
      B[o + 16] = inv[0]; B[o + 17] = inv[3]; B[o + 18] = inv[6]; B[o + 19] = p0;
      B[o + 20] = inv[1]; B[o + 21] = inv[4]; B[o + 22] = inv[7]; B[o + 23] = s.count;
      B[o + 24] = inv[2]; B[o + 25] = inv[5]; B[o + 26] = inv[8];
      var mp = s.mass / Math.sqrt(s.count);   // the 'contact mass' of a particle: stiff enough to hold the body on a few points, soft enough to stay stable on many
      for (var k = 0; k < s.count; k++) {
        var lo = (p0 + k) * 8;
        L[lo] = s.points[k * 3]; L[lo + 1] = s.points[k * 3 + 1]; L[lo + 2] = s.points[k * 3 + 2]; L[lo + 3] = i;
        L[lo + 4] = s.radius; L[lo + 5] = mp;
      }
      p0 += s.count; maxR = Math.max(maxR, s.radius);
    });
    return { B: B, L: L, nB: nB, nP: nP, cell: 2 * maxR };
  }
  function settings(opts) {
    var sub = Math.max(1, opts.substeps | 0 || 8);
    return { sub: sub, gravity: opts.gravity != null ? +opts.gravity : 9.81, omegaK: opts.stiffness || 0.3, zeta: opts.damping != null ? +opts.damping : 0.45, mu: opts.friction != null ? +opts.friction : 0.6, linDamp: 0.05, angDamp: 0.4, maxV: 40, floorY: 0 };
  }
  function hashCell(x, y, z, n) { return (Math.imul(x, 73856093) ^ Math.imul(y, 19349663) ^ Math.imul(z, 83492791)) & (n - 1); }   // n: a power of two (the same cell as the shader's %)
  function nextPow2(n) { var p = 1; while (p < n) p <<= 1; return p; }

  // ---------------------------------------------------------------- engine on the processor
  function CpuEngine(opts) {
    this.kind = 'cpu'; this.S = settings(opts); this.S.sub = Math.max(2, Math.min(this.S.sub, opts.cpuSubsteps || 6)); this.W = null; this.serial = 0;
  }
  CpuEngine.prototype.load = function (bodies) {
    var w = pack(bodies);
    w.nCells = Math.max(4096, nextPow2(w.nP * 2)); w.slots = 16; w.cnt = new Uint32Array(w.nCells); w.slotsArr = new Uint32Array(w.nCells * w.slots);
    w.pPos = new Float32Array(Math.max(1, w.nP) * 4); w.pVel = new Float32Array(Math.max(1, w.nP) * 4); w.pF = new Float32Array(Math.max(1, w.nP) * 3);
    this.W = w; return Promise.resolve();
  };
  CpuEngine.prototype.setBody = function (i, pos, q, v, w, kinematic) {
    var B = this.W.B, o = i * BODY_F;
    B[o] = pos[0]; B[o + 1] = pos[1]; B[o + 2] = pos[2]; B[o + 4] = q[0]; B[o + 5] = q[1]; B[o + 6] = q[2]; B[o + 7] = q[3];
    B[o + 8] = v[0]; B[o + 9] = v[1]; B[o + 10] = v[2]; B[o + 11] = kinematic ? 1 : 0; B[o + 12] = w[0]; B[o + 13] = w[1]; B[o + 14] = w[2];
  };
  CpuEngine.prototype.step = function (frameDt, cb) {
    var W = this.W; if (!W || !W.nB) { if (cb) cb(W ? W.B : null, this.serial); return; }
    var S = this.S, dt = Math.min(frameDt, 1 / 30) / S.sub, omega = S.omegaK / dt;
    for (var s = 0; s < S.sub; s++) { cpuToWorld(W); cpuCollide(W, S, omega); cpuIntegrate(W, S, dt); }
    this.serial++;
    if (cb) cb(W.B, this.serial);
  };
  function cpuToWorld(W) {
    var B = W.B, L = W.L, nP = W.nP, cell = W.cell, NC = W.nCells, SL = W.slots, cnt = W.cnt, slots = W.slotsArr, PP = W.pPos, PV = W.pVel;
    cnt.fill(0);
    for (var i = 0; i < nP; i++) {                 // particles in the world, in their cells (as on the graphics card)
      var bi = L[i * 8 + 3], bo = bi * BODY_F, qx = B[bo + 4], qy = B[bo + 5], qz = B[bo + 6], qw = B[bo + 7];
      var lx = L[i * 8], ly = L[i * 8 + 1], lz = L[i * 8 + 2];
      var tx = 2 * (qy * lz - qz * ly), ty = 2 * (qz * lx - qx * lz), tz = 2 * (qx * ly - qy * lx);
      var r0 = lx + qw * tx + (qy * tz - qz * ty), r1 = ly + qw * ty + (qz * tx - qx * tz), r2 = lz + qw * tz + (qx * ty - qy * tx);
      var px = B[bo] + r0, py = B[bo + 1] + r1, pz = B[bo + 2] + r2;
      PP[i * 4] = px; PP[i * 4 + 1] = py; PP[i * 4 + 2] = pz; PP[i * 4 + 3] = L[i * 8 + 4];
      var wx = B[bo + 12], wy = B[bo + 13], wz = B[bo + 14];
      PV[i * 4] = B[bo + 8] + wy * r2 - wz * r1; PV[i * 4 + 1] = B[bo + 9] + wz * r0 - wx * r2; PV[i * 4 + 2] = B[bo + 10] + wx * r1 - wy * r0; PV[i * 4 + 3] = bi;
      var h = hashCell(Math.floor(px / cell) | 0, Math.floor(py / cell) | 0, Math.floor(pz / cell) | 0, NC);
      var kk = cnt[h]++; if (kk < SL) slots[h * SL + kk] = i;
    }
  }
  function cpuCollide(W, S, omega) {
    var B = W.B, L = W.L, nP = W.nP, cell = W.cell, NC = W.nCells, SL = W.slots, cnt = W.cnt, slots = W.slotsArr, PP = W.pPos, PV = W.pVel, PF = W.pF;
    var om2 = omega * omega, zc = 2 * S.zeta * omega, mu = S.mu, floorY = S.floorY;
    for (var i = 0; i < nP; i++) {
      var fx = 0, fy = 0, fz = 0, b1 = PV[i * 4 + 3];
      if (B[b1 * BODY_F + 11] < 0.5) {
        var px = PP[i * 4], py = PP[i * 4 + 1], pz = PP[i * 4 + 2], pr = PP[i * 4 + 3], mi = L[i * 8 + 5];
        var vix = PV[i * 4], viy = PV[i * 4 + 1], viz = PV[i * 4 + 2];
        var cx = Math.floor(px / cell) | 0, cy = Math.floor(py / cell) | 0, cz = Math.floor(pz / cell) | 0;
        for (var dx = -1; dx <= 1; dx++) for (var dy = -1; dy <= 1; dy++) for (var dz = -1; dz <= 1; dz++) {
          var hc = hashCell(cx + dx, cy + dy, cz + dz, NC), nn = cnt[hc] < SL ? cnt[hc] : SL;
          for (var n = 0; n < nn; n++) {
            var j = slots[hc * SL + n]; if (j === i || PV[j * 4 + 3] === b1) continue;
            var ddx = px - PP[j * 4], ddy = py - PP[j * 4 + 1], ddz = pz - PP[j * 4 + 2], d2 = ddx * ddx + ddy * ddy + ddz * ddz, rs = pr + PP[j * 4 + 3];
            if (d2 < rs * rs && d2 > 1e-12) {
              var dist = Math.sqrt(d2), mj = L[j * 8 + 5], meff = B[PV[j * 4 + 3] * BODY_F + 11] > 0.5 ? mi : mi * mj / (mi + mj);
              var nx = ddx / dist, ny = ddy / dist, nz = ddz / dist, vx = vix - PV[j * 4], vy = viy - PV[j * 4 + 1], vz = viz - PV[j * 4 + 2];
              var vn = vx * nx + vy * ny + vz * nz, fn = meff * (om2 * (rs - dist) - zc * vn); if (fn < 0) fn = 0;
              var tx = vx - vn * nx, ty = vy - vn * ny, tz = vz - vn * nz, tl = Math.sqrt(tx * tx + ty * ty + tz * tz);
              fx += fn * nx; fy += fn * ny; fz += fn * nz;
              if (tl > 1e-5) { var ft = Math.min(mu * fn, meff * omega * tl) / tl; fx -= tx * ft; fy -= ty * ft; fz -= tz * ft; }
            }
          }
        }
        var pen = pr - (py - floorY);
        if (pen > 0) {
          var fn2 = mi * (om2 * pen - zc * viy); if (fn2 < 0) fn2 = 0;
          var tl2 = Math.sqrt(vix * vix + viz * viz);
          fy += fn2;
          if (tl2 > 1e-5) { var ft2 = Math.min(mu * fn2, mi * omega * tl2) / tl2; fx -= vix * ft2; fz -= viz * ft2; }
        }
      }
      PF[i * 3] = fx; PF[i * 3 + 1] = fy; PF[i * 3 + 2] = fz;
    }
  }
  function cpuIntegrate(W, S, dt) {
    var B = W.B, PP = W.pPos, PF = W.pF, a;
    for (var b = 0; b < W.nB; b++) {
      var o = b * BODY_F;
      var pos = [B[o], B[o + 1], B[o + 2]], qq = [B[o + 4], B[o + 5], B[o + 6], B[o + 7]], v = [B[o + 8], B[o + 9], B[o + 10]], w = [B[o + 12], B[o + 13], B[o + 14]];
      if (B[o + 11] < 0.5) {
        var im = B[o + 3], F = [0, -S.gravity / im, 0], T = [0, 0, 0], p0 = B[o + 19], pn = B[o + 23];
        for (var k = p0; k < p0 + pn; k++) {
          var fx = PF[k * 3], fy = PF[k * 3 + 1], fz = PF[k * 3 + 2], rx = PP[k * 4] - pos[0], ry = PP[k * 4 + 1] - pos[1], rz = PP[k * 4 + 2] - pos[2];
          F[0] += fx; F[1] += fy; F[2] += fz; T[0] += ry * fz - rz * fy; T[1] += rz * fx - rx * fz; T[2] += rx * fy - ry * fx;
        }
        var ld = Math.max(0, 1 - S.linDamp * dt), ad = Math.max(0, 1 - S.angDamp * dt);
        for (a = 0; a < 3; a++) v[a] = (v[a] + F[a] * im * dt) * ld;
        var R = qToMat3(qq), Tl = m3tv(R, T[0], T[1], T[2]);
        var al = [B[o + 16] * Tl[0] + B[o + 20] * Tl[1] + B[o + 24] * Tl[2], B[o + 17] * Tl[0] + B[o + 21] * Tl[1] + B[o + 25] * Tl[2], B[o + 18] * Tl[0] + B[o + 22] * Tl[1] + B[o + 26] * Tl[2]];
        var aw = m3v(R, al[0], al[1], al[2]);
        for (a = 0; a < 3; a++) w[a] = (w[a] + aw[a] * dt) * ad;
        var wl = Math.hypot(w[0], w[1], w[2]); if (wl > 60) for (a = 0; a < 3; a++) w[a] *= 60 / wl;
        var vl = Math.hypot(v[0], v[1], v[2]); if (vl > S.maxV) for (a = 0; a < 3; a++) v[a] *= S.maxV / vl;
      }
      for (a = 0; a < 3; a++) pos[a] += v[a] * dt;
      var dq = qmul([w[0] * dt / 2, w[1] * dt / 2, w[2] * dt / 2, 0], qq);
      qq = qnorm([qq[0] + dq[0], qq[1] + dq[1], qq[2] + dq[2], qq[3] + dq[3]]);
      B[o] = pos[0]; B[o + 1] = pos[1]; B[o + 2] = pos[2]; B[o + 4] = qq[0]; B[o + 5] = qq[1]; B[o + 6] = qq[2]; B[o + 7] = qq[3];
      B[o + 8] = v[0]; B[o + 9] = v[1]; B[o + 10] = v[2]; B[o + 12] = w[0]; B[o + 13] = w[1]; B[o + 14] = w[2];
    }
  }

  // ---------------------------------------------------------------- engine on the graphics card (WebGPU)
  function GpuEngine(device, opts) {
    this.kind = 'webgpu'; this.dev = device; this.S = settings(opts); this.W = null; this.serial = 0; this.gen = 0;
    var mod = device.createShaderModule({ code: WGSL });
    this.module = mod;
    var mk = function (entry) { return device.createComputePipeline({ layout: 'auto', compute: { module: mod, entryPoint: entry } }); };
    this.pipes = { clearGrid: mk('clearGrid'), toWorld: mk('toWorld'), collide: mk('collide'), integrate: mk('integrate') };
    this.uniform = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.staging = []; this.lost = false;
  }
  GpuEngine.create = function (opts) {
    if (typeof navigator === 'undefined' || !navigator.gpu) return Promise.reject(new Error('This browser has no WebGPU'));
    return navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }).then(function (ad) {
      if (!ad) throw new Error('No WebGPU adapter');
      return ad.requestDevice();
    }).then(function (dev) {
      var e = new GpuEngine(dev, opts);
      dev.lost.then(function (info) { e.lost = true; if (e.onLost) e.onLost(info); });
      return e.module.getCompilationInfo ? e.module.getCompilationInfo().then(function (ci) {
        var errs = (ci.messages || []).filter(function (m) { return m.type === 'error'; });
        if (errs.length) throw new Error('WGSL: ' + errs.map(function (m) { return m.lineNum + ': ' + m.message; }).join('; '));
        return e;
      }) : e;
    });
  };
  GpuEngine.prototype.load = function (bodies) {
    var dev = this.dev, w = pack(bodies), U = GPUBufferUsage;
    if (this.W) ['bodies', 'pLocal', 'pPos', 'pVel', 'pForce', 'cellCount', 'cellSlots'].forEach(function (k) { this.W[k].destroy(); }, this);
    this.staging.forEach(function (s) { s.dead = true; }); this.staging = [];
    var buf = function (bytes, usage, data) {
      var b = dev.createBuffer({ size: Math.max(16, bytes), usage: usage, mappedAtCreation: !!data });
      if (data) { new Float32Array(b.getMappedRange()).set(data); b.unmap(); }
      return b;
    };
    w.nCells = Math.max(4096, nextPow2(w.nP * 2)); w.slots = 16;
    w.bodies = buf(w.B.byteLength, U.STORAGE | U.COPY_SRC | U.COPY_DST, w.B);
    w.pLocal = buf(w.L.byteLength, U.STORAGE, w.L);
    w.pPos = buf(Math.max(1, w.nP) * 16, U.STORAGE); w.pVel = buf(Math.max(1, w.nP) * 16, U.STORAGE); w.pForce = buf(Math.max(1, w.nP) * 16, U.STORAGE);
    w.cellCount = buf(w.nCells * 4, U.STORAGE); w.cellSlots = buf(w.nCells * w.slots * 4, U.STORAGE);
    var self = this, entries = [this.uniform, w.bodies, w.pLocal, w.pPos, w.pVel, w.pForce, w.cellCount, w.cellSlots].map(function (b, i) { return { binding: i, resource: { buffer: b } }; });
    w.groups = {};
    Object.keys(this.pipes).forEach(function (k) {
      var p = self.pipes[k], used = p.getBindGroupLayout(0);
      // 'auto' layouts only hold the bindings each entry point uses
      var need = { clearGrid: [0, 6], toWorld: [0, 1, 2, 3, 4, 6, 7], collide: [0, 1, 2, 3, 4, 5, 6, 7], integrate: [0, 1, 3, 5] }[k];
      w.groups[k] = dev.createBindGroup({ layout: used, entries: entries.filter(function (e) { return need.indexOf(e.binding) >= 0; }) });
    });
    this.W = w; this.gen++;
    return dev.queue.onSubmittedWorkDone ? dev.queue.onSubmittedWorkDone() : Promise.resolve();
  };
  GpuEngine.prototype.setBody = function (i, pos, q, v, w, kinematic) {
    if (!this.W || i >= this.W.nB) return;
    var a = new Float32Array(16), B = this.W.B, o = i * BODY_F;
    a[0] = pos[0]; a[1] = pos[1]; a[2] = pos[2]; a[3] = B[o + 3];
    a[4] = q[0]; a[5] = q[1]; a[6] = q[2]; a[7] = q[3];
    a[8] = v[0]; a[9] = v[1]; a[10] = v[2]; a[11] = kinematic ? 1 : 0;
    a[12] = w[0]; a[13] = w[1]; a[14] = w[2];
    B[o + 11] = a[11];
    this.dev.queue.writeBuffer(this.W.bodies, i * BODY_F * 4, a);
  };
  GpuEngine.prototype.step = function (frameDt, cb) {
    var W = this.W, dev = this.dev, S = this.S; if (!W || !W.nB || this.lost) return;
    var dt = Math.min(frameDt, 1 / 30) / S.sub;
    var u = new ArrayBuffer(64), f = new Float32Array(u), ui = new Uint32Array(u);
    f[0] = dt; f[1] = S.gravity; f[2] = W.cell; ui[3] = W.nP; ui[4] = W.nB; ui[5] = W.nCells; ui[6] = W.slots; f[7] = S.omegaK / dt;
    f[8] = S.zeta; f[9] = S.mu; f[10] = S.linDamp; f[11] = S.angDamp; f[12] = S.floorY; f[13] = S.maxV;
    dev.queue.writeBuffer(this.uniform, 0, u);
    var enc = dev.createCommandEncoder(), pipes = this.pipes, G = W.groups;
    var run = function (pass, k, n) { pass.setPipeline(pipes[k]); pass.setBindGroup(0, G[k]); pass.dispatchWorkgroups(Math.ceil(n / 64)); };
    var pass = enc.beginComputePass();
    for (var s = 0; s < S.sub; s++) {
      run(pass, 'clearGrid', W.nCells); run(pass, 'toWorld', W.nP); run(pass, 'collide', W.nP); run(pass, 'integrate', W.nB);
    }
    pass.end();
    // the bodies come back one frame later: a free staging buffer, or none this frame
    var st = null;
    for (var i = 0; i < this.staging.length; i++) if (!this.staging[i].busy) { st = this.staging[i]; break; }
    if (!st && this.staging.length < 3) { st = dev.createBuffer({ size: W.B.byteLength, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }); this.staging.push(st); }
    if (st) enc.copyBufferToBuffer(W.bodies, 0, st, 0, W.B.byteLength);
    dev.queue.submit([enc.finish()]);
    var serial = ++this.serial, gen = this.gen, self = this;
    if (st) {
      st.busy = true;
      st.mapAsync(GPUMapMode.READ).then(function () {
        if (!st.dead && gen === self.gen) {
          var out = new Float32Array(st.getMappedRange().slice(0));
          // keep the kinematic flags of the processor's copy (it is the one that sets them)
          for (var b = 0; b < W.nB; b++) out[b * BODY_F + 11] = W.B[b * BODY_F + 11];
          if (cb) cb(out, serial);
        }
        st.unmap(); st.busy = false;
        if (st.dead) st.destroy();
      }, function () { st.busy = false; });
    }
  };

  return {
    DEG: DEG, BODY_F: BODY_F, WGSL: WGSL, sampleModel: sampleModel, modelParts: modelParts, modelBounds: modelBounds, normPart: normPart,
    compile: compile, flatParts: flatParts, formula: formula, path2d: path2d, path3d: path3d, curveFrames: curveFrames, terrainH: terrainH,
    qmul: qmul, qrot: qrot, qnorm: qnorm, qFromYaw: qFromYaw, qToMat3: qToMat3, eulerToMat3: eulerToMat3,
    CpuEngine: CpuEngine, GpuEngine: GpuEngine, pack: pack
  };
})();
// ============================================================================================================
// Holodeck (EsaSim) · the view: an empty world with a floor, entered with a VR headset (WebXR: Oculus Rift,
// Quest Link, SteamVR headsets) or with mouse and keys. Your hands grab, move, turn and scale what is built; pins
// mark where things should go; a director camera films the scene from its own point of view; your avatar (a
// placeholder body) follows your head and hands. It starts in the lobby: a menu of the worlds made so far, or a new
// one. What is in each world comes from the project's assets:
//   worlds/<world>/scene.json   a world: its name, models (where: "at": "P1" or "pos", turned, scaled, static), pins,
//                               director camera, where you start; written by Save world (and by Claude)
//   worlds/<world>/claude.json  Claude's avatar in that world (worlds/claude-lobby.json in the lobby)
//   models/<name>.model.json    a model made of parts (esasim.parts/1), shared by all worlds, or models/<name>.glb
//   behaviours/<name>.py        behaviour scripts, run by the World host block on a worker
// The view picks up changed assets by itself, a few seconds after they are saved.
// While a session runs (the World host block), the view sends where you are, where you look and point, your pins
// and the objects' poses; the host's commands (push, move, colour, say) come back on its live telemetry.
// ============================================================================================================

function render(ctx) {
  'use strict';
  var THREE = ctx.THREE, C = VRCORE, P = ctx.params || {};
  var MM_TEST = false;   // (the motion test copy: a viewer only: no room, its own host channel, nothing saved; a walk test)
  if (MM_TEST && ctx.assets) { ['put', 'upload', 'remove', 'delete'].forEach(function (k) { if (typeof ctx.assets[k] === 'function') ctx.assets[k] = function () { return Promise.resolve({}); }; }); }
  if (!THREE) { ctx.status('three.js is missing in this frame', true); return; }
  ctx.keepAcrossRuns();                                 // a session starting must not reload the view (you may be in VR)
  // ---------------------------------------------------------------- a new version, without loading the page again
  // When the block gets a new version, this one asks for it (ctx.latestCode), stops itself (dispose) and runs the new
  // code in its place: the same renderer, so a VR session goes on; the same world, where you stand, what you changed.
  var HOT = ctx.hot || null, hotState = HOT && HOT.state || null;
  var alive = true, cleanups = [], frameErrs = {};
  function listen(t, type, fn, opt) { t.addEventListener(type, fn, opt); cleanups.push(function () { t.removeEventListener(type, fn, opt); }); }
  function every(fn, ms) { var id = setInterval(function () { if (alive) fn(); }, ms); cleanups.push(function () { clearInterval(id); }); return id; }
  function later(fn, ms) { return setTimeout(function () { if (alive) fn(); }, ms); }
  function on(ev, fn) { ctx.on(ev, function () { if (alive) return fn.apply(this, arguments); }); }
  function num(k, d) { var v = P[k]; return v === undefined || v === null || v === '' || isNaN(+v) ? d : +v; }
  function str(k, d) { var v = P[k]; return v === undefined || v === null || v === '' ? d : String(v); }
  var SPACING = Math.max(0.03, num('spacing', 0.08)), SUBSTEPS = Math.max(1, num('substeps', 8)) | 0;
  var PHYS_MODE = str('physics', 'auto'), PRESENCE_HZ = Math.max(0.5, num('presence_hz', 4)), REFRESH_S = Math.max(10, num('refresh_s', 10));   // (the project's files looked at again: at most every 10 s, each look is a request to the server)
  var FLOOR = Math.max(10, num('floor_size', 200)), MOVE_SPEED = num('move_speed', 2.0), SNAP = num('snap_turn_deg', 30) * Math.PI / 180;
  var LOBBY_CLAUDE = 'worlds/claude-lobby.json';
  var world = null;                                     // the world you are in ({slug, name, file, claudeFile}); null: the lobby
  var GUEST = ctx.guest || null;                        // a guest who came in with a guest link: {name, room, label}
  var SHARE = GUEST && GUEST.share ? GUEST.share : null; // a visitor of a world shared with them (signed in): {id, owner, world, name, perms: {talk, chat, move}}
  function shareNo(what) { note({ move: 'The owner of this world lets visitors look around, not move things', talk: 'The owner of this world has not turned talking on for visitors: write in the chat', chat: 'The owner of this world has not turned the chat on for visitors' }[what] || 'Not allowed here'); }
  function shareEdits() { return !!(SHARE && SHARE.perms.edit && !hostPeer()); }   // (a visitor the owner lets change the world, with the owner not here: their page saves it)
  var shareSaveT = 0;
  function shareSaveSoon() { clearTimeout(shareSaveT); shareSaveT = setTimeout(function () { if (dirty && shareEdits() && world) saveWorld(); }, 4000); }
  // the recorder: a guest page opened with #rec (the worker's browser): no body, no controls, the host's camera, recorded
  var REC = false;   // (no recorder page: streaming is in Holodeck PRO)
  if (GUEST) PHYS_MODE = 'off';                         // (the host's browser keeps the physics: a guest's world follows it)
  // Two host pages at once (two tabs, two computers): the newest hosts; the others stand by (no voice, no assistant, no answers)
  var HOST_SINCE = Date.now(), newerHost = 0, newerSeen = 0, hostBC = null, standbyShown = false;
  function hostStandby() {
    if (GUEST) return false;
    var by = newerHost > HOST_SINCE && Date.now() - newerSeen < 15000;
    if (!by && typeof room !== 'undefined' && room && room.peers) by = Object.keys(room.peers).some(function (id) { var a = room.peers[id]; return a.powner && +a.hs > HOST_SINCE && Date.now() - (a.seen || 0) < 15000; });
    if (by !== standbyShown) { standbyShown = by; try { note(by ? 'Another Holodeck page is hosting now: this one stands by (no voice, no assistant)' : 'This page is hosting again'); } catch (e) { } }
    return by;
  }
  try {
    if (!GUEST && window.BroadcastChannel) {
      hostBC = new BroadcastChannel(MM_TEST ? 'holodeck-host-mmtest' : 'holodeck-host');
      hostBC.onmessage = function (e) { var h = +(e.data && e.data.hs) || 0; if (h > HOST_SINCE) { newerHost = Math.max(newerHost, h); newerSeen = Date.now(); } };
      hostBC.postMessage({ hs: HOST_SINCE });
      every(function () { if (!hostStandby()) try { hostBC.postMessage({ hs: HOST_SINCE }); } catch (e) { } }, 5000);
      cleanups.push(function () { try { hostBC.close(); } catch (e) { } });
    }
  } catch (e) { }
  var dirty = false;                                    // changes since the world was last saved
  var AVATAR_LAYER = 5, PROP_LAYER = 6;
  var V3 = THREE.Vector3, Q4 = THREE.Quaternion, M4 = THREE.Matrix4;
  var dark = true;

  // ---------------------------------------------------------------- page layout
  var el = ctx.el;
  el.innerHTML = '';
  // ---- loading: the files the world fetches (its models, pictures, sounds, bodies), weighed by their sizes; while it
  // takes a while, a turning ring in the middle with how much has come (a guest's files come whole through the page:
  // counted as each arrives)
  var loading = { n: 0, bytes: 0, doneBytes: 0, files: 0, doneFiles: 0, since: 0, quiet: 0, el: null, txt: null, sub: null, shown: false };
  (function () {
    var A = ctx.assets; if (!A) return;
    ['buffer', 'json', 'text', 'image', 'blob'].forEach(function (k) {
      var f = A[k]; if (typeof f !== 'function') return;
      try {
        A[k] = function (a) {
          var p = f.apply(A, arguments); if (!p || typeof p.then !== 'function') return p;
          var sz = Math.max(1, +(a && a.size) || 20000);
          if (!loading.n) { loading.since = performance.now(); loading.bytes = loading.doneBytes = loading.files = loading.doneFiles = 0; }
          loading.n++; loading.files++; loading.bytes += sz;
          var end = function () { loading.n = Math.max(0, loading.n - 1); loading.doneFiles++; loading.doneBytes += sz; if (!loading.n) loading.quiet = performance.now(); };
          p.then(end, end); return p;
        };
      } catch (e) { }
    });
  })();
  function loadingUi(now) {
    var L = loading, want = L.n > 0 && now - L.since > 700 && !trip;   // (arriving or travelling: the veil shows it instead)
    if (!want) {
      if (L.shown && now - L.quiet > 400) { L.shown = false; L.el.style.opacity = '0'; setTimeout(function () { if (!L.shown) L.el.style.display = 'none'; }, 450); }
      return;
    }
    if (!L.el) {
      if (!document.getElementById('holo-spin-css')) { var css = document.createElement('style'); css.id = 'holo-spin-css'; css.textContent = '@keyframes holoSpin{to{transform:rotate(360deg)}}'; document.head.appendChild(css); }
      L.el = document.createElement('div'); L.el.style.cssText = 'position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);z-index:9;display:none;flex-direction:column;align-items:center;gap:10px;padding:18px 26px;border-radius:14px;background:rgba(12,15,22,.72);pointer-events:none;opacity:0;transition:opacity .4s';
      var ring = document.createElement('div'); ring.style.cssText = 'width:54px;height:54px;border-radius:50%;border:5px solid rgba(120,140,200,.22);border-top-color:#e0900a;animation:holoSpin .9s linear infinite';
      L.txt = document.createElement('div'); L.txt.style.cssText = 'font-size:15px;font-weight:600;color:#dfe6fb;letter-spacing:.02em';
      L.sub = document.createElement('div'); L.sub.style.cssText = 'font-size:12px;color:#9aa6c4';
      L.el.appendChild(ring); L.el.appendChild(L.txt); L.el.appendChild(L.sub); el.appendChild(L.el);
    }
    if (!L.shown) { L.shown = true; L.el.style.display = 'flex'; requestAnimationFrame(function () { if (L.shown) L.el.style.opacity = '1'; }); }
    var pct = Math.min(99, Math.floor(100 * L.doneBytes / Math.max(1, L.bytes)));
    L.txt.textContent = 'Loading the world… ' + pct + '%'; L.sub.textContent = L.doneFiles + ' of ' + L.files + ' files';
  }
  el.style.cssText = 'position:relative;overflow:hidden;overflow:clip;background:#0b0d12;font:13px/1.35 system-ui,-apple-system,Segoe UI,sans-serif;color:#e8ebf2;width:100%;height:100%;user-select:none';
  var css = document.createElement('style');
  css.textContent = [
    '.vr-bar{position:absolute;left:10px;bottom:10px;display:flex;gap:6px;align-items:center;flex-wrap:wrap;z-index:6}',
    '.vr-btn{background:#20263a;color:#e8ebf2;border:1px solid #39415c;border-radius:999px;padding:6px 11px;cursor:pointer;font:inherit}',
    '.vr-btn:hover{background:#2a3250}.vr-btn.on{background:#2f4ae0;border-color:#4f68ff}.vr-btn:disabled{opacity:.45;cursor:default}',
    // the icons at the top right (white; red when off), and the tabs at the left and right edges (people, chat)
    '.vr-tr{position:absolute;top:10px;right:10px;display:flex;gap:6px;align-items:center;z-index:7}',
    '.vr-live{order:-1;padding:5px 11px;border-radius:5px;background:#e5243b;color:#fff;font:800 13px/18px system-ui,sans-serif;letter-spacing:.1em;box-shadow:0 2px 10px rgba(229,36,59,.45);cursor:default;user-select:none}',
    '.vr-ico{position:relative;width:38px;height:38px;padding:0;display:inline-flex;align-items:center;justify-content:center;background:rgba(20,24,36,.86);color:#fff;border:1px solid #39415c;border-radius:50%;cursor:pointer;font:600 16px system-ui,sans-serif}',
    '.vr-ico:hover{background:#2a3250}.vr-ico.on{background:#2f4ae0;border-color:#4f68ff}.vr-ico.off{color:#ff4b4b;border-color:#8a2c2c;background:rgba(58,14,18,.9)}.vr-ico.off:hover{background:rgba(80,20,24,.95)}',
    '.vr-ico svg,.vr-tab svg{width:20px;height:20px;fill:none;stroke:currentColor;stroke-width:1.9;stroke-linecap:round;stroke-linejoin:round}',
    '.vr-ico.rec{color:#ff3b3b;border-color:#ff3b3b;animation:vrRec 1.2s ease-in-out infinite}@keyframes vrRec{50%{box-shadow:0 0 0 4px rgba(255,59,59,.3)}}',
    '.vr-ico .t{position:absolute;top:42px;right:0;padding:1px 6px;border-radius:6px;background:#e5243b;color:#fff;font:700 11px/16px system-ui,sans-serif;white-space:nowrap;pointer-events:none}',
    '.vr-tab{position:absolute;top:50%;transform:translateY(-50%);z-index:11;width:32px;padding:14px 0;display:flex;flex-direction:column;align-items:center;gap:10px;background:rgba(20,24,36,.9);color:#e8ebf2;border:1px solid #39415c;cursor:pointer;font:600 12px system-ui,sans-serif;letter-spacing:.1em;text-transform:uppercase}',
    '.vr-tab.l{left:0;border-left:0;border-radius:0 10px 10px 0}.vr-tab.r{right:0;border-right:0;border-radius:10px 0 0 10px}.vr-tab:hover{background:#2a3250}.vr-tab.on{background:#2f4ae0;border-color:#4f68ff}',
    '.vr-tab span{writing-mode:vertical-rl}.vr-tab.l span{transform:rotate(180deg)}',
    '.vr-tab .n{writing-mode:horizontal-tb;transform:none;min-width:20px;height:20px;padding:0 5px;box-sizing:border-box;border-radius:10px;background:#e5243b;color:#fff;font:700 11px/20px system-ui,sans-serif;text-align:center;letter-spacing:0}',
    '.vr-side-acts{display:flex;flex-wrap:wrap;gap:6px;padding:0 16px 12px}',
    '.vr-stat{position:absolute;left:10px;top:10px;z-index:3;background:rgba(10,12,18,.72);border:1px solid #2a3046;border-radius:9px;padding:7px 10px;max-width:46%;white-space:pre-line}',
    '.vr-dir{display:none;position:absolute;right:10px;top:10px;width:34%;aspect-ratio:16/9;z-index:2;border:1px solid #39415c;border-radius:9px;overflow:hidden;background:#000;cursor:pointer;box-shadow:0 6px 20px rgba(0,0,0,.5)}',
    '.vr-dir.big{display:block;left:0;top:0;right:0;bottom:0;width:auto;aspect-ratio:auto;border-radius:0;border:0}',
    '.vr-dir b{position:absolute;left:8px;top:6px;font-size:11px;letter-spacing:.06em;color:#fff;text-shadow:0 1px 3px #000;pointer-events:none}',
    '.vr-dir i{position:absolute;right:8px;top:8px;width:9px;height:9px;border-radius:50%;background:#e33;box-shadow:0 0 8px #f44}',
    '.vr-help{position:absolute;inset:40px 12% auto 12%;z-index:4;background:rgba(12,14,22,.95);border:1px solid #39415c;border-radius:12px;padding:16px 20px;display:none;max-height:80%;overflow:auto}',
    '.vr-help h3{margin:.2em 0 .5em;font-size:15px}.vr-help td{padding:2px 12px 2px 0;vertical-align:top}.vr-help td:first-child{color:#9fb0ff;white-space:nowrap}',
    '.vr-menu{position:absolute;inset:0 0 52px 0;z-index:5;background:rgba(8,10,16,.8);display:none;align-items:center;justify-content:center;overflow:auto}',
    '.vr-menu-box{width:min(920px,92%);padding:22px 0}.vr-menu h2{margin:0 0 4px;font-size:22px}.vr-menu p{margin:0 0 16px;color:#9aa3b8}',
    '.vr-cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:14px}.vr-list{display:flex;flex-direction:column;gap:10px;max-width:520px}',
    '.vr-card{background:#1b2133;border:1px solid #39415c;border-radius:12px;padding:0;overflow:hidden;cursor:pointer;text-align:left;color:inherit;font:inherit}',
    '.vr-card:hover{border-color:#4f68ff;background:#222a44}.vr-card .th{aspect-ratio:16/9;background:#2a3146 center/cover no-repeat;display:flex;align-items:center;justify-content:center;font-size:44px;color:#9fb0ff}',
    '.vr-card:focus{outline:3px solid #9fb0ff;outline-offset:2px}',
    '.vr-card b{display:block;padding:9px 12px 0;font-size:15px}.vr-card small{display:block;padding:2px 12px 10px;color:#9aa3b8}.vr-list .vr-card b{padding-top:12px}'
  ].join('\n');
  el.appendChild(css);
  var canvasWrap = document.createElement('div'); canvasWrap.style.cssText = 'position:absolute;inset:0'; el.appendChild(canvasWrap);
  var stat = document.createElement('div'); stat.className = 'vr-stat'; el.appendChild(stat);
  var dirBox = document.createElement('div'); dirBox.className = 'vr-dir'; dirBox.title = 'Director camera (on the page while you are in VR)';
  dirBox.innerHTML = '<b>DIRECTOR</b><i></i>'; el.appendChild(dirBox);
  var bar = document.createElement('div'); bar.className = 'vr-bar'; el.appendChild(bar);
  function button(text, title, fn) { var b = document.createElement('button'); b.className = 'vr-btn'; b.textContent = text; b.title = title || ''; b.onclick = fn; bar.appendChild(b); return b; }
  // the icons at the top right, in this order: worlds, mic, music, sounds, photo, record, help, settings
  var topRow = document.createElement('div'); topRow.className = 'vr-tr'; el.appendChild(topRow);
  // a press on these controls is theirs: it does not reach the view behind them (no turning the camera, no taking the mouse)
  function ownClicks(x) { ['pointerdown', 'pointerup', 'mousedown', 'mouseup', 'click', 'dblclick', 'wheel', 'contextmenu'].forEach(function (t) { x.addEventListener(t, function (e) { e.stopPropagation(); }); }); }
  ownClicks(topRow);
  el.addEventListener('scroll', function () { if (el.scrollLeft || el.scrollTop) { el.scrollLeft = 0; el.scrollTop = 0; } });   // (the view never slides sideways)
  var ICON = {
    globe: '<circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3a14 14 0 0 1 0 18M12 3a14 14 0 0 0 0 18"/>',
    mic: '<path d="M12 3a3 3 0 0 0-3 3v6a3 3 0 0 0 6 0V6a3 3 0 0 0-3-3z"/><path d="M5 11a7 7 0 0 0 14 0M12 18v3"/>',
    music: '<path d="M9 18V5l11-2v13"/><circle cx="6" cy="18" r="3"/><circle cx="17" cy="16" r="3"/>',
    sound: '<path d="M4 9h4l5-4v14l-5-4H4z"/><path d="M16.5 9a4 4 0 0 1 0 6M19 6.5a8 8 0 0 1 0 11"/>',
    soundOff: '<path d="M4 9h4l5-4v14l-5-4H4z"/><path d="M16 9.5l5 5M21 9.5l-5 5"/>',
    slash: '<path d="M4 4l16 16"/>',
    camera: '<path d="M4 8h3l2-3h6l2 3h3v11H4z"/><circle cx="12" cy="13" r="3.5"/>',
    video: '<rect x="3" y="7" width="13" height="10" rx="2"/><path d="M16 11l5-3v8l-5-3z"/>',
    stop: '<rect x="7" y="7" width="10" height="10" rx="1.5" fill="currentColor" stroke="none"/>',
    gear: '<path d="M12.22 2h-.44a2 2 0 0 0-2 2v.18a2 2 0 0 1-1 1.73l-.43.25a2 2 0 0 1-2 0l-.15-.08a2 2 0 0 0-2.73.73l-.22.38a2 2 0 0 0 .73 2.73l.15.1a2 2 0 0 1 1 1.72v.51a2 2 0 0 1-1 1.74l-.15.09a2 2 0 0 0-.73 2.73l.22.38a2 2 0 0 0 2.73.73l.15-.08a2 2 0 0 1 2 0l.43.25a2 2 0 0 1 1 1.73V20a2 2 0 0 0 2 2h.44a2 2 0 0 0 2-2v-.18a2 2 0 0 1 1-1.73l.43-.25a2 2 0 0 1 2 0l.15.08a2 2 0 0 0 2.73-.73l.22-.39a2 2 0 0 0-.73-2.73l-.15-.08a2 2 0 0 1-1-1.74v-.5a2 2 0 0 1 1-1.74l.15-.09a2 2 0 0 0 .73-2.73l-.22-.38a2 2 0 0 0-2.73-.73l-.15.08a2 2 0 0 1-2 0l-.43-.25a2 2 0 0 1-1-1.73V4a2 2 0 0 0-2-2z"/><circle cx="12" cy="12" r="3"/>',   // (a toothed gear)
    people: '<circle cx="9" cy="8" r="3"/><path d="M3 20a6 6 0 0 1 12 0"/><circle cx="17" cy="9" r="2.5"/><path d="M15.5 14.5A5 5 0 0 1 21 19"/>',
    chat: '<path d="M4 5h16v11H9l-5 4z"/>',
    vr: '<path d="M3 8.5a1.5 1.5 0 0 1 1.5-1.5h15A1.5 1.5 0 0 1 21 8.5v7a1.5 1.5 0 0 1-1.5 1.5h-4.2l-2-2.6h-2.6l-2 2.6H4.5A1.5 1.5 0 0 1 3 15.5z"/><circle cx="8" cy="11.5" r="1.6"/><circle cx="16" cy="11.5" r="1.6"/>',
    cast: '<circle cx="12" cy="12" r="2" fill="currentColor"/><path d="M8.5 8.5a5 5 0 0 0 0 7M15.5 8.5a5 5 0 0 1 0 7M5.6 5.6a9 9 0 0 0 0 12.8M18.4 5.6a9 9 0 0 1 0 12.8"/>'
  };
  function svg(p) { return '<svg viewBox="0 0 24 24" aria-hidden="true">' + p + '</svg>'; }
  function icoBtn(icon, title, order, fn) { var b = document.createElement('button'); b.className = 'vr-ico'; b.innerHTML = svg(icon); b.title = title || ''; b.setAttribute('aria-label', title || ''); b.style.order = order; b.onclick = fn; topRow.appendChild(b); return b; }
  var help = document.createElement('div'); help.className = 'vr-help'; el.appendChild(help);
  help.innerHTML = '<h3>Holodeck · controls</h3><table>' + [
    ['Grip (squeeze)', 'Grab what your hand touches, or what the ray points at (far grab). Both grips on one object: move, turn and scale it'],
    ['Wrist panel', 'Left wrist (left stick click shows or hides it): Save · New world · Worlds · Start session · Photo (what you see becomes the world\'s cover) · Exit VR, pressed with the right hand\'s ray and trigger'],
    ['A / X', 'Make the pointed or held object static ↔ physical'],
    ['B / Y', 'Ping the AI Assistant: “look at what I point at” (sent with your position)'],
    ['Left stick', 'Walk (where you look) · click: wrist monitor with the director view'],
    ['Right stick', 'Left/right: snap turn · up/down while far-grabbing: pull/push the object · click: a test cube in your hand'],
    ['Gamepad', 'Left stick: walk (press: run) · right stick: look · LT/RT: down/up · A: pin at the circle · B: remove pin · RB: grab/let go · X: static ↔ physical · Y: ping the AI Assistant · LB: test cube · right stick press: photo (the cover) · Start: save (lobby: new world) · Back: worlds · menus: D-pad and A'],
    ['3D mouse', 'Press 3D mouse once to connect it · push/pull the cap: walk · lift/press: up/down · twist: turn · tilt: look up/down · left button: pin (menus: press) · right button: grab/let go'],
    ['Editor / Player', 'The world\'s editor (not guests): G or the Editor button. Editor mode: you fly (Q/E or the 3D mouse: down/up), through walls, no gravity. Player mode: you walk, climb and fall like everyone; lifting the 3D mouse\'s cap still flies you up (press it down to land)'],
    ['Desktop', 'Left drag: look around · WASD / arrows or wheel: walk · Q/E: down/up (flying) · G: editor ↔ player · right click: menu (drop a pin, remove pins; on an object also Move / Rotate / Scale), then click to put it down (Esc: cancel) · F: static ↔ physical · C: photo · V: director ↔ first-person view · P: ping · T: test cube (X: clear them) · Space: jump · Shift+Space: pause physics · Del: remove pin']
  ].map(function (r) { return '<tr><td>' + r[0] + '</td><td>' + r[1] + '</td></tr>'; }).join('') + '</table><p style="color:#9aa3b8">Click anywhere on this panel to close it.</p>';
  help.onclick = function () { help.style.display = 'none'; };

  // ---------------------------------------------------------------- renderer, scene, floor, light
  var renderer = (HOT && HOT.renderer) || new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
  // sharper edges: beside the 4 samples a pixel, the picture is drawn bigger than the screen and the browser scales it down
  // (supersampling): 1.5 times on an ordinary screen, up to 2 when the frame rate allows; a screen that is already 2 (retina)
  // stays at 2. Too slow (under 45 a second): a step down, by itself; up again only after a minute steady at 57 or more
  // (it starts at the screen's own size and only goes up while the frame rate holds: at most about 8 million pixels drawn)
  var aa = { dpr: window.devicePixelRatio || 1, r: 0, lo: 0, hi: 0, t: 0, held: 0, down: -1e9 };
  aa.lo = Math.min(aa.dpr, 2); aa.hi = aa.dpr < 1.5 ? 2 : Math.min(aa.dpr, 2); aa.r = aa.lo;
  renderer.setPixelRatio(aa.r);
  function aaTune(now) {
    if (xrOn() || now - aa.t < 1000) return; aa.t = now; aa.held++;
    var fps = info.fps || 0, r = aa.r;
    if (fps < 45 && r > aa.lo && aa.held >= 2) { r = aa.lo; aa.down = now; }   // (slow, even stalled: straight back to the screen's own size)
    else if (fps >= 57 && aa.held >= 6 && r < aa.hi && now - aa.down > 60000) {
      var cw = el.clientWidth || 640, ch = el.clientHeight || 400, cap = Math.sqrt(8.3e6 / Math.max(1, cw * ch));
      r = Math.min(aa.hi, cap, r + 0.25); if (r < aa.r + 0.01) r = aa.r;
    }
    if (r !== aa.r) { aa.r = r; aa.held = 0; renderer.setPixelRatio(r); resize(); }
  }
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  if ('outputColorSpace' in renderer && THREE.SRGBColorSpace) renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = 1.0;
  var shaderErrs = [];                                  // shader errors (a guest reports them to the host: holodeck/guest-diag.json)
  try { renderer.debug.onShaderError = function (gl, prog, vs, fs) { try { shaderErrs.push(String(gl.getProgramInfoLog(prog) || '') + ' | ' + String(gl.getShaderInfoLog(fs) || '').slice(0, 600) + ' | ' + String(gl.getShaderInfoLog(vs) || '').slice(0, 300)); if (shaderErrs.length > 6) shaderErrs.shift(); } catch (e) { } }; } catch (e) { }
  renderer.xr.enabled = true; if (!renderer.xr.isPresenting) renderer.xr.setReferenceSpaceType('local-floor');
  if (renderer.xr.setFoveation) renderer.xr.setFoveation(0.5);
  renderer.domElement.style.cssText = 'width:100%;height:100%;display:block;outline:none;touch-action:none';
  renderer.domElement.tabIndex = 0;
  canvasWrap.appendChild(renderer.domElement);

  var scene = new THREE.Scene(), defaultSky = null;
  var SKY_TOP = new THREE.Color(0x6f8fb8), SKY_HOR = new THREE.Color(0xc9d3df), GROUND = new THREE.Color(0x4a4f57);
  scene.background = SKY_HOR.clone(); scene.fog = new THREE.Fog(0xc9d3df, 60, Math.min(FLOOR, 260));
  (function sky() {
    var g = new THREE.SphereGeometry(400, 32, 16), col = [], p = g.attributes.position;
    for (var i = 0; i < p.count; i++) { var t = Math.max(0, p.getY(i) / 400), c = SKY_HOR.clone().lerp(SKY_TOP, Math.pow(t, 0.6)); col.push(c.r, c.g, c.b); }
    g.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
    var m = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.BackSide, fog: false, depthWrite: false }));
    m.renderOrder = -10; m.layers.enableAll(); scene.add(m); defaultSky = m;
  })();
  function gridTexture() {
    var c = document.createElement('canvas'); c.width = c.height = 512; var g = c.getContext('2d');
    g.fillStyle = '#8d939c'; g.fillRect(0, 0, 512, 512);
    g.strokeStyle = 'rgba(40,44,52,.22)'; g.lineWidth = 1;
    for (var i = 0; i <= 10; i++) { var x = i * 51.2; g.beginPath(); g.moveTo(x, 0); g.lineTo(x, 512); g.stroke(); g.beginPath(); g.moveTo(0, x); g.lineTo(512, x); g.stroke(); }
    g.strokeStyle = 'rgba(30,33,40,.65)'; g.lineWidth = 3; g.strokeRect(0, 0, 512, 512);
    var t = new THREE.CanvasTexture(c); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(FLOOR, FLOOR);
    t.anisotropy = 8; if (THREE.SRGBColorSpace) t.colorSpace = THREE.SRGBColorSpace;
    return t;
  }
  var floor = new THREE.Mesh(new THREE.PlaneGeometry(FLOOR, FLOOR), new THREE.MeshStandardMaterial({ map: gridTexture(), roughness: 0.92, metalness: 0 }));
  floor.rotation.x = -Math.PI / 2; floor.receiveShadow = true; floor.userData.floor = true; floor.layers.enableAll(); scene.add(floor);
  var originMark = new THREE.Mesh(new THREE.RingGeometry(0.18, 0.22, 48), new THREE.MeshBasicMaterial({ color: 0x2f4ae0 }));
  originMark.rotation.x = -Math.PI / 2; originMark.position.y = 0.002; originMark.layers.enableAll(); scene.add(originMark);
  var hemi = new THREE.HemisphereLight(0xdfe8ff, 0x7a7f88, 1.25); hemi.layers.enableAll(); scene.add(hemi);
  var sun = new THREE.DirectionalLight(0xffffff, 2.2); sun.position.set(8, 14, 6); sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048); sun.shadow.bias = -0.0004; sun.shadow.normalBias = 0.02;
  var sc = sun.shadow.camera; sc.left = -18; sc.right = 18; sc.top = 18; sc.bottom = -18; sc.near = 0.5; sc.far = 60;
  sun.layers.enableAll(); scene.add(sun); scene.add(sun.target);
  // a world's lighting: worlds/<slug>/lighting.json (or "lighting" in its scene): hemi (sky fill), sun, env (reflections
  // and soft fill from the sky), exposure, sun_dir [x, y, z] (towards the sun), sun_color, hemi_sky, hemi_ground; live
  var LIGHT0 = { hemi: 1.25, sun: 2.2, env: 1, exposure: 1, sun_dir: [8, 14, 6] }, sunOff = new THREE.Vector3(8, 14, 6).normalize().multiplyScalar(45), lightId = null, shadowFixed = null;
  sc.far = 110; sc.near = 1; sc.updateProjectionMatrix();
  var voiceFx = { conf: null, key: null, bus: null };   // (the room's effect on voices: see voiceBus)
  var music = { conf: null, file: null, assetId: null, src: null, gain: null, loading: false, buf: null };   // (the world's background music: see updateMusic)
  var curLight = null;                                  // the world's lighting as its file has it (the settings panel edits it)
  function applyLighting(L) {
    curLight = L ? JSON.parse(JSON.stringify(L)) : {};
    L = Object.assign({}, LIGHT0, L || {});
    hemi.intensity = +L.hemi; sun.intensity = +L.sun; scene.environmentIntensity = +L.env;
    renderer.toneMappingExposure = +L.exposure; if (typeof dirRenderer !== 'undefined' && dirRenderer) dirRenderer.toneMappingExposure = +L.exposure;
    var d = Array.isArray(L.sun_dir) ? L.sun_dir : LIGHT0.sun_dir; sunOff.set(+d[0], +d[1], +d[2]).normalize().multiplyScalar(45);
    // the shadow box: by default it follows you (±18 m); "shadow_center" [x, y, z] pins it over a place (a whole room),
    // "shadow_size" its half width (m), "shadow_map" its resolution
    shadowFixed = Array.isArray(L.shadow_center) ? new THREE.Vector3(+L.shadow_center[0], +L.shadow_center[1] || 0, +L.shadow_center[2]) : null;
    var hs = +L.shadow_size || 18; sc.left = -hs; sc.right = hs; sc.top = hs; sc.bottom = -hs; sc.near = 1; sc.far = 110; sc.updateProjectionMatrix();
    var ms = Math.max(512, Math.min(4096, +L.shadow_map || 2048));
    if (sun.shadow.mapSize.x !== ms) { sun.shadow.mapSize.set(ms, ms); if (sun.shadow.map) { sun.shadow.map.dispose(); sun.shadow.map = null; } }
    sun.color.set(L.sun_color || '#ffffff'); hemi.color.set(L.hemi_sky || '#dfe8ff'); hemi.groundColor.set(L.hemi_ground || '#7a7f88');
    setProbe(L.probe); applySky(L.sky, L.background);
    try { buildShafts(L.shafts, L.sun_color); } catch (e) { note('Light shafts: ' + (e.message || e)); }
    voiceFx.conf = L.voice && typeof L.voice === 'object' ? L.voice : null; voiceFx.key = null;
    music.conf = L.music && typeof L.music === 'object' && L.music.file ? L.music : null;
    bloomConf = L.bloom === false ? null : Object.assign({ strength: 0.35, threshold: 0.8, radius: 0.85 }, typeof L.bloom === 'object' ? L.bloom : {});
  }
  var bloomConf = { strength: 0.35, threshold: 0.8, radius: 0.85 };
  // ---------------------------------------------------------------- light shafts: the sun's beams through the windows,
  // seen in the dusty air (lighting.json "shafts": {intensity, dust, windows: [{pos: [x, y, z] (bottom middle of the
  // opening, on the wall's inside face), along: "x" or "z" (the wall's direction), w, h (to the top of the arch),
  // mullion (width of the bar in the middle, m)}], stop: [[xmin, ymin, zmin], [xmax, ymax, zmax]] (where they end)}).
  // Each beam is the window's shape pushed along the sunlight; it glows softly (strongest where you look through most
  // of it), fades with distance, and slowly moving dust drifts in it
  var shaftGroup = null, shaftMat = null;
  function buildShafts(c, sunColor) {
    if (shaftGroup) { scene.remove(shaftGroup); shaftGroup.traverse(function (o) { if (o.geometry) o.geometry.dispose(); }); shaftGroup = null; }
    if (!c || !Array.isArray(c.windows) || !c.windows.length) return;
    var Ld = sunOff.clone().normalize().negate();             // the way the light travels
    var stop = Array.isArray(c.stop) ? c.stop : [[-9.95, 0.04, -6.95], [9.95, 8, 6.95]];
    if (!shaftMat) shaftMat = new THREE.ShaderMaterial({
      uniforms: { uTime: holoTime, uCol: { value: new THREE.Color() }, uI: { value: 0.05 }, uDust: { value: 0.5 } },
      vertexShader: 'attribute float aT;\nvarying float vT;\nvarying vec3 vW;\nvarying vec3 vN;\nvoid main() {\n  vT = aT; vec4 w = modelMatrix * vec4(position, 1.0); vW = w.xyz; vN = normalize(mat3(modelMatrix) * normal);\n  gl_Position = projectionMatrix * viewMatrix * w;\n}',
      fragmentShader: 'uniform float uTime;\nuniform vec3 uCol;\nuniform float uI;\nuniform float uDust;\nvarying float vT;\nvarying vec3 vW;\nvarying vec3 vN;\n' +
        'float h3(vec3 p) { p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }\n' +
        'float n3(vec3 x) { vec3 i = floor(x), f = fract(x); f = f * f * (3.0 - 2.0 * f);\n  return mix(mix(mix(h3(i), h3(i + vec3(1,0,0)), f.x), mix(h3(i + vec3(0,1,0)), h3(i + vec3(1,1,0)), f.x), f.y),\n             mix(mix(h3(i + vec3(0,0,1)), h3(i + vec3(1,0,1)), f.x), mix(h3(i + vec3(0,1,1)), h3(i + vec3(1,1,1)), f.x), f.y), f.z); }\n' +
        'void main() {\n  vec3 V = normalize(cameraPosition - vW);\n  float face = abs(dot(normalize(vN), V));\n  float soft = face * face * (0.35 + 0.65 * face);\n' +
        '  float fall = exp(-vT * 1.6) * smoothstep(0.0, 0.04, vT) * (1.0 - smoothstep(0.85, 1.0, vT));\n' +
        '  vec3 q = vW * 1.7 + vec3(uTime * 0.05, uTime * 0.012, -uTime * 0.03);\n  float d = n3(q) * 0.6 + n3(q * 2.7) * 0.4;\n  float dust = mix(1.0, 0.45 + 1.1 * d, uDust);\n' +
        '  float near = smoothstep(0.3, 1.6, distance(cameraPosition, vW));\n' +
        '  gl_FragColor = vec4(uCol * (uI * soft * fall * dust * near), 1.0);\n}',
      transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide, toneMapped: false
    });
    shaftMat.uniforms.uCol.value.set(sunColor || '#ffd0a0'); shaftMat.uniforms.uI.value = c.intensity != null ? +c.intensity : 0.05; shaftMat.uniforms.uDust.value = c.dust != null ? +c.dust : 0.5;
    shaftGroup = new THREE.Group(); shaftGroup.name = 'light-shafts';
    c.windows.forEach(function (win) {
      var w = +win.w || 1.8, h = +win.h || 3.9, g = (+win.mullion || 0) / 2, rs = w / 2, hs = h - rs, P = Array.isArray(win.pos) ? win.pos : [0, 0, 0];
      var along = win.along === 'x' ? new V3(1, 0, 0) : new V3(0, 0, 1), up = new V3(0, 1, 0), base = new V3(+P[0], +P[1], +P[2]);
      // the window's outline (one half or both halves, either side of the middle bar)
      function half(sign) {
        var pts = [[g, 0], [rs, 0], [rs, hs]], a1 = Math.acos(Math.min(1, g / rs));
        for (var k = 1; k <= 10; k++) { var a = a1 * k / 10; pts.push([rs * Math.cos(a), hs + rs * Math.sin(a)]); }
        if (g > 0) pts.push([g, hs + Math.sqrt(Math.max(0, rs * rs - g * g))]); else pts.push([0, h]);
        return pts.map(function (q) { return [q[0] * sign, q[1]]; });
      }
      var shapes = g > 0 ? [half(1), half(-1)] : [half(-1).slice().reverse().concat(half(1).slice(1))];
      shapes.forEach(function (pts) {
        var pos = [], ts = [], idx = [], n = pts.length;
        pts.forEach(function (q) {
          var p0 = base.clone().addScaledVector(along, q[0]).addScaledVector(up, q[1]);
          // how far until it leaves the room (the stop box)
          var tmax = 40;
          for (var ax = 0; ax < 3; ax++) { var dd = Ld.getComponent(ax); if (Math.abs(dd) < 1e-5) continue; var lim = dd > 0 ? stop[1][ax] : stop[0][ax]; var tt = (lim - p0.getComponent(ax)) / dd; if (tt > 0) tmax = Math.min(tmax, tt); }
          var p1 = p0.clone().addScaledVector(Ld, tmax);
          pos.push(p0.x, p0.y, p0.z, p1.x, p1.y, p1.z); ts.push(0, Math.min(1, tmax / 22));
        });
        for (var i = 0; i < n; i++) { var j = (i + 1) % n, a = i * 2, b = j * 2; idx.push(a, b, a + 1, b, b + 1, a + 1); }
        var geo = new THREE.BufferGeometry(); geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); geo.setAttribute('aT', new THREE.Float32BufferAttribute(ts, 1));
        geo.setIndex(idx); geo.computeVertexNormals();
        var m = new THREE.Mesh(geo, shaftMat); m.renderOrder = 4; m.frustumCulled = false; m.raycast = function () { }; m.userData.halo = false; m.layers.enableAll();
        shaftGroup.add(m);
      });
    });
    scene.add(shaftGroup);
  }
   // lighting.json "bloom": {strength, threshold, radius} or false
  // a world's sky (lighting.json "sky"): a gradient dome with the sun where the sun light comes from (its glow and
  // disc), distant dunes (a desert horizon), sand underfoot, and the reflections taken from that same sky
  // {zenith, mid, horizon, ground, sun (colour), dunes: true, sand: colour}
  var skyState = { key: null, mesh: null, dunes: null, env: null };
  function skyMaterial(c) {
    var col = function (v, d) { return new THREE.Color(v || d); };
    return new THREE.ShaderMaterial({
      uniforms: { zen: { value: col(c.zenith, '#2a3768') }, mid: { value: col(c.mid, '#c8677a') }, hor: { value: col(c.horizon, '#ffad5e') }, gnd: { value: col(c.ground, '#a8784a') },
        midFar: { value: col(c.mid_far || c.mid, '#4f6aa6') }, horFar: { value: col(c.horizon_far || c.horizon, '#9fb3d4') },
        cloudCov: { value: c.clouds != null ? +c.clouds : 0 }, cloudLit: { value: col(c.cloud_lit, '#ffc68a') }, cloudShade: { value: col(c.cloud_shade, '#6a5a7a') },
        sunCol: { value: col(c.sun, '#ffd9a0') }, sunDir: { value: sunOff }, uTime: holoTime },
      vertexShader: 'varying vec3 vDir;\nvoid main() { vDir = position; vec4 p = projectionMatrix * modelViewMatrix * vec4(position, 1.0); gl_Position = p; gl_Position.z = p.w * 0.99999; }',
      fragmentShader: 'uniform vec3 zen; uniform vec3 mid; uniform vec3 hor; uniform vec3 gnd; uniform vec3 sunCol; uniform vec3 sunDir;\n' +
        'uniform vec3 midFar; uniform vec3 horFar; uniform float cloudCov; uniform vec3 cloudLit; uniform vec3 cloudShade; uniform float uTime;\nvarying vec3 vDir;\n' +
        'float hsh(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }\n' +
        'float vn(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f); return mix(mix(hsh(i), hsh(i + vec2(1.0, 0.0)), f.x), mix(hsh(i + vec2(0.0, 1.0)), hsh(i + vec2(1.0, 1.0)), f.x), f.y); }\n' +
        'float fbm(vec2 p) { float s = 0.0, a = 0.5; for (int k = 0; k < 5; k++) { s += a * vn(p); p = p * 2.03 + vec2(1.7, 9.2); a *= 0.5; } return s; }\n' +
        'void main() {\n  vec3 d = normalize(vDir); float h = d.y; vec3 sd = normalize(sunDir);\n' +
        '  float az = 0.5 + 0.5 * dot(normalize(d.xz + 1e-5), normalize(sd.xz + 1e-5)); float w = pow(az, 1.6);\n' +
        '  vec3 hz = mix(horFar, hor, w), md = mix(midFar, mid, w);\n' +
        '  vec3 c = mix(hz, md, smoothstep(0.0, 0.2, h)); c = mix(c, zen, smoothstep(0.12, 0.75, h));\n' +
        '  if (cloudCov > 0.0 && h > 0.0) {\n    vec2 uv = d.xz / (h + 0.12) * 1.3 + vec2(uTime * 0.004, uTime * 0.0015);\n' +
        '    float n = fbm(uv * 1.6) * 0.7 + fbm(uv * vec2(0.6, 3.2) + 4.0) * 0.45;\n' +
        '    float cov = smoothstep(1.0 - cloudCov, 1.0 - cloudCov + 0.32, n) * smoothstep(0.0, 0.08, h) * (1.0 - smoothstep(0.55, 0.95, h));\n' +
        '    float lit = pow(max(dot(d, sd), 0.0), 3.0) * 0.8 + w * 0.35;\n' +
        '    vec3 cc = mix(cloudShade, cloudLit, clamp(lit + (n - 0.6) * 0.6, 0.0, 1.0));\n    c = mix(c, cc, cov * 0.9);\n  }\n' +
        '  if (h < 0.0) c = mix(hor * 0.8, gnd, smoothstep(0.0, 0.08, -h));\n' +
        '  float s = max(dot(d, sd), 0.0);\n' +
        '  c += sunCol * (pow(s, 5.0) * 0.45 * (1.0 - smoothstep(-0.05, 0.45, h)) + pow(s, 64.0) * 0.8);\n' +
        '  c += sunCol * smoothstep(0.99935, 0.99965, s) * 8.0;\n' +
        '  gl_FragColor = vec4(c, 1.0);\n  #include <tonemapping_fragment>\n  #include <colorspace_fragment>\n}',
      side: THREE.BackSide, depthWrite: false, fog: false
    });
  }
  function duneGeometry(seed) {                       // three rings of dunes far away, crests that rise and fall
    var pos = [], idx = [], uvs = [], N = 220, R = [[125, 7], [175, 12], [250, 20]], rnd = function (k) { var x = Math.sin(k * 127.1 + seed * 311.7) * 43758.5453; return x - Math.floor(x); };
    R.forEach(function (ring, ri) {
      var r = ring[0], amp = ring[1], base = pos.length / 3, ph = [rnd(ri + 1) * 6.28, rnd(ri + 7) * 6.28, rnd(ri + 13) * 6.28];
      for (var i = 0; i <= N; i++) {
        var a = i / N * Math.PI * 2, h = amp * (0.35 + 0.4 * (0.5 + 0.5 * Math.sin(a * 5 + ph[0])) * (0.6 + 0.4 * Math.sin(a * 11 + ph[1])) + 0.25 * Math.pow(0.5 + 0.5 * Math.sin(a * 23 + ph[2]), 3));
        var ca = Math.cos(a), sa = Math.sin(a), rr = r + 6 * Math.sin(a * 7 + ph[1]);
        pos.push(ca * (rr - 45), -0.3, sa * (rr - 45), ca * (rr - 8), h * 0.75, sa * (rr - 8), ca * rr, h, sa * rr, ca * (rr + 50), h * 0.15, sa * (rr + 50));
        uvs.push(ca * (rr - 45) / 6, sa * (rr - 45) / 6, ca * (rr - 8) / 6, sa * (rr - 8) / 6, ca * rr / 6, sa * rr / 6, ca * (rr + 50) / 6, sa * (rr + 50) / 6);
        if (i < N) for (var k = 0; k < 3; k++) { var q = base + i * 4 + k; idx.push(q, q + 4, q + 1, q + 1, q + 4, q + 5); }
      }
    });
    var g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2)); g.setIndex(idx); g.computeVertexNormals(); return g;
  }
  var sandMaps = {};                                  // wind-rippled sand with grains (tileable), by colour
  function sandSurface(col) {
    if (sandMaps[col]) return sandMaps[col];
    var base = srgb(col, '#d6bc90');
    var t0 = performance.now(), sf = makeSurface(512, 2.5, function (u, v) {
      var w = noise.fbm(u * 4, v * 4, 4, 3), w2 = noise.fbm(u * 2 + 5, v * 2, 2, 3), r = Math.sin(2 * Math.PI * (u * 9 + v * 2 + w * 2.4)) * (0.55 + 0.45 * smooth(-0.2, 0.3, w2)), gr = noise.fbm(u * 96, v * 96, 96, 2), k = 0.94 + 0.025 * r + 0.1 * gr + 0.08 * w;
      return [base[0] * k, base[1] * k, base[2] * k, r * 0.22 + gr * 0.3, 0.97];
    });
    work('sand texture', performance.now() - t0);
    return (sandMaps[col] = sf);
  }
  function sandOn(mat, col, rep) {
    var sf = sandSurface(col);
    ['map', 'normalMap', 'roughnessMap'].forEach(function (k) { var t = sf[k].clone(); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(rep, rep); t.needsUpdate = true; mat[k] = t; });
    mat.color.set('#ffffff'); mat.roughness = 1; mat.needsUpdate = true;
  }
  // lighting.json "background": a colour in place of the default sky when the world has none (black for a closed
  // cave: nothing bright outside it to show through a gap or come back in its reflections)
  function applySky(c, bg) {
    var key = JSON.stringify([c || null, (!c && bg) || null]); if (key === skyState.key) return; skyState.key = key;
    if (skyState.mesh) { scene.remove(skyState.mesh); skyState.mesh.geometry.dispose(); skyState.mesh.material.dispose(); skyState.mesh = null; }
    if (skyState.dunes) { scene.remove(skyState.dunes); skyState.dunes.geometry.dispose(); skyState.dunes.material.dispose(); skyState.dunes = null; }
    if (defaultSky) defaultSky.visible = !c && !bg;
    if (!c) {
      var bgc = bg ? new THREE.Color(bg) : null;
      scene.background = bgc ? bgc.clone() : SKY_HOR.clone(); scene.fog = new THREE.Fog(bgc ? bgc.clone() : 0xc9d3df, 60, Math.min(FLOOR, 260));
      floor.material.color.set('#ffffff'); floor.material.normalMap = null; floor.material.roughnessMap = null; floor.material.map = gridTexture(); floor.material.needsUpdate = true;
      if (skyState.env) { var old = scene.environment; scene.environment = skyState.env; skyState.env = null; if (old) old.dispose(); }
      return;
    }
    var sky = new THREE.Mesh(new THREE.SphereGeometry(450, 48, 24), skyMaterial(c)); sky.renderOrder = -10; sky.layers.enableAll(); sky.frustumCulled = false; sky.name = 'sky';
    scene.add(sky); skyState.mesh = sky;
    var hz = new THREE.Color(c.horizon || '#ffad5e'); scene.background = hz.clone(); scene.fog = new THREE.Fog(hz, 140, 430);
    if (c.sand || c.dunes) {
      var sand = c.sand || '#c4935a';
      sandOn(floor.material, sand, FLOOR / 3);
      if (c.dunes !== false) { var dm = new THREE.MeshStandardMaterial({ color: sand, roughness: 1, metalness: 0 }); sandOn(dm, sand, 1); var dn = new THREE.Mesh(duneGeometry(+c.seed || 3), dm); dn.receiveShadow = false; dn.layers.enableAll(); dn.name = 'dunes'; scene.add(dn); skyState.dunes = dn; }
    }
    try {                                             // reflections and soft light from this sky
      var es = new THREE.Scene(), em = new THREE.Mesh(new THREE.SphereGeometry(50, 32, 16), skyMaterial(c)); es.add(em);
      var gd = new THREE.Mesh(new THREE.CircleGeometry(49, 32), new THREE.MeshBasicMaterial({ color: c.sand || '#c4935a' })); gd.rotation.x = -Math.PI / 2; gd.position.y = -0.5; es.add(gd);
      var pm = new THREE.PMREMGenerator(renderer), tex = pm.fromScene(es, 0.02).texture; pm.dispose(); em.geometry.dispose(); em.material.dispose(); gd.geometry.dispose(); gd.material.dispose();
      if (!skyState.env) skyState.env = scene.environment; else if (scene.environment) scene.environment.dispose();
      scene.environment = tex;
    } catch (e) { note('Sky reflections: ' + (e.message || e)); }
    scheduleProbe(1500);
  }
  // a reflection probe (lighting.json "probe": {center, box: [[min], [max]], size}): the room seen from one point,
  // captured again a moment after anything changes; materials with "probe": true reflect it, projected onto the
  // room's box so that columns, windows and lamps land where they are (polished floors, marble)
  var probe = { conf: null, due: 0, crt: null, cam: null, pmrem: null, rt: null, mats: [],
    pos: { value: new THREE.Vector3() }, bmin: { value: new THREE.Vector3(-10, 0, -10) }, bmax: { value: new THREE.Vector3(10, 8, 10) } };
  // stalls: frames that took over 100 ms, with the heavy work done just before them (holodeck/perf.json, for Claude)
  var perf = { work: [], stalls: [], saved: 0, frames: 0, since: Date.now() };
  function work(what, ms) { if (ms >= 15) { perf.work.push({ t: Date.now(), what: what, ms: Math.round(ms) }); if (perf.work.length > 40) perf.work.shift(); } }
  // where a frame's time goes (holodeck/perf.json "prof", every 10 s): the work before drawing, the drawing on the
  // processor, the drawing on the graphics card (a timer query), what was drawn, and the heaviest objects
  var prof = { n: 0, upd: 0, cpu: 0, gpu: 0, gpuN: 0, flare: 0, q: null, ext: null, calls: 0, tris: 0 };
  try { prof.ext = renderer.getContext().getExtension('EXT_disjoint_timer_query_webgl2'); } catch (e) { }
  function profGpuBegin() {
    var gl = renderer.getContext(), x = prof.ext; if (!x || xrOn()) return null;
    if (prof.q) {                                            // the last frame's answer, when it is ready
      if (gl.getQueryParameter(prof.q, gl.QUERY_RESULT_AVAILABLE)) { if (!gl.getParameter(x.GPU_DISJOINT_EXT)) { prof.gpu += gl.getQueryParameter(prof.q, gl.QUERY_RESULT) / 1e6; prof.gpuN++; } gl.deleteQuery(prof.q); prof.q = null; }
      else return null;
    }
    var q = gl.createQuery(); gl.beginQuery(x.TIME_ELAPSED_EXT, q); return q;
  }
  function profGpuEnd(q) { if (!q) return; var gl = renderer.getContext(); gl.endQuery(prof.ext.TIME_ELAPSED_EXT); prof.q = q; }
  function profReport() {
    var n = Math.max(1, prof.n), r = { frames: prof.n, update_ms: +(prof.upd / n).toFixed(2), flare_ms: +(prof.flare / n).toFixed(2), draw_cpu_ms: +(prof.cpu / n).toFixed(2),
      draw_gpu_ms: prof.gpuN ? +(prof.gpu / prof.gpuN).toFixed(2) : null, calls: Math.round(prof.calls / n), tris: Math.round(prof.tris / n),
      programs: (renderer.info.programs || []).length, textures: renderer.info.memory.textures, geometries: renderer.info.memory.geometries,
      canvas: [renderer.domElement.width, renderer.domElement.height], pixelRatio: renderer.getPixelRatio(), xr: xrOn(), bloom: !!bloomConf, view: viewMode, engine: 301 };
    r.parts_ms = {}; Object.keys(prof.parts || {}).forEach(function (k) { r.parts_ms[k] = +(prof.parts[k] / n).toFixed(2); }); prof.parts = {};   // (each part of a frame, per frame)
    r.renders = {}; Object.keys(prof.rend || {}).forEach(function (k) { var e = prof.rend[k]; r.renders[k] = { per_frame: +(e.n / n).toFixed(2), ms_each: +(e.ms / e.n).toFixed(2), calls_each: Math.round(e.calls / e.n), from: e.from || null }; }); prof.rend = {};
    try {
      var heavy = [];
      objList.forEach(function (o) {
        var t = 0, m = 0, sh = 0; o.root.traverse(function (x) { if (!x.isMesh || !x.visible) return; m++; var g = x.geometry, c = g.index ? g.index.count : (g.attributes.position ? g.attributes.position.count : 0); var k = x.isInstancedMesh ? x.count : 1; t += c / 3 * k; if (x.castShadow) sh++; });
        heavy.push({ id: o.id, meshes: m, tris: Math.round(t), shadow_casters: sh });
      });
      heavy.sort(function (a, b) { return b.tris - a.tris; }); r.heavy = heavy.slice(0, 10);
      var lights = []; scene.traverse(function (x) { if (x.isLight && x.visible) lights.push(x.type + (x.castShadow ? '+shadow' : '')); }); r.lights = lights;
    } catch (e) { r.err = String(e.message || e); }
    prof.n = prof.upd = prof.cpu = prof.gpu = prof.gpuN = prof.flare = prof.calls = prof.tris = 0;
    return r;
  }
  function perfFrame(gap) {
    perf.frames++;
    var pc = renderer.info.programs ? renderer.info.programs.length : 0;
    if (perf.pc != null && pc > perf.pc) work('compiled ' + (pc - perf.pc) + ' new shaders', 99); perf.pc = pc;
    if (gap > 100) { var now = Date.now(); perf.stalls.push({ t: new Date(now).toISOString(), ms: Math.round(gap), xr: xrOn(), before: perf.work.filter(function (w) { return now - w.t < gap + 400; }).map(function (w) { return w.what + ' ' + w.ms + 'ms'; }) }); if (perf.stalls.length > 60) perf.stalls.shift(); }
    if (!GUEST && Date.now() - (perf.savedT || 0) > 30000) {
      perf.saved = perf.stalls.length; perf.savedT = Date.now();
      try { ctx.assets.put('holodeck/perf.json', JSON.stringify({ updated: new Date().toISOString(), fps: info.fps, frames: perf.frames, since: new Date(perf.since).toISOString(), prof: profReport(), stalls: perf.stalls.slice(-12) }, null, 1)); } catch (e) { }
    }
  }
  function scheduleProbe(ms) { if (probe.conf) probe.due = Math.max(performance.now() + (ms || 4000), (probe.last || 0) + 15000); }   // quiet a while first, at most every 15 s
  function captureProbe() {
    var c = probe.conf, size = Math.max(64, Math.min(1024, +c.size || 256));
    if (!probe.cam || probe.crt.width !== size) {
      if (probe.crt) probe.crt.dispose();
      probe.crt = new THREE.WebGLCubeRenderTarget(size, { type: THREE.HalfFloatType, generateMipmaps: false });
      probe.cam = new THREE.CubeCamera(0.05, 300, probe.crt); scene.add(probe.cam);
      probe.cam.layers.set(0); probe.cam.layers.enable(AVATAR_LAYER);   // (what the director sees: not the white-out of a portal, the sign, the director's camera, the flare)
      if (!probe.pmrem) probe.pmrem = new THREE.PMREMGenerator(renderer);
    }
    var ce = Array.isArray(c.center) ? c.center : [0, 1.6, 0], bx = Array.isArray(c.box) ? c.box : [[-10, 0, -10], [10, 8, 10]];
    probe.cam.position.set(+ce[0], +ce[1], +ce[2]); probe.pos.value.copy(probe.cam.position);
    probe.bmin.value.set(+bx[0][0], +bx[0][1], +bx[0][2]); probe.bmax.value.set(+bx[1][0], +bx[1][1], +bx[1][2]);
    var t0 = performance.now();
    var sau = renderer.shadowMap.autoUpdate; renderer.shadowMap.autoUpdate = false;   // (the shadows are already drawn this frame)
    try { probe.cam.update(renderer, scene); } catch (e) { renderer.shadowMap.autoUpdate = sau; note('Reflection probe: ' + (e.message || e)); return; }
    renderer.shadowMap.autoUpdate = sau; probe.last = performance.now();
    var old = probe.rt; probe.rt = probe.pmrem.fromCubemap(probe.crt.texture);
    probe.mats.forEach(function (m) { var had = !!m.envMap; m.envMap = probe.rt.texture; if (!had) m.needsUpdate = true; });
    if (old) old.dispose();
    info.probeMs = Math.round(performance.now() - t0); work('reflection snapshot', info.probeMs);
  }
  function setProbe(conf) {
    probe.conf = conf && typeof conf === 'object' ? conf : null;
    if (probe.conf) { scheduleProbe(800); var pt = performance.now(); probe.early = [pt + 2500, pt + 7000, pt + 16000]; }   // (and again as the room comes in: what loads slowly, a guest's especially, is in the later ones)
    else { probe.mats.forEach(function (m) { if (m.envMap) { m.envMap = null; m.needsUpdate = true; } }); if (probe.rt) { probe.rt.dispose(); probe.rt = null; } }
  }
  function loadLighting() {
    var f = world ? world.file.replace(/scene\.json$/, 'lighting.json') : null, a = f ? ctx.assets.list().filter(function (x) { return x.name === f; })[0] : null, id = a ? a.id : 'scene:' + JSON.stringify((sceneDef && sceneDef.lighting) || null);
    if (id === lightId) return; lightId = id;
    if (!a) { applyLighting(sceneDef && sceneDef.lighting); return; }
    ctx.assets.json(a).then(function (L) { if (lightId !== id) return; if (curLight && JSON.stringify(L) === JSON.stringify(curLight)) return; applyLighting(L); }, function () { note('lighting.json: not valid JSON'); });   // (the file the settings just saved: already applied)
  }

  // ---------------------------------------------------------------- you: the rig (where you stand), your eyes
  var rig = new THREE.Group(); scene.add(rig);
  var camera = new THREE.PerspectiveCamera(70, 1, 0.03, 800);
  camera.position.set(0, 1.65, 0); camera.layers.enable(PROP_LAYER); rig.add(camera);
  var saved = (hotState && hotState.saved) || ctx.state || {};
  var look = { yaw: 0, pitch: -0.12 };
  if (saved.rig) { rig.position.set(saved.rig.x || 0, 0, saved.rig.z == null ? 4 : saved.rig.z); rig.rotation.y = saved.rig.yaw || 0; } else rig.position.set(0, 0, 4);
  var xrActive = false;                                 // from the moment the headset's session is ours (three.js says so a frame later)
  function xrOn() { return renderer.xr.isPresenting || xrActive; }
  function headPose() {                                // the eyes in the world, VR or not
    // (in VR three.js copies the headset's pose into this camera, which is a child of the rig: its world matrix is right
    // in both cases, where the XR array camera's own matrix is relative to the rig)
    var cam = camera;
    cam.updateWorldMatrix(true, false);
    var p = new V3(), q = new Q4(); cam.matrixWorld.decompose(p, q, new V3());
    return { pos: p, quat: q, fwd: new V3(0, 0, -1).applyQuaternion(q) };
  }

  // ---------------------------------------------------------------- status lines (page and VR wrist panel)
  var notes = [], notesDirty = true;
  function note(text) { notes.push({ t: Date.now(), text: String(text) }); if (notes.length > 5) notes.shift(); notesDirty = true; }
  var info = { physics: 'starting', session: false, fps: 0, bodies: 0, particles: 0 };

  // ---------------------------------------------------------------- surfaces: procedural textures (marble, tiles, gold…) and reflections
  // A part asks for one with "material": "<id>": the project's library (materials/<id>.material.json, esasim.material/1)
  // first, then the built-in ones (BUILTIN). Its colour tints it; the material's "size" (m) is how big one tile of the
  // texture is in the world. A material is a generator with params, or pictures from the assets (maps), plus shading.
  var maxAniso = renderer.capabilities.getMaxAnisotropy ? Math.min(8, renderer.capabilities.getMaxAnisotropy()) : 4;
  var noise = (function () {
    var P = new Uint8Array(512), i, s = 1234567;
    function rnd() { s = (s * 16807) % 2147483647; return s / 2147483647; }
    for (i = 0; i < 256; i++) P[i] = i;
    for (i = 255; i > 0; i--) { var j = Math.floor(rnd() * (i + 1)), t = P[i]; P[i] = P[j]; P[j] = t; }
    for (i = 0; i < 256; i++) P[i + 256] = P[i];
    function fade(t) { return t * t * t * (t * (t * 6 - 15) + 10); }
    function grad(h, x, y) { switch (h & 7) { case 0: return x + y; case 1: return -x + y; case 2: return x - y; case 3: return -x - y; case 4: return x; case 5: return -x; case 6: return y; default: return -y; } }
    function n2(x, y, per) {                          // gradient noise that repeats every `per` units (tileable)
      var X = Math.floor(x), Y = Math.floor(y), xf = x - X, yf = y - Y;
      var X0 = ((X % per) + per) % per, Y0 = ((Y % per) + per) % per, X1 = (X0 + 1) % per, Y1 = (Y0 + 1) % per;
      var u = fade(xf), v = fade(yf);
      var a = grad(P[P[X0] + Y0], xf, yf), b = grad(P[P[X1] + Y0], xf - 1, yf), c = grad(P[P[X0] + Y1], xf, yf - 1), d = grad(P[P[X1] + Y1], xf - 1, yf - 1);
      var ab = a + (b - a) * u, cd = c + (d - c) * u; return ab + (cd - ab) * v;
    }
    function fbm(x, y, per, oct) { var f = 0, amp = 0.5; for (var k = 0; k < oct; k++) { f += amp * n2(x, y, per); x *= 2; y *= 2; per *= 2; amp *= 0.5; } return f; }
    function hash(a, b) { var h = (a * 374761393 + b * 668265263) | 0; h = (h ^ (h >>> 13)) * 1274126177 | 0; return ((h ^ (h >>> 16)) >>> 0) / 4294967295; }
    return { n2: n2, fbm: fbm, hash: hash };
  })();
  function smooth(a, b, x) { var t = Math.max(0, Math.min(1, (x - a) / (b - a))); return t * t * (3 - 2 * t); }
  function makeSurface(N, bump, fn) {                 // fn(u, v) -> [r, g, b (0..1), height, roughness]: colour, normal and roughness maps
    function cv() { var c = document.createElement('canvas'); c.width = c.height = N; return c; }
    var cc = cv(), rc = cv(), nc = cv(), ci = cc.getContext('2d').createImageData(N, N), ri = rc.getContext('2d').createImageData(N, N), ni = nc.getContext('2d').createImageData(N, N);
    var H = new Float32Array(N * N), x, y, k, o;
    for (y = 0; y < N; y++) for (x = 0; x < N; x++) {
      o = fn(x / N, y / N); k = y * N + x; H[k] = o[3];
      ci.data[k * 4] = o[0] * 255; ci.data[k * 4 + 1] = o[1] * 255; ci.data[k * 4 + 2] = o[2] * 255; ci.data[k * 4 + 3] = 255;
      ri.data[k * 4] = ri.data[k * 4 + 1] = ri.data[k * 4 + 2] = Math.max(0, Math.min(1, o[4])) * 255; ri.data[k * 4 + 3] = 255;
    }
    for (y = 0; y < N; y++) for (x = 0; x < N; x++) {
      k = y * N + x;
      var dx = (H[y * N + (x + 1) % N] - H[y * N + (x + N - 1) % N]) * bump, dy = (H[((y + 1) % N) * N + x] - H[((y + N - 1) % N) * N + x]) * bump, l = Math.sqrt(dx * dx + dy * dy + 1);
      ni.data[k * 4] = (-dx / l * 0.5 + 0.5) * 255; ni.data[k * 4 + 1] = (dy / l * 0.5 + 0.5) * 255; ni.data[k * 4 + 2] = (1 / l * 0.5 + 0.5) * 255; ni.data[k * 4 + 3] = 255;
    }
    cc.getContext('2d').putImageData(ci, 0, 0); rc.getContext('2d').putImageData(ri, 0, 0); nc.getContext('2d').putImageData(ni, 0, 0);
    function tex(c, srgb) { var t = new THREE.CanvasTexture(c); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.anisotropy = maxAniso; if (srgb && THREE.SRGBColorSpace) t.colorSpace = THREE.SRGBColorSpace; return t; }
    return { map: tex(cc, true), roughnessMap: tex(rc), normalMap: tex(nc) };
  }
  var TAU = Math.PI * 2;
  function marbleAt(u, v, seed, sharp) {              // marble: soft clouds and thin veins (tileable)
    var w = noise.fbm(u * 4 + seed, v * 4, 4, 5), w2 = noise.fbm(u * 8 + 3 + seed, v * 8 + 7, 8, 4), sh = sharp || 18;
    var vein = Math.pow(1 - Math.abs(Math.sin(TAU * (u + 2 * v) + w * 7)), sh) * 0.75 + Math.pow(1 - Math.abs(Math.sin(TAU * (3 * u - v) + w2 * 9)), sh * 2.2) * 0.45;
    return { cloud: 0.95 + w * 0.08, vein: vein };
  }
  // generators: a pattern, drawn once at its resolution, tileable; p = the material's "params" (colours '#hex' or [r,g,b] 0..1)
  function srgb(c, d) { if (c == null) c = d; if (Array.isArray(c)) return c; var k = new THREE.Color(c), o = {}; k.getRGB(o, THREE.SRGBColorSpace); return [o.r, o.g, o.b]; }   // the colour as written (the canvas is sRGB)
  function rgb(c, d) { if (c == null) c = d; if (Array.isArray(c)) return c; var k = new THREE.Color(c); return [k.r, k.g, k.b]; }
  function mix(a, b, t) { return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]; }
  var GENERATORS = {
    marble: function (p) {              // base, vein, veins (strength), sharpness, seed, rough_min
      var base = rgb(p.base, '#f4f1ea'), vein = rgb(p.vein, '#7d7f86'), vs = p.veins != null ? +p.veins : 0.55, sh = p.sharpness || 18, seed = p.seed || 0, r0 = p.rough_min != null ? +p.rough_min : 0.14;
      return function (u, v) { var m = marbleAt(u, v, seed, sh), k = Math.min(1, m.vein * vs), c = mix([base[0] * m.cloud, base[1] * m.cloud, base[2] * m.cloud], vein, k);
        return [c[0], c[1], c[2], -m.vein, r0 + m.vein * 0.2]; }; },
    tiles: function (p) {               // count (per texture), joint (width 0..0.5), joint_color, alternate (tint), variation, bevel, face + face_params
      var n = p.count || 4, jw = p.joint != null ? +p.joint : 0.006, jc = rgb(p.joint_color, '#8c8780'), alt = p.alternate ? rgb(p.alternate) : null, va = p.variation || 0, bev = p.bevel || 0;
      var face = GENERATORS[p.face || 'marble'](p.face_params || {}), tl = +p.tilt || 0, wv = +p.wave || 0;
      return function (u, v) {
        var tu = u * n, tv = v * n, iu = Math.floor(tu), iv = Math.floor(tv), fu = tu - iu, fv = tv - iv, e = Math.min(fu, 1 - fu, fv, 1 - fv);
        if (e < jw) return [jc[0], jc[1], jc[2], -1, 0.8];
        var o = face(u, v), k = 1 + (noise.hash(iu, iv) - 0.5) * va, r = o[0] * k, g = o[1] * k, b = o[2] * k;
        if (alt && ((iu + iv) & 1)) { r *= alt[0]; g *= alt[1]; b *= alt[2]; }
        var edge = bev ? smooth(jw, jw + bev, e) : 1;
        // "tilt": every tile laid a hair off level; "wave": the polish's gentle undulation (both bend reflections)
        var hgt = o[3] * 0.5 + edge * 0.6;
        if (tl) hgt += tl * ((fu - 0.5) * (noise.hash(iu * 7 + 3, iv) * 2 - 1) + (fv - 0.5) * (noise.hash(iu, iv * 5 + 11) * 2 - 1));
        if (wv) hgt += wv * noise.fbm(u * 2, v * 2, 2, 3);
        return [r, g, b, hgt, o[4] + (1 - edge) * 0.2];
      }; },
    glazed: function (p) {              // color, wobble, crackle, rough
      var c0 = rgb(p.color, '#ffffff'), wob = p.wobble != null ? +p.wobble : 0.25, cr = p.crackle || 0;
      return function (u, v) { var w = noise.fbm(u * 8, v * 8, 8, 3), k = 1 + w * wob, x = cr ? Math.pow(1 - Math.abs(noise.n2(u * 12 + w * 3, v * 12, 12)), 30) * cr : 0;
        return [c0[0] * k - x * 0.2, c0[1] * k - x * 0.2, c0[2] * k - x * 0.2, w * 0.5 - x, (p.rough || 0.08) + x * 0.3]; }; },
    brushed: function (p) {             // color, streaks, rough (brushed metal)
      var c0 = rgb(p.color, '#ffffff'), along = p.streaks || 64;
      return function (u, v) { var s = noise.fbm(u * 2, v * along, 2, 4) * 0.5 + noise.fbm(u * 16, v * 16, 16, 3) * 0.3, k = 0.94 + s * 0.12;
        return [c0[0] * k, c0[1] * k, c0[2] * k, s, (p.rough || 0.26) + s * 0.2]; }; },
    noise: function (p) {               // a, b (colours), scale, fine, stretch [x, y], rough: soil, plaster, sand, concrete…
      var a = rgb(p.a, '#555555'), b = rgb(p.b, '#aaaaaa'), sc = p.scale || 8, fine = p.fine || 0, st = p.stretch || [1, 1], ro = p.rough != null ? +p.rough : 0.85;
      return function (u, v) { var f = noise.fbm(u * sc * st[0], v * sc * st[1], sc * st[0], 5) + (fine ? noise.fbm(u * 64 + 5, v * 64, 64, 2) * fine : 0), c = mix(a, b, Math.max(0, Math.min(1, f + 0.5)));
        return [c[0], c[1], c[2], f, ro]; }; },
    fibres: function (p) {              // a, b, rings, rough: bark, wood grain
      var a = rgb(p.a, '#3d2b1c'), b = rgb(p.b, '#7a5a3a'), rings = p.rings || 10, ro = p.rough || 0.9;
      return function (u, v) { var f = noise.fbm(u * 24, v * 3, 24, 4), r = Math.pow(Math.abs(Math.sin(v * TAU * rings + f * 3)), 6), c = mix(a, b, Math.max(0, Math.min(1, 0.5 + f - r * 0.5)));
        return [c[0], c[1], c[2], f - r, ro]; }; },
    barkplates: function (p) {          // a (furrow), b (plate), c (lichen), rough: rough tree bark, fine detail
      var a = rgb(p.a, '#43382f'), b = rgb(p.b, '#a39484'), lc = rgb(p.c, '#8c9476'), ro = p.rough || 0.92;
      return function (u, v) {
        var f = noise.fbm(u * 3, v * 9, 3, 4), fis = 1 - smooth(0.0, 0.1, Math.abs(f)), fib = noise.fbm(u * 6, v * 64, 6, 3), sp = noise.fbm(u * 16 + 9, v * 16, 16, 3);
        var c = mix(b, a, Math.min(1, fis * 0.9 + 0.25 + fib * 0.35)); if (sp > 0.28) c = mix(c, lc, Math.min(0.6, (sp - 0.28) * 4));
        return [c[0], c[1], c[2], -fis * 1.2 + fib * 0.5, ro]; }; },
    blades: function (p) {              // a, b, rough: grass
      var a = rgb(p.a, '#1f3d14'), b = rgb(p.b, '#5f9a3a');
      return function (u, v) { var bl = noise.fbm(u * 64, v * 16, 64, 3), f = noise.fbm(u * 6, v * 6, 6, 4), c = mix(a, b, Math.max(0, Math.min(1, 0.5 + bl * 1.2 + f * 0.5)));
        return [c[0], c[1], c[2], bl, p.rough || 0.75]; }; },
    leaf: function (p) {                // ribs, rough
      var ribs = p.ribs || 3;
      return function (u, v) { var f = noise.fbm(u * 10, v * 10, 10, 4), rib = Math.pow(1 - Math.abs(Math.sin(u * TAU * ribs)), 14), c = 0.82 + f * 0.35 + rib * 0.15;
        return [c, c, c, f + rib * 0.4, p.rough || 0.55]; }; },
    ripples: function (p) { return function (u, v) { var h = noise.fbm(u * 4, v * 4, 4, 5); return [1, 1, 1, h, p.rough || 0.03]; }; },
    voronoi: function (p) {             // cells (per texture), a, b (cell colours), edge (joint width), edge_color, dome (raised stones), jitter, rough
      var n = Math.max(1, p.cells | 0 || 8), a = rgb(p.a, '#8a8278'), b = rgb(p.b, '#b9b1a4'), ec = rgb(p.edge_color, '#4a453f'), ew = p.edge != null ? +p.edge : 0.04, dome = p.dome != null ? +p.dome : 0.6, jit = p.jitter != null ? +p.jitter : 0.9, ro = p.rough != null ? +p.rough : 0.8;
      var pts = []; for (var j = 0; j < n; j++) for (var i = 0; i < n; i++) pts.push([(i + 0.5 + (noise.hash(i, j + 101) - 0.5) * jit) / n, (j + 0.5 + (noise.hash(i + 57, j) - 0.5) * jit) / n]);
      return function (u, v) {
        var ci = Math.floor(u * n), cj = Math.floor(v * n), f1 = 9, f2 = 9, id = 0;
        for (var dj = -1; dj <= 1; dj++) for (var di = -1; di <= 1; di++) {
          var ii = ((ci + di) % n + n) % n, jj = ((cj + dj) % n + n) % n, q = pts[jj * n + ii];
          var qx = q[0] + Math.floor((ci + di) / n) * 1 + ((ci + di) < 0 ? 0 : 0), qy = q[1] + Math.floor((cj + dj) / n);
          var dx = u - (q[0] + Math.floor((ci + di) / n)), dy = v - (q[1] + Math.floor((cj + dj) / n)), d = Math.sqrt(dx * dx + dy * dy) * n;
          if (d < f1) { f2 = f1; f1 = d; id = jj * n + ii; } else if (d < f2) f2 = d;
        }
        var e = (f2 - f1) / 2, edge = smooth(ew * n * 0.5, ew * n * 0.5 + 0.08, e), h0 = noise.hash(id, 7), fine = noise.fbm(u * 32, v * 32, 32, 3);
        var c = mix(a, b, h0); c = mix(ec, [c[0] * (1 + fine * 0.3), c[1] * (1 + fine * 0.3), c[2] * (1 + fine * 0.3)], edge);
        return [c[0], c[1], c[2], edge * (1 - f1 * dome * 0.6) + fine * 0.2, ro + (1 - edge) * 0.15];
      }; },
    bricks: function (p) {              // rows (per texture), per_row, bond ('running' | 'stack' | 'third'), joint, joint_color, a, b, face, face_params
      var rows = p.rows || 8, per = p.per_row || 4, jw = p.joint != null ? +p.joint : 0.06, jc = rgb(p.joint_color, '#c9c2b5'), a = rgb(p.a, '#8e4a32'), b = rgb(p.b, '#b5694a');
      var shift = p.bond === 'stack' ? 0 : p.bond === 'third' ? 1 / 3 : 0.5, face = p.face ? GENERATORS[p.face](p.face_params || {}) : null;
      return function (u, v) {
        var tv = v * rows, r = Math.floor(tv), fv = tv - r, tu = u * per + (r * shift) % 1, c = Math.floor(tu), fu = tu - c;
        var ex = Math.min(fu, 1 - fu) / per * rows, ey = Math.min(fv, 1 - fv), e = Math.min(ex, ey);   // (in brick heights)
        if (e < jw / 2) return [jc[0], jc[1], jc[2], -1, 0.9];
        var h = noise.hash(((c % per) + per) % per, r), col = mix(a, b, h), f = face ? face(u, v) : null, fine = noise.fbm(u * 64, v * 64, 64, 2);
        if (f) col = [col[0] * f[0] * 1.6, col[1] * f[1] * 1.6, col[2] * f[2] * 1.6];
        var edge = smooth(jw / 2, jw / 2 + 0.06, e);
        return [col[0] * (1 + fine * 0.2), col[1] * (1 + fine * 0.2), col[2] * (1 + fine * 0.2), edge * 0.8 + fine * 0.2, (p.rough || 0.85)];
      }; },
    ashlar: function (p) {              // cut limestone: rows (courses per texture), min/max (block length, share of the texture), joint (share of a course), a, b, joint_color, pores, beds, plain (no joints: one big stone), rough
      var rows = p.rows || 8, mn = p.min || 0.12, mx = p.max || 0.34, jw = p.joint != null ? +p.joint : 0.018, a = srgb(p.a, '#e4d8bf'), b = srgb(p.b, '#d3c3a3'), jc = srgb(p.joint_color, '#8f8068');
      var pores = p.pores != null ? +p.pores : 1, beds = p.beds != null ? +p.beds : 1, plain = !!p.plain, ro = p.rough != null ? +p.rough : 0.88, cuts = [];
      for (var r = 0; r < rows; r++) {                // each course cut into blocks of random length (the cuts wrap round: tileable)
        var xs = [], acc = noise.hash(r, 401) * mx, k = 0; var st = acc; while (acc - st < 1 && k < 40) { xs.push(acc); acc += mn + (mx - mn) * noise.hash(r * 31 + k, 409); k++; }
        var off = xs[0], span = acc - off; cuts.push(xs.map(function (x) { return (x - off) / span + noise.hash(r, 419); }));
      }
      return function (u, v) {
        var tv = v * rows, rr = Math.floor(tv), fv = tv - rr, cs = cuts[((rr % rows) + rows) % rows], uu, i, lo = 0, hi = 1, id = 0;
        for (i = 0; i < cs.length; i++) { var c0 = cs[i], c1 = i + 1 < cs.length ? cs[i + 1] : cs[0] + 1; uu = ((u - c0) % 1 + 1) % 1; if (uu < c1 - c0) { lo = uu; hi = c1 - c0 - uu; id = i; break; } }
        var ex = plain ? 9 : Math.min(lo, hi) * rows, ey = plain ? 9 : Math.min(fv, 1 - fv), e = Math.min(ex, ey);    // distance to the joint, in course heights
        var bh = noise.hash(id * 13 + rr, 431), col = mix(a, b, plain ? 0.4 : bh * 0.85);
        var bed = beds ? noise.fbm(u * 3, v * 40, 3, 4) * 0.5 + noise.fbm(u * 12, v * 90, 12, 2) * 0.25 : 0;    // travertine bedding: faint horizontal streaks
        var cloud = noise.fbm(u * 6 + bh * 3, v * 6, 6, 4), fine = noise.fbm(u * 160, v * 160, 160, 2);
        var pv = noise.fbm(u * 64 + 3, v * 160, 64, 2), pore = pores ? Math.max(0, (pv - 0.26) * 7) * pores : 0;              // small pits, stretched along the beds
        var big = pores ? Math.max(0, (noise.fbm(u * 20 + 9, v * 48, 20, 3) - 0.36) * 4) * pores : 0;
        var dk = 1 + cloud * 0.09 + bed * 0.12 + fine * 0.09, pd = Math.min(0.38, pore * 0.4 + big * 0.3);
        var edge = smooth(jw / 2, jw / 2 + 0.035 + Math.abs(fine) * 0.03, e);                                          // worn, slightly rounded arrises
        if (e < jw / 2) return [jc[0], jc[1], jc[2], -1.2, 0.95];
        dk *= 0.86 + 0.14 * edge;
        return [col[0] * dk * (1 - pd * 0.75), col[1] * dk * (1 - pd * 0.85), col[2] * dk * (1 - pd),  edge * 0.7 + cloud * 0.12 + fine * 0.08 - pore * 0.5 - big * 0.4, ro];
      }; },
    wood: function (p) {                // planks (per texture), a, b, rings, joint, rough: floorboards and panels
      var n = p.planks || 6, a = rgb(p.a, '#6b4428'), b = rgb(p.b, '#a8784c'), rings = p.rings || 7, jw = p.joint != null ? +p.joint : 0.02, ro = p.rough || 0.55;
      return function (u, v) {
        var tv = v * n, k = Math.floor(tv), fv = tv - k, off = noise.hash(k, 3), uu = ((u + off) % 1 + 1) % 1;
        var cutU = ((uu * 2 + noise.hash(k, 9)) % 1), e = Math.min(fv, 1 - fv);
        if (e < jw * n / 2 || cutU < 0.004) return [a[0] * 0.4, a[1] * 0.4, a[2] * 0.4, -1, 0.9];
        var g = noise.fbm(uu * 2, fv * 0.6 + k * 0.37, 2, 4), ring = Math.pow(Math.abs(Math.sin((fv * 1.3 + g * 2.5 + off) * Math.PI * rings)), 0.6);
        var fib = noise.fbm(uu * 48, v * 4, 48, 2), c = mix(a, b, Math.max(0, Math.min(1, ring * 0.7 + fib * 0.4 + (off - 0.5) * 0.3)));
        return [c[0], c[1], c[2], fib * 0.4 + ring * 0.2, ro + fib * 0.1];
      }; },
    layers: function (p) {              // layers: [{generator, params, blend: mix|multiply|add|screen|overlay, opacity, mask: {generator, params, invert}}]
      var L = (p.layers || []).map(function (l) {
        return { f: GENERATORS[l.generator || 'noise'](l.params || {}), blend: l.blend || 'mix', op: l.opacity != null ? +l.opacity : 1,
          mask: l.mask ? GENERATORS[l.mask.generator || 'noise'](l.mask.params || {}) : null, inv: l.mask && l.mask.invert, mk: l.mask && l.mask.use || 'height', hw: l.height != null ? +l.height : 1 };
      });
      return function (u, v) {
        var o = [0.5, 0.5, 0.5, 0, 0.8];
        L.forEach(function (l, li) {
          var s = l.f(u, v), m = l.op;
          if (l.mask) { var mv = l.mask(u, v), t = l.mk === 'color' ? (mv[0] + mv[1] + mv[2]) / 3 : Math.max(0, Math.min(1, mv[3] + 0.5)); m *= l.inv ? 1 - t : t; }
          if (li === 0 && l.blend === 'mix') { o = s.slice(); o[3] *= l.hw; return; }
          for (var c = 0; c < 3; c++) {
            var A = o[c], B = s[c], r;
            r = l.blend === 'multiply' ? A * B : l.blend === 'add' ? A + B : l.blend === 'screen' ? 1 - (1 - A) * (1 - B) : l.blend === 'overlay' ? (A < 0.5 ? 2 * A * B : 1 - 2 * (1 - A) * (1 - B)) : B;
            o[c] = A + (r - A) * m;
          }
          o[3] += s[3] * l.hw * m; o[4] = o[4] + (s[4] - o[4]) * m;
        });
        return o;
      }; }
  };
  // the built-in library; the project's own materials (materials/<id>.material.json) are added to it and win
  var BUILTIN = {
    marble: { name: 'White marble', generator: 'marble', size: 2.4, resolution: 512, bump: 0.6, clearcoat: 0.35, clearcoatRoughness: 0.12 },
    'marble-floor': { name: 'Marble floor, 60 cm tiles', generator: 'tiles', params: { count: 4, joint: 0.006, joint_color: '#8c8780', alternate: '#f0e3cf', face: 'marble' }, size: 2.4, resolution: 1024, bump: 1.2, clearcoat: 0.6, clearcoatRoughness: 0.06 },
    zellige: { name: 'Turquoise zellige, 10 cm tiles', generator: 'tiles', params: { count: 4, joint: 0.035, joint_color: '#dbd6ca', variation: 0.35, bevel: 0.06, face: 'glazed', face_params: { color: '#1a8794', wobble: 0.3 } }, own: true, size: 0.4, resolution: 512, bump: 2.2, clearcoat: 1, clearcoatRoughness: 0.05 },
    gold: { name: 'Brushed gold', generator: 'brushed', size: 0.6, resolution: 256, bump: 0.4, color: '#c9a14a', metalness: 1 },
    glass: { name: 'Clear glass', color: '#bfe6ea', opacity: 0.25, roughness: 0.02, metalness: 0, clearcoat: 1, envMapIntensity: 2, depthWrite: false, shadows: false },
    water: { name: 'Water', generator: 'ripples', size: 1.6, resolution: 256, bump: 3, color: '#2f8fae', opacity: 0.7, roughness: 0.03, clearcoat: 1, envMapIntensity: 1.6, depthWrite: false, shadows: false,
      glsl: 'diffuseColor.rgb *= 0.92 + 0.08 * sin(holoUv.x * 9.0 + holoTime * 1.7) * sin(holoUv.y * 7.0 - holoTime * 1.3);' },
    glaze: { name: 'Glazed ceramic', generator: 'glazed', params: { crackle: 1, wobble: 0.12 }, size: 0.5, resolution: 256, bump: 0.5, clearcoat: 1, clearcoatRoughness: 0.04 },
    soil: { name: 'Garden soil', generator: 'noise', params: { a: '#2a1c12', b: '#5e4632', scale: 8, fine: 0.5, rough: 0.95 }, own: true, size: 1.2, resolution: 256, bump: 4 },
    grass: { name: 'Lawn', generator: 'blades', own: true, size: 1.0, resolution: 512, bump: 3 },
    bark: { name: 'Palm bark', generator: 'fibres', own: true, size: 0.6, resolution: 256, bump: 4 },
    leaf: { name: 'Leaves', generator: 'leaf', size: 0.5, resolution: 256, bump: 1.2 }
  };
  var library = {}, libVersion = {};                  // id -> material doc (built-in + the project's), and which version of it
  Object.keys(BUILTIN).forEach(function (k) { library[k] = Object.assign({ id: k, builtin: true }, BUILTIN[k]); libVersion[k] = 'builtin'; });

  // a sprig of leaves painted as a cut-out picture (alpha), for leaf cards: the twig rises from the bottom middle
  // params: seed, leaves (count), color (base green), under (the paler underside), twig (colour), serration, veins
  function paintSprig(N, p) {
    var seed = (p.seed || 7) >>> 0; function R() { seed = (seed * 16807) % 2147483647; return seed / 2147483647; }
    var cc = document.createElement('canvas'), hc = document.createElement('canvas'); cc.width = cc.height = hc.width = hc.height = N;
    var c = cc.getContext('2d'), h = hc.getContext('2d'); h.fillStyle = '#000'; h.fillRect(0, 0, N, N);
    var base = new THREE.Color(p.color || '#4f8a2e'), under = new THREE.Color(p.under || '#8aa36a'), twig = p.twig || '#5a4030';
    var nLeaves = p.leaves || 9, ser = p.serration != null ? +p.serration : 1, hsl = {}; base.getHSL(hsl);
    function col(hh, ss, ll, a) { return 'hsla(' + (hh * 360).toFixed(1) + ',' + (ss * 100).toFixed(1) + '%,' + (ll * 100).toFixed(1) + '%,' + (a == null ? 1 : a) + ')'; }
    // the twig: from the bottom middle, gently curving, thinning
    var tw = [], tx = N * 0.5, ty = N * 1.0, ang = -Math.PI / 2 + (R() - 0.5) * 0.2;
    for (var i = 0; i <= 20; i++) { tw.push([tx, ty]); ang += (R() - 0.5) * 0.12; tx += Math.cos(ang) * N * 0.036; ty += Math.sin(ang) * N * 0.036; }
    c.lineCap = 'round';
    for (i = 0; i < 20; i++) { var wd = N * (0.016 - 0.011 * i / 20); c.strokeStyle = twig; c.lineWidth = wd; c.beginPath(); c.moveTo(tw[i][0], tw[i][1]); c.lineTo(tw[i + 1][0], tw[i + 1][1]); c.stroke();
      h.strokeStyle = '#aaa'; h.lineWidth = wd; h.beginPath(); h.moveTo(tw[i][0], tw[i][1]); h.lineTo(tw[i + 1][0], tw[i + 1][1]); h.stroke(); }
    function leaf(x, y, a, L, W, flip) {        // one apple leaf: ovate, pointed tip, serrated edge, midrib and side veins
      var hh = hsl.h + (R() - 0.5) * 0.05, ss = Math.max(0.15, hsl.s + (R() - 0.5) * 0.18), ll = hsl.l * (0.8 + R() * 0.45);
      if (flip) { var uh = {}; under.getHSL(uh); hh = uh.h; ss = uh.s; ll = uh.l * (0.9 + R() * 0.2); }
      var bend = (R() - 0.5) * 0.35, pts = [], k, M = 90;
      for (k = 0; k <= M; k++) {                 // outline: one side from base to tip, then back down the other side
        var side = k <= M / 2 ? 1 : -1, t = k <= M / 2 ? k / (M / 2) : (M - k) / (M / 2);
        var wdt = W * Math.pow(Math.sin(Math.PI * Math.pow(t, 0.82)), 0.9) * (1 - 0.25 * t * t);
        var tooth = (t > 0.12 && t < 0.97) ? ser * W * 0.035 * (((t * 38) % 1) < 0.7 ? ((t * 38) % 1) / 0.7 : (1 - ((t * 38) % 1)) / 0.3) : 0;
        var px = side * (wdt + tooth), py = -t * L, cx = bend * L * t * t;
        pts.push([px + cx, py]);
      }
      c.save(); c.translate(x, y); c.rotate(a); h.save(); h.translate(x, y); h.rotate(a);
      // petiole
      c.strokeStyle = col(hh, ss * 0.8, ll * 0.9); c.lineWidth = N * 0.005; c.beginPath(); c.moveTo(0, 0); c.lineTo(0, -L * 0.1); c.stroke();
      c.translate(0, -L * 0.1); h.translate(0, -L * 0.1);
      c.beginPath(); h.beginPath(); pts.forEach(function (q, j) { if (j) { c.lineTo(q[0], q[1]); h.lineTo(q[0], q[1]); } else { c.moveTo(q[0], q[1]); h.moveTo(q[0], q[1]); } }); c.closePath(); h.closePath();
      var g = c.createLinearGradient(-W, 0, W, 0);
      g.addColorStop(0, col(hh, ss, ll * 0.78)); g.addColorStop(0.45, col(hh + 0.01, ss * 1.05, ll * 1.12)); g.addColorStop(0.55, col(hh + 0.01, ss * 1.05, ll * 1.12)); g.addColorStop(1, col(hh, ss, ll * 0.72));
      c.fillStyle = g; c.fill();
      var hg = h.createLinearGradient(-W, 0, W, 0); hg.addColorStop(0, '#6a6a6a'); hg.addColorStop(0.5, '#9a9a9a'); hg.addColorStop(1, '#6a6a6a'); h.fillStyle = hg; h.fill();
      c.save(); c.clip();
      for (k = 0; k < 140; k++) { c.fillStyle = col(hh + (R() - 0.5) * 0.04, ss, ll * (0.75 + R() * 0.5), 0.12); var rx = (R() - 0.5) * 2 * W, ry = -R() * L; c.beginPath(); c.arc(rx, ry, N * (0.002 + R() * 0.006), 0, 7); c.fill(); }
      if (R() < 0.3) { var bx = (R() - 0.5) * W, by = -L * (0.3 + R() * 0.6), br = W * (0.5 + R() * 0.6), rg = c.createRadialGradient(bx, by, 0, bx, by, br);   // a soft yellowing patch
        rg.addColorStop(0, 'hsla(52,50%,42%,0.3)'); rg.addColorStop(1, 'hsla(52,50%,42%,0)'); c.fillStyle = rg; c.fillRect(bx - br, by - br, br * 2, br * 2); }
      // veins: the midrib and curving side veins
      var vc = col(hh + 0.03, ss * 0.6, Math.min(0.85, ll * 1.6), 0.55), nv = 7 + (R() * 3 | 0);
      c.strokeStyle = vc; c.lineWidth = N * 0.0035; c.beginPath(); c.moveTo(0, 0); c.quadraticCurveTo(bend * L * 0.25, -L * 0.5, bend * L, -L); c.stroke();
      h.strokeStyle = '#555'; h.lineWidth = N * 0.004; h.beginPath(); h.moveTo(0, 0); h.quadraticCurveTo(bend * L * 0.25, -L * 0.5, bend * L, -L); h.stroke();
      c.lineWidth = N * 0.0016; h.lineWidth = N * 0.002;
      for (k = 1; k <= nv; k++) {
        var tv = k / (nv + 1.5), vy = -tv * L, vx = bend * L * tv * tv;
        [-1, 1].forEach(function (sd) {
          var ex = vx + sd * W * 0.85 * Math.sin(Math.PI * Math.min(1, tv + 0.12)), ey = vy - L * 0.16;
          c.beginPath(); c.moveTo(vx, vy); c.quadraticCurveTo(vx + sd * W * 0.45, vy - L * 0.03, ex, ey); c.stroke();
          h.beginPath(); h.moveTo(vx, vy); h.quadraticCurveTo(vx + sd * W * 0.45, vy - L * 0.03, ex, ey); h.stroke();
        });
      }
      c.restore();
      c.strokeStyle = col(hh, ss, ll * 0.55, 0.6); c.lineWidth = N * 0.0015; c.beginPath(); pts.forEach(function (q, j) { if (j) c.lineTo(q[0], q[1]); else c.moveTo(q[0], q[1]); }); c.closePath(); c.stroke();
      c.restore(); h.restore();
    }
    // leaves alternate along the twig, and a cluster at its tip
    for (i = 0; i < nLeaves; i++) {
      var tip = i >= nLeaves - 3, t = tip ? 19 : 3 + Math.floor((i / (nLeaves - 3)) * 15), q = tw[t], sd = i % 2 ? 1 : -1;
      var aa = tip ? (i - nLeaves + 2) * 0.55 + (R() - 0.5) * 0.3 : sd * (0.55 + R() * 0.5);
      var L = N * (tip ? 0.30 + R() * 0.08 : 0.24 + R() * 0.1);
      leaf(q[0], q[1], aa, L, L * (0.27 + R() * 0.06), R() < 0.22);
    }
    // the bump: normal map from the painted heights (alpha keeps the cut-out)
    var H = h.getImageData(0, 0, N, N).data, ni = c.createImageData(N, N), d = ni.data, bump = p.bump || 3;
    for (var y = 0; y < N; y++) for (var x = 0; x < N; x++) {
      var k2 = y * N + x, xl = H[(y * N + Math.max(0, x - 1)) * 4], xr = H[(y * N + Math.min(N - 1, x + 1)) * 4], yu = H[(Math.max(0, y - 1) * N + x) * 4], yd = H[(Math.min(N - 1, y + 1) * N + x) * 4];
      var dx = (xr - xl) / 255 * bump, dy = (yd - yu) / 255 * bump, l = Math.sqrt(dx * dx + dy * dy + 1);
      d[k2 * 4] = (-dx / l * 0.5 + 0.5) * 255; d[k2 * 4 + 1] = (dy / l * 0.5 + 0.5) * 255; d[k2 * 4 + 2] = (1 / l * 0.5 + 0.5) * 255; d[k2 * 4 + 3] = 255;
    }
    var nc = document.createElement('canvas'); nc.width = nc.height = N; nc.getContext('2d').putImageData(ni, 0, 0);
    function tex(cv, srgb) { var t = new THREE.CanvasTexture(cv); t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping; t.anisotropy = maxAniso; if (srgb && THREE.SRGBColorSpace) t.colorSpace = THREE.SRGBColorSpace; return t; }
    return { map: tex(cc, true), normalMap: tex(nc), roughnessMap: null };
  }
  var surfCache = {};                                // material id + version -> its maps
  function surface(doc) {
    if (doc.generator === 'sprig') { var ks = doc.id + '@' + libVersion[doc.id]; if (!surfCache[ks]) { var ts0 = performance.now(); surfCache[ks] = paintSprig(Math.min(2048, doc.resolution || 1024), doc.params || {}); work('leaf texture ' + doc.id, performance.now() - ts0); } return surfCache[ks]; }
    if (!doc.generator || !GENERATORS[doc.generator]) return null;
    var key = doc.id + '@' + libVersion[doc.id];
    if (!surfCache[key]) { var t0 = performance.now(); surfCache[key] = makeSurface(Math.min(2048, doc.resolution || 512), doc.bump != null ? +doc.bump : 1, GENERATORS[doc.generator](doc.params || {})); info.texMs = (info.texMs || 0) + Math.round(performance.now() - t0); work('texture ' + doc.id, performance.now() - t0); }
    return surfCache[key];
  }
  var imgCache = {};
  function reliefMap(path, k) {                       // a normal map worked out from a picture's brightness (high-passed: tone patches stay flat)
    var key = path + '#relief' + k; if (imgCache[key]) return imgCache[key];
    var t = new THREE.Texture(); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.anisotropy = maxAniso;
    var a = ctx.assets.find(path);
    if (a) ctx.assets.url(a).then(function (url) {
      var im = new Image(); im.crossOrigin = 'anonymous';
      im.onload = function () {
        var t0 = performance.now(), N = im.width, M = im.height, c = document.createElement('canvas'); c.width = N; c.height = M; var g2 = c.getContext('2d'); g2.drawImage(im, 0, 0);
        var d = g2.getImageData(0, 0, N, M), px = d.data, L = new Float32Array(N * M), B = new Float32Array(N * M), T = new Float32Array(N * M), x, y, i, r = Math.max(4, Math.round(N / 40));
        for (i = 0; i < N * M; i++) L[i] = (px[i * 4] * 0.3 + px[i * 4 + 1] * 0.55 + px[i * 4 + 2] * 0.15) / 255;
        for (y = 0; y < M; y++) { var acc = 0; for (x = -r; x <= r; x++) acc += L[y * N + ((x % N) + N) % N]; for (x = 0; x < N; x++) { T[y * N + x] = acc / (2 * r + 1); acc += L[y * N + (x + r + 1) % N] - L[y * N + ((x - r) % N + N) % N]; } }
        for (x = 0; x < N; x++) { var ac = 0; for (y = -r; y <= r; y++) ac += T[(((y % M) + M) % M) * N + x]; for (y = 0; y < M; y++) { B[y * N + x] = ac / (2 * r + 1); ac += T[((y + r + 1) % M) * N + x] - T[(((y - r) % M + M) % M) * N + x]; } }
        for (i = 0; i < N * M; i++) L[i] -= B[i] * 0.85;
        for (y = 0; y < M; y++) for (x = 0; x < N; x++) {
          i = y * N + x; var dx = (L[y * N + (x + 1) % N] - L[y * N + (x + N - 1) % N]) * k, dy = (L[((y + 1) % M) * N + x] - L[((y + M - 1) % M) * N + x]) * k, l = Math.sqrt(dx * dx + dy * dy + 1);
          px[i * 4] = (-dx / l * 0.5 + 0.5) * 255; px[i * 4 + 1] = (dy / l * 0.5 + 0.5) * 255; px[i * 4 + 2] = (1 / l * 0.5 + 0.5) * 255; px[i * 4 + 3] = 255;
        }
        g2.putImageData(d, 0, 0); t.image = c; t.needsUpdate = true; work('relief ' + path, performance.now() - t0);
      };
      im.src = url;
    });
    return (imgCache[key] = t);
  }
  function imageMap(path, srgb) {                     // a picture from the project's assets as a texture
    if (imgCache[path]) return imgCache[path];
    var t = new THREE.Texture(); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.anisotropy = maxAniso; if (srgb && THREE.SRGBColorSpace) t.colorSpace = THREE.SRGBColorSpace;
    var a = ctx.assets.find(path);
    if (!a) note('Texture not found: ' + path);
    else ctx.assets.url(a).then(function (url) { var im = new Image(); im.crossOrigin = 'anonymous'; im.onload = function () { t.image = im; t.needsUpdate = true; }; im.src = url; });
    return (imgCache[path] = t);
  }
  // reflections: the sky, the ground and a few bright windows, prefiltered for every roughness
  (function environment() {
    var env = new THREE.Scene(), g = new THREE.SphereGeometry(50, 48, 24), col = [], p = g.attributes.position;
    var top = new THREE.Color(0x9fc0e8), hor = new THREE.Color(0xf3eee4), gnd = new THREE.Color(0x6d6458);
    for (var i = 0; i < p.count; i++) { var t = p.getY(i) / 50, c = t > 0 ? hor.clone().lerp(top, Math.pow(t, 0.7)) : hor.clone().lerp(gnd, Math.min(1, -t * 4)); col.push(c.r, c.g, c.b); }
    g.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
    env.add(new THREE.Mesh(g, new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.BackSide })));
    [[20, 30, 10, 10, 6], [-25, 18, -15, 14, 5], [0, 45, 0, 18, 18], [30, 8, -20, 8, 4]].forEach(function (w) {
      var m = new THREE.Mesh(new THREE.PlaneGeometry(w[3], w[4]), new THREE.MeshBasicMaterial({ color: new THREE.Color(3, 2.9, 2.7), side: THREE.DoubleSide }));
      m.position.set(w[0], w[1], w[2]); m.lookAt(0, 0, 0); env.add(m);
    });
    try { var pm = new THREE.PMREMGenerator(renderer); scene.environment = pm.fromScene(env, 0.02).texture; pm.dispose(); }
    catch (e) { note('No reflections: ' + (e.message || e)); }
  })();
  function surfaceUV(geo, q, mat4, size) {            // texture coordinates in metres: tiles keep their size on every part
    var sh = q.shape;
    if (sh === 'cylinder' || sh === 'cone' || sh === 'lathe' || sh === 'sphere' || sh === 'torus') {
      var su, sv;
      if (sh === 'lathe') { var rmax = 0, ymin = 1e9, ymax = -1e9; q.profile.forEach(function (p) { rmax = Math.max(rmax, p[0]); ymin = Math.min(ymin, p[1]); ymax = Math.max(ymax, p[1]); }); su = TAU * rmax; sv = Math.max(0.05, ymax - ymin); }
      else if (sh === 'sphere') { su = TAU * q.radius; sv = Math.PI * q.radius; }
      else if (sh === 'torus') { su = TAU * q.radius * (q.arc || TAU) / TAU; sv = TAU * q.tube; }
      else { su = TAU * Math.max(q.radiusTop || 0, q.radiusBottom || 0); sv = q.height; }
      su = Math.max(1, Math.round(su / size)); sv = sv / size;                     // a whole number of tiles around: no seam
      var uv = geo.attributes.uv, pa = geo.attributes.position, na = geo.attributes.normal, w3 = new V3(); if (!uv) return geo;
      for (var i = 0; i < uv.count; i++) {
        if ((sh === 'cylinder' || sh === 'cone') && na && Math.abs(na.getY(i)) > 0.99) {   // the flat ends: laid flat, like a floor
          w3.fromBufferAttribute(pa, i).applyMatrix4(mat4); uv.setXY(i, w3.x / size, w3.z / size);
        } else uv.setXY(i, uv.getX(i) * su, uv.getY(i) * sv);
      }
      uv.needsUpdate = true; return geo;
    }
    if (sh === 'sweep' || sh === 'terrain') {         // their own coordinates, in metres
      var u0 = geo.attributes.uv, per = 1;
      if (sh === 'sweep') { var sc_ = q.section || [[q.radius, 0]]; per = q.section ? 0 : TAU * q.radius; if (q.section) for (var si = 0; si < sc_.length; si++) per += Math.hypot(sc_[si][0] - sc_[(si + 1) % sc_.length][0], sc_[si][1] - sc_[(si + 1) % sc_.length][1]); }
      for (var ui = 0; ui < u0.count; ui++) u0.setXY(ui, sh === 'sweep' ? u0.getX(ui) / size : u0.getX(ui) * q.size[0] / size, sh === 'sweep' ? u0.getY(ui) * per / size : u0.getY(ui) * q.size[1] / size);
      u0.needsUpdate = true; return geo;
    }
    var g = geo.index ? geo.toNonIndexed() : geo, p = g.attributes.position, out = new Float32Array(p.count * 2);
    var a = new V3(), b = new V3(), c = new V3(), n = new V3(), e1 = new V3(), e2 = new V3(), vs = [a, b, c];
    for (var t = 0; t + 2 < p.count; t += 3) {
      a.fromBufferAttribute(p, t).applyMatrix4(mat4); b.fromBufferAttribute(p, t + 1).applyMatrix4(mat4); c.fromBufferAttribute(p, t + 2).applyMatrix4(mat4);
      n.crossVectors(e1.subVectors(b, a), e2.subVectors(c, a)); var ax = Math.abs(n.x), ay = Math.abs(n.y), az = Math.abs(n.z);
      for (var k = 0; k < 3; k++) {
        var v = vs[k], u, w;
        if (ax >= ay && ax >= az) { u = v.z; w = v.y; } else if (ay >= az) { u = v.x; w = v.z; } else { u = v.x; w = v.y; }
        out[(t + k) * 2] = u / size; out[(t + k) * 2 + 1] = w / size;
      }
    }
    g.setAttribute('uv', new THREE.Float32BufferAttribute(out, 2)); return g;
  }
  // ---------------------------------------------------------------- materials and visual models
  var matCache = {}, libMats = {};                    // material id -> the materials made from it (updated when it changes)
  var holoTime = { value: 0 };
  function configure(m, doc, p) {                     // a physical material from a library doc and the part's own overrides
    var s = surface(doc), mp = doc.maps || {};
    m.color.set(doc.own ? (p.tint || '#ffffff') : (p.color || doc.color || '#ffffff'));
    m.map = s ? s.map : (mp.color ? imageMap(mp.color, true) : null);
    m.normalMap = s ? s.normalMap : (mp.normal ? imageMap(mp.normal) : mp.color && mp.relief ? reliefMap(mp.color, +mp.relief) : null);   // "relief": bumps read from the photo itself (dark joints and pores sit lower)
    m.roughnessMap = s ? s.roughnessMap : (mp.roughness ? imageMap(mp.roughness) : null);
    m.metalnessMap = mp.metalness ? imageMap(mp.metalness) : null;
    var ns = doc.normalScale != null ? +doc.normalScale : 1; m.normalScale.set(ns, ns);
    // "clearcoatNormal": how much the surface's bumps also ripple its glossy top coat (and so its sharp reflections)
    var cn = +doc.clearcoatNormal || 0; m.clearcoatNormalMap = cn && m.normalMap ? m.normalMap : null; m.clearcoatNormalScale.set(cn * ns, cn * ns);
    m.roughness = p.roughness != null ? +p.roughness : doc.roughness != null ? +doc.roughness : m.roughnessMap ? 1 : 0.6;
    m.metalness = p.metalness != null ? +p.metalness : doc.metalness != null ? +doc.metalness : 0;
    m.clearcoat = +doc.clearcoat || 0; m.clearcoatRoughness = doc.clearcoatRoughness != null ? +doc.clearcoatRoughness : 0.1;
    m.sheen = +doc.sheen || 0; if (doc.sheenColor) m.sheenColor.set(doc.sheenColor);
    m.transmission = +doc.transmission || 0; m.thickness = +doc.thickness || 0; m.ior = doc.ior != null ? +doc.ior : 1.5;
    m.envMapIntensity = doc.envMapIntensity != null ? +doc.envMapIntensity : 1;
    var op = p.opacity != null ? +p.opacity : doc.opacity != null ? +doc.opacity : 1;
    m.opacity = op; m.transparent = op < 1; m.depthWrite = doc.depthWrite != null ? !!doc.depthWrite : op > 0.6;
    m.emissive.set(p.emissive || doc.emissive || '#000000');
    m.emissiveIntensity = p.emissiveIntensity != null ? +p.emissiveIntensity : doc.emissiveIntensity != null ? +doc.emissiveIntensity : 1;
    m.side = doc.side === 'front' ? THREE.FrontSide : THREE.DoubleSide;
    if (doc.uv === 'own' && s) [m.map, m.normalMap, m.roughnessMap].forEach(function (t) { if (t) t.repeat.set(1 / (+doc.size || 1), 1 / (+doc.size || 1)); });
    m.alphaTest = +doc.alphaTest || 0; m.alphaToCoverage = !!doc.alphaTest; m.userData.ownUv = doc.uv === 'own' || !!doc.alphaTest;
    if (doc.alphaTest) { m.transparent = false; m.depthWrite = true; }
    m.userData.size = +doc.size || 1; m.userData.shadows = doc.shadows !== false && op >= 0.6;
    // a material's own shader code ("glsl"): runs after the lights' inputs are known; it can change diffuseColor,
    // roughnessFactor, metalnessFactor and totalEmissiveRadiance, with holoUv (texture coordinates) and holoTime (s)
    var glsl = typeof doc.glsl === 'string' ? doc.glsl : '';
    // "flow": the normal map moves (water): two copies of it slide at speeds a and b (texture tiles per second), the
    // second one scaled by scale2, and their bumps add up, so the surface keeps changing
    var flow = doc.flow && typeof doc.flow === 'object' ? doc.flow : null, flowFn = '';
    if (flow) {
      var fv = function (v, d) { v = Array.isArray(v) ? v : d; return 'vec2(' + (+v[0] || 0).toFixed(4) + ', ' + (+v[1] || 0).toFixed(4) + ')'; };
      flowFn = 'vec3 holoFlowN() {\n  vec3 n1 = texture2D(normalMap, vNormalMapUv + ' + fv(flow.a, [0.03, 0.02]) + ' * holoTime).xyz * 2.0 - 1.0;\n' +
        '  vec3 n2 = texture2D(normalMap, vNormalMapUv * ' + (flow.scale2 != null ? +flow.scale2 : 1.37).toFixed(4) + ' + ' + fv(flow.b, [-0.02, 0.03]) + ' * holoTime).xyz * 2.0 - 1.0;\n' +
        '  return normalize(vec3(n1.xy + n2.xy, n1.z * n2.z));\n}\n';
    }
    var useProbe = !!doc.probe;
    // "specAlpha": a see-through surface (water, glass) keeps its reflections and highlights: where it reflects
    // brightly it becomes that much less see-through (otherwise its own transparency would fade them away)
    var specA = +doc.specAlpha || 0;
    if (useProbe) { if (probe.mats.indexOf(m) < 0) probe.mats.push(m); m.envMap = probe.rt ? probe.rt.texture : null; }
    else { var pi = probe.mats.indexOf(m); if (pi >= 0) { probe.mats.splice(pi, 1); m.envMap = null; } }
    m.onBeforeCompile = function (sh) {
      if (!glsl && !flowFn && !useProbe && !specA) return;
      sh.uniforms.holoTime = holoTime;
      var fs = 'uniform float holoTime;\n' + sh.fragmentShader;
      if (useProbe) {                                 // box-projected reflections of the probe
        sh.uniforms.holoProbePos = probe.pos; sh.uniforms.holoBoxMin = probe.bmin; sh.uniforms.holoBoxMax = probe.bmax;
        sh.vertexShader = 'varying vec3 vHoloWorld;\n' + sh.vertexShader.replace('#include <worldpos_vertex>', '#include <worldpos_vertex>\n  vHoloWorld = (modelMatrix * vec4(transformed, 1.0)).xyz;');
        var ep = (THREE.ShaderChunk.envmap_physical_pars_fragment || '').split('reflectVec = inverseTransformDirection( reflectVec, viewMatrix );').join('reflectVec = inverseTransformDirection( reflectVec, viewMatrix );\n reflectVec = holoBoxProj( reflectVec );');
        fs = 'uniform vec3 holoProbePos;\nuniform vec3 holoBoxMin;\nuniform vec3 holoBoxMax;\nvarying vec3 vHoloWorld;\n' +
          'vec3 holoBoxProj( vec3 d ) { vec3 a = ( holoBoxMax - vHoloWorld ) / d, b = ( holoBoxMin - vHoloWorld ) / d, f = max( a, b ); float t = min( min( f.x, f.y ), f.z ); return normalize( vHoloWorld + d * t - holoProbePos ); }\n' +
          fs.replace('#include <envmap_physical_pars_fragment>', ep);
      }
      if (glsl) fs = fs.replace('#include <emissivemap_fragment>',
        '#include <emissivemap_fragment>\n  {\n  #ifdef USE_MAP\n  vec2 holoUv = vMapUv;\n  #else\n  vec2 holoUv = vec2(0.0);\n  #endif\n' + glsl + '\n  }');
      var chunk = THREE.ShaderChunk.normal_fragment_maps || '', from = 'texture2D( normalMap, vNormalMapUv ).xyz * 2.0 - 1.0';
      if (flowFn && m.normalMap && chunk.indexOf(from) >= 0 && fs.indexOf('void main() {') >= 0)
        fs = fs.replace('#include <normal_fragment_maps>', chunk.split(from).join('holoFlowN()')).replace('void main() {', '#ifdef USE_NORMALMAP\n' + flowFn + '#endif\nvoid main() {');
      if (specA) fs = fs.replace('#include <opaque_fragment>', '{\n  vec3 hs = reflectedLight.directSpecular + reflectedLight.indirectSpecular;\n  #ifdef USE_CLEARCOAT\n  hs += clearcoatSpecularDirect + clearcoatSpecularIndirect;\n  #endif\n  float hl = dot(hs, vec3(0.2126, 0.7152, 0.0722));\n  diffuseColor.a = clamp(diffuseColor.a + (1.0 - diffuseColor.a) * clamp(hl * ' + specA.toFixed(3) + ', 0.0, 1.0), 0.0, 1.0);\n  }\n#include <opaque_fragment>');
      sh.fragmentShader = fs;
    };
    m.customProgramCacheKey = function () { return 'holo:' + glsl + '|' + flowFn + '|' + useProbe + '|' + specA; };
    m.needsUpdate = true;
  }
  function material(p, def) {
    var id = p.material ? String(p.material) : p.map ? 'map:' + p.map : null;
    var color = p.color || def.color || '#c9ccd3', key = [id || '', p.tint, color, p.metalness, p.roughness, p.opacity, p.emissive, p.emissiveIntensity, p._vc ? 'vc' : ''].join('|');
    if (matCache[key]) return matCache[key];
    var m;
    if (id) {                                         // from the library (or a picture): physical, updated when the material changes
      if (!library[id] && p.map) library[id] = { id: id, maps: { color: p.map }, size: +p.tex || 1 };
      m = new THREE.MeshPhysicalMaterial();
      configure(m, library[id] || { id: id, color: color }, p);
      if (!library[id]) note('Material ' + id + ' is not in the library (yet)');
      (libMats[id] = libMats[id] || []).push({ m: m, p: p });
    } else {
      m = new THREE.MeshStandardMaterial({ color: new THREE.Color(color), metalness: p.metalness != null ? +p.metalness : 0.05, roughness: p.roughness != null ? +p.roughness : 0.7, side: THREE.DoubleSide });
      if (p.opacity != null && +p.opacity < 1) { m.transparent = true; m.opacity = +p.opacity; m.depthWrite = +p.opacity > 0.6; }
      if (p.emissive) { m.emissive = new THREE.Color(p.emissive); m.emissiveIntensity = p.emissiveIntensity != null ? +p.emissiveIntensity : 1; }
      m.userData.shadows = !(p.opacity != null && +p.opacity < 0.6);
    }
    if (p._vc) { m.vertexColors = true; m.needsUpdate = true; }
    return (matCache[key] = m);
  }
  // the project's material library: materials/<id>.material.json (kind esasim.material/1), read again when it changes
  var libLoading = {};
  function loadLibrary() {
    ctx.assets.list().forEach(function (a) {
      var mm = /^materials\/([A-Za-z0-9_.\-]+)\.material\.json$/i.exec(a.name); if (!mm) return;
      var id = mm[1]; if (libVersion[id] === a.id || libLoading[id] === a.id) return; libLoading[id] = a.id;
      ctx.assets.json(a).then(function (doc) {
        if (libLoading[id] !== a.id || !doc) return;
        libVersion[id] = a.id; library[id] = Object.assign({}, doc, { id: id });
        (libMats[id] || []).forEach(function (e) { configure(e.m, library[id], e.p); });
        note('Material ' + (doc.name || id) + (libMats[id] && libMats[id].length ? ' updated' : ' ready'));
      }).catch(function (e) { note('Material ' + id + ': ' + (e.message || e)); });
    });
  }
  loadLibrary(); on('assets', loadLibrary);
  function geometryOf(q) {
    var seg = q.segments || 48;
    switch (q.shape) {
      case 'box': return q.bevel > 0 ? roundedBox(q.size[0], q.size[1], q.size[2], q.bevel, q.bevel_segments || 3) : new THREE.BoxGeometry(q.size[0], q.size[1], q.size[2]);
      case 'sphere': return new THREE.SphereGeometry(q.radius, seg, Math.max(8, seg >> 1));
      case 'csg': return csgGeometry(q);
      case 'sweep': return sweepGeometry(q);
      case 'terrain': return terrainGeometry(q);
      case 'cylinder': case 'cone': return new THREE.CylinderGeometry(q.radiusTop, q.radiusBottom, q.height, seg);
      case 'capsule':
        if (THREE.CapsuleGeometry) return new THREE.CapsuleGeometry(q.radius, q.height, 10, seg);
        return new THREE.CylinderGeometry(q.radius, q.radius, q.height + 2 * q.radius, seg);
      case 'torus': return new THREE.TorusGeometry(q.radius, q.tube, Math.max(8, seg >> 2), seg * 2, q.arc);
      case 'extrude':
        var sh = new THREE.Shape(q.outline.map(function (p) { return new THREE.Vector2(p[0], p[1]); }));
        (q.holes || []).forEach(function (h) { sh.holes.push(new THREE.Path(h.map(function (p) { return new THREE.Vector2(p[0], p[1]); }))); });
        var bv = Math.min(+q.bevel || 0, q.depth / 2.01);
        var eg = new THREE.ExtrudeGeometry(sh, bv > 0 ? { depth: q.depth - 2 * bv, bevelEnabled: true, bevelThickness: bv, bevelSize: bv, bevelOffset: -bv, bevelSegments: q.bevel_segments || 3, curveSegments: 24 } : { depth: q.depth, bevelEnabled: false, curveSegments: 24 });
        eg.translate(0, 0, -q.depth / 2 + bv); return eg;
      case 'lathe': return new THREE.LatheGeometry(q.profile.map(function (p) { return new THREE.Vector2(p[0], p[1]); }), seg, (+q.start || 0) * C.DEG, (q.arc != null ? +q.arc : 360) * C.DEG);
      case 'mesh':
        var bg = new THREE.BufferGeometry(); bg.setAttribute('position', new THREE.Float32BufferAttribute(q.v, 3));
        if (q.uv && q.uv.length) bg.setAttribute('uv', new THREE.Float32BufferAttribute(q.uv, 2));
        if (q.f && q.f.length) bg.setIndex(q.f); bg.computeVertexNormals(); return bg;
    }
    return new THREE.BoxGeometry(0.2, 0.2, 0.2);
  }
  // ---------------------------------------------------------------- the modeller's geometry: rounded boxes, booleans, sweeps, terrain
  function roundedBox(sx, sy, sz, r, k) {            // a box with every edge rounded by r (a sphere stretched over a box)
    var segs = 2 * (k || 3) + 1, g = new THREE.BoxGeometry(1, 1, 1, segs, segs, segs), p = g.attributes.position, nm = g.attributes.normal, v = new V3();
    var hx = sx / 2 - r, hy = sy / 2 - r, hz = sz / 2 - r;
    for (var i = 0; i < p.count; i++) {
      v.set(p.getX(i), p.getY(i), p.getZ(i)); var sx_ = Math.sign(v.x), sy_ = Math.sign(v.y), sz_ = Math.sign(v.z); v.normalize();
      nm.setXYZ(i, v.x, v.y, v.z); p.setXYZ(i, sx_ * hx + v.x * r, sy_ * hy + v.y * r, sz_ * hz + v.z * r);
    }
    return g;
  }
  function sweepGeometry(q) {                        // a section carried along a curve, with ends closed
    var ns = Math.max(3, Math.min(32, q.sides | 0 || 16));
    var sec = q.section ? q.section.slice() : (function () { var c = []; for (var i = 0; i < ns; i++) c.push([q.radius * Math.cos(2 * Math.PI * i / ns), q.radius * Math.sin(2 * Math.PI * i / ns)]); return c; })();
    var area = 0; for (var a = 0; a < sec.length; a++) { var p0 = sec[a], p1 = sec[(a + 1) % sec.length]; area += p0[0] * p1[1] - p1[0] * p0[1]; }
    if (area < 0) sec.reverse();
    var F = q.frames, n = F.length, m = sec.length, pos = [], idx = [], uv = [], len = 0, LT = [0];
    for (var li = 1; li < n; li++) LT.push(LT[li - 1] + Math.hypot(F[li].p[0] - F[li - 1].p[0], F[li].p[1] - F[li - 1].p[1], F[li].p[2] - F[li - 1].p[2]));
    var tp = q.taper != null ? +q.taper : 1, tot = LT[n - 1] || 1;   // taper: the section's size at the end (1 = the same all along)
    function scl(fi) { return 1 + (tp - 1) * Math.pow(LT[fi] / tot, 0.85); }
    // "bark": real relief (metres, at the start; it thins with the branch): deep furrows between raised plates,
    // "flare": the trunk swells into root buttresses at its start. Seamless around (noise sampled on the circle).
    var bk = !q.section && (+q.bark || +q.flare) ? { a: +q.bark || 0, fl: +q.flare || 0, c1: q.radius / 0.032, sd: (q.seed || 1) * 13.7 } : null, shade = bk ? [] : null;
    function barkAt(j, fi, kb) {
      var th = 2 * Math.PI * j / m, ct = Math.cos(th), st = Math.sin(th), y = LT[fi] / 0.24 + bk.sd;
      var f = noise.n2(ct * bk.c1 + 17.3, y, 65536) + noise.n2(st * bk.c1 + 51.1, y * 1.13 + 9.7, 65536) * 0.9;
      var det = noise.n2(ct * bk.c1 * 3 + 5, LT[fi] / 0.04 + bk.sd, 65536) + noise.n2(st * bk.c1 * 3 + 7, LT[fi] / 0.045, 65536);
      var fis = 1 - smooth(0.02, 0.2, Math.abs(f)), rl = q.radius * kb;
      var d = bk.a * kb * (-fis + 0.18 * det + 0.25);
      var fl = bk.fl ? bk.fl * Math.exp(-LT[fi] / 0.35) * (1 + 0.45 * Math.cos(5 * th + 1.3) + 0.2 * Math.cos(3 * th + 0.4)) : 0;
      if (j < m) shade[fi * m + j] = 0.5 + 0.5 * (1 - fis) * (0.85 + 0.15 * det);
      return Math.max(0.2, (rl * (1 + fl) + d) / rl);
    }
    for (var i = 0; i < n; i++) {
      len = LT[i];
      for (var j = 0; j <= m; j++) {
        var s0 = sec[j % m], k0 = scl(i) * (bk ? barkAt(j, i, scl(i)) : 1), s = [s0[0] * k0, s0[1] * k0], f = F[i];
        pos.push(f.p[0] + f.side[0] * s[0] + f.up[0] * s[1], f.p[1] + f.side[1] * s[0] + f.up[1] * s[1], f.p[2] + f.side[2] * s[0] + f.up[2] * s[1]);
        uv.push(len, bk ? j / m * 2 * Math.PI * q.radius : j / m);   // bark: metres along and around
      }
    }
    var ring = m + 1, rings = q.closed ? n + 1 : n;
    for (i = 0; i < rings - 1; i++) {
      var r0 = i * ring, r1 = ((i + 1) % n) * ring;
      for (j = 0; j < m; j++) idx.push(r0 + j, r1 + j, r0 + j + 1, r0 + j + 1, r1 + j, r1 + j + 1);
    }
    if (!q.closed) {                                 // the two ends
      var tri = THREE.ShapeUtils.triangulateShape(sec.map(function (s) { return new THREE.Vector2(s[0], s[1]); }), []);
      [0, n - 1].forEach(function (fi, e) {
        var base = pos.length / 3, f = F[fi];
        var kk = scl(fi); sec.forEach(function (s1) { var s = [s1[0] * kk, s1[1] * kk]; pos.push(f.p[0] + f.side[0] * s[0] + f.up[0] * s[1], f.p[1] + f.side[1] * s[0] + f.up[1] * s[1], f.p[2] + f.side[2] * s[0] + f.up[2] * s[1]); uv.push(s[0], s[1]); });
        tri.forEach(function (t) { if (e) idx.push(base + t[0], base + t[1], base + t[2]); else idx.push(base + t[0], base + t[2], base + t[1]); });
      });
    }
    var g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
    if (shade) {                                      // the furrows darker: vertex colours (ends: plain)
      var cl = new Float32Array(pos.length), nv = pos.length / 3;
      for (var vi = 0; vi < nv; vi++) { var sh = 1; if (vi < n * (m + 1)) { var ri = Math.floor(vi / (m + 1)), ji = vi % (m + 1); sh = shade[ri * m + (ji % m)]; if (sh == null) sh = 1; } cl[vi * 3] = cl[vi * 3 + 1] = cl[vi * 3 + 2] = sh; }
      g.setAttribute('color', new THREE.BufferAttribute(cl, 3));
    }
    g.setIndex(idx); g.computeVertexNormals(); return g;
  }
  function terrainGeometry(q) {
    var res = q._res, w = q.size[0], d = q.size[1], pos = [], uv = [], idx = [], r1 = res + 1;
    for (var j = 0; j <= res; j++) for (var i = 0; i <= res; i++) { pos.push(-w / 2 + w * i / res, q._H[j * r1 + i], -d / 2 + d * j / res); uv.push(i / res, j / res); }
    for (j = 0; j < res; j++) for (i = 0; i < res; i++) { var a = j * r1 + i; idx.push(a, a + r1, a + 1, a + 1, a + r1, a + r1 + 1); }
    var g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
    g.setIndex(idx); g.computeVertexNormals(); return g;
  }
  // booleans on meshes: BSP trees (after Evan Wallace's csg.js, MIT)
  var BSP = (function () {
    var EPS = 1e-5;
    function lerpV(a, b, t) { return { p: [a.p[0] + (b.p[0] - a.p[0]) * t, a.p[1] + (b.p[1] - a.p[1]) * t, a.p[2] + (b.p[2] - a.p[2]) * t], n: [a.n[0] + (b.n[0] - a.n[0]) * t, a.n[1] + (b.n[1] - a.n[1]) * t, a.n[2] + (b.n[2] - a.n[2]) * t], uv: [a.uv[0] + (b.uv[0] - a.uv[0]) * t, a.uv[1] + (b.uv[1] - a.uv[1]) * t] }; }
    function flipV(v) { return { p: v.p, n: [-v.n[0], -v.n[1], -v.n[2]], uv: v.uv }; }
    function planeOf(vs) {
      var a = vs[0].p, b = vs[1].p, c = vs[2].p, u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], w = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
      var n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]], l = Math.hypot(n[0], n[1], n[2]);
      if (l < 1e-12) return null; n = [n[0] / l, n[1] / l, n[2] / l];
      return { n: n, w: n[0] * a[0] + n[1] * a[1] + n[2] * a[2] };
    }
    function Poly(vs, plane) { this.vs = vs; this.plane = plane || planeOf(vs); }
    Poly.prototype.flip = function () { this.vs = this.vs.slice().reverse().map(flipV); this.plane = { n: [-this.plane.n[0], -this.plane.n[1], -this.plane.n[2]], w: -this.plane.w }; };
    function split(plane, poly, cf, cb, f, b) {
      var types = [], type = 0, i;
      for (i = 0; i < poly.vs.length; i++) {
        var p = poly.vs[i].p, t = plane.n[0] * p[0] + plane.n[1] * p[1] + plane.n[2] * p[2] - plane.w, ty = t < -EPS ? 2 : t > EPS ? 1 : 0;
        type |= ty; types.push(ty);
      }
      if (type === 0) { (plane.n[0] * poly.plane.n[0] + plane.n[1] * poly.plane.n[1] + plane.n[2] * poly.plane.n[2] > 0 ? cf : cb).push(poly); return; }
      if (type === 1) { f.push(poly); return; }
      if (type === 2) { b.push(poly); return; }
      var fv = [], bv = [];
      for (i = 0; i < poly.vs.length; i++) {
        var j = (i + 1) % poly.vs.length, ti = types[i], tj = types[j], vi = poly.vs[i], vj = poly.vs[j];
        if (ti !== 2) fv.push(vi); if (ti !== 1) bv.push(ti !== 2 ? vi : vi);
        if ((ti | tj) === 3) {
          var di = plane.n[0] * vi.p[0] + plane.n[1] * vi.p[1] + plane.n[2] * vi.p[2], dj = plane.n[0] * vj.p[0] + plane.n[1] * vj.p[1] + plane.n[2] * vj.p[2];
          var v = lerpV(vi, vj, (plane.w - di) / (dj - di)); fv.push(v); bv.push(v);
        }
      }
      if (fv.length >= 3) f.push(new Poly(fv, poly.plane));
      if (bv.length >= 3) b.push(new Poly(bv, poly.plane));
    }
    function Node(polys) { this.plane = null; this.front = null; this.back = null; this.polys = []; if (polys) this.build(polys); }
    Node.prototype.invert = function () {
      var stack = [this];
      while (stack.length) {
        var n = stack.pop();
        n.polys.forEach(function (p) { p.flip(); });
        if (n.plane) n.plane = { n: [-n.plane.n[0], -n.plane.n[1], -n.plane.n[2]], w: -n.plane.w };
        var t = n.front; n.front = n.back; n.back = t;
        if (n.front) stack.push(n.front); if (n.back) stack.push(n.back);
      }
    };
    Node.prototype.clipPolys = function (polys) {
      if (!this.plane) return polys.slice();
      var f = [], b = [], self = this;
      polys.forEach(function (p) { split(self.plane, p, f, b, f, b); });
      if (this.front) f = this.front.clipPolys(f);
      b = this.back ? this.back.clipPolys(b) : [];
      return f.concat(b);
    };
    Node.prototype.clipTo = function (bsp) {
      var stack = [this];
      while (stack.length) { var n = stack.pop(); n.polys = bsp.clipPolys(n.polys); if (n.front) stack.push(n.front); if (n.back) stack.push(n.back); }
    };
    Node.prototype.all = function () {
      var out = [], stack = [this];
      while (stack.length) { var n = stack.pop(); for (var i = 0; i < n.polys.length; i++) out.push(n.polys[i]); if (n.front) stack.push(n.front); if (n.back) stack.push(n.back); }
      return out;
    };
    Node.prototype.build = function (polys) {
      var jobs = [[this, polys]];
      while (jobs.length) {
        var job = jobs.pop(), n = job[0], ps = job[1];
        if (!ps.length) continue;
        if (!n.plane) n.plane = ps[0].plane;
        var f = [], b = [];
        ps.forEach(function (p) { split(n.plane, p, n.polys, n.polys, f, b); });
        if (f.length) { n.front = n.front || new Node(); jobs.push([n.front, f]); }
        if (b.length) { n.back = n.back || new Node(); jobs.push([n.back, b]); }
      }
    };
    function fromGeometry(g) {
      var ng = g.index ? g.toNonIndexed() : g, p = ng.attributes.position, nm = ng.attributes.normal, uv = ng.attributes.uv, out = [];
      if (!nm) { ng.computeVertexNormals(); nm = ng.attributes.normal; }
      for (var i = 0; i + 2 < p.count; i += 3) {
        var vs = [];
        for (var k = 0; k < 3; k++) vs.push({ p: [p.getX(i + k), p.getY(i + k), p.getZ(i + k)], n: [nm.getX(i + k), nm.getY(i + k), nm.getZ(i + k)], uv: uv ? [uv.getX(i + k), uv.getY(i + k)] : [0, 0] });
        var pl = planeOf(vs); if (pl) out.push(new Poly(vs, pl));
      }
      return out;
    }
    function toGeometry(polys) {
      var pos = [], nor = [], uv = [];
      polys.forEach(function (p) {
        for (var i = 2; i < p.vs.length; i++) [p.vs[0], p.vs[i - 1], p.vs[i]].forEach(function (v) { pos.push(v.p[0], v.p[1], v.p[2]); nor.push(v.n[0], v.n[1], v.n[2]); uv.push(v.uv[0], v.uv[1]); });
      });
      var g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('normal', new THREE.Float32BufferAttribute(nor, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
      return g;
    }
    function op(mode, A, B) {                        // A, B: polygon lists -> polygon list
      var a = new Node(A), b = new Node(B);
      if (mode === 'union') { a.clipTo(b); b.clipTo(a); b.invert(); b.clipTo(a); b.invert(); a.build(b.all()); return a.all(); }
      if (mode === 'subtract') { a.invert(); a.clipTo(b); b.clipTo(a); b.invert(); b.clipTo(a); b.invert(); a.build(b.all()); a.invert(); return a.all(); }
      a.invert(); b.clipTo(a); b.invert(); a.clipTo(b); b.clipTo(a); a.build(b.all()); a.invert(); return a.all();   // intersect
    }
    return { fromGeometry: fromGeometry, toGeometry: toGeometry, op: op };
  })();
  function partMatrix(q) {                           // a part's place in its parent: position, turn, scale (mirror)
    var R = q.R, m = new THREE.Matrix4().set(R[0], R[1], R[2], 0, R[3], R[4], R[5], 0, R[6], R[7], R[8], 0, 0, 0, 0, 1);
    var qq = new Q4().setFromRotationMatrix(m), s = q.S || [1, 1, 1];
    return new THREE.Matrix4().compose(new V3(q.pos[0], q.pos[1], q.pos[2]), qq, new V3(s[0], s[1], s[2]));
  }
  function flipWinding(g) {                          // after a mirror: triangles the right way round again
    var p = g.attributes.position;
    ['position', 'normal', 'uv'].forEach(function (k) {
      var a = g.attributes[k]; if (!a) return; var s = a.itemSize, arr = a.array;
      for (var i = 0; i + 2 < p.count; i += 3) for (var c = 0; c < s; c++) { var t = arr[(i + 1) * s + c]; arr[(i + 1) * s + c] = arr[(i + 2) * s + c]; arr[(i + 2) * s + c] = t; }
      a.needsUpdate = true;
    });
  }
  function placedGeometry(q) {                       // a part's geometry, in its parent's frame
    var g = geometryOf(q); g = g.index ? g.toNonIndexed() : g.clone();
    if (!g.attributes.normal) g.computeVertexNormals();
    var m = partMatrix(q); g.applyMatrix4(m); if (m.determinant() < 0) flipWinding(g);
    return g;
  }
  function csgGeometry(q) {
    var polys = null, t0 = performance.now();
    q.ops.forEach(function (o) {
      var ps = [];
      o.parts.forEach(function (c) { ps = ps.concat(BSP.fromGeometry(placedGeometry(c))); });
      if (polys === null) { polys = o.mode === 'subtract' || o.mode === 'intersect' ? [] : ps; return; }
      polys = BSP.op(o.mode === 'base' ? 'union' : o.mode, polys, ps);
    });
    info.csgMs = (info.csgMs || 0) + Math.round(performance.now() - t0);
    return BSP.toGeometry(polys || []);
  }
  function mergeMeshes(g) {                          // one mesh per material: far fewer draw calls for big static models
    var groups = {}, order = [];
    g.children.slice().forEach(function (m) {
      if (!m.isMesh) return;
      m.updateMatrix();
      var geo = m.geometry.index ? m.geometry.toNonIndexed() : m.geometry.clone();
      if (!geo.attributes.normal) geo.computeVertexNormals();
      geo.applyMatrix4(m.matrix); if (m.matrix.determinant() < 0) flipWinding(geo);
      var key = m.material.uuid + '|' + m.castShadow;
      if (!groups[key]) { groups[key] = { mat: m.material, cast: m.castShadow, geos: [] }; order.push(key); }
      groups[key].geos.push(geo); g.remove(m);
    });
    order.forEach(function (key) {
      var e = groups[key], n = 0; e.geos.forEach(function (x) { n += x.attributes.position.count; });
      var pos = new Float32Array(n * 3), nor = new Float32Array(n * 3), uv = new Float32Array(n * 2), o = 0, col = e.mat.vertexColors ? new Float32Array(n * 3).fill(1) : null;
      e.geos.forEach(function (x) {
        var c = x.attributes.position.count; pos.set(x.attributes.position.array, o * 3); nor.set(x.attributes.normal.array, o * 3);
        if (x.attributes.uv) uv.set(x.attributes.uv.array, o * 2); if (col && x.attributes.color) col.set(x.attributes.color.array, o * 3); o += c;
      });
      var bg = new THREE.BufferGeometry();
      bg.setAttribute('position', new THREE.BufferAttribute(pos, 3)); bg.setAttribute('normal', new THREE.BufferAttribute(nor, 3)); bg.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
      if (col) bg.setAttribute('color', new THREE.BufferAttribute(col, 3));
      bg.computeBoundingSphere();
      var mm = new THREE.Mesh(bg, e.mat); mm.castShadow = e.cast; mm.receiveShadow = true; cutoutShadow(mm); g.add(mm);
    });
  }
  function cutoutShadow(m) {                         // cut-out leaves cast leaf-shaped shadows, not squares
    var mt = m.material; if (!mt || !mt.alphaTest || !mt.map) return;
    m.customDepthMaterial = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking, map: mt.map, alphaTest: mt.alphaTest, side: THREE.DoubleSide });
  }
  // sparkles: a part with "sparkle": size (m) gets a star of light that flashes as you move (each one shines only
  // when you see it from a few angles, and drifts slowly in time): cut crystal, gems, sequins
  var sparkTex = null, sparkHalfH = { value: 500 };
  // a sparkle: a bright core with a soft glow, a long thin horizontal streak across the whole picture (as a camera
  // lens draws a bright point), a shorter vertical ray and faint diagonals. The picture is drawn three times wider
  // than the glow, so the streak can reach out (the points are drawn that much bigger)
  var SPARK_SPREAD = 3.0;
  function sparkleTexture() {
    if (sparkTex) return sparkTex;
    var N = 256, H = N / 2, c = document.createElement('canvas'); c.width = c.height = N; var x = c.getContext('2d');
    var R = H / SPARK_SPREAD, rg = x.createRadialGradient(H, H, 0, H, H, R);
    rg.addColorStop(0, 'rgba(255,255,255,1)'); rg.addColorStop(0.08, 'rgba(255,255,255,0.95)'); rg.addColorStop(0.25, 'rgba(255,244,228,0.18)'); rg.addColorStop(1, 'rgba(255,255,255,0)');
    x.fillStyle = rg; x.fillRect(0, 0, N, N); x.globalCompositeOperation = 'lighter';
    function ray(a, L, w, alpha, tint) {
      x.save(); x.translate(H, H); x.rotate(a);
      var lg = x.createLinearGradient(-L, 0, L, 0); lg.addColorStop(0, 'rgba(' + tint + ',0)'); lg.addColorStop(0.35, 'rgba(' + tint + ',' + (alpha * 0.25) + ')'); lg.addColorStop(0.5, 'rgba(255,255,255,' + alpha + ')'); lg.addColorStop(0.65, 'rgba(' + tint + ',' + (alpha * 0.25) + ')'); lg.addColorStop(1, 'rgba(' + tint + ',0)');
      x.fillStyle = lg;
      for (var k = 0; k < 3; k++) { var ww = w * (1 + k * 1.6); x.globalAlpha = k === 0 ? 1 : 0.28 / k; x.fillRect(-L, -ww / 2, 2 * L, ww); }   // a sharp line with a soft halo around it
      x.restore(); x.globalAlpha = 1;
    }
    ray(0, H, 2.2, 1.0, '200,225,255');                 // the long horizontal streak (a cool tint at its ends)
    ray(Math.PI / 2, H / 2.2, 1.8, 0.85, '255,240,220');   // a shorter vertical ray
    ray(Math.PI / 4, H / 4.5, 1.1, 0.45, '255,255,255'); ray(-Math.PI / 4, H / 4.5, 1.1, 0.45, '255,255,255');
    sparkTex = new THREE.CanvasTexture(c); if (THREE.SRGBColorSpace) sparkTex.colorSpace = THREE.SRGBColorSpace; return sparkTex;
  }
  var VORTEX_PULSE = 'float holoPulse(float t) { float p = 0.5 + 0.5 * sin(6.2831853 * 0.75 * t - 1.5707963); return p * p; }\n';
  // the swirl of bumps a portal bends the light with (a normal map, made once)
  var vortexNormalTex = null;
  function vortexNormals() {
    if (vortexNormalTex) return vortexNormalTex;
    var S = 256, c = document.createElement('canvas'); c.width = c.height = S; var g2 = c.getContext('2d'), im = g2.createImageData(S, S), H = new Float32Array(S * S);
    for (var y = 0; y < S; y++) for (var x = 0; x < S; x++) {
      var u = (x + 0.5) / S * 2 - 1, v = (y + 0.5) / S * 2 - 1, r = Math.sqrt(u * u + v * v), a = Math.atan2(v, u);
      var w = r >= 0.97 ? 0 : Math.pow(1 - Math.pow(r / 0.97, 2), 1.2) * Math.min(1, r / 0.08);
      H[y * S + x] = w * (Math.sin(a * 3 + Math.log(Math.max(r, 0.02)) * 5) * 0.8 + Math.sin(a * 2 - r * 6) * 0.2);
    }
    for (y = 0; y < S; y++) for (x = 0; x < S; x++) {
      var hx = H[y * S + Math.min(S - 1, x + 1)] - H[y * S + Math.max(0, x - 1)], hy = H[Math.min(S - 1, y + 1) * S + x] - H[Math.max(0, y - 1) * S + x];
      var nx = -hx * 6, ny = -hy * 6, nz = 1, l = Math.sqrt(nx * nx + ny * ny + nz * nz), k = (y * S + x) * 4;
      im.data[k] = (nx / l * 0.5 + 0.5) * 255; im.data[k + 1] = (ny / l * 0.5 + 0.5) * 255; im.data[k + 2] = (nz / l * 0.5 + 0.5) * 255; im.data[k + 3] = 255;
    }
    g2.putImageData(im, 0, 0);
    vortexNormalTex = new THREE.CanvasTexture(c); vortexNormalTex.center.set(0.5, 0.5); vortexNormalTex.colorSpace = THREE.NoColorSpace;
    return vortexNormalTex;
  }
  // ---------------------------------------------------------------- each world's own logic: worlds/<slug>/world.js
  // A world's script runs while you are in it, and is swapped live when its file changes. It returns its hooks:
  //   return { enter: function (w) {}, frame: function (dt, w) {}, leave: function (w) {} };
  // w (what the world can reach): THREE, scene, world {slug, name}, object(id) (an object's root), objects() (their
  // ids), rig (where you stand: move it to move yourself), head() ({pos, quat, fwd}), time (s), audio() ({cx, out}: make
  // sounds into out), ground() (your feet are on something, not falling), note(text) (a line on
  // the status panel), lighting() (this world's lighting settings), light(patch) (change some of them live), state
  // (anything the script keeps while you stay in the world), add(object3d) / remove(object3d) (things only the script
  // makes: taken away when you leave), json(path) / buffer(path) (a file of the project, as JSON / as an ArrayBuffer)
  var wscript = { id: null, slug: null, hooks: null, api: null, added: [], t: 0, failed: null };
  var stageShare = {}, stageOn = [];   /* (a world script's shared state (host to guests, in the room state) and its listeners (guests' messages to the host)) */
  function stageHear(d, from) { stageOn.slice().forEach(function (fn) { try { fn(d, from); } catch (e) { } }); }
  function worldApi() {
    var api = {
      THREE: THREE, scene: scene, renderer: renderer, renderer2: dirRenderer, world: { slug: world.slug, name: world.name }, rig: rig, camera: camera, state: {},
      object: function (id) { var o = objects[id]; return o ? o.root : null; },
      host: !GUEST,   /* (this page is the host's: what it simulates, the guests see through share) */
      share: function (k, v) { if (GUEST) return; if (v == null) delete stageShare[k]; else stageShare[k] = v; },   /* (the host: a small value the guests get, with the room) */
      shared: function (k) { if (!GUEST) return stageShare[k] || null; var hp = hostPeer(); return hp && hp.sg ? hp.sg[k] || null : null; },
      emit: function (d) { if (GUEST) roomEvent({ t: 'stage', d: d, n: GUEST.name || '' }); else stageHear(d, { name: 'host' }); },   /* (a guest: a message to the host's world script) */
      on: function (fn) { if (typeof fn === 'function') stageOn.push(fn); },
      off: function (fn) { var i = stageOn.indexOf(fn); if (i >= 0) stageOn.splice(i, 1); },
      pad: function () { return GP.pad && performance.now() - GP.at < 1200 && !menu.open ? GP.pad : null; },   /* (the gamepad now, {id, index, buttons, axes}, as the page passes it in (this frame cannot read gamepads itself); null in a menu) */
      emote: function (k) { return doEmote(String(k), true); },   /* (your body plays a clip once (punch, kick, clap, wave), seen by everyone: false if it has no such clip) */
      clip: function (k) { var r = avatar.rig, a = r && r.acts && r.acts[String(k)]; return a ? { dur: a.dur } : null; },   /* (one of your body's clips: how long it is) */
      view: function () { return viewCam(); },   /* (the camera the picture is drawn from: yours, or the director's) */
      objects: function () { return objList.filter(function (o) { return !o.local; }).map(function (o) { return o.id; }); },
      head: function () { return headPose(); }, note: function (t) { note(String(t)); },
      lighting: function () { return JSON.parse(JSON.stringify(curLight || {})); },
      light: function (patch) { if (!patch || typeof patch !== 'object') return; curLight = Object.assign(curLight || {}, patch); Object.keys(patch).forEach(function (k) { try { quickLight(k); } catch (e) { } }); },
      add: function (o) { if (o && o.isObject3D) { scene.add(o); wscript.added.push(o); cwarm.due = performance.now() + 600; } return o; },   /* (new things: their shaders made in the background soon, see cwarm) */
      remove: function (o) { if (!o) return; scene.remove(o); var i = wscript.added.indexOf(o); if (i >= 0) wscript.added.splice(i, 1); },
      audio: function () { var cx = audioContext(); return cx ? { cx: cx, out: soundMaster(cx) } : null; },   // (the world's sounds: off with the sound button)
      ground: function () { return !walkConf() || (walk.fall === 0 && walk.vy === 0); },   // (your feet on something)
      steps: function (node) { foot.out = node || null; },   // (your footsteps into this sound node, e.g. the world's echo; none: straight out)
      json: function (path) { var a = ctx.assets.find(String(path)); return a ? ctx.assets.json(a).catch(function () { return null; }) : Promise.resolve(null); },   // (a JSON file of the project)
      buffer: function (path) { var a = ctx.assets.find(String(path)); return a ? ctx.assets.buffer(a).catch(function () { return null; }) : Promise.resolve(null); },   // (a binary file of the project, as an ArrayBuffer: a sound to decode, ...)
      version: function (path) { var a = ctx.assets.find(String(path)); return a ? a.id : null; },   // (changes whenever that file does)
      save: function (path, text) {              // (the host only: write a file of this world's own folder, worlds/<slug>/...; true when sent)
        path = String(path || ''); if (GUEST || !world.slug || path.indexOf('worlds/' + world.slug + '/') !== 0 || /\.\./.test(path)) return false;
        try { var pr = ctx.assets.put(path, String(text)); if (pr && pr.catch) pr.catch(function () { }); return true; } catch (e) { return false; }
      },
    };
    Object.defineProperty(api, 'time', { get: function () { return holoTime.value; } });
    return api;
  }
  // ---- footsteps, in every world: a step each 72 cm walked with your feet on the ground (not flying, falling or
  // climbing), a heavier one when you land after a fall: real shoes on a stone floor (three recorded steps, by Erdie,
  // freesound.org/s/41579, CC BY 3.0, as cut for Minetest), each step a little different (pitch, tone, loudness),
  // the left and right feet a little apart; nothing until they are decoded
  var FOOT_STEPS = ['SUQzBAAAAAAAI1RTU0UAAAAPAAADTGF2ZjYwLjE2LjEwMAAAAAAAAAAAAAAA//tQwAAAAAAAAAAAAAAAAAAAAAAASW5mbwAAAA8AAAAMAAAKmwAnJycnJycnJzo6Ojo6Ojo6Tk5OTk5OTk5iYmJiYmJiYmJ2dnZ2dnZ2domJiYmJiYmJnZ2dnZ2dnZ2dsbGxsbGxsbHExMTExMTExNjY2NjY2NjY2Ozs7Ozs7Ozs//////////8AAAAATGF2YzYwLjMxAAAAAAAAAAAAAAAAJANwAAAAAAAACpspFLZNAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAP/7UMQAAAY8Gz00wIAh6yCt9x7wAgAAIADgj+AQAIAcLEL7ANye/gIFw9lDj6wfeo5g//n8H/8P4gBDE9H/+D/KO////lAwAAAmvHbG3G5G263WGGSAFQT4wVyykkJelc/jHjnactMDTFGcxlXo8fGghStgZv4kfESW1t+0saPjUBOQ66vujzFOqFHH+feta+28/2p8QIj++7V1rVa1mvTFbxL3190eRP/92z//84/3jeKPwfAYOHJUJA1/5xP/6BVKa0hZATRRbkUAfR6oeZb/+1LEBwAMMPNTvPQAAXYM6vDzDdRvN5cXE3YyFvWgtiQwqwkLKEM0WtV73qJgeLSb9WssLOpK+UrXbeVPLX/k3Kxf8d7NEdf/E171/f1PxVXSxJoVEQhTcSQJXMOjh3vo0mVd6fayep120YC1Mz/IT5EuCBbjqLk3I1UsSWVRIpniVBDSB67Qgihad5OdG2U1cIqmlgMgFQiFQ4aIomj7H2uOIKmxEeDj2XoMC1LjoJgQ+pZ55msRJS0Tcb9mrXUCp7e1G+qJ0AABlsLOTdcMbv/7UsQFgAuQqUMHmHCBfw1pcPSZEequPxRK26VVpzNQXydhNzMWGREFXtDCBe2S0XImH2ehDjr31i/UsXuLF5i0X9ZEGCz5dRAqgLpQpKiiVQ+IIywBmif9X/m2kHkHqSDkTFB4yWr00NRDKK02ooXEnIwUvdImiigdYuIyTng2mid4ki+zD0arCRLJt0UW0UVrGx2PtUcSh/1LvngvOp0W/5vbLhTC+LiUtZK7pTf+WL8X//7/ts6Kwd/m8bfe5zl5vem742qT9ptREhIECScH//tSxAUAC6CTUaY8yUFjHus8wYn4hbNFBXGjivIpUKLyB/AfA3SbIJGIWfg+yoICSpWp1adTmSUJSHIfHYsos04srIiSjgUkRFAZyruDwQHEEUkOTTxVnsuseFxViEf////c2tO+++mWZWQzMQQBcm3oIReXD6ZlFMHkERnWAxWqqhwkSKd0+i6dunn9dPJXr+RL//CmR10EInXek76rT/PetK375ldhWYeZDEIAV+5lXxWrS+g2ooKKFSAqgWmlrokUyaAAKj2RCcghygGRGKr/+1LECAAMDJ9PhjDJQXsWabj2DHACglMysqjPaKgLE4SyYz1TtxWWSm4JSGEzqxxswJRRRNUJUikgs1lPD5PZ9UXiPDGGuiXJp4aGhpUeNWp8wbPobp//85Z/vSyKJPIexlrnqS0QampmAAAtVTmCTk2AmBcPFIJB0dgeWHY8Es1xk4fccoOMKM+LTuaGGIUNkfDOMKyEV2QnI1IrCuamhOcOojwQoeLqDBNUqOWKCudAZZii5hL8UmkRrS3T7vqq6mbk1dddrM0iUCU5AFwUZv/7UsQGAArMc1GnpGcBZY5psPSM6HhzjARaNNAMECMnHJtCSDR0VECEKcRBNFBzPdGlzBoYLvnFjD0QAVBkPRzDyDzUQiGmVHpFDd/XLqPqa5jOr/+YzcSMMmr01xatclkTSABUG6HWi1ISIuZcYjQDaQjRclcPprkrT1VkcSJGspCnhIx55pUBGpHUIEUELnkHOKFGCIgs21SC717VoCyLnmrAwXpPC7vMMdSTv+GHMaBigopFVGyt3msdSMoi2wWAIG5QcCQTDyKI2uXGSUmE//tSxAwAimRBT4Ykw0E+iamwJhgozmyDlmv4k23LGhYSiUShpKGhcHxk+LnTYHlRFHGwI5J82kL39p9zb0Fa0sZIJUjcM3/1qQyLoZ3U3wk77bUkRii14MRFEstl4RiuXw5EsTwnsdSJ8EGSOJJZ6tp3TjZDRSCg0ShkcdEo1QMywNLeColxKCrgaQ7ILc5I0bb1FZuLloD///cV+7bfpWaDZCIxLlBiuwKhvRDrSED6UTjMAMCuTxWFZPbQV54JZX1f8udE20M5xyOnvAbSDQP/+1LEGIAKfFlRzDBpQUkOqWT2DSibcfrEhROIAQU6w451DFaW2k6aWk4TNk2sy7//6a/kKN/FFIegAAAJc7jSZjmQ4vYOU4DhJIETFawSj4QiatLOXgeqdNMxZgTRprhdhMmXextKMEwyidBUNRy3BIUAhUr7XI+kCiWElb2LEpKj//tbl3HajXWqjdkTJF4pVQrFgvZG0nZONTBGJTpQKdwy7XhDrill4eAnzVbWpuThJAoIh8KDxiQyYFgsw0ZKmwyUUaAwgPOqX3KxJjD29//7UsQjAAoga0VmGG5BP4ko8PYYKEclKP/+/Woe5PcaiembSMiLNKSROKxCHQaQEE8qj+xCJLQ8sFBSFm4lZfZ/J3g1GRHjnuDSHBMsLIiVKOSqQOQWeIuBVIdrkVvx5A6PCDmkPq/6FbnzNiSwt9vYSBQAKYrGgeQrDpSdiIDZQrKmIS18sMLVZwVSsiLZgdGhmsiBwWNAsEwiZBESBcEb4cHhxTBpIgsDCGmnWBht5wz1gep9J2u1u35L/72bUv3v4vbvfrI620iQHEma0UyW//tSxDCACmxBPwY9gAFJDCq2nmAHJafyHpxcmiqk6ikkyIa3GJFxdg1tkbMjhAxEXlPhbKY1VG9InE8SRUWGJihG8PyMyS1Zt+Lex+7eNl6Kko90y/zJd6/SVIVxdVdkhXVW+PytibAIAiD8SFtzFbMmNacfV01SXssZRSrfY6rnGwuSgYyuR+H1aIwGEuq1lwwEQshOSqIwZGHZrRJiEASCihqApp7I66MxWjUsd+X50l6QZvrIaSWv1EpfJLEi3DkovU+e8KOmllf7mGH2K1X/+1LEO4ATSPk9+ZwAAjsz5rMxQAC5F6e3Sbp/3+O+f+/y3r/13B/IxLI3T37Ats/xiHQGf//0hgolGESJEggAACQACKqRnpyrghou94m46zH0nazEXJ5oDFowMMFEhDLKCwFAoqQj4XKZjmooqGVGkXhPRFcx8rili2M+IVU5wxLql8WE3KRMjnDqLq9kdXHKOk6VWPF1FFIyur+Ui9k6TqBkTVRefUkXv+eNTEwpqSSRRSU+k////+kktH/fRv//5qkbHv/oCAgECHAwCCiRKv/7UsQFA8k8Lw7cYQAAAAA0gAAABN9VVHEiRJKYCAhQdWDQNA0DUGn5YGgaPdQNAqCoas1A0GiwNLO4NHtQNHuCoNHue+WBoOfKgqCvK/iUFQV8sDNMQU1FMy4xMDBVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVV',
    'SUQzBAAAAAAAI1RTU0UAAAAPAAADTGF2ZjYwLjE2LjEwMAAAAAAAAAAAAAAA//tQwAAAAAAAAAAAAAAAAAAAAAAASW5mbwAAAA8AAAAMAAAKmwAnJycnJycnJzo6Ojo6Ojo6Tk5OTk5OTk5iYmJiYmJiYmJ2dnZ2dnZ2domJiYmJiYmJnZ2dnZ2dnZ2dsbGxsbGxsbHExMTExMTExNjY2NjY2NjY2Ozs7Ozs7Ozs//////////8AAAAATGF2YzYwLjMxAAAAAAAAAAAAAAAAJANvAAAAAAAACpuk6hLIAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAP/7UMQAAAikPTRU8YABnhUuNx6QAwAF5C0gJIBkDAOBTqNEBqxxu2BWVV6jnAxcAAAQWgGBiwfB8PuEAIAgCZ/SCAIAg7id/gmD58P/+CDv4IBj//E74gBD9wAACSIDQrctkklsttABIAVBMkTDmHQcaE1/YjIVLF5gL1VD+gDZOAGX/58nOCTIqq/LsNk84QlAgXmkalDcpAxJBLKSuMNh97DdQRz8FFgpHoGdIejDxtvLizz+6d/gDsIUVj/WoU/quqAEDqvWhyDUag9JPij/+1LEBwAMJXVTPMKACWqPabDEmcAeWRLIxwDcKx4PT0OB0AgIExIRFRwgMOU3V3Z1KqkKsrGyKHhEaRGQxVR66u8qt93JJZuVFo0z6FRvdv9KbXp+3/T6fT9V/JZOwk6mUFeL3rHlIxBjgAAABoPDkOU5IHsvhwHDBmXykHy47cEd4MTHQInS1dB5W7XEao4iSBRR56AUROkqka1NSfTBZlRwIVipxYqwcO5dg8yGQCxYoM2VEHVf////5YqMCp6eJEIAzAAAFqiaEIRZfDWMpP/7UsQHAAwQf0cnmHCBdxPorMSNoCVScsyWLErV09OZVIlhVrjFAyRZMJ3bRxGSQrjqF9moozklTB1GF4kNGgjKljbBGJErNw+cNpFxaZVUJXlUFFsFZVC3VrvXo/N4os+tmg7ZUIaGiGaQRgLwXjghjIwTmBZHMPkRgBwq646PsOSijWfGaT7TyLCSqqwJFOpmySV9MRXjmc/32ZGKwYLvnzymIIDh1425cWCRqcYZW16OkgwQZLo7XMka7Q4YE4fhB9brqqGwEmBgAAMgu4JQ//tSxAWAC5CBR4YwZ8FqDSlw9gzgNh5OxxI5ZVKjM1ZZQzM8XKWn38crn/CvGhCOzhZSraK7URUVm/UxnlGMRGw2fhxpkgavDAbEAgYwADqEvTSQr731I/st1ru3p9zJhGLCwDeqmpRxpgMACuBNT+LEfqlNInQMS0oBATFZnc/Pjg/bKoIqsCu4cKCQMMOSAkJ90h4JBogJChadBgUOgkNKhVZGQFeVOpfp0uI3OMEmcan7dWS5pN16EJZ2OdFbrenY5UyWgAVHoASATjIQAIX/+1LECAAMVJ9TpKRrwX4YK7SUmLhDry5kKNlJIzMWJqllQpkGCMne5Uufc8kola1ZHG5prJBjEazzCU4Ihf3U75ohUDSs2cD8uAElHpcM2ymGQ+GUOyBdinOBZ0aDrNEevqbgVJ/qRrUnIQgSSynPZ46NEKJCfaQX2WN7e1Ok6tYqQiYdH1JwTpnKLKElOKSA0ho4YTCCZZA9rovvNTprZan2NQcy4MIlFpCU7WnmwnAMIQ7+6hG0/DkogVZ//mQiCxky4Ub0VbdVRmhTEgABLf/7UsQEgArgR1/mJGjBRAypLMSNIFgCqGCA5iIHYUEM/Ag+ZwQjorTTc+wzszc2VaINVPPIPA24JirjoSOhJ4rDpFzlnQkLPM5UKLGmQCsiZAXpUq+7ihEmvV8SOFssdaFa6HHa40DQPkErh6UbBWSzIfVkxAPmhpx+BMv3P2kzd4gkh4fnrz6EYJxKgsqLB5yJ8VYMQswLFr6Z1FWtq51SI6Bk1PRp1/rUuQGIk5BhupFdyq54rIkSoqXA4DYSSeNh9C8kBOeQiMMBc2NIZCLI//tSxA6ACmRpS4YkyIF2kylwlI046gaTQjPeY+5sWmY59Tj3XXYIsPFjIYcBmgQMh4O6mC23QoZMJaYbouW4/SiKrvr+m/1Yp+30RJRpgKkAASFQUBkA4rHpNDTI4hSFDIoRZtwUZMh5kG00IoKCHGjrRXCJGDKxohoMEyqCHd1jlTYShSFY6kWCOioqHygIqLn6takEhVBclFw/Q0/f5nuZ/qr/oRpboXDUawAACsybF0SR1TLAJEMSoT0srKBLDdJJErSOaTCVeTZqpLZavCn/+1LEFAAKNGtPhhhtAUwGaWzEmJjJhVQ+CooLiJ4BtIi7TptbWFnnFaXfaWeJRueHqU1EKfXzTXLuIv9/u1JdNRtAP4S2TRPCMH9ZE5onaC16YKBTbNhtMB4CEhMAxgHAIBBgXYGDQuQKqhwk0sKFlrHiZIJjHnCqA8oc5KxCWEzmtCKLRDm0TG33fuTc78I/Wk/NMogC7IFQCJCsNZwO54TmTKAjF/E0yAEfiZVoJLc4mZqKzTTD83KmE73pMa69JtYoSkZe2fHR3UNWGW2fPv/7UsQfgApUq0lmGG1BSgto8PYMMJO8WFkEUwZY/a1n7W6e92zqtbi2WslbJFKmjsG4FJdLxkIjBBVrniyO5WeTLQYCqOWKe1D/SvTOgZCEUOFwBIWnUkC4kBmE48WBAew3GCwXeGhMx2ii+GtBWBNUseei6vyn5KT7ClVxyatlReNEQREwlA2OB3DEvEoOz9YShoolGmo+rO0uDDWoqQ+HhUGyz2HT+qSEKljGudDjY9VyyICFSIwGRQCDxGZYRpDhlTX7K/0//7P2x5bKhCIA//tSxCqACgRHQ2SwwUFLDmcsxI1QKDw9JokGKpDOKDcxPacONyDRNqoiNyEzMlCpxnanVJVuQJo4SJHCiCJ4EEgqKTwukVDZlDRd5EWHuUolXqiy3vr2tZ0huvFfW7I3XlvUVvvuiPLWxdVC2tBzPkcaSqSZ0u2d4hLfOqJRoXJupTsZFkcwtlWRSnUqy/aW0509D8yDFy5Kpdu1gqKYVFT5JDYVJLUbY2+t1Xx7uS5hZYZ/6MUSqbKibZ2IZHaogk0xQGojo6yjK3H3UBrGISr/+1LENwAJ6LU7h5huwUGfZWDBinCsscyyFNaHUizfJn/hqWalzhz7CialB3yy+obbllobb012rChi8Y/e7kt8iT93V/f8lTc2XBUaNufOUSJEjcqqrX5pEijlVT0S2crZI1ppFRxIlrBjCgJcbZj0MBNiVzREeBUQyqQV1ukcq+HcOkrder5HiJ8iJZXlTrKQBmkRkZGRkRgGmERmR+Rn//iMiMuRkR///lsvYsBgwjkasFBArLLLJZ/2T/+X/+y2Uvstn+1kssVgYIEHQPGgq//7UsRFAwkwkxYDDFoBEqcXiBCNuHU3iosqTEFNRTMuMTAwqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqq',
    'SUQzBAAAAAAAI1RTU0UAAAAPAAADTGF2ZjYwLjE2LjEwMAAAAAAAAAAAAAAA//tQwAAAAAAAAAAAAAAAAAAAAAAASW5mbwAAAA8AAAAMAAAKmwAnJycnJycnJzo6Ojo6Ojo6Tk5OTk5OTk5iYmJiYmJiYmJ2dnZ2dnZ2domJiYmJiYmJnZ2dnZ2dnZ2dsbGxsbGxsbHExMTExMTExNjY2NjY2NjY2Ozs7Ozs7Ozs//////////8AAAAATGF2YzYwLjMxAAAAAAAAAAAAAAAAJAN2AAAAAAAACpuYV0AOAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAP/7UMQAAAggUyc0kYABvyOt9x6wAgAAsABCkYrBMEw22ogQNrzn/DPC/ROohe7u6IiBAQBAHwfwcBCJz/6PKAhv9YPv8EHaf+UBA5//9QYB8HwfD/wfgEAjeb7Wb8nlzYjFgYlXBMDxF2DVOBeCXmIgmJ/gALF+BLMaY7wBxqHkB6G43sBEGZoO3bUXTzpuf/Rh9tRNzez7ntNX8JxcPZFP9aJp01x1f73y+/55b//+b2z7p7+f/2///+nbD+GSBCdd//SiUZp5RgZbjeNs6kn/+1LEBQALmJ1LPPQAAXwOqTD2DOALkhwbyPWT/NFCD/XSpjJxXjhckI3YQRaTxWxro4z62mGJIMYtLlO/riohabYsc0jhU5jRlmApDLTTU2GMvrFGg0gOjH2EqFmd45/+//2PFqboSRdyIACDddy6kYQRwkFHIrnB6H9qIcBYIRYFIkl4mXYOwNBZQrh6+mxPqe7K4ap7DUERI8ksHiwsGxWdFyoqBAKWayabiR7kaxp1JJ7CqRhSdCpmKWSlpp11dauUmemlBSQAAUgXBsaJgP/7UsQFAAu0nUEEsGfBapVocPMOGGAUZXj7IeKVpZTADAOMTtlMjOlsrWIeUVxx/mFogdq0zpwutiIbGRIcIz5EdBCmEUSAYWXdKCYY8EaHmQipRfCyn4s5VzdSv29IrSk60zwqwhaSa0SnESKElXZPSmkczhLEqi/K5RolGq9x69tfhQ4QsyNQnYNKUctbydW259GWXVQ6ysJMYeJlZ3icP48DA4AjQyFgUCpk22pYsxx4IUMXWdBZOiav/ds1/R/tatVua1hEKBVcllIihuOg//tSxAaADARjR4ewxQl5k6n4x6Uo6UmAHAPh+yJZpdMUFC2PBD4zfHtDZQSK6qltylc92w5SNe1mbadv4G5B8Lgj6Yk4ktEQLNrRnMkDLPOq+zr9P7/+79f//t03z6vP/k+09dvf/hikGxmYqZpasGWUFAorgLlI+eO1EMaoGMaozzVAggC4ekuhxq03jdL4lEOUKqKkCNht86y98PFDw+9YGDSaEgE6EiQzbcVSVY3Eo4pK9xAPPGmXHCYEGvP1zQrduqfahdFGQAAAAAVGYA//+1LEBQALrG9Np7DDwW+M6nT2GDBAWgvgiGAgCxSXofeWDgeFMG5MKa9MYRHZPBgGFmEJPWICFoflRyoaU6GY6zlmgQD40oA0FgAD408PjTUKm0KeHKXGOuOdde6hGhwqvFmM3/rR/b7IYiyAQCnNUUMY4GkOzwuHBcSgYRLSbAuLS6RGApFkjQDZHK18w3SKBJMihRpJ5ZyIQEwKiIkRZApIOrAQFVWdetaNxb6dxDJSp5gDY+LFTK2CiGf9T1Ylpjma1fY27E0SCmptoKkQoP/7UsQGAAtsO1OmCM4BQIspMMMNYJBCEodi+CRGXhKTWVb5TuolGGBmdJYiCoLAVYqRfULJCQm30jRVhxl7VlhcxC779CF+pyXB556oCipgeA2pM9+AyeQORYBkdoXDgEFmNFV1RuFgERQWqLR+VAdHk/BoJAfD2mtQKBlDtNW6EFmFoI2bDFkXCrvgmoA71NCLRGBxQMpHSTAa7lhk2ARI4yE7HPSaxx9zr7f6f/5ChnahnpWWZxMACAMCRaKNVjcJRYqQSMDhjrKAZAIQnzqS//tSxA4ACiR5SYYkxoFIj6kwxI0YZT4meXq96Vm+imy/kIIGGI1UQpQQEAoAQmkYBwuTicTjwUF6ggZQKA1wE9RYvsTTmK////bLYokQQAGH3y2Dc1G5UKKMhgUDY+RExw+3F6zTBpxzZmh1Y/SIuaqqqcZVUtmDAVxYRPjiC9o0S0WoFzmfMr1ECshWfIqHOGP//qFOk5z6kb3HlX5VUk1CLIS3LAGglC6HaoyAYKhtQFywoJDqETiiHiFyJykV3qL7Fli3c8rCMPDNY/5xPP//+1LEGgAKKNVNh6RnyUmVKFSTDLg6u6FNJhJT0LJspu+haksuEADXtlon7/+/mYy/OpSAAcUgQCJCOGgoywEkFOL5IKg0bVa8ijjinQGtkZyGUuQMwOSSVauR4N12fknGbbk6FEhC88CsGYBDRFIsROjjdiZZe1Y54l1q/HcwynyNlX9KS7kcREIwiYlw5J0aCbBcIAgQAgRCUhBl013oBe4kW0OB4FVRpMrStl8ieEmZuVM/1NWveEasUNQpx8glmjvWu5OHRQjLM+9n/okMc//7UsQmAAosrUNnpGVBQQioMMSM4B8XWretbU0bjJQVRmxFYBIthMbhMGrCrJKRNLsAlFChiFJZaR4MTXHiyAZIFWFVLdade2WuWwGklUb3FZkiVEVxGKP/yP2SejU/j2Ooiw8qJDVryKxlYQAAUwmpIidbQ812tpMmuZfmXGMjICC1HI1apDJqTK0qGRlLSaxyAgoMMgsGntwELgmZds/Hkn7f4LBMMgJv/+8WQaCpJ+qzUukGJqFEygJZNqgImFRhU6IstBq8Qhoj8RVPiI6H//tSxDMDSOClGkMEbsEmht9AMInARL2BICgYCuHgsWPBoiHSx6eWd4lSnEtTqdZZ+JZ1R4sBQEIoNFXQas5Y8gBmY6aadpaaaaKqqtIqqqq6abbS0000f/6RVVVV27+wkrTDIVVXWBqqqi//+wkrTDIf/6BiVUQ///ytNNJn//g1VUQf//5Wmmkz//6qTEFNRTMuMTAwqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqr/+1LESIPJkAJ0QIRgCAAANIAAAASqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqv/7UsSAA8AAAaQAAAAgAAA0gAAABKqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqq'];
  var foot = { out: null, stride: 0, last: null, wasOn: true, fellFrom: null, bufs: null, side: 1, prev: -1 };
  function footBufs(cx) {
    if (foot.bufs) return; foot.bufs = [];
    FOOT_STEPS.forEach(function (s64) {
      try {
        var s = atob(s64), u = new Uint8Array(s.length); for (var i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
        var pr = cx.decodeAudioData(u.buffer, function (b) { foot.bufs.push(b); }, function () { }); if (pr && pr.catch) pr.catch(function () { });
      } catch (e) { }
    });
  }
  function footSound(hard) {
    var cx = audioCx; if (!cx || cx.state !== 'running' || !sounds.master) return;
    footBufs(cx); var n = foot.bufs.length; if (!n) return;
    var k = Math.floor(Math.random() * n); if (n > 1 && k === foot.prev) k = (k + 1) % n; foot.prev = k;   // (never the same one twice running)
    var out = foot.out || sounds.master, t0 = cx.currentTime + 0.005;
    var src = cx.createBufferSource(), lp = cx.createBiquadFilter(), g = cx.createGain();
    src.buffer = foot.bufs[k]; src.playbackRate.value = hard ? 0.82 : 0.93 + Math.random() * 0.12;
    lp.type = 'lowpass'; lp.Q.value = 0.6; lp.frequency.value = hard ? 2600 : 3200 + Math.random() * 3000;   // (some steps a little softer)
    g.gain.value = hard ? 0.5 : 0.24 + Math.random() * 0.08;
    src.connect(lp); lp.connect(g);
    if (cx.createStereoPanner) { var p = cx.createStereoPanner(); foot.side = -foot.side; p.pan.value = hard ? 0 : 0.1 * foot.side; g.connect(p); p.connect(out); } else g.connect(out);
    src.start(t0);
  }
  // everyone else's steps (the guests, the assistant): the same sounds, from where the foot lands, softer further off, to the
  // left or right of you; off with the Sound button
  function footAt(pos, hard) {
    var cx = audioCx; if (!cx || cx.state !== 'running' || !sounds.master || !pos) return;
    var hp = headPose(), d = hp.pos.distanceTo(pos); if (d > 25) return;
    footBufs(cx); var n = foot.bufs.length; if (!n) return;
    var k = Math.floor(Math.random() * n), src = cx.createBufferSource(), lp = cx.createBiquadFilter(), g = cx.createGain();
    src.buffer = foot.bufs[k]; src.playbackRate.value = hard ? 0.82 : 0.93 + Math.random() * 0.12;
    lp.type = 'lowpass'; lp.Q.value = 0.6; lp.frequency.value = (hard ? 2600 : 3200 + Math.random() * 3000) * Math.max(0.35, 1 - d / 30);   // (further: duller)
    g.gain.value = (hard ? 0.5 : 0.22 + Math.random() * 0.08) * Math.min(1, 2.2 / Math.max(0.6, d));
    src.connect(lp); lp.connect(g);
    if (cx.createStereoPanner) { var p = cx.createStereoPanner(), rt = new V3(1, 0, 0).applyQuaternion(hp.quat).setY(0).normalize(), rel = pos.clone().sub(hp.pos).setY(0); p.pan.value = rel.lengthSq() > 1e-6 ? Math.max(-1, Math.min(1, rel.normalize().dot(rt))) * 0.8 : 0; g.connect(p); p.connect(sounds.master); } else g.connect(sounds.master);
    src.start(cx.currentTime + 0.005);
  }
  function stepsFrame(dt) {
    if (!world) return;
    Object.keys((room && room.peers) || {}).forEach(function (id) {
      var a = room.peers[id], p = a.p; if (!p || a.sit || a.fly || a.leaving) { if (a) a.fLast = null; return; }
      var f = new V3(p.x, a.gY != null ? a.gY : p.y - 1.65, p.z);
      if (!a.fLast) { a.fLast = f; a.fStr = 0; return; }
      var d = Math.hypot(f.x - a.fLast.x, f.z - a.fLast.z); a.fLast = f;
      if (a.air || d > 2 || d / Math.max(dt, 1e-3) < 0.35) { a.fStr = Math.min(a.fStr || 0, 0.45); return; }
      a.fStr = (a.fStr || 0) + d; if (a.fStr > 0.72) { a.fStr = 0; footAt(f, false); }
    });
    var c = claude; if (!c || !c.base || !c.rigOn || !c.group || !c.group.visible || c.st || (c.rig && c.rig.mm)) { if (c) c.fLast = null; return; }   // (a body with feet; on stairs each landing makes its own)
    if (!c.fLast) { c.fLast = c.base.clone(); c.fStr = 0; return; }
    var d2 = Math.hypot(c.base.x - c.fLast.x, c.base.z - c.fLast.z); c.fLast.copy(c.base);
    if (d2 > 2 || d2 / Math.max(dt, 1e-3) < 0.2) { c.fStr = Math.min(c.fStr, 0.45); return; }   // (slow first and last steps heard too)
    c.fStr += d2; if (c.fStr > 0.72) { c.fStr = 0; footAt(c.base, false); }
  }
  function footFrame(dt) {
    var p = rig.position, last = foot.last; foot.last = p.clone();
    if (!last || !world || sit) return;
    var dx = p.x - last.x, dz = p.z - last.z, d = Math.hypot(dx, dz);
    var on = !flying() && !walk.climb && (!walkConf() || (walk.fall === 0 && walk.vy === 0));
    if (on && !foot.wasOn && foot.fellFrom != null && foot.fellFrom - p.y > 0.8) footSound(true);   // (landing)
    if (!on && foot.wasOn) foot.fellFrom = p.y; if (on) foot.fellFrom = null;
    foot.wasOn = on;
    if (!on || d > 2 || d / Math.max(dt, 1e-3) < 0.35) { foot.stride = Math.min(foot.stride, 0.45); return; }
    foot.stride += d;
    if (foot.stride > 0.72) { foot.stride = 0; footSound(false); }
  }
  // ---- sitting, in every world: walk backwards into a seat (or into it from its front) and you sit down in it; any
  // move stands you up again. The seats: a scene object's own "seats" ([{"at": [across, front], as parts of its width
  // and depth from its middle, "face": the way the sitter faces, degrees, 0: the object's +z}], or false for none), or
  // one in the middle of anything called a chair, armchair, sofa, couch, bench or stool (its id or its model's name),
  // facing its +z; how high a seat is, is found on the model itself. With the clips animations/Stand To Sit,
  // Sitting Idle (needed) and Sit To Stand; the others here see you sit
  var SEAT_NAME = /chair|sofa|couch|bench|stool|seat/i;
  var sit = null, sitLast = null, sitCool = null;
  function seatsOf(o) {
    var e = o.entry || {}, list = Array.isArray(e.seats) ? e.seats : (e.seats !== false && SEAT_NAME.test(o.id + ' ' + (o.modelName || '')) ? [{ at: [0, 0], face: 0 }] : null);
    if (!list || !list.length || o.held.length) return null;
    var key = (o.placeKey || '') + JSON.stringify(list), p0 = o.root.position, q0 = o.root.quaternion;
    if (o.seats && o.seatKey === key && o.seatAt && o.seatAt.distanceToSquared(p0) < 1e-6 && o.seatQ && Math.abs(o.seatQ.dot(q0)) > 0.99999) return o.seats;   // (moved or turned: the seats again)
    o.root.updateMatrixWorld(true);
    var inv = new M4().copy(o.inner.matrixWorld).invert(), box = new THREE.Box3(), bb = new THREE.Box3(), meshes = [];
    o.inner.traverse(function (m) {
      if (!m.isMesh || !m.geometry) return;
      if (!m.geometry.boundingBox) m.geometry.computeBoundingBox();
      bb.copy(m.geometry.boundingBox).applyMatrix4(new M4().multiplyMatrices(inv, m.matrixWorld)); box.union(bb); meshes.push(m);
    });
    o.seatKey = key; o.seatAt = p0.clone(); o.seatQ = q0.clone(); o.seats = [];
    if (box.isEmpty()) return null;
    var sz = box.getSize(new V3()), ct = box.getCenter(new V3()), rc = new THREE.Raycaster(), floorY = new V3().setFromMatrixPosition(o.inner.matrixWorld).y;
    o.seats = list.map(function (s) {
      if (!s) return null;
      var at = Array.isArray(s.at) ? s.at : [0, 0], a = (+s.face || 0) * C.DEG;
      var top = new V3(ct.x + (+at[0] || 0) * sz.x, box.max.y + 0.05, ct.z + (+at[1] || 0) * sz.z).applyMatrix4(o.inner.matrixWorld);
      rc.set(top, new V3(0, -1, 0)); rc.far = 20;
      var hits = rc.intersectObjects(meshes, false), h = hits[0]; if (!h) return null;
      var f = new V3(Math.sin(a), 0, Math.cos(a)).transformDirection(o.root.matrixWorld).setY(0);
      if (f.lengthSq() < 1e-8) return null; f.normalize();
      // (how far the seat's front edge is from that point: the hips go forward until the knees are past it)
      var front = 0; [0, 1].forEach(function (ix) { [0, 1].forEach(function (iz) { [0, 1].forEach(function (iy) { var cn = new V3(ix ? box.max.x : box.min.x, iy ? box.max.y : box.min.y, iz ? box.max.z : box.min.z).applyMatrix4(o.inner.matrixWorld); front = Math.max(front, cn.sub(h.point).setY(0).dot(f)); }); }); });
      return { p: h.point.clone(), f: f, yaw: Math.atan2(-f.x, -f.z), floor: floorY, front: front };
    }).filter(Boolean);
    return o.seats.length ? o.seats : null;
  }
  // how a body is posed in a seat: the clips' weights and times, how far its hips are taken to the seat (across and
  // down), and how far it is turned to face out (ph: down, idle, up; t: seconds into it)
  function sitPoseFor(s, ph, t, r, sync) {   // (sync: the hips go to the seat only while the clip itself moves them (a cast member, its feet staying put))
    var A = (r && r.acts) || {}, cal = r && r.cal, dD = A.sitDown ? A.sitDown.dur : 0.9, dU = A.standUp ? A.standUp.dur : 0.9;
    var w = {}, time = {}, u, wH, wV, yawW;
    if (ph === 'down') {
      u = Math.min(1, t / dD);
      if (A.sitDown) { var x = smooth01(0.86, 1, u); w.sitDown = 1 - x; w.sitIdle = x; time.sitDown = t; time.sitIdle = 0; }
      else { w.sitIdle = smooth01(0, 1, u); time.sitIdle = t; }
      wH = sync ? smooth01(0.28, 0.7, u) : smooth01(0.05, 0.6, u); wV = smooth01(0.45, 0.9, u); yawW = smooth01(0, sync ? 0.22 : 0.35, u);
    } else if (ph === 'up') {
      u = Math.min(1, t / dU);
      if (A.standUp) { var a = smooth01(0, 0.08, u); w.standUp = a * (1 - smooth01(0.9, 1, u)); w.sitIdle = 1 - a; time.standUp = t; time.sitIdle = 0; }
      else { w.sitIdle = 1 - smooth01(0, 1, u); time.sitIdle = 0; }
      wH = 1 - (sync ? smooth01(0.3, 0.75, u) : smooth01(0.3, 0.85, u)); wV = 1 - (sync ? smooth01(0.3, 0.72, u) : smooth01(0.05, 0.4, u)); yawW = 1 - smooth01(0.8, 1, u);
    } else { w.sitIdle = 1; time.sitIdle = t; wH = wV = yawW = 1; }
    var leg = cal ? cal.thigh + cal.shin : 0.9, thigh = cal && cal.thigh ? cal.thigh : 0.45;
    var fwd = Math.max(0, Math.min(0.6, (s.front || 0) - 0.82 * thigh));   // (deep seats: forward, so the shins hang in front of it, not through it)
    return { yaw: s.yaw, f: s.f, w: w, time: time, wH: wH, wV: wV, yawW: yawW, hip: s.p.clone().add(new V3(0, 0.1 * leg / 0.9, 0)).addScaledVector(s.f, fwd) };
  }
  function sitEye(s, hl) {                       // where your eyes are, seated
    var hs = Math.max(0.75, Math.min(1.25, hl.y / 1.65));
    return s.p.clone().add(new V3(0, 0.74 * hs, 0)).addScaledVector(s.f, 0.12 * hs);
  }
  function sitStand(s) { return new V3(s.p.x, s.floor, s.p.z).addScaledVector(s.f, Math.max(0.62, (s.front || 0) + 0.2)); }   // (where you stand up to, and turn to sit from: just clear of the seat's front edge, its shins not through it)
  // each frame, after you moved (prev: where you were before): sit down when you move into a seat from its front; seated,
  // your eyes in the seat (the rig carried so they are there, your headset free to look round), any move stands you up
  function sitFrame(dt, prev) {
    var r = avatar.rig, A = r && r.mixer ? r.acts : null;
    var can = !!(world && walkConf() && !trip && !editMode && !flying() && !walk.climb && A && A.sitIdle);
    var hp = headPose().pos;
    if (!sit) {
      var v = new V3(rig.position.x - prev.x, 0, rig.position.z - prev.z).divideScalar(Math.max(dt, 1e-3));
      if (sitCool) { var cs = sitCool.s; if (Math.hypot(hp.x - cs.p.x, hp.z - cs.p.z) > 1.3) sitCool = null; }
      if (!can || walk.fall || walk.vy || v.length() < 0.3) return;
      var best = null;
      objList.forEach(function (o) {
        var ss = seatsOf(o); if (!ss) return;
        ss.forEach(function (s, i) {
          if (sitCool && sitCool.o === o && sitCool.i === i) return;
          var d = new V3(hp.x - s.p.x, 0, hp.z - s.p.z), along = d.dot(s.f), side = Math.abs(d.x * s.f.z - d.z * s.f.x);
          if (along > -0.2 && along < 0.9 && side < 0.5 && v.dot(s.f) < -0.3 && Math.abs(s.floor - rig.position.y) < 0.35 && (!best || d.length() < best.d)) best = { o: o, i: i, s: s, d: d.length() };
        });
      });
      if (!best) return;
      rig.position.copy(prev);
      var hw = headPose().pos;
      sit = { o: best.o, i: best.i, s: best.s, ph: 'down', t: 0, hl: hw.clone().sub(rig.position), head0: hw, rot: rig.rotation.y };
      sitLast = null; walk.vy = 0; walk.fall = 0; walk.lastP = null;
      return;
    }
    var s = sit.s, moved = Math.hypot(rig.position.x - prev.x, rig.position.z - prev.z) > 1e-4;
    if (sit.rot !== rig.rotation.y) { sit.rot = rig.rotation.y; sit.hl = headPose().pos.sub(rig.position); moved = false; }   // (a turn on the spot, in the headset: not a move)
    else rig.position.copy(prev);
    if (!can || !objects[sit.o.id] || objects[sit.o.id] !== sit.o) { sitEnd(); return; }
    sit.t += dt;
    var dD = A.sitDown ? A.sitDown.dur : 0.9, dU = A.standUp ? A.standUp.dur : 0.9;
    if (sit.ph === 'down' && sit.t >= dD) { sit.ph = 'idle'; sit.t = 0; }
    if (!moved) sit.armed = true;                 // (still holding the key you backed in with: not a move to stand up)
    if (moved && sit.armed && (sit.ph === 'idle' || (sit.ph === 'down' && sit.t > dD * 0.6))) { sit.ph = 'up'; sit.t = 0; }
    if (sit.ph === 'up' && sit.t >= dU) { sitEnd(); return; }
    var se = sitEye(s, sit.hl), st = sitStand(s).add(new V3(0, sit.hl.y, 0)), E;
    if (sit.ph === 'down') {
      var u = sit.t / dD, kh = smooth01(0, 0.55, u), kv = smooth01(0.25, 0.95, u);
      E = new V3(sit.head0.x + (se.x - sit.head0.x) * kh, sit.head0.y + (se.y - sit.head0.y) * kv, sit.head0.z + (se.z - sit.head0.z) * kh);
    } else if (sit.ph === 'up') {
      var uu = sit.t / dU, kh2 = smooth01(0.25, 0.9, uu), kv2 = smooth01(0.05, 0.6, uu);
      E = new V3(se.x + (st.x - se.x) * kh2, se.y + (st.y - se.y) * kv2, se.z + (st.z - se.z) * kh2);
    } else E = se;
    rig.position.set(E.x - sit.hl.x, E.y - sit.hl.y, E.z - sit.hl.z);
    if (!xrOn() && sit.ph === 'down') {          // (looking out of the seat, as you sit)
      var ty = s.yaw - rig.rotation.y, dy = Math.atan2(Math.sin(ty - look.yaw), Math.cos(ty - look.yaw));
      look.yaw += dy * Math.min(1, dt * 5);
    }
    walk.vy = 0; walk.fall = 0; walk.lastP = null;
  }
  function sitEnd() {                            // up and out of the seat, on your feet in front of it
    if (!sit) return;
    var p = sitStand(sit.s);
    rig.position.set(p.x - sit.hl.x, sit.s.floor, p.z - sit.hl.z);
    sitCool = { o: sit.o, i: sit.i, s: sit.s }; sit = null; sitLast = null; walk.vy = 0; walk.fall = 0; walk.lastP = null;
    if (avatar.rig) avatar.rig.sitPose = null;
  }
  function worldScriptStop() {
    foot.out = null;
    if (wscript.hooks && wscript.hooks.leave) { try { wscript.hooks.leave(wscript.api); } catch (e) { note('world.js (leave): ' + (e.message || e)); } }
    wscript.added.forEach(function (o) { scene.remove(o); }); wscript.added = [];
    wscript.hooks = null; wscript.api = null; wscript.id = null; wscript.slug = null;
  }
  function worldScriptFrame(dt) {
    var now = performance.now();
    if (now - wscript.t > (trip ? 150 : 1000)) {     // (which script, every second, or at once while a world loads: a changed file takes over live)
      wscript.t = now;
      var a = world && !(world.first) ? ctx.assets.find('worlds/' + world.slug + '/world.js') : null;
      if (!a) { if (wscript.slug) worldScriptStop(); }
      else if (a.id !== wscript.id && a.id !== wscript.failed && !wscript.loading) {
        wscript.loading = true; var slug = world.slug;
        ctx.assets.text(a).then(function (code) {
          wscript.loading = false; if (!world || world.slug !== slug) return;
          worldScriptStop();
          try {
            var hooks = new Function('THREE', '"use strict";\n' + code)(THREE) || {};
            wscript.id = a.id; wscript.slug = slug; wscript.hooks = hooks; wscript.api = worldApi();
            if (hooks.enter) hooks.enter(wscript.api);
            note(world.name + ': its own logic is running');
          } catch (e) { wscript.failed = a.id; wscript.hooks = null; note('world.js: ' + (e.message || e)); }
        }, function () { wscript.loading = false; });
      }
    }
    if (wscript.slug && (!world || world.slug !== wscript.slug)) worldScriptStop();   // (you left that world)
    if (wscript.hooks && wscript.hooks.frame) {
      try { wscript.hooks.frame(dt, wscript.api); } catch (e) { note('world.js (frame): ' + (e.message || e)); wscript.failed = wscript.id; wscript.hooks = null; }
    }
  }
  // ---------------------------------------------------------------- walking on things, and falling (scene.json "walk":
  // {gravity: m/s², collide: [object ids whose surfaces you stand on and can't walk through], respawn: [x, y, z] (where
  // you come back if you fall out of everything), floor: false (no grid floor)}). Your feet find the surface under you
  // (steps up to 45 cm), walls stop you (you slide along them), and where there is nothing under you, you fall
  var walk = { vy: 0, fall: 0, meshes: [], meshT: 0, rc: new THREE.Raycaster() };
  // editor mode (the world's editor only, not guests: G or the Editor button): you fly (Q/E, the 3D mouse), through
  // walls, without gravity, to look at the world from anywhere; player mode: you walk like everyone. In player mode the
  // 3D mouse still flies you up when you lift its cap (walk.smFly), until you bring yourself back down to the ground
  var editMode = false; try { editMode = !GUEST && localStorage.getItem('holodeck.edit') === '1'; } catch (e) { }
  // the host's mode: Play (walk like everyone), Edit (fly through walls, build), Camera (no body: a cameraman flying freely,
  // with the gamepad or the 3D mouse; what you see is what the recorder records)
  var hostMode = GUEST ? 'play' : (function () { var m = null; try { m = localStorage.getItem('holodeck.mode'); } catch (e) { } return m === 'camera' || m === 'edit' || m === 'play' ? m : editMode ? 'edit' : 'play'; })();
  var camMode = hostMode === 'camera'; if (camMode) editMode = true;
  var camPrevView = null;
  function flying() { return !GUEST && (editMode || !!walk.smFly); }
  function myFly() { return flying() && !xrOn() && camera.position.y > 1.8; }   // (off the ground: the body hangs, arms out)
  function landFromFlight() {                    // back to walking: you drop from where you are onto what is under you
    if (!xrOn()) { rig.position.y += camera.position.y - 1.65; camera.position.y = 1.65; }
    walk.vy = 0; walk.fall = rig.position.y > 0.01 ? 0.001 : 0; walk.lastP = null; walk.smFly = false;
  }
  function setHostMode(m) {
    if (GUEST || (m !== 'play' && m !== 'edit' && m !== 'camera')) return;
    var was = hostMode; hostMode = m; try { localStorage.setItem('holodeck.mode', m); } catch (e) { }
    camMode = m === 'camera';
    if (m === 'play') { if (editMode) { editMode = false; try { localStorage.setItem('holodeck.edit', '0'); } catch (e) { } landFromFlight(); } }
    else if (!editMode) { editMode = true; try { localStorage.setItem('holodeck.edit', '1'); } catch (e) { } }
    if (camMode && was !== 'camera') { camPrevView = viewMode; if (viewMode === 'director' && typeof toggleView === 'function') toggleView(); }
    if (!camMode && was === 'camera' && camPrevView === 'director' && viewMode !== 'director' && typeof toggleView === 'function') toggleView();
    if (typeof editBtn !== 'undefined' && editBtn) editBtn.textContent = m === 'camera' ? 'Camera' : m === 'edit' ? 'Edit' : 'Play';
    note(m === 'camera' ? 'Camera mode: no body, you are the camera. Fly with the gamepad or the 3D mouse (Q/E: down/up); this is what the recorder films' : m === 'edit' ? 'Edit mode: you fly (Q/E: down/up), through walls' : 'Play mode: you walk, climb and fall');
  }
  function setEditMode(on) {
    if (GUEST) return; on = !!on; if (on === editMode && !camMode) return; if (camMode) { setHostMode(on ? 'edit' : 'play'); return; }
    editMode = on; try { localStorage.setItem('holodeck.edit', on ? '1' : '0'); } catch (e) { }
    if (!on) landFromFlight();
    hostMode = on ? 'edit' : 'play'; try { localStorage.setItem('holodeck.mode', hostMode); } catch (e) { }
    if (typeof editBtn !== 'undefined' && editBtn) editBtn.textContent = on ? 'Edit' : 'Play';
    note(on ? 'Edit mode: you fly (Q/E: down/up), through walls' : 'Play mode: you walk, climb and fall');
  }
  function walkJump() {                           // a jump: where you walk, or on the plain floor (not mid-air)
    if (trip || xrOn() && false) return false;
    var c = walkConf();
    if (c && !(walk.fall === 0 && walk.vy === 0)) return true;
    if (!c && (walk.vy || rig.position.y > 0.001)) return true;
    if (!c && !world) return false;
    walk.vy = 4.2; walk.fall = 0.001; return true;
  }
  // (a world without "walk": you walk on everything in it, and on the floor; "walk": false: you float, as before)
  var WALK_ALL = { gravity: 9.81, collide: 'all', auto: true };
  function walkConf() {
    if (!world || !sceneDef) return null;
    var w = sceneDef.walk; if (w === false) return null;
    return w && typeof w === 'object' ? w : WALK_ALL;
  }
  function solidMesh(x) {                        // a surface people stand on and can't walk through (not water, glass, light, sky, leaves)
    if (!x.isMesh || !x.visible || x.isInstancedMesh || x.isSprite || x.isPoints) return false;
    if (x.userData && (x.userData.solid === false || x.userData.portal)) return false;
    var m = Array.isArray(x.material) ? x.material[0] : x.material; if (!m) return false;
    if (m.side === THREE.BackSide || m.depthWrite === false || m.colorWrite === false) return false;
    if (m.transparent && m.opacity < 0.9) return false;
    if (m.alphaTest > 0.05 || (m.transmission || 0) > 0.3) return false;      // (leaves on cards, glass)
    var g = x.geometry; if (!g) return false; if (!g.boundingSphere) g.computeBoundingSphere();
    return true;
  }
  function walkMeshList(c, now) {
    if (now - walk.meshT < 1000) return walk.meshes;
    walk.meshT = now; var list = [];
    if (c.collide === 'all' || c.auto) {                // everything in the world but what is held, small things and the not-solid
      objList.forEach(function (o) {
        if (!o.root || (o.held && o.held.length) || (o.entry && o.entry.solid === false)) return;
        var bb = new THREE.Box3().setFromObject(o.root), sz = bb.getSize(new V3());
        if (Math.max(sz.x, sz.y, sz.z) < 0.3 || bb.isEmpty()) return;
        o.root.traverse(function (x) { if (solidMesh(x)) list.push(x); });
      });
    } else {
      var ids = Array.isArray(c.collide) ? c.collide : [];
      ids.forEach(function (id) { var o = objects[id]; if (o) o.root.traverse(function (x) { if (x.isMesh && x.visible) list.push(x); }); });
    }
    walk.boxes = new Map(); list.forEach(function (x) { var b = new THREE.Box3().setFromObject(x); b.expandByScalar(0.02); walk.boxes.set(x, b); });
    return (walk.meshes = list);
  }
  function walkHit(o, d, far, ms) {
    var rc = walk.rc; rc.set(o, d); rc.near = 0; rc.far = far; rc.layers.enableAll();
    if (walk.boxes && ms === walk.meshes && ms.length > 8) {   // (only the meshes whose box the ray goes through)
      var bx = walk.boxes, hitP = new V3();
      ms = ms.filter(function (m) { var b = bx.get(m); if (!b) return true; if (b.containsPoint(o)) return true; var p = rc.ray.intersectBox(b, hitP); return p && p.distanceTo(o) <= far; });
      if (!ms.length) return null;
    }
    var bothWas = rayBoth.on, sides = ms.map(function (m) { var s0 = m.material && m.material.side; if (m.material && !Array.isArray(m.material)) m.material.side = THREE.DoubleSide; return s0; });
    rayBoth.on = true;
    try { var h = rc.intersectObjects(ms, false); } finally { rayBoth.on = bothWas; ms.forEach(function (m, i) { if (m.material && !Array.isArray(m.material)) m.material.side = sides[i]; }); }
    return h.length ? h[0] : null;
  }
  // climbing: walking into something between your knees and your chest (up to CLIMB_MAX high) with room on top for
  // you: after a moment of pushing you climb up onto it (the body plays the climb clip, animations/Climbing...)
  var CLIMB_MAX = 1.3;
  function tryClimb(dir, blocked, prev, head0, ms, dt, now) {
    var c = walkConf(); if (c && c.climb === false) return false;   // ("walk": {"climb": false}: no climbing in that world)
    var wn = blocked.face.normal.clone().transformDirection(blocked.object.matrixWorld);
    if (Math.abs(wn.y) > 0.35) { walk.push = 0; return false; }   // (a face to climb: upright, not a slope of rock)
    var reach = blocked.distance + 0.32, ax = head0.x + dir.x * reach, az = head0.z + dir.z * reach;
    var th = walkHit(new V3(ax, prev.y + CLIMB_MAX + 0.4, az), new V3(0, -1, 0), CLIMB_MAX + 0.4, ms);
    var ok = th && th.face && Math.abs(th.face.normal.clone().transformDirection(th.object.matrixWorld).y) > 0.85;   // (a flat top)
    var h = ok ? th.point.y - prev.y : 0;
    if (!ok || h < 0.4 || h > CLIMB_MAX || walkHit(new V3(ax, th.point.y + 0.05, az), new V3(0, 1, 0), 1.75, ms)   // (room to stand up there)
      || walkHit(new V3(head0.x, th.point.y + 0.35, head0.z), dir, reach + 0.45, ms)) { walk.push = 0; return false; }   // (nothing right behind the edge: not a wall going on up)
    walk.push = (walk.push || 0) + dt; if (walk.push < 0.3) return false;
    walk.push = 0;
    walk.climb = { t0: now, dur: 0.75 + h * 0.6, h: h, y0: prev.y, y1: th.point.y, x0: prev.x, z0: prev.z, dx: dir.x * (reach + 0.1), dz: dir.z * (reach + 0.1) };
    rig.position.set(prev.x, prev.y, prev.z);
    return true;
  }
  function myClimb() { var cl = walk.climb; return cl ? { k: Math.min(1, (performance.now() - cl.t0) / 1000 / cl.dur), h: cl.h, dur: cl.dur } : null; }
  function updateWalk(dt, prev, head0) {
    var c = walkConf(), now = performance.now();
    floor.visible = !(c && c.floor === false); originMark.visible = floor.visible;
    if (!c && !trip && (walk.vy || rig.position.y > 0)) {   // a jump on the plain floor
      walk.vy -= 9.81 * dt; rig.position.y += walk.vy * dt;
      if (rig.position.y <= 0) { rig.position.y = 0; walk.vy = 0; walk.fall = 0; }
    }
    if (!c || trip) return;
    if (sit) { walk.vy = 0; walk.fall = 0; walk.lastP = null; return; }   // (seated: no walls, no falling)
    if (flying()) {                                  // flying (the editor): no gravity, no walls, no eye height
      if (walk.smFly && !editMode && camera.position.y <= 1.8 && !(walk.smLift > 0)) landFromFlight();
      else { walk.vy = 0; walk.fall = 0; walk.climb = null; walk.lastP = null; return; }
    }
    if (!xrOn()) camera.position.y += (1.65 - camera.position.y) * Math.min(1, dt * 8);   // (where you walk, your eyes stay at a person's height: no flying up)
    var ms = walkMeshList(c, now), flOn = floor.visible;
    if (!ms.length && !flOn) return;
    if (walk.climb) {                                // climbing up onto something: up first, then over the edge
      var cl = walk.climb, k = Math.min(1, (now - cl.t0) / 1000 / cl.dur), sm = function (x) { x = Math.max(0, Math.min(1, x)); return x * x * (3 - 2 * x); };
      rig.position.y = cl.y0 + (cl.y1 - cl.y0) * sm(k / 0.62);
      var fk = sm((k - 0.4) / 0.6); rig.position.x = cl.x0 + cl.dx * fk; rig.position.z = cl.z0 + cl.dz * fk;
      walk.vy = 0; walk.fall = 0; if (k >= 1) walk.climb = null;
      return;
    }
    var G = c.gravity != null ? +c.gravity : 9.81, R = 0.28, hp = headPose();
    // walls: the way you moved this frame (by walking, not by leaning in the headset), stopped or slid along them
    var dx = rig.position.x - prev.x, dz = rig.position.z - prev.z, len = Math.hypot(dx, dz);
    if (len > 1e-5) {
      for (var pass = 0; pass < 2 && len > 1e-5; pass++) {
        var dir = new V3(dx / len, 0, dz / len), blocked = null;
        [0.5, 1.2].forEach(function (hgt) { if (blocked) return; var h = walkHit(new V3(head0.x, prev.y + hgt, head0.z), dir, len + R, ms); if (h && h.face) blocked = h; });
        if (!blocked) { if (pass === 0) walk.push = 0; break; }
        if (pass === 0 && walk.vy <= 0.1 && walk.fall === 0 && tryClimb(dir, blocked, prev, head0, ms, dt, now)) return;
        var n = blocked.face.normal.clone().transformDirection(blocked.object.matrixWorld); n.y = 0;
        if (n.lengthSq() < 1e-6) { dx = dz = 0; break; }
        n.normalize(); if (n.x * dx + n.z * dz > 0) n.negate();   // (the wall's side facing you, whichever way its triangles were made)
        var dot = dx * n.x + dz * n.z; if (dot < 0) { dx -= n.x * dot; dz -= n.z * dot; }
        var back = Math.max(0, (len + R) - blocked.distance); dx += n.x * back * 0.5; dz += n.z * back * 0.5;   // (keep a hand's width from the wall)
        len = Math.hypot(dx, dz);
      }
      rig.position.x = prev.x + dx; rig.position.z = prev.z + dz;
      hp = headPose();
    }
    // the ground: the highest walkable surface under your feet (a few probes, so gaps between planks don't swallow you)
    var fx = hp.pos.x, fz = hp.pos.z, top = rig.position.y + 0.45, g = null, y = rig.position.y;
    var lp = walk.lastP;                             // (standing still on the ground: nothing to look for)
    if (lp && walk.vy === 0 && walk.fall === 0 && Math.abs(lp[0] - fx) < 0.005 && Math.abs(lp[1] - fz) < 0.005 && Math.abs(lp[2] - y) < 0.002 && now - lp[3] < 500) return;
    walk.lastP = [fx, fz, y, now];
    function probe(o) {
      var h = walkHit(new V3(fx + o[0], top, fz + o[1]), new V3(0, -1, 0), 400, ms);
      if (h && h.face && Math.abs(h.face.normal.clone().transformDirection(h.object.matrixWorld).y) > 0.45 && (g === null || h.point.y > g)) g = h.point.y;
    }
    [[0, 0], [0.2, 0], [-0.2, 0], [0, 0.2], [0, -0.2]].forEach(probe);
    if (flOn && top >= 0 && (g === null || g < 0)) g = 0;   // (the grid floor, where it is shown)
    if ((g === null || g < y - 0.3) && walk.vy <= 0.1 && ms.length) {   // (no board right under you: a gap between planks is not a hole, so look a little wider before falling)
      for (var i = 0; i < 8; i++) { var an = i * Math.PI / 4; probe([Math.cos(an) * 0.4, Math.sin(an) * 0.4]); }
    }
    if (g !== null && g >= y - 0.3 && walk.vy <= 0.1) { rig.position.y = y + (g - y) * Math.min(1, dt * 18); walk.vy = 0; walk.fall = 0; }
    else {                                           // nothing close under you: you fall
      walk.vy = Math.max(-55, walk.vy - G * dt); var ny = y + walk.vy * dt; walk.fall += dt;
      if (g !== null && ny <= g) { ny = g; walk.vy = 0; walk.fall = 0; }
      rig.position.y = ny;
      if ((g === null && walk.fall > 4) || walk.fall > 15) {   // fell out of everything: back where the world says
        var Rs = Array.isArray(c.respawn) ? c.respawn : (sceneDef.spawn && sceneDef.spawn.pos) || [0, 0, 0];
        rig.position.set(+Rs[0] || 0, +Rs[1] || 0, +Rs[2] || 0); walk.vy = 0; walk.fall = 0; note('You fell out of the world: back at the start');
      }
    }
  }
  // ---------------------------------------------------------------- portals: walking into one ("portal": {to: the
  // world's slug, arrive: [x, z] where you come out there, yaw: the way you face (degrees)}) turns everything white as
  // you get close; while the other world loads, a turning sign says where you are going; once all of it is built you
  // stand there with its portal behind you, and the white clears. The same portal can't take you again until you
  // have stepped away from it.
  var trip = null, portalArm = {}, portalSide = {}, whiteOut = null, myFade = 1, arrivedT = 0;   // (myFade: how much of your body the others see)
  function travelUi() {
    if (whiteOut) return whiteOut;
    var sph = new THREE.Mesh(new THREE.SphereGeometry(0.25, 24, 16), new THREE.MeshBasicMaterial({ color: 0xffffff, side: THREE.BackSide, transparent: true, opacity: 0, depthTest: false, depthWrite: false, toneMapped: false }));
    sph.renderOrder = 2000; sph.frustumCulled = false; sph.layers.set(PROP_LAYER);   // (your eyes only: not a white ball in the director's picture)
    sph.visible = false; sph.raycast = function () { };
    var cv2 = document.createElement('canvas'); cv2.width = 512; cv2.height = 512; var tex = new THREE.CanvasTexture(cv2); tex.colorSpace = THREE.SRGBColorSpace;
    var sign = new THREE.Mesh(new THREE.PlaneGeometry(0.16, 0.16), new THREE.MeshBasicMaterial({ map: tex, transparent: true, opacity: 0, depthTest: false, depthWrite: false, toneMapped: false }));
    sign.position.set(0, 0, -0.2); sign.renderOrder = 2001; sign.frustumCulled = false; sign.layers.set(PROP_LAYER); sign.visible = false; sign.raycast = function () { };
    camera.add(sph); camera.add(sign);
    whiteOut = { sph: sph, sign: sign, cv: cv2, tex: tex, drawn: 0, dark: true }; sph.material.color.set(0x000000);
    // the same veil on the page (out of the headset): it covers the director's picture too, and its ring turns even
    // while the browser is busy building the world (a CSS animation)
    try {
      if (!document.getElementById('holo-spin-css')) { var cssS = document.createElement('style'); cssS.id = 'holo-spin-css'; cssS.textContent = '@keyframes holoSpin{to{transform:rotate(360deg)}}'; document.head.appendChild(cssS); }
      var hv = document.createElement('div'); hv.style.cssText = 'position:absolute;inset:0;z-index:30;display:none;opacity:0;align-items:center;justify-content:center;background:#000;pointer-events:auto;cursor:progress';
      var box = document.createElement('div'); box.style.cssText = 'display:flex;flex-direction:column;align-items:center;gap:14px;transition:opacity .25s';
      var ring = document.createElement('div'); ring.style.cssText = 'width:64px;height:64px;border-radius:50%;border:6px solid rgba(224,144,10,.2);border-top-color:#e0900a;animation:holoSpin .9s linear infinite';
      var ht = document.createElement('div'); ht.style.cssText = 'font:600 20px system-ui,sans-serif;letter-spacing:.02em';
      var barO = document.createElement('div'); barO.style.cssText = 'width:300px;height:8px;border-radius:4px;background:rgba(224,144,10,.18);overflow:hidden';
      var barI = document.createElement('div'); barI.style.cssText = 'height:100%;width:3%;background:#e0900a;transition:width .2s'; barO.appendChild(barI);
      var hp = document.createElement('div'); hp.style.cssText = 'font:500 15px system-ui,sans-serif';
      var hs = document.createElement('div'); hs.style.cssText = 'font:400 13px system-ui,sans-serif;opacity:.75;min-height:17px';
      [ring, ht, barO, hp, hs].forEach(function (x) { box.appendChild(x); }); hv.appendChild(box); el.appendChild(hv);
      Object.assign(whiteOut, { html: hv, hBox: box, hTitle: ht, hBar: barI, hPct: hp, hSub: hs, hShown: false });
    } catch (e) { }
    return whiteOut;
  }
  function drawSign(now, title, frac, sub) {
    var W = whiteOut, g2 = W.cv.getContext('2d'), S = 512, t = now / 1000;
    if (W.html) {
      var inkH = W.dark ? '#f1e8d8' : '#1b5a66', pc = Math.round(100 * Math.max(0, Math.min(1, frac)));
      W.hTitle.textContent = title; W.hTitle.style.color = inkH; W.hPct.textContent = pc + '%'; W.hPct.style.color = inkH;
      W.hBar.style.width = Math.max(3, pc) + '%'; W.hSub.textContent = sub || ''; W.hSub.style.color = inkH;
    }
    g2.clearRect(0, 0, S, S);
    for (var k = 0; k < 3; k++) {                      // three turning rings, teal on white
      g2.beginPath(); g2.lineWidth = 10 - k * 2.5; g2.strokeStyle = 'rgba(' + (W.dark ? [240, 160, 30] : [224, 144, 10]).join(',') + ',' + (0.85 - k * 0.22) + ')';
      var a0 = t * (1.8 + k * 0.9) * (k % 2 ? -1 : 1);
      g2.arc(S / 2, S / 2 - 40, 120 - k * 30, a0, a0 + Math.PI * (1.1 + 0.25 * k)); g2.stroke();
    }
    var ink = W.dark ? '#f1e8d8' : '#1b5a66';
    g2.fillStyle = ink; g2.font = '600 34px system-ui,sans-serif'; g2.textAlign = 'center';
    g2.fillText(title, S / 2, S / 2 + 140);
    g2.fillStyle = 'rgba(224,144,10,.2)'; g2.fillRect(96, S / 2 + 175, 320, 10);
    g2.fillStyle = '#e0900a'; g2.fillRect(96, S / 2 + 175, 320 * Math.max(0.03, Math.min(1, frac)), 10);
    g2.fillStyle = ink; g2.font = '500 24px system-ui,sans-serif'; g2.fillText(Math.round(100 * Math.max(0, Math.min(1, frac))) + '%', S / 2, S / 2 + 228);
    W.tex.needsUpdate = true;
  }
  // the page's veil follows the one in your eyes: as white (or dark), its words as clear as the sign's
  function syncVeil() {
    var W = whiteOut; if (!W || !W.html) return;
    var a = W.sph.visible ? W.sph.material.opacity : 0, show = a > 0.002 && !xrOn();
    if (show !== W.hShown) { W.hShown = show; W.html.style.display = show ? 'flex' : 'none'; }
    if (!show) return;
    W.html.style.pointerEvents = trip ? 'auto' : 'none'; W.html.style.opacity = a.toFixed(3); W.html.style.background = '#000';
    W.hBox.style.opacity = W.sign.visible ? String(Math.max(0, Math.min(1, W.sign.material.opacity))) : '0';
  }
  function setWhite(a) {
    var W = travelUi(); a = Math.max(0, Math.min(1, a));
    W.sph.visible = a > 0.002; W.sph.material.opacity = a;
  }
  function veil(dark) {                                // the veil's colour: white through a portal, dark when arriving from the lobby or the page
    var W = travelUi(); W.dark = true; W.sph.material.color.set(0x000000);   // (always black now: through a portal too)
  }
  // the world drawn once behind the veil, all of it, whichever way you look: its shaders compiled, its pictures and meshes
  // sent to the graphics card, so nothing has to be made the first time it comes into view (that froze the picture)
  var warm = null;
  function warmUp() {
    warm = []; var seen = new Set();
    scene.traverse(function (o) {
      if ((o.isMesh || o.isPoints || o.isLine || o.isSprite) && o.frustumCulled) { o.frustumCulled = false; warm.push(o); }
      var ms = o.material ? (Array.isArray(o.material) ? o.material : [o.material]) : [];
      ms.forEach(function (m) { for (var k in m) { var t = m[k]; if (t && t.isTexture && !t.isVideoTexture && !t.isRenderTargetTexture && !seen.has(t)) { seen.add(t); try { if (renderer.initTexture) renderer.initTexture(t); } catch (e) { } } } });
    });
  }
  function coolDown() { if (warm) warm.forEach(function (o) { o.frustumCulled = true; }); warm = null; }
  function portalsHere() {
    var list = [];
    objList.forEach(function (o) { o.root.traverse(function (x) { if (x.userData && x.userData.portal && x.userData.portal.to) list.push(x); }); });
    return list;
  }
  function tripPlace() {                         // stand where the portal lets you out, its portal behind you
    var A = Array.isArray(trip.arrive) ? trip.arrive : null;
    if (A && A.length >= 3) { setRig(+A[0] || 0, +A[2] || 0, (+trip.yaw || 0) * C.DEG); rig.position.y = +A[1] || 0; }   // [x, y, z]
    else if (A) setRig(+A[0] || 0, +A[1] || 0, (+trip.yaw || 0) * C.DEG);                                   // [x, z]
    walk.vy = 0; walk.fall = 0;
  }
  var frameMs = 16;
  // every shader the world can need, made now: hidden things too (your body is hidden during a trip, and comes back
  // fading in, then solid: both looks, with this world's lights). Building them when they first showed froze the picture
  function compileAllAsync(cb) {
    var shown = [], n = 0, fin = function () { if (++n === 2) cb(); };
    scene.traverse(function (o) { if (!o.visible) { o.visible = true; shown.push(o); } });
    var run = function () { try { if (renderer.compileAsync) renderer.compileAsync(scene, camera).then(fin, fin); else { renderer.compile(scene, camera); fin(); } } catch (e) { fin(); } };
    var ar = avatar && avatar.rig;
    try { if (ar) fadeGroup(ar.outer, 0.5, avatar.rigFade); } catch (e) { }
    run();
    try { if (ar) fadeGroup(ar.outer, 1, avatar.rigFade); } catch (e) { }
    run();
    try { if (ar) fadeGroup(ar.outer, (camMode || REC) ? 0 : myFade, avatar.rigFade); } catch (e) { }
    shown.forEach(function (o) { o.visible = false; });
  }
  // later changes (a world script adding things or a light, a light turning its shadow on): every shader made again in the
  // background, all at once, instead of one by one as each thing first comes into view, which froze the picture for
  // seconds each time you turned (each new light changes the shaders of everything it lights)
  var cwarm = { sig: null, due: 0, busy: false };
  every(function () {
    if (!world || trip || cwarm.busy) return;
    var sig = []; scene.traverse(function (o) { if (o.isLight) sig.push(o.type + (o.castShadow ? '+s' : '')); });
    sig = sig.sort().join(',');
    if (cwarm.sig !== null && sig !== cwarm.sig) cwarm.due = Math.min(cwarm.due || Infinity, performance.now() + 300);
    cwarm.sig = sig;
    if (!cwarm.due || performance.now() < cwarm.due) return;
    cwarm.due = 0; cwarm.busy = true;
    var t0 = performance.now();
    try { compileAllAsync(function () { cwarm.busy = false; work('shaders made in the background', performance.now() - t0); }); } catch (e) { cwarm.busy = false; }
  }, 1000);
  function worldLoaded() {
    if (!world || !trip || world.slug !== trip.to || world.first || reconciling || rebuildQueued) return false;
    var ents = (sceneDef.objects || []).filter(function (e) { return e && e.id && e.model; });
    var built = ents.filter(function (e) { return !!objects[e.id]; }).length, L = loading;
    var wsa = ctx.assets.find ? ctx.assets.find('worlds/' + world.slug + '/world.js') : null;
    if (wsa && wscript.id !== wsa.id && wscript.failed !== wsa.id) { trip.frac = Math.min(0.97, Math.max(trip.frac || 0, built / Math.max(1, ents.length) * 0.97)); return false; }   // (its own logic loads what it shows: wait for it)
    var files = L.n ? L.doneBytes / Math.max(1, L.bytes) : 1, quiet = !L.n && performance.now() - L.quiet > 500;   // (every file it asked for in, its script's too, and nothing more coming)
    trip.frac = Math.min(ents.length ? built / ents.length : 1, files) * (built === ents.length && quiet ? 1 : 0.98);
    return built === ents.length && quiet;
  }
  function updatePortals(now, dt) {                 // (guests travel too: their room follows the world they are in)
    var hp = headPose();
    if (!trip) {
      var near = 0;
      portalsHere().forEach(function (pg) {
        var P = pg.userData.portal, c = pg.getWorldPosition(new V3()), n = new V3(0, 0, 1).applyQuaternion(pg.getWorldQuaternion(new Q4()));
        var d = hp.pos.clone().sub(c), sd = d.dot(n), along = Math.abs(sd), side = d.clone().addScaledVector(n, -sd).length(), key = pg.uuid;
        var prevSd = portalSide[key]; portalSide[key] = sd;
        var crossed = prevSd != null && (prevSd > 0) !== (sd > 0) && Math.abs(prevSd - sd) < 3;   // (walked through it between two frames)
        if (along > 1.6 || side > P.R * 1.4) portalArm[key] = true;          // stepped away: it can take you again
        if (portalArm[key] === false) return;
        if (portalArm[key] === undefined) portalArm[key] = true;
        if (side < P.R * 1.05) near = Math.max(near, 1 - (along - 0.45) / 1.55);
        if ((along < 0.45 || crossed) && side < P.R * 0.9) {
          var w = findWorld(P.to);
          if (!w) { if (!trip && now - (updatePortals.asked || 0) > 3000) { updatePortals.asked = now; refreshWorldList(true); note('Looking for ' + P.to + '…'); } return; }
          trip = { to: w.slug, name: w.name, arrive: P.arrive, yaw: P.yaw, phase: 'out', t: now, frac: 0 }; veil(false); myFade = 0;   // (gone for the others at once)
          sendEvent({ type: 'portal', to: w.slug });
        }
      });
      setWhite(trip ? 1 : Math.pow(Math.max(0, near), 1.6) * 0.92);
      var ft = arrivedT ? Math.min(1, (now - arrivedT) / 1400) : 1; if (ft >= 1) arrivedT = 0;
      myFade = Math.min(ft, 1 - 0.6 * Math.max(0, Math.min(1, near)));
      if (whiteOut) whiteOut.sign.visible = false;
      if (!trip) return;
    }
    var W = travelUi(), el2 = now - trip.t;
    if (trip.phase !== 'in') myFade = Math.max(0, myFade - dt * 1.6); else myFade = Math.min(1, (now - arrivedT) / 1400);   // (the others see you dissolve into it)
    if (trip.phase === 'out') {                       // all white: then off to the other world
      setWhite(1); W.sign.visible = true; W.sign.material.opacity = 1;   // (straight to black, the sign at 0%)
      if (now - W.drawn > 40) { W.drawn = now; drawSign(now, 'Travelling to ' + trip.name, 0); }
      if (room.on && world && room.okT > trip.t && !trip.toldAt) trip.toldAt = now;   // (the room has your 'gone')
      if ((el2 > 120 && (!room.on || !world)) || (trip.toldAt && now - trip.toldAt > 750) || el2 > 3000) {   // (the others told, and time for them to see you go to pieces: then the heavy loading)
        trip.phase = 'load'; trip.t = now; var w2 = findWorld(trip.to); thenLeave({}, function () { openWorld(w2.slug, w2.name); });
      }
    } else if (trip.phase === 'load') {
      setWhite(1); W.sign.visible = true; W.sign.material.opacity = 1;
      if (now - W.drawn > 40) { W.drawn = now; drawSign(now, (trip.direct ? 'Entering ' : 'Travelling to ') + trip.name, trip.frac || 0); }
      if (!trip.placed && world && world.slug === trip.to) { trip.placed = true; tripPlace(); }   // (where you will stand, already: what loads near you loads now)
      var ready = worldLoaded();
      if ((el2 > (trip.direct ? 600 : 1600) && ready) || el2 > 45000) {
        if (!ready) note('The world took long to load');
        trip.phase = 'settle'; trip.t = now; trip.wf = 0; trip.good = 0; trip.compiled = false;
        tripPlace(); warmUp();
        if (probe.conf) { try { renderer.shadowMap.needsUpdate = true; captureProbe(); } catch (e) { } probe.early = []; probe.due = 0; }   // (a first one now, so its shaders are made with the rest; taken again below, once lit)   // (its reflections taken now, behind the veil: not a jolt later)
        var tp = trip; compileAllAsync(function () { tp.compiled = true; });
      }
    } else if (trip.phase === 'settle') {             // built: its graphics made ready, then a few smooth frames before you see it
      setWhite(1); W.sign.visible = true; W.sign.material.opacity = 1;
      if (now - W.drawn > 40) { W.drawn = now; drawSign(now, (trip.direct ? 'Entering ' : 'Travelling to ') + trip.name, 0.99, trip.compiled ? 'Almost there…' : 'Preparing the graphics…'); }
      if (!trip.compiled && el2 < 15000) return;
      trip.wf++;
      if (trip.wf === 8) { coolDown(); warmUp(); }    // (the textures of whatever came last, too)
      if (trip.wf === 10) { coolDown(); if (probe.conf) { try { renderer.shadowMap.needsUpdate = true; captureProbe(); } catch (e) { } probe.early = []; probe.due = 0; } }   // (the reflections again, now that the world has been drawn with its shadows)
      if (trip.wf <= 10) return;
      if (loading.n || frameMs > 50) trip.good = 0; else trip.good++;   // (nothing still coming, and the frames come fast)
      if ((trip.good >= 15 || el2 > 25000) && !splash) {   // (and you have chosen your body: the world comes once you go in)
        coolDown(); tripPlace(); drawSign(now, (trip.direct ? 'Entering ' : 'Travelling to ') + trip.name, 1);
        portalsHere().forEach(function (pg) { portalArm[pg.uuid] = false; });   // (the portal you came out of waits until you step away)
        trip.phase = 'in'; trip.t = now; arrivedT = now; note('Welcome to ' + trip.name);
        TP.pos = null; TP.dist = null; TP.ang = 0; TP.cand = 0; TP.portT = 0;   // (the director starts again behind you, on this side of the portal)
      }
    } else if (trip.phase === 'in') {                 // the white clears
      var k = Math.min(1, el2 / 900); setWhite(1 - k); W.sign.material.opacity = Math.max(0, 1 - k * 2);
      if (k >= 1) { W.sign.visible = false; trip = null; }
    }
  }
  // a vortex (a portal: "effect": "vortex", "vortex": {radius, count, speed, inner, outer}): a flat disk facing +z/-z
  // in its part's frame, radius "radius" (m). A swirling sheet of light
  // (spiral arms that turn and drift inward, bright at the core, soft at the rim) and "count" particles that circle and
  // spiral into the centre, faster near it, then come back at the rim; a brighter ring of particles runs round the edge,
  // the other way: the inside of the swirl turns against its edge.
  // Colours: "inner" (the core) and "outer" (the rim); "speed" (turns per second at the rim). All of it moves on the
  // graphics card (nothing per frame here)
  function makeVortex(part) {
    var raw = part.vortex && typeof part.vortex === 'object' ? Object.assign({}, part.vortex) : {};
    if (part.portal) raw.portal = part.portal;
    var R = +raw.radius || 1.4, N = Math.max(100, Math.min(8000, +raw.count || 2500)), sp = raw.speed != null ? +raw.speed : 0.35;
    var cin = new THREE.Color(raw.inner || '#7ff0ff'), cout = new THREE.Color(raw.outer || '#0a7fa0');
    var grp = new THREE.Group(); grp.name = 'vortex';
    var U = { uTime: holoTime, uR: { value: R }, uSp: { value: sp }, uIn: { value: cin }, uOut: { value: cout }, uHalfH: sparkHalfH };
    // the sheet
    var diskMat = new THREE.ShaderMaterial({
      uniforms: U,
      vertexShader: 'uniform float uTime;\nvarying vec2 vP;\n' + VORTEX_PULSE + 'void main() { vP = position.xy; gl_Position = projectionMatrix * modelViewMatrix * vec4(position.xy * (1.0 + 0.055 * holoPulse(uTime)), position.z, 1.0); }',
      fragmentShader: 'uniform float uTime;\nuniform float uR;\nuniform float uSp;\nuniform vec3 uIn;\nuniform vec3 uOut;\nvarying vec2 vP;\n' + VORTEX_PULSE +
        'float h2(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }\n' +
        'float n2(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f); return mix(mix(h2(i), h2(i + vec2(1, 0)), f.x), mix(h2(i + vec2(0, 1)), h2(i + vec2(1, 1)), f.x), f.y); }\n' +
        'void main() {\n  float r = length(vP) / uR; if (r > 1.3) discard;\n  float a = atan(vP.y, vP.x);\n' +
        '  float sw = a * 3.0 + log(max(r, 0.02)) * 7.0 + uTime * uSp * 6.2831 * 2.2;\n' +
        '  float arms = 0.5 + 0.5 * sin(sw);\n  float nz = n2(vec2(sw * 0.8, r * 6.0 - uTime * 0.9)) * 0.6 + n2(vec2(a * 4.0 + uTime * 0.3, r * 14.0)) * 0.4;\n' +
        '  float band = pow(arms, 2.2) * (0.55 + 0.9 * nz);\n' +
        '  float wob = 0.035 * (n2(vec2(a * 3.0 + uTime * 0.7, uTime * 0.4)) - 0.5) + 0.02 * sin(a * 7.0 - uTime * 2.0);\n' +
        '  float rr = r + wob;\n' +
        '  float rim = exp(-pow((rr - 0.93) / 0.11, 2.0));\n  float halo = exp(-pow((rr - 1.0) / 0.2, 2.0)) * 0.45;\n' +
        '  float inner = smoothstep(0.35, 0.9, r) * smoothstep(1.05, 0.85, r);\n' +
        '  vec3 col = mix(uIn, uOut, smoothstep(0.6, 1.15, rr));\n' +
        '  float I = rim * (0.75 + 0.6 * band) + halo + band * inner * 0.22;\n' +
        '  gl_FragColor = vec4(col * I * 0.75 * (0.8 + 0.45 * holoPulse(uTime)), 1.0);\n}',
      transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide, toneMapped: false
    });
    var disk = new THREE.Mesh(new THREE.CircleGeometry(R * 1.3, 96), diskMat); disk.renderOrder = 6; disk.raycast = function () { }; disk.userData.halo = false; grp.add(disk);
    // the particles: per particle where it starts (radius 0..1 along its trip in), its angle, speed and size
    function swarm(n, rim) {
      var pos = new Float32Array(n * 3), a = new Float32Array(n * 4);
      for (var i = 0; i < n; i++) {
        a[i * 4] = Math.random(); a[i * 4 + 1] = Math.random() * 6.2831; a[i * 4 + 2] = 0.6 + Math.random() * 0.8; a[i * 4 + 3] = 0.6 + Math.random() * 0.9;
        pos[i * 3 + 2] = (Math.random() - 0.5) * (rim ? 0.06 : 0.16);
      }
      var gg = new THREE.BufferGeometry(); gg.setAttribute('position', new THREE.BufferAttribute(pos, 3)); gg.setAttribute('aP', new THREE.BufferAttribute(a, 4));
      gg.boundingSphere = new THREE.Sphere(new V3(), R * 1.3);
      var haze = rim === 'haze'; if (haze) rim = false;
      var m = new THREE.ShaderMaterial({
        uniforms: U, defines: haze ? { HAZE: 1 } : rim ? { RIM: 1 } : {},
        vertexShader: 'attribute vec4 aP;\nuniform float uTime;\nuniform float uR;\nuniform float uSp;\nuniform vec3 uIn;\nuniform vec3 uOut;\nuniform float uHalfH;\nvarying vec3 vC;\nvarying float vA;\n' +
          VORTEX_PULSE + 'void main() {\n  float t = uTime * uSp;\n' +
          '#ifdef RIM\n  float r = 0.9 + 0.08 * sin(aP.x * 40.0 + t * 3.0) + 0.06 * (aP.w - 1.0);\n  float ang = aP.y + t * 6.2831 * 1.1 * aP.z;\n  float life = 1.0;\n' +
          '#else\n  float ph = fract(aP.x - t * 0.35 * aP.z);\n  float r = 0.5 + 0.55 * pow(ph, 0.7);\n  float ang = aP.y - (t * 6.2831 * aP.z / pow(r, 0.9) * 0.55 + log(r) * 2.5);\n#ifdef HAZE\n  ang = aP.y + t * 6.2831 * aP.z / pow(r, 0.9) * 0.55 + log(r) * 2.5;\n  r = 0.85 + 0.3 * pow(ph, 0.6);\n#endif\n  float life = smoothstep(0.0, 0.3, ph) * smoothstep(1.0, 0.85, ph);\n#endif\n' +
          '  vec3 p = vec3(cos(ang) * r * uR, sin(ang) * r * uR, position.z * (0.3 + r)) * vec3(vec2(1.0 + 0.055 * holoPulse(uTime)), 1.0);\n  vec4 mv = modelViewMatrix * vec4(p, 1.0);\n  gl_Position = projectionMatrix * mv;\n' +
          '  vC = mix(uIn, uOut, smoothstep(0.0, 1.0, r)) * (1.0 + (1.0 - r) * 0.6);\n  vA = life;\n' +
          '#ifdef HAZE\n  gl_PointSize = 0.16 * aP.w * projectionMatrix[1][1] * uHalfH / max(0.2, -mv.z);\n#else\n  gl_PointSize = 0.022 * aP.w * projectionMatrix[1][1] * uHalfH / max(0.2, -mv.z);\n#endif\n}',
        fragmentShader: 'varying vec3 vC;\nvarying float vA;\nvoid main() {\n  vec2 d = gl_PointCoord - 0.5;\n#ifdef HAZE\n  float q = exp(-dot(d, d) * 14.0) * 0.16;\n#else\n  float q = (1.0 - smoothstep(0.1, 0.5, length(d))) * 0.6;\n#endif\n  gl_FragColor = vec4(vC * q * vA, 1.0);\n}',
        transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false
      });
      var pts = new THREE.Points(gg, m); pts.renderOrder = 7; pts.raycast = function () { }; pts.userData.halo = false; return pts;
    }
    grp.add(swarm(N, false)); grp.add(swarm(Math.round(N * 0.35), true)); grp.add(swarm(Math.round(N * 0.22), 'haze'));
    // the air behind it bends: a clear disk that refracts what is behind it through a turning swirl of bumps
    var dm = vortexNormals();
    var lens = new THREE.Mesh(new THREE.CircleGeometry(R * 0.98, 96), new THREE.MeshPhysicalMaterial({ color: 0xffffff, transmission: 1, roughness: 0.04, metalness: 0, thickness: 0.6, ior: 1.3,
      normalMap: dm, normalScale: new THREE.Vector2(1.4, 1.4), side: THREE.FrontSide, envMapIntensity: 0.15, specularIntensity: 0.3, attenuationColor: new THREE.Color('#bff6ff'), attenuationDistance: 3, depthWrite: false }));   // (no depth: the glow and the sparks show through it)
    lens.renderOrder = 5; lens.raycast = function () { }; lens.userData.halo = false; lens.castShadow = false; lens.receiveShadow = false;
    // it turns with the swirl inside, against the rim's sparks, at half their speed, and throbs with its hum (0.75 a second,
    // on the clock the sound starts on). All in its shaders: the world's copies of a model share them (a copy keeps no callbacks)
    var spinRate = -sp * 6.2831 * 0.55;
    lens.material.onBeforeCompile = function (sh) {
      sh.uniforms.uTime = holoTime; sh.uniforms.uSpinRate = { value: spinRate };
      sh.vertexShader = 'uniform float uTime;\n' + VORTEX_PULSE + sh.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>\n  transformed.xy *= 1.0 + 0.055 * holoPulse(uTime);');
      var ch = (THREE.ShaderChunk.normal_fragment_maps || '').replace('vec3 mapN = texture2D( normalMap, vNormalMapUv ).xyz * 2.0 - 1.0;',
        'float sa = -uTime * uSpinRate; vec2 suv = mat2(cos(sa), sin(sa), -sin(sa), cos(sa)) * (vNormalMapUv - 0.5) + 0.5;\n  vec3 mapN = texture2D( normalMap, suv ).xyz * 2.0 - 1.0;\n  mapN.xy = mat2(cos(-sa), sin(-sa), -sin(-sa), cos(-sa)) * mapN.xy;');
      sh.fragmentShader = 'uniform float uTime;\nuniform float uSpinRate;\n' + sh.fragmentShader.replace('#include <normal_fragment_maps>', ch);
    };
    lens.material.customProgramCacheKey = function () { return 'vortex-lens'; };
    grp.add(lens);
    var lens2 = new THREE.Mesh(lens.geometry, lens.material); lens2.rotation.y = Math.PI; lens2.renderOrder = 5; lens2.raycast = function () { }; lens2.userData.halo = false; grp.add(lens2);   // (seen from behind too)
    if (raw.portal && typeof raw.portal === 'object') grp.userData.portal = { to: String(raw.portal.to || ''), arrive: raw.portal.arrive, yaw: +raw.portal.yaw || 0, R: R };
    grp.userData.disposeAll = function () { grp.traverse(function (o) { if (o.geometry) o.geometry.dispose(); if (o.material) o.material.dispose(); }); };
    return grp;
  }
  function makeSparkles(pos, sizes) {
    var n = sizes.length, ax = new Float32Array(n * 3), ph = new Float32Array(n);
    for (var i = 0; i < n; i++) { var v = new THREE.Vector3(Math.random() - 0.5, Math.random() - 0.5, Math.random() - 0.5).normalize(); ax[i * 3] = v.x; ax[i * 3 + 1] = v.y; ax[i * 3 + 2] = v.z; ph[i] = Math.random(); }
    var geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); geo.setAttribute('aAxis', new THREE.BufferAttribute(ax, 3));
    geo.setAttribute('aPhase', new THREE.BufferAttribute(ph, 1)); geo.setAttribute('aSize', new THREE.Float32BufferAttribute(sizes, 1)); geo.computeBoundingSphere();
    var mat = new THREE.ShaderMaterial({
      uniforms: { uTex: { value: sparkleTexture() }, uTime: holoTime, uHalfH: sparkHalfH },
      vertexShader: 'attribute vec3 aAxis;\nattribute float aPhase;\nattribute float aSize;\nuniform float uTime;\nuniform float uHalfH;\nvarying float vB;\nvarying vec3 vTint;\n' +
        'void main() {\n  vec4 wp = modelMatrix * vec4(position, 1.0);\n  vec3 vd = normalize(cameraPosition - wp.xyz);\n  float g = dot(vd, normalize(mat3(modelMatrix) * aAxis));\n' +
        '  float s = sin(g * 55.0 + aPhase * 40.0 + uTime * (0.5 + aPhase));\n  vB = pow(max(0.0, s), 30.0);\n  wp.xyz += vd * aSize * 0.45;\n  vec4 mv = viewMatrix * wp;\n  gl_Position = projectionMatrix * mv;\n' +
        '  gl_PointSize = vB < 0.02 ? 0.0 : ' + SPARK_SPREAD.toFixed(2) + ' * aSize * projectionMatrix[1][1] * uHalfH / max(0.1, -mv.z) * (0.45 + 0.55 * vB);\n' +
        '  vTint = mix(vec3(1.0), 0.5 + 0.5 * cos(aPhase * 6.2831 + vec3(0.0, 2.1, 4.2)), 0.35);\n}',
      fragmentShader: 'uniform sampler2D uTex;\nvarying float vB;\nvarying vec3 vTint;\nvoid main() {\n  vec4 t = texture2D(uTex, gl_PointCoord);\n  gl_FragColor = vec4(t.rgb * vTint * vB * 2.5 * t.a, 1.0);\n  #include <colorspace_fragment>\n}',
      transparent: true, depthWrite: false, blending: THREE.AdditiveBlending
    });
    var pts = new THREE.Points(geo, mat); pts.name = 'sparkles'; pts.renderOrder = 5; return pts;
  }
  function buildVisual(def) {
    var g = new THREE.Group(), flat = C.flatParts(def), t0 = performance.now(), spkP = [], spkS = [];
    C.modelParts(def).forEach(function (q, i) {
      var raw = flat[i], mat = material(raw, def), geo;
      if (raw.effect === 'vortex') {                  // a portal: a swirling disk of light and particles ("effect": "vortex")
        var vx = makeVortex(raw); partMatrix(q).decompose(vx.position, vx.quaternion, vx.scale); g.add(vx);
        if (raw.sound) vx.userData.sound = typeof raw.sound === 'object' ? raw.sound : { kind: String(raw.sound) };
        return;
      }
      if (raw.sparkle) { var sm4 = partMatrix(q).elements; spkP.push(sm4[12], sm4[13], sm4[14]); spkS.push(+raw.sparkle > 0 && raw.sparkle !== true ? +raw.sparkle : 0.06); }
      if (raw.sound) {                                // a sound source: "sound": "water", or {kind, volume, ref, rolloff}
        var sm = new THREE.Object3D(); sm.name = 'sound'; partMatrix(q).decompose(sm.position, sm.quaternion, sm.scale);
        sm.userData.sound = typeof raw.sound === 'object' ? raw.sound : { kind: String(raw.sound) }; g.add(sm);
      }
      if (raw.visible === false) {                    // an unseen part can still be a lamp (a light with no bulb to see)
        if (raw.light) { var L0 = typeof raw.light === 'object' ? raw.light : { intensity: +raw.light }, tp = new V3();
          partMatrix(q).decompose(tp, new Q4(), new V3());
          var pl0 = new THREE.PointLight(new THREE.Color(L0.color || raw.emissive || '#ffd7a0'), L0.intensity != null ? +L0.intensity : 3, L0.distance || 8, 2); pl0.position.copy(tp); pl0.layers.enableAll(); g.add(pl0); }
        return;
      }
      try { geo = geometryOf(q); } catch (e) { note('Part ' + (i + 1) + ' (' + q.shape + '): ' + (e.message || e)); return; }
      if (geo.attributes.color && !mat.vertexColors) mat = material(Object.assign({}, raw, { _vc: 1 }), def);
      if (raw.flat) { if (geo.index) geo = geo.toNonIndexed(); geo.deleteAttribute('normal'); geo.computeVertexNormals(); }   // "flat": crisp faces (cut stone, octagons)
      var m = new THREE.Mesh(geo, mat);
      m.matrixAutoUpdate = true; partMatrix(q).decompose(m.position, m.quaternion, m.scale);
      if ((raw.material || raw.map) && !(raw.uv && raw.uv.length) && !mat.userData.ownUv) { m.updateMatrix(); m.geometry = surfaceUV(m.geometry, q, m.matrix, mat.userData.size || 1); }
      m.castShadow = mat.userData.shadows !== false && raw.shadows !== false; m.receiveShadow = true; cutoutShadow(m); g.add(m);
      if (raw.light) {                                // a lamp: "light": intensity, or {color, intensity, distance}
        var L = typeof raw.light === 'object' ? raw.light : { intensity: +raw.light };
        var pl = new THREE.PointLight(new THREE.Color(L.color || raw.emissive || '#ffd7a0'), L.intensity != null ? +L.intensity : 3, L.distance || 8, 2);
        pl.position.copy(m.position); pl.layers.enableAll(); g.add(pl);
      }
    });
    var meshes = g.children.filter(function (c) { return c.isMesh; }).length;
    if (def.merge !== false && meshes > 6) mergeMeshes(g);
    if (spkS.length) g.add(makeSparkles(spkP, spkS));
    info.buildMs = Math.round(performance.now() - t0); scheduleProbe(4000); work('build ' + (def.name || 'model') + ' (' + flat.length + ' parts)', info.buildMs);
    return g;
  }

  // ---------------------------------------------------------------- models from the project's assets
  var modelCache = {}, modelMeta = {};   // asset id + settings -> Promise<{def, visual (prototype), kind, key, deps}>
  var defCache = {};                       // asset id -> Promise<the model file>
  function loadDef(asset) {
    return defCache[asset.id] || (defCache[asset.id] = ctx.assets.json(asset).then(function (def) {
      if (!def || !Array.isArray(def.parts)) throw new Error(asset.name + ' has no parts');
      return def;
    }));
  }
  function usesOf(v, out) {                // the models a model uses (op: "use"), by name
    if (Array.isArray(v)) v.forEach(function (x) { usesOf(x, out); });
    else if (v && typeof v === 'object') { if (v.op === 'use' && typeof v.model === 'string' && v.model.charAt(0) !== '=') out[v.model] = 1; for (var k in v) if (typeof v[k] === 'object') usesOf(v[k], out); }
    return out;
  }
  function gatherIncludes(def, acc, depth) {
    acc = acc || { map: {}, ids: {} };
    if (depth > 6) return Promise.resolve(acc);
    return Promise.all(Object.keys(usesOf(def.parts, {})).map(function (path) {
      if (acc.map[path]) return null;
      var a = ctx.assets.find(path); if (!a) { note('Model ' + path + ' not found (used by another model)'); return null; }
      acc.ids[path] = a.id;
      return loadDef(a).then(function (d) { acc.map[path] = d; registerModelMaterials(d); return gatherIncludes(d, acc, depth + 1); }, function () { return null; });
    })).then(function () { return acc; });
  }
  function registerModelMaterials(def) {   // materials a model carries: used unless the library has its own of that name
    Object.keys(def.materials || {}).forEach(function (id) {
      var doc = def.materials[id]; if (!doc || typeof doc !== 'object') return;
      var cur = library[id]; if (cur && !cur.fromModel && !cur.builtin) return;
      var v = 'model:' + JSON.stringify(doc).length + ':' + (JSON.stringify(doc).split('').reduce(function (h, c) { return (h * 31 + c.charCodeAt(0)) | 0; }, 7));
      if (libVersion[id] === v) return;
      library[id] = Object.assign({}, doc, { id: id, fromModel: true }); libVersion[id] = v;
      (libMats[id] || []).forEach(function (e) { configure(e.m, library[id], e.p); });
    });
  }
  function depSig(deps) { return Object.keys(deps || {}).sort().map(function (p) { var a = ctx.assets.find(p); return p + '=' + (a ? a.id : '-'); }).join(','); }
  function loadModel(asset, params) {
    var key = asset.id + (params && Object.keys(params).length ? '|' + JSON.stringify(params) : '');
    var meta = modelMeta[key];
    if (modelCache[key] && meta && meta.deps && depSig(meta.deps) !== meta.sig) { delete modelCache[key]; Object.keys(meta.deps).forEach(function (p) { var a = ctx.assets.find(p); if (a) delete defCache[a.id]; }); }
    if (modelCache[key]) return modelCache[key];
    var p;
    if (/\.(glb|gltf)$/i.test(asset.name)) {
      var GL = THREE.GLTFLoader || (THREE.addons && THREE.addons.GLTFLoader);   // (EsaSim gives the loaders in THREE.addons)
      if (!GL) p = Promise.reject(new Error('this view has no glTF loader: give the model as .model.json'));
      else p = ctx.assets.buffer(asset).then(function (buf) {
        return new Promise(function (res, rej) {
          var gl = new GL();
          try { gl.register(function (parser) { parser.textureLoader = new THREE.TextureLoader(); return { name: 'esasim_images' }; }); gl.register(specGloss); } catch (e) { }   // (its pictures through <img>: the frame may not fetch)
          gl.parse(buf, '', res, rej);
        });
      }).then(function (gltf) {
        var root = gltf.scene; root.traverse(function (o) { if (o.isMesh) { o.castShadow = o.receiveShadow = true; } });
        var box = new THREE.Box3().setFromObject(root), sz = box.getSize(new V3()), ct = box.getCenter(new V3());
        root.position.sub(new V3(ct.x, box.min.y, ct.z));        // its base centre at the origin, like the parts models
        var holder = new THREE.Group(); holder.add(root);
        return { def: { parts: [{ shape: 'box', size: [sz.x, sz.y, sz.z], pos: [0, sz.y / 2, 0] }], physics: {} }, visual: holder, kind: 'glb', key: key };
      });
    } else {
      p = loadDef(asset).then(function (def0) {
        registerModelMaterials(def0);
        return gatherIncludes(def0).then(function (inc) {
          var def = Object.assign({}, def0, { _params: params || null, _include: inc.map });
          var visual = buildVisual(def);
          if (def._errors && def._errors.length) note(asset.name + ': ' + def._errors.slice(0, 3).join('; '));
          modelMeta[key] = { deps: inc.ids, sig: depSig(inc.ids) };
          return { def: def, visual: visual, kind: 'parts', key: key + '#' + modelMeta[key].sig, deps: inc.ids, sig: modelMeta[key].sig };
        });
      });
    }
    modelCache[key] = p;
    p.catch(function (e) { delete modelCache[key]; note('Model ' + asset.name + ': ' + (e && e.message || e)); });
    return p;
  }
  var sampleCache = {};
  function sampleFor(assetId, def, scale) {
    var key = assetId + '|' + scale.toFixed(4) + '|' + SPACING;
    return sampleCache[key] || (sampleCache[key] = C.sampleModel(def, scale, SPACING));
  }

  // ---------------------------------------------------------------- objects in the world
  var objects = {}, objList = [];            // id -> object
  var pickables = [];                        // meshes the rays may hit
  function refreshPickables() {
    pickables = [floor];
    objList.forEach(function (o) { o.inner.traverse(function (m) { if (m.isMesh) { m.userData.obj = o; pickables.push(m); } }); });
    markerList.forEach(function (m) { m.group.traverse(function (x) { if (x.isMesh) { x.userData.marker = m; pickables.push(x); } }); });
    director.prop.traverse(function (x) { if (x.isMesh) { x.userData.director = true; pickables.push(x); } });
    if (typeof claude !== 'undefined' && claude) claude.group.traverse(function (x) { if (x.isMesh) { x.userData.claude = true; pickables.push(x); } });
    if (typeof menuMesh !== 'undefined' && menuMesh) pickables.push(menuMesh);
    if (typeof panel !== 'undefined' && panel) pickables.push(panel);
  }
  function baseOf(o) {                        // where the model's own origin (its base centre) is in the world
    o.root.updateMatrixWorld(); var p = new V3(); o.inner.getWorldPosition(p); return p;
  }
  function yawOf(q) { var e = new THREE.Euler().setFromQuaternion(q, 'YXZ'); return e.y; }
  // place an object so that its base centre sits at `base`, turned by quaternion q, at scale s
  function placeObject(o, base, q, s) {
    o.scale = s; o.root.scale.setScalar(s);
    var com = new V3().fromArray(o.comUnit).multiplyScalar(s).applyQuaternion(q);
    o.root.position.copy(base).add(com); o.root.quaternion.copy(q);
    o.v = [0, 0, 0]; o.w = [0, 0, 0];
  }
  function makeObject(id, entry, model, asset) {
    var o = { id: id, entry: entry, assetId: asset.id, modelName: asset.name, def: model.def, held: [], v: [0, 0, 0], w: [0, 0, 0], scale: 1, tags: entry.tags || [],
      modelKey: model.key || asset.id, deps: model.deps || null, depSig: model.sig || '', paramsKey: JSON.stringify(entry.params || null) };
    o.root = new THREE.Group(); o.root.name = 'object:' + id;
    o.inner = model.visual.clone(true); o.root.add(o.inner); scene.add(o.root);
    var phys = model.def.physics || {};
    o.dynamic = entry.dynamic != null ? !!entry.dynamic : (entry.static != null ? !entry.static : !phys.static);
    var unit = sampleFor(o.modelKey, model.def, 1);
    o.comUnit = unit.com.slice(); o.inner.position.set(-o.comUnit[0], -o.comUnit[1], -o.comUnit[2]);
    if (entry.color) setColor(o, entry.color);
    objects[id] = o; objList.push(o);
    return o;
  }
  function removeObject(o) {
    releaseObjectFromHands(o);
    scene.remove(o.root); delete objects[o.id]; objList.splice(objList.indexOf(o), 1);
  }
  function setColor(o, color) {
    o.inner.traverse(function (m) { if (m.isMesh) { m.material = m.material.clone(); m.material.color = new THREE.Color(color); } });
  }
  function entryPlacement(entry) {           // where the scene file puts it: a pin, a position, or near you
    var base = null;
    if (entry.at) {
      var mk = markerByLabel(entry.at);
      if (mk) base = new V3().fromArray(mk.pos);
      else note('Pin ' + entry.at + ' (for ' + entry.id + ') is not there: placed in front of you');
    }
    if (!base && Array.isArray(entry.pos)) base = new V3(+entry.pos[0] || 0, +entry.pos[1] || 0, +entry.pos[2] || 0);
    if (!base) { var h = headPose(), f = h.fwd.clone().setY(0).normalize(); base = h.pos.clone().addScaledVector(f, 2.5).setY(0); }
    if (Array.isArray(entry.offset)) base.add(new V3().fromArray(entry.offset));
    var q = new Q4();
    if (Array.isArray(entry.rot)) q.setFromEuler(new THREE.Euler(entry.rot[0] * C.DEG, entry.rot[1] * C.DEG, entry.rot[2] * C.DEG, 'XYZ'));
    else q.setFromAxisAngle(new V3(0, 1, 0), (+entry.yaw || 0) * C.DEG);
    return { base: base, q: q, s: entry.scale != null ? +entry.scale || 1 : 1 };
  }
  function placementKey(entry) { return JSON.stringify([entry.at || null, entry.pos || null, entry.offset || null, entry.yaw || 0, entry.rot || null, entry.scale || 1, entry.model]); }

  // ---------------------------------------------------------------- the scene file: reconcile the world with it
  var lastDirectorKey = null, lastPinsKey = null;
  var sceneAssetId = null, sceneDef = { objects: [] }, reconciling = false, reconcileAgain = false;
  saved.worlds = saved.worlds || {};
  function localWorld() { return world ? (saved.worlds[world.slug] = saved.worlds[world.slug] || {}) : {}; }   // what this computer keeps of a world
  function reconcile() {
    if (!world) return;
    if (reconciling) { reconcileAgain = true; return; }
    var a = ctx.assets.find(world.file), w = world;
    if (!a) { if (sceneAssetId) { note('The file of ' + world.name + ' is gone: back to the lobby'); enterLobby(); } return; }
    reconciling = true;
    var prom = a.id === sceneAssetId ? Promise.resolve(sceneDef) : ctx.assets.json(a);
    prom.then(function (def) {
      if (w !== world) return;                       // (you left that world meanwhile)
      sceneAssetId = a.id; sceneDef = def || { objects: [] }; loadLighting();
      if (w.first) {                                 // the world just opened: its name, and where you start in it
        w.first = false; w.name = sceneDef.name || w.name; updateWorldUi();
        var lw = localWorld();
        if ((GUEST || !lw.rig) && sceneDef.spawn && Array.isArray(sceneDef.spawn.pos)) { setRig(+sceneDef.spawn.pos[0] || 0, +sceneDef.spawn.pos[2] || 0, (+sceneDef.spawn.yaw || 0) * C.DEG); rig.position.y = +sceneDef.spawn.pos[1] || 0; }
        if (w.localPins) lastPinsKey = JSON.stringify(sceneDef.pins || []);   // (the pins you left here last time win)
      }
      if (sceneDef.name && sceneDef.name !== w.name) { w.name = sceneDef.name; updateWorldUi(); note('This world is called ' + w.name + ' now'); }   // (renamed in its file)
      var dk = JSON.stringify(sceneDef.director || null);
      if (dk !== lastDirectorKey) applyDirectorDef(THIRD_PERSON(sceneDef.director));   // (in every world the director is the third-person view)
      lastDirectorKey = dk;
      var pk = JSON.stringify(sceneDef.pins || []);
      if (pk !== lastPinsKey) {                      // the file's pins changed (Claude placed some): they are the pins now
        lastPinsKey = pk;
        markerList.slice().forEach(function (m) { removeMarker(m, true); });
        (sceneDef.pins || []).forEach(function (p) { if (p && p.label && Array.isArray(p.pos)) addMarker(new V3().fromArray(p.pos), null, null, p.label, true); });
      }
      var entries = (sceneDef.objects || []).filter(function (e) { return e && e.id && e.model; });
      var want = {}; entries.forEach(function (e) { want[e.id] = e; });
      var changed = false;
      objList.slice().forEach(function (o) { if (!o.local && !want[o.id]) { removeObject(o); changed = true; note('Removed ' + o.id); } });
      return Promise.all(entries.map(function (e) {
        var asset = ctx.assets.find(e.model);
        if (!asset) { note('Waiting for ' + e.model + ' (for ' + e.id + ')'); return null; }
        var o = objects[e.id];
        if (o && o.assetId === asset.id && o.paramsKey === JSON.stringify(e.params || null) && (!o.deps || depSig(o.deps) === o.depSig)) {   // the same model: move it only if the scene file moved it
          var k = placementKey(e);
          if (k !== o.placeKey) { var pl = entryPlacement(e); placeObject(o, pl.base, pl.q, pl.s); o.placeKey = k; changed = true; note('Moved ' + e.id); }
          var dyn = e.dynamic != null ? !!e.dynamic : (e.static != null ? !e.static : !((o.def.physics || {}).static));
          if (JSON.stringify([e.dynamic, e.static]) !== o.dynKey) { o.dynKey = JSON.stringify([e.dynamic, e.static]); if (dyn !== o.dynamic) { o.dynamic = dyn; changed = true; } }
          if (e.color !== o.colorKey) { o.colorKey = e.color; if (e.color) setColor(o, e.color); }
          o.entry = e; o.tags = e.tags || [];
          return null;
        }
        return loadModel(asset, e.params).then(function (model) {
          var keep = null;
          if (o) { keep = { base: baseOf(o), q: o.root.quaternion.clone(), s: o.scale, key: o.placeKey }; removeObject(o); }
          var n = makeObject(e.id, e, model, asset), k = placementKey(e);
          n.dynKey = JSON.stringify([e.dynamic, e.static]); n.colorKey = e.color;
          var sp = (localWorld().poses || {})[e.id];
          if (keep && keep.key === k) { placeObject(n, keep.base, keep.q, keep.s); note('Updated ' + e.id); }
          else if (!keep && sp && sp.key === k) { placeObject(n, new V3().fromArray(sp.base), new Q4().fromArray(sp.q), sp.s || 1); if (sp.dynamic != null && e.dynamic == null && e.static == null) n.dynamic = sp.dynamic; }
          else { var pl = entryPlacement(e); placeObject(n, pl.base, pl.q, pl.s); note((keep ? 'Rebuilt ' : 'Built ') + e.id + (e.at ? ' at ' + e.at : '')); }
          n.placeKey = k; changed = true;
        }, function () { return null; });
      })).then(function () { if (changed && w === world) structural(); });
    }).catch(function (e) { note('Scene file: ' + (e && e.message || e)); }).then(function () {
      reconciling = false; if (reconcileAgain) { reconcileAgain = false; reconcile(); }
    });
  }
  // behaviour scripts go to the World host (it runs them on a worker)
  var scriptsKey = '';
  function sendScripts(force) {
    var list = ctx.assets.list().filter(function (a) { return /^behaviours\/.+\.py$/i.test(a.name); });
    var key = list.map(function (a) { return a.id; }).join(',');
    if (!force && key === scriptsKey) return;
    if (!sessionActive()) return;
    scriptsKey = key;
    Promise.all(list.map(function (a) { return ctx.assets.text(a).then(function (t) { return [a.name, t]; }); })).then(function (pairs) {
      var o = {}; pairs.forEach(function (p) { o[p[0]] = p[1]; });
      send('scripts', o);
    });
  }
  on('assets', function () { reconcile(); sendScripts(false); if (!world && menu.kind === 'lobby') refreshWorldList(false); });
  every(function () { if (!document.hidden || xrOn()) parent.postMessage({ type: 'esasim:assets-refresh' }, '*'); }, REFRESH_S * 1000);

  // ---------------------------------------------------------------- pins (markers)
  var markers = {}, markerList = [];
  function markerByLabel(l) { return markers[String(l).toUpperCase()] || null; }
  function labelSprite(text, color) {
    var c = document.createElement('canvas'); c.width = 256; c.height = 96; var g = c.getContext('2d');
    g.fillStyle = color || '#2f4ae0'; roundRect(g, 4, 8, 248, 80, 22); g.fill();
    g.fillStyle = '#fff'; g.font = 'bold 54px system-ui,sans-serif'; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(text, 128, 50);
    var t = new THREE.CanvasTexture(c); if (THREE.SRGBColorSpace) t.colorSpace = THREE.SRGBColorSpace;
    var s = new THREE.Sprite(new THREE.SpriteMaterial({ map: t, depthTest: false, transparent: true }));
    s.scale.set(0.32, 0.12, 1); s.renderOrder = 10; s.layers.enableAll(); return s;
  }
  function roundRect(g, x, y, w, h, r) { g.beginPath(); g.moveTo(x + r, y); g.arcTo(x + w, y, x + w, y + h, r); g.arcTo(x + w, y + h, x, y + h, r); g.arcTo(x, y + h, x, y, r); g.arcTo(x, y, x + w, y, r); g.closePath(); }
  var pinMat = new THREE.MeshStandardMaterial({ color: 0x2f4ae0, emissive: 0x1b2a8a, roughness: 0.4 });
  function addMarker(pos, normal, onObj, label, quiet) {
    if (!label) { var n = 1; while (markers['P' + n]) n++; label = 'P' + n; }
    label = String(label).toUpperCase();
    if (markers[label]) removeMarker(markers[label], true);
    var g = new THREE.Group(); g.position.copy(pos);
    var stem = new THREE.Mesh(new THREE.CylinderGeometry(0.006, 0.006, 0.36, 8), pinMat); stem.position.y = 0.18;
    var head = new THREE.Mesh(new THREE.SphereGeometry(0.035, 16, 10), pinMat); head.position.y = 0.37;
    var ring = new THREE.Mesh(new THREE.RingGeometry(0.06, 0.08, 32), new THREE.MeshBasicMaterial({ color: 0x4f68ff, side: THREE.DoubleSide })); ring.rotation.x = -Math.PI / 2; ring.position.y = 0.004;
    var sp = labelSprite(label); sp.position.y = 0.5;
    [stem, head, ring].forEach(function (m) { m.layers.enableAll(); g.add(m); }); g.add(sp);
    scene.add(g);
    var m = { label: label, pos: [pos.x, pos.y, pos.z], normal: normal ? [normal.x, normal.y, normal.z] : [0, 1, 0], on: onObj ? onObj.id : null, group: g, t: Date.now() };
    markers[label] = m; markerList.push(m); refreshPickables(); markersChanged();
    if (!quiet) { note('Pin ' + label + ' at ' + fmtV(pos) + (onObj ? ' on ' + onObj.id : '')); sendEvent({ type: 'pin', label: label, pos: m.pos, on: m.on }); markDirty(); }
    return m;
  }
  function removeMarker(m, quiet) {
    scene.remove(m.group); delete markers[m.label]; markerList.splice(markerList.indexOf(m), 1); refreshPickables(); markersChanged();
    if (!quiet) { note('Pin ' + m.label + ' removed'); sendEvent({ type: 'pin-removed', label: m.label }); markDirty(); }
  }
  function clearMarkers() { markerList.slice().forEach(function (m) { removeMarker(m, true); }); markDirty(); sendEvent({ type: 'pins-cleared' }); }
  function markersChanged() { send('markers', markerList.map(function (m) { return { label: m.label, pos: r3(m.pos), on: m.on }; })); saveSoon(); }

  // ---------------------------------------------------------------- the director camera: a prop you can grab
  var director = (function () {
    var prop = new THREE.Group(); prop.name = 'director';
    var dm = new THREE.MeshStandardMaterial({ color: 0x23262e, roughness: 0.5, metalness: 0.3 });
    var body = new THREE.Mesh(new THREE.BoxGeometry(0.16, 0.12, 0.22), dm);
    var lens = new THREE.Mesh(new THREE.CylinderGeometry(0.04, 0.05, 0.08, 24), new THREE.MeshStandardMaterial({ color: 0x0c0d10, roughness: 0.2, metalness: 0.6 }));
    lens.rotation.x = Math.PI / 2; lens.position.z = -0.15;
    var tally = new THREE.Mesh(new THREE.SphereGeometry(0.012, 10, 8), new THREE.MeshBasicMaterial({ color: 0xff2a2a })); tally.position.set(0.05, 0.07, -0.08);
    var top = new THREE.Mesh(new THREE.BoxGeometry(0.03, 0.03, 0.12), dm); top.position.y = 0.075;
    var rod = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.012, 1, 8), dm); rod.position.y = -0.56;   // a stand: length set each frame
    [body, lens, tally, top, rod].forEach(function (m) { m.layers.set(PROP_LAYER); m.castShadow = true; prop.add(m); });
    var cam = new THREE.PerspectiveCamera(50, 16 / 9, 0.05, 800);
    cam.layers.enable(0); cam.layers.enable(AVATAR_LAYER); cam.layers.disable(PROP_LAYER);
    cam.position.z = -0.12; prop.add(cam);
    scene.add(prop);
    prop.position.set(3.5, 1.7, 7); prop.lookAt(0, 1.2, 0);
    return { prop: prop, cam: cam, rod: rod, mode: 'fixed', def: {}, held: [], target: null, t0: Date.now() };
  })();
  function aimDirector(target) { var p = director.prop.position, m = new M4().lookAt(p, target, new V3(0, 1, 0)); director.prop.quaternion.setFromRotationMatrix(m); }
  function directorTarget(t) {
    if (Array.isArray(t)) return new V3(+t[0] || 0, +t[1] || 0, +t[2] || 0);
    if (t === 'user' || t === 'me' || !t) { var h = headPose(); return h.pos.clone().add(new V3(0, -0.35, 0)); }
    var o = objects[t]; if (o) { var b = new THREE.Box3().setFromObject(o.root); return b.getCenter(new V3()); }
    var mk = markerByLabel(t); if (mk) return new V3().fromArray(mk.pos).add(new V3(0, 0.8, 0));
    return new V3(0, 1, 0);
  }
  function THIRD_PERSON(d) {                       // behind you, a little to the side and above, looking where you look
    return { mode: 'follow', target: 'user', distance: 2.6, side: 0.45, rise: 0.35, fov: d && d.fov || null, third: true };
  }
  function applyDirectorDef(d) {
    director.def = d || {}; director.mode = d.mode || 'fixed'; director.t0 = Date.now();
    if (d.fov) director.cam.fov = +d.fov, director.cam.updateProjectionMatrix();
    if (Array.isArray(d.pos)) director.prop.position.fromArray(d.pos);
    if (Array.isArray(d.quat)) director.prop.quaternion.fromArray(d.quat).normalize();
    if (d.target != null && director.mode === 'fixed') aimDirector(directorTarget(d.target));
    note('Director: ' + director.mode + (d.target ? ' on ' + d.target : ''));
  }
  // the third-person camera: it follows your body from behind and picks its angle: of a few angles round you (straight
  // behind, a little to either side, further round, higher) the one that sees you without a wall or a column in the
  // way, keeping to the one it has unless another is clearly better; further back when you run, higher and further
  // when you fly, closer where it is tight. It frames you and where you look, turning smoothly
  var TP = { ang: 0, cand: 0, evalT: 0, pos: null, dist: null, q: new Q4() };
  function thirdPerson(h, d, dt) {
    var now = performance.now(), r = avatar.rig, fl = typeof myFly === 'function' && myFly();
    var chest = r && r.outer ? r.outer.position.clone().add(new V3(0, 1.3, 0)) : h.pos.clone().add(new V3(0, -0.35, 0));
    if (fl) chest.y = h.pos.y - 0.35;
    var byaw = r && r.yaw != null ? r.yaw : yawOf(h.quat), spd = r && r.vel ? r.vel.length() : 0;
    var D = Math.max(3.3, d.distance || 0) * (spd > 2.5 ? 1.2 : 1) * (fl ? 1.5 : 1), rise = fl ? 1.1 : 0.5;
    // the way the camera stands: it swings in behind you as you walk away (not when you walk towards it: then it
    // waits, and you come to it); standing, it comes round slowly
    if (TP.base == null || !TP.pos || TP.pos.distanceTo(chest) > 25) TP.base = byaw;
    var rel = Math.atan2(Math.sin(byaw - TP.base), Math.cos(byaw - TP.base));
    // (walking with the 3D mouse or a gamepad: you steer your body, so the camera stays right behind it, at once)
    var direct = (typeof SM !== 'undefined' && now - SM.at < 1500) || (typeof GP !== 'undefined' && GP.pad && now - GP.at < 1500);
    var lyaw = yawOf(h.quat), lrel = Math.atan2(Math.sin(lyaw - TP.base), Math.cos(lyaw - TP.base));   /* (3D mouse, gamepad, Camera mode: the camera stays behind where you look, not where the body turns) */
    if (direct || camMode) TP.base += lrel * Math.min(1, dt * 8); else TP.base += rel * Math.min(1, dt * (spd > 0.3 ? (Math.abs(rel) < 1.9 ? 1.6 : 0) : (Math.abs(rel) < 1.9 ? 0.9 : 0.35)));
    var wc = walkConf(), ms = wc ? walkMeshList(wc, now) : [];
    var spot = function (a, dist) { var yw = TP.base + a; return chest.clone().add(new V3(Math.sin(yw) * dist, rise, Math.cos(yw) * dist)); };   // (behind: +z of where the body faces)
    if (!TP.portT || now - TP.portT > 500) {         // (the portals here: the camera never looks through one)
      TP.portT = now; TP.ports = portalsHere().map(function (pg) { return { c: pg.getWorldPosition(new V3()), n: new V3(0, 0, 1).applyQuaternion(pg.getWorldQuaternion(new Q4())), R: (pg.userData.portal.R || 1.2) * 1.5 }; });
    }
    var clear = function (p, wallOnly) {             // how far the camera can be along that line before something is in the way
      var to = p.clone().sub(chest), L = to.length(); to.normalize(); var lim = L;
      if (ms.length) { var hb = walkHit(chest, to, L + 0.35, ms); if (hb) lim = Math.max(0.35, hb.distance - 0.35); }
      if (wallOnly) return lim;
      (TP.ports || []).forEach(function (P) {        // (a portal: the camera stays on your side of it, the portal behind the camera)
        var dn = to.dot(P.n); if (Math.abs(dn) < 1e-4) return;
        var t = P.c.clone().sub(chest).dot(P.n) / dn; if (t <= 0 || t > L + 0.8) return;
        if (chest.clone().addScaledVector(to, t).distanceTo(P.c) < P.R) lim = Math.min(lim, Math.max(0.35, t - 0.7));
      });
      return lim;
    };
    if (now - TP.evalT > 180) {                      // (a few times a second: which angle sees you best)
      TP.evalT = now; var best = null;
      [0, 0.4, -0.4, 0.85, -0.85, 1.35, -1.35, 2.2, -2.2].forEach(function (a) {
        var p = spot(a, D), L = p.distanceTo(chest), c = clear(p, true);   // (only walls count against an angle: coming closer before a portal is fine)
        var score = Math.abs(a) * (direct || camMode ? 3 : 0.9) + (L - c) * 1.6 + (c < 1.3 ? 4 : 0) + Math.abs(a - TP.cand) * 0.6;
        if (!best || score < best.s) best = { a: a, s: score };
      });
      TP.cand = best.a;
    }
    var da = Math.atan2(Math.sin(TP.cand - TP.ang), Math.cos(TP.cand - TP.ang)); TP.ang += da * Math.min(1, dt * 2.5);
    var want = spot(TP.ang, D), cd = clear(want), full = want.distanceTo(chest);
    var dist = Math.min(full, cd); TP.dist = TP.dist == null ? dist : TP.dist + (dist - TP.dist) * Math.min(1, dt * (dist < TP.dist ? 12 : 3));   // (in fast, out slowly)
    want = chest.clone().add(want.sub(chest).normalize().multiplyScalar(TP.dist));
    want.y += Math.max(0, D - TP.dist) * 0.4;      // (held in close: a little higher, to still see all of you)
    var snap = !TP.pos || TP.pos.distanceTo(want) > 25;
    if (snap) TP.pos = want.clone(); else TP.pos.lerp(want, Math.min(1, dt * 5));
    director.prop.position.copy(TP.pos);
    // what it looks at: you, and a little of where you look
    var aim = camMode ? h.pos.clone().addScaledVector(h.fwd, 30) : chest.clone().add(new V3(0, -0.2, 0)).addScaledVector(h.fwd, 1.4);   /* (Camera mode: it looks where you look, pitch too) */
    var q = new Q4().setFromRotationMatrix(new M4().lookAt(TP.pos, aim, new V3(0, 1, 0)));
    if (snap) director.prop.quaternion.copy(q); else director.prop.quaternion.slerp(q, Math.min(1, dt * 6));
  }
  function updateDirector(dt) {
    var d = director.def;
    if (director.held.length) return;
    if (director.mode === 'follow') {          // behind and beside you, looking at you (or at its target)
      var h = headPose(), f = h.fwd.clone().setY(0).normalize(), side = new V3(-f.z, 0, f.x);
      var want = h.pos.clone().addScaledVector(f, -(d.distance || 3.2)).addScaledVector(side, d.side != null ? +d.side : 1.4);
      want.y = d.height != null ? +d.height : h.pos.y + (d.rise != null ? +d.rise : 0.3);
      if (d.third) { thirdPerson(h, d, dt); } else {
        director.prop.position.lerp(want, Math.min(1, dt * 1.5));
        aimDirector(directorTarget(d.target || 'user'));
      }
    } else if (director.mode === 'orbit') {
      var c = directorTarget(d.target || 'user'), r = d.distance || 5, sp = (d.speed || 8) * C.DEG, a = (Date.now() - director.t0) / 1000 * sp;
      director.prop.position.set(c.x + Math.cos(a) * r, d.height != null ? +d.height : c.y + 1, c.z + Math.sin(a) * r);
      aimDirector(c);
    } else if (director.mode === 'look' && d.target) aimDirector(directorTarget(d.target));
    // its stand: upright, from the camera down to the floor
    var inv = director.prop.quaternion.clone().invert(), L = Math.max(0.05, director.prop.position.y - 0.06);
    director.rod.scale.y = L; director.rod.quaternion.copy(inv);
    director.rod.position.copy(new V3(0, -L / 2 - 0.06, 0).applyQuaternion(inv));
    director.rod.visible = director.mode === 'fixed' || director.mode === 'look';
  }
  // its picture: a second renderer on the page, and a monitor on your left wrist in VR
  var dirRenderer = (HOT && HOT.dirRenderer) || new THREE.WebGLRenderer({ antialias: true });
  dirRenderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
  dirRenderer.shadowMap.enabled = true; dirRenderer.toneMapping = THREE.ACESFilmicToneMapping;
  if ('outputColorSpace' in dirRenderer && THREE.SRGBColorSpace) dirRenderer.outputColorSpace = THREE.SRGBColorSpace;
  dirRenderer.domElement.style.cssText = 'width:100%;height:100%;display:block';
  dirBox.insertBefore(dirRenderer.domElement, dirBox.firstChild);
  var viewMode = 'director';   // the page without a headset: 'director' (third person, the default) or 'first' (your eyes); in a headset, always your eyes
  function viewCam() { if (REC && recCam) return recCam; return viewMode === 'director' && !xrOn() ? director.cam : camera; }
  var recCam = null;
  var dirRT = new THREE.WebGLRenderTarget(512, 288, { samples: 2 });
  if (THREE.SRGBColorSpace) dirRT.texture.colorSpace = THREE.SRGBColorSpace;
  var wrist = new THREE.Group();
  var screen = new THREE.Mesh(new THREE.PlaneGeometry(0.2, 0.1125), new THREE.MeshBasicMaterial({ map: dirRT.texture, toneMapped: false }));
  var frame = new THREE.Mesh(new THREE.PlaneGeometry(0.212, 0.1245), new THREE.MeshBasicMaterial({ color: 0x111318 })); frame.position.z = -0.001;
  wrist.add(frame); wrist.add(screen); wrist.visible = false;

  // ---------------------------------------------------------------- hands
  var SKIN = new THREE.MeshStandardMaterial({ color: 0xd9a98c, roughness: 0.65, metalness: 0, side: THREE.DoubleSide });
  var SKIN_HELD = new THREE.MeshStandardMaterial({ color: 0xa8c1ff, roughness: 0.5, emissive: 0x1a2a66, side: THREE.DoubleSide });
  // A hand in the controller's grip space (WebXR): origin in the fist, +X out of the back of the right hand, -Z
  // towards the thumb along the handle, fingers leaving the palm towards -Y and curling round the handle to -X.
  function makeHand(side) {
    var g = new THREE.Group(), s = side === 'left' ? -1 : 1;
    g.scale.set(s, 1, 1);
    var meshes = [];
    function part(geo, parent, pos) { var m = new THREE.Mesh(geo, SKIN); m.castShadow = true; if (pos) m.position.copy(pos); parent.add(m); meshes.push(m); return m; }
    var palm = part(new THREE.BoxGeometry(0.026, 0.09, 0.082), g, new V3(0.036, 0.024, 0.004));
    palm.rotation.z = 0.12;
    var wristM = part(new THREE.CylinderGeometry(0.026, 0.03, 0.05, 14), g, new V3(0.042, 0.088, 0.004));
    var fingers = [], defs = [[-0.028, [0.042, 0.026, 0.02]], [-0.009, [0.046, 0.029, 0.022]], [0.010, [0.043, 0.027, 0.021]], [0.028, [0.034, 0.021, 0.018]]];
    defs.forEach(function (fd) {
      var chain = [], parent = g, start = new V3(0.03, -0.022, fd[0]);
      fd[1].forEach(function (len, k) {
        var j = new THREE.Group(); j.position.copy(k === 0 ? start : new V3(0, -fd[1][k - 1], 0)); parent.add(j);
        var seg = part(new THREE.CylinderGeometry(0.0085 - k * 0.0009, 0.0092 - k * 0.0009, len, 10), j, new V3(0, -len / 2, 0));
        part(new THREE.SphereGeometry(0.0092 - k * 0.0009, 10, 8), j, null);
        chain.push(j); parent = j;
      });
      fingers.push(chain);
    });
    var thumb = [], tp = g, tlen = [0.036, 0.03, 0.024];
    tlen.forEach(function (len, k) {
      var j = new THREE.Group(); j.position.copy(k === 0 ? new V3(0.022, 0.03, -0.04) : new V3(0, -tlen[k - 1], 0)); tp.add(j);
      part(new THREE.CylinderGeometry(0.0095, 0.011, len, 10), j, new V3(0, -len / 2, 0));
      part(new THREE.SphereGeometry(0.011, 10, 8), j, null);
      thumb.push(j); tp = j;
    });
    thumb[0].rotation.set(0.9, 0, -0.5);
    return { group: g, fingers: fingers, thumb: thumb, meshes: meshes };
  }
  function poseHand(h, grip, trig, thumbDown, pointing) {
    h.fingers.forEach(function (ch, i) {
      var c = i === 0 ? (pointing ? 0.05 : trig) : grip;
      ch.forEach(function (j, k) { j.rotation.z = -(0.18 + c * [1.25, 1.35, 1.0][k]); });
    });
    h.thumb[1].rotation.z = -(0.15 + (thumbDown ? 0.7 : 0.1)); h.thumb[2].rotation.z = -(0.1 + (thumbDown ? 0.6 : 0.1));
  }
  function rayLine() {
    var g = new THREE.BufferGeometry().setFromPoints([new V3(0, 0, 0), new V3(0, 0, -1)]);
    var l = new THREE.Line(g, new THREE.LineBasicMaterial({ color: 0x9fb0ff, transparent: true, opacity: 0.55 }));
    l.scale.z = 5; return l;
  }
  function reticle() {
    var m = new THREE.Mesh(new THREE.RingGeometry(0.018, 0.026, 24), new THREE.MeshBasicMaterial({ color: 0xffffff, side: THREE.DoubleSide, depthTest: false, transparent: true }));
    m.renderOrder = 20; m.visible = false; scene.add(m); return m;
  }
  var hands = {};                    // 'left' | 'right' -> state
  var xrSources = (HOT && HOT.xrSources) || [null, null];   // the input source of each controller (kept across versions)
  for (var ci = 0; ci < 2; ci++) (function (i) {
    var ctrl = renderer.xr.getController(i), grip = renderer.xr.getControllerGrip(i), xhand = renderer.xr.getHand ? renderer.xr.getHand(i) : null;
    rig.add(ctrl); rig.add(grip); if (xhand) rig.add(xhand);
    // the trigger on a menu or the wrist panel: handled in the XR event itself, which the browser counts as a click
    // (so a VR button may start the session, which needs one)
    listen(ctrl, 'selectstart', function () {
      Object.keys(hands).forEach(function (k) {
        var h = hands[k]; if (h.index !== i || !h.connected) return;
        if (h.hit && h.hit.ui) { h.uiPress = performance.now(); uiClick(h.hit); }
      });
    });
    listen(ctrl, 'connected', function (e) {
      var src = e.data, side = src.handedness === 'left' ? 'left' : 'right'; xrSources[i] = src;
      var h = hands[side] = hands[side] || { side: side };
      h.index = i; h.src = src; h.ctrl = ctrl; h.grip = grip; h.xhand = xhand; h.connected = true;
      if (!h.model) h.model = makeHand(side);
      if (h.model.group.parent !== grip) grip.add(h.model.group);
      if (!h.ray) { h.ray = rayLine(); ctrl.add(h.ray); h.reticle = reticle(); }
      h.prev = h.prev || {}; h.held = null; h.joints = null;
      if (side === 'left' && wrist.parent !== grip) { wrist.visible = true; lastStat = ''; grip.add(wrist); wrist.position.set(-0.06, 0.1, 0); wrist.rotation.set(0, -Math.PI / 2, 0); }   // on the back of the left wrist
      note((side === 'left' ? 'Left' : 'Right') + (src.hand ? ' hand (tracked)' : ' controller') + ' connected');
    });
    listen(ctrl, 'disconnected', function (e) {
      xrSources[i] = null;
      Object.keys(hands).forEach(function (k) { var h = hands[k]; if (h.index === i) { if (h.held) releaseHand(h); h.connected = false; } });
    });
  })(ci);

  // ---------------------------------------------------------------- your avatar (a placeholder body)
  // the same body is used for the people in the room, so everybody looks the same from every point of view
  var AVATAR_BLUE = 0x3d5bd9;
  function buildBody(clothColor, layer) {        // layer: AVATAR_LAYER for your own (not seen from your eyes), else all
    var g = new THREE.Group(); scene.add(g);
    var body = new THREE.MeshStandardMaterial({ color: clothColor, roughness: 0.55 }), skin = new THREE.MeshStandardMaterial({ color: 0xd9a98c, roughness: 0.6 }), darkM = new THREE.MeshStandardMaterial({ color: 0x20232b, roughness: 0.4, metalness: 0.2 });
    function mesh(geo, mat) { var m = new THREE.Mesh(geo, mat); if (layer == null) m.layers.enableAll(); else m.layers.set(layer); m.castShadow = true; g.add(m); return m; }
    function bone(r, mat) { var m = mesh(new THREE.CylinderGeometry(r, r * 0.9, 1, 12), mat); return m; }
    function ball(r, mat) { return mesh(new THREE.SphereGeometry(r, 16, 12), mat); }
    var a = {
      head: ball(0.105, skin), visor: mesh(new THREE.BoxGeometry(0.17, 0.07, 0.07), darkM),
      neck: bone(0.04, skin), torso: mesh(new THREE.CapsuleGeometry ? new THREE.CapsuleGeometry(0.15, 0.32, 6, 16) : new THREE.CylinderGeometry(0.16, 0.14, 0.62, 16), body),
      pelvis: ball(0.14, darkM),
      uarm: [bone(0.042, body), bone(0.042, body)], larm: [bone(0.035, skin), bone(0.035, skin)], elbow: [ball(0.042, body), ball(0.042, body)],
      thigh: [bone(0.065, darkM), bone(0.065, darkM)], shin: [bone(0.05, darkM), bone(0.05, darkM)], knee: [ball(0.06, darkM), ball(0.06, darkM)],
      foot: [mesh(new THREE.BoxGeometry(0.1, 0.06, 0.24), darkM), mesh(new THREE.BoxGeometry(0.1, 0.06, 0.24), darkM)],
      fist: [ball(0.045, skin), ball(0.045, skin)],
      yaw: null, feet: null, step: [null, null], lastHips: null
    };
    a.group = g; return a;
  }
  var avatar = buildBody(AVATAR_BLUE, AVATAR_LAYER); avatar.group.name = 'avatar';
  var UP = new V3(0, 1, 0);
  function setBone(m, a, b) {
    var d = b.clone().sub(a), l = d.length(); if (l < 1e-5) { m.visible = false; return; }
    m.visible = true; m.position.copy(a).addScaledVector(d, 0.5); m.quaternion.setFromUnitVectors(UP, d.divideScalar(l)); m.scale.set(1, l, 1);
  }
  function ik2(A, T, l1, l2, pole) {           // the middle joint of a two-bone limb from A towards T, bent towards pole
    var d = T.clone().sub(A), dist = Math.min(Math.max(d.length(), 1e-4), l1 + l2 - 1e-4), dir = d.normalize();
    var a = (l1 * l1 - l2 * l2 + dist * dist) / (2 * dist), h = Math.sqrt(Math.max(l1 * l1 - a * a, 0));
    var pd = pole.clone().sub(A); pd.addScaledVector(dir, -pd.dot(dir)); if (pd.lengthSq() < 1e-8) pd.set(0, -1, 0); pd.normalize();
    return { joint: A.clone().addScaledVector(dir, a).addScaledVector(pd, h), end: A.clone().addScaledVector(dir, dist) };
  }
  // pose a body from the head (position, rotation) and the hands (world positions, or null: by the sides)
  function poseBody(a, headPos, headQuat, handT, showFist, dt) {
    var hfwd = new V3(0, 0, -1).applyQuaternion(headQuat), hy = yawOf(headQuat);
    if (a.yaw == null) a.yaw = hy;
    var dy = Math.atan2(Math.sin(hy - a.yaw), Math.cos(hy - a.yaw));
    a.yaw += dy * Math.min(1, dt * (Math.abs(dy) > 0.6 ? 6 : 1.5));      // the body turns after the head
    var fwd = new V3(-Math.sin(a.yaw), 0, -Math.cos(a.yaw)), right = new V3(-fwd.z, 0, fwd.x);
    var head = headPos.clone().addScaledVector(hfwd, -0.06);
    a.head.position.copy(head); a.head.quaternion.copy(headQuat);
    a.visor.position.copy(head).add(new V3(0, 0.01, -0.085).applyQuaternion(headQuat)); a.visor.quaternion.copy(headQuat);
    var neckTop = head.clone().add(new V3(0, -0.09, 0)), neckBase = head.clone().add(new V3(0, -0.2, 0)).addScaledVector(fwd, -0.03);
    setBone(a.neck, neckBase, neckTop);
    var hips = neckBase.clone().add(new V3(0, -0.6, 0)).addScaledVector(fwd, -0.02);
    var legLen = 0.9; if (hips.y > legLen + 0.06) hips.y = legLen + 0.06;
    a.torso.position.copy(neckBase).lerp(hips, 0.5); a.torso.quaternion.setFromUnitVectors(UP, neckBase.clone().sub(hips).normalize());
    a.torso.quaternion.multiply(new Q4().setFromAxisAngle(UP, a.yaw));
    a.pelvis.position.copy(hips);
    [-1, 1].forEach(function (s, k) {
      var sh = neckBase.clone().add(new V3(0, -0.04, 0)).addScaledVector(right, 0.19 * s);
      var target = handT[k] ? handT[k].clone() : hips.clone().addScaledVector(right, 0.24 * s).add(new V3(0, 0.02, 0)).addScaledVector(fwd, 0.05);
      var pole = sh.clone().addScaledVector(right, 0.35 * s).add(new V3(0, -0.5, 0)).addScaledVector(fwd, -0.4);
      var r = ik2(sh, target, 0.3, 0.29, pole);
      setBone(a.uarm[k], sh, r.joint); setBone(a.larm[k], r.joint, r.end); a.elbow[k].position.copy(r.joint);
      a.fist[k].position.copy(r.end); a.fist[k].visible = showFist[k];
      // feet: planted until the hips leave them, then a step
      var hipJ = hips.clone().addScaledVector(right, 0.1 * s), home = new V3(hipJ.x, 0, hipJ.z).addScaledVector(fwd, 0.03);
      if (!a.feet) a.feet = [null, null];
      if (!a.feet[k] || a.feet[k].distanceTo(home) > 3) { a.feet[k] = home.clone(); a.step[k] = null; }
      var st = a.step[k];
      if (!st && a.feet[k].distanceTo(home) > 0.28 && !a.step[1 - k]) { a.step[k] = st = { from: a.feet[k].clone(), to: home.clone().addScaledVector(home.clone().sub(a.feet[k]).setY(0).normalize(), 0.1), t: 0 }; }
      var foot = a.feet[k].clone();
      if (st) {
        st.t += dt / 0.28; var u = Math.min(1, st.t);
        foot = st.from.clone().lerp(st.to, u); foot.y = Math.sin(u * Math.PI) * 0.09;
        if (u >= 1) { a.feet[k] = st.to.clone(); a.step[k] = null; }
      }
      var ankle = foot.clone().add(new V3(0, 0.07, 0));
      var leg = ik2(hipJ, ankle, 0.45, 0.43, hipJ.clone().addScaledVector(fwd, 0.8).add(new V3(0, -0.4, 0)));
      setBone(a.thigh[k], hipJ, leg.joint); setBone(a.shin[k], leg.joint, leg.end); a.knee[k].position.copy(leg.joint);
      a.foot[k].position.copy(leg.end).add(new V3(0, -0.04, 0)).addScaledVector(fwd, 0.05); a.foot[k].quaternion.setFromAxisAngle(UP, a.yaw);
    });
  }
  function myAir() { return walk.climb || flying() ? false : walkConf() ? !(walk.fall === 0 && walk.vy === 0) : (walk.vy !== 0 || rig.position.y > 0.001); }   // (your feet off the ground: a jump, a fall)
  // the head your body shows: yours; in the director's view (third person, no headset) level, looking where you
  // face (you watch from the director's camera there, so where your own eyes point up or down is not a look)
  function bodyHeadQuat(q) {
    if (xrOn() || !(viewMode === 'director' && director.def && director.def.third)) return q;
    var e = new THREE.Euler().setFromQuaternion(q, 'YXZ'); return new Q4().setFromEuler(new THREE.Euler(0, e.y, 0, 'YXZ'));
  }
  function updateAvatar(dt) {
    var hp = headPose(); hp.quat = bodyHeadQuat(hp.quat); var handT = [null, null], fist = [true, true];
    ['left', 'right'].forEach(function (side, k) {
      var h = hands[side];
      if (h && h.connected && xrOn()) { var t = new V3(); h.grip.getWorldPosition(t); var gq = new Q4(); h.grip.getWorldQuaternion(gq); handT[k] = t.add(new V3(0, 0.07, 0.01).applyQuaternion(gq)); fist[k] = false; }
    });
    var myFile = myAvatarFile(), tpl = rigTemplate(myFile);
    if (tpl && (!avatar.rig || avatar.rig.tpl !== tpl || avatar.rig.gen !== tpl.gen)) { var nr = makeRig(AVATAR_LAYER, myFile); if (nr) { disposeRig(avatar.rig); avatar.rig = nr; avatar.rigFade = {}; } }
    if (avatar.rig) {                              // the rigged body: the placeholder hides
      var hq2 = [null, null];
      ['left', 'right'].forEach(function (side, k) { var h = hands[side]; if (handT[k] && h) { hq2[k] = new Q4(); h.grip.getWorldQuaternion(hq2[k]); } });
      avatar.rig.sitPose = sit && avatar.rig.mixer ? sitPoseFor(sit.s, sit.ph, sit.t, avatar.rig) : null;
      try { poseRig(avatar.rig, hp.pos, hp.quat, handT, hq2, sit ? sit.s.floor : rig.position.y, dt, myAir(), myClimb(), myFly()); } catch (e) { note('Avatar: ' + (e.message || e)); if (avatar.rig.tpl) { avatar.rig.tpl.failed = avatar.rig.tpl.id; avatar.rig.tpl.gltf = null; } disposeRig(avatar.rig); avatar.rig = null; }
      avatar.group.visible = false;
      if (avatar.rig) fadeGroup(avatar.rig.outer, (camMode || REC) ? 0 : myFade, avatar.rigFade);
      return;
    }
    avatar.group.visible = false;                // (no stand-in figure while the body loads: it appears when it is there)
  }
  // ---------------------------------------------------------------- people's bodies: rigged characters from the assets
  // (a Mixamo skeleton). Everyone picks theirs (the gear: "Your body"): the knight in models/, and any model put in
  // avatars/ (avatars/avatars.json may give them names and credits). Each body is moved from where the head is (and
  // the hands, in a headset) and animated with the motion-capture clips in animations/ (see the animator below);
  // without clips, a drawn gait. Every person gets their own copy (one picture of the textures)
  var rigTs = {};                                // the loaded bodies, by file: { id, gltf, gen, B, bakes }
  var RIG_FILES = ['models/avatar.glb', 'models/knight.glb', 'models/medieval_knight__sculpture__game_ready.glb', 'models/Medieval Knight.glb'];
  var avatarMeta = {}, avatarMetaId = null, myAvatar = null;
  // (kept per person: the host, each guest by name; and per tab, so a host and a guest in the same browser each
  // get their own body back after a refresh)
  var AV_KEY = 'holodeck.avatar.' + (GUEST ? 'guest.' + String(GUEST.name || GUEST.label || 'guest').toLowerCase() : 'host');
  // (and handed over to a new version of the Holodeck, and kept for the host with the world and place in its saved
  // state, where the browser's storage may not last)
  myAvatar = (hotState && hotState.myAvatar) || null;
  if (!myAvatar) try { myAvatar = sessionStorage.getItem(AV_KEY) || null; } catch (e) { }
  if (!myAvatar && !GUEST && saved.avatar) myAvatar = saved.avatar;
  if (!myAvatar) try { myAvatar = localStorage.getItem(AV_KEY) || (GUEST ? null : localStorage.getItem('holodeck.avatar')) || null; } catch (e) { }
  function avatarFiles() {                       // the bodies there are (file names)
    var out = [], seen = {};
    RIG_FILES.forEach(function (n) { var a = ctx.assets.find(n); if (a && !seen[a.name]) { seen[a.name] = 1; out.push(a.name); } });
    ctx.assets.list().forEach(function (a) { if (/^avatars\/.+\.(glb|gltf|fbx)$/i.test(a.name) && !seen[a.name]) { seen[a.name] = 1; out.push(a.name); } });
    Object.keys(avatarMeta).forEach(function (f) { var a = ctx.assets.find(f); if (a && !seen[a.name]) { seen[a.name] = 1; out.push(a.name); } });
    return out.filter(function (f) { return !avatarReserved(f); });   // (the speakers' bodies are theirs: nobody else picks them)   // (and any model avatars.json names, wherever it is)
    return out;
  }
  var avatarStyleKey = null;
  function loadAvatarMeta() {
    var a = ctx.assets.find('avatars/avatars.json'); if (!a || a.id === avatarMetaId) return; avatarMetaId = a.id;
    ctx.assets.json(a).then(function (d) {
      avatarMeta = {}; (Array.isArray(d) ? d : (d && d.avatars) || []).forEach(function (e) { if (e && e.file) avatarMeta[e.file] = e; });
      if (setPanel && setPanel.style.display !== 'none') drawSettings();
      if (typeof picker !== 'undefined' && picker.el) pickLabels();
      Object.keys(rigTs).forEach(function (f) { bodyMaterials(rigTs[f]); bodyShine(rigTs[f]); });
      // (the clips are fitted to the bodies again only if a body's style of motion changed: that takes a moment)
      var sk = JSON.stringify(Object.keys(avatarMeta).sort().map(function (f) { return [f, avatarMeta[f].anims || avatarMeta[f].style || '']; }));
      if (typeof anim !== 'undefined' && avatarStyleKey !== null && sk !== avatarStyleKey) anim.gen++;
      avatarStyleKey = sk;
    }, function () { note('avatars/avatars.json: not valid JSON'); });
  }
  on('assets', loadAvatarMeta); later(loadAvatarMeta, 900);
  // the bodies avatars.json marks "reserved": not in anyone's choice of body (a person who had one gets the default)
  function avatarReserved(f) { return !!(avatarMeta[f] && avatarMeta[f].reserved); }
  function avatarLabel(f) {
    var m = avatarMeta[f]; if (m && m.name) return m.name;
    return String(f).replace(/^.*\//, '').replace(/\.(glb|gltf|fbx)$/i, '').replace(/__.*$/, '').replace(/[_-]+/g, ' ').trim().replace(/\b\w/g, function (c) { return c.toUpperCase(); });
  }
  function defaultAvatar(list) {
    list = list || avatarFiles();
    var d = list.filter(function (f) { return avatarMeta[f] && avatarMeta[f]['default']; })[0];
    return d || list[0] || null;
  }
  function avatarFor(want) { var l = avatarFiles(); return want && l.indexOf(want) >= 0 ? want : defaultAvatar(l); }
  function myAvatarFile() { return avatarFor(myAvatar); }
  function setMyAvatar(f) { myAvatar = f; try { sessionStorage.setItem(AV_KEY, f); } catch (e) { } try { localStorage.setItem(AV_KEY, f); } catch (e) { } if (!GUEST) { saved.avatar = f; saveSoon(); } note('Your body: ' + avatarLabel(f)); }
  // a body's file, counted as it comes (the selector shows how far: prog, 0 to 1, on the object given)
  function bodyBuffer(a, p) {
    p.prog = 0;
    if (typeof ctx.assets.url !== 'function' || !window.fetch || bodyBuffer.noFetch) return ctx.assets.buffer(a);
    return ctx.assets.url(a).then(function (url) { return fetch(url); }).then(function (r) {
      if (!r.ok || !r.body || !r.body.getReader) throw new Error('no stream');
      var total = +r.headers.get('content-length') || +a.size || 0, got = 0, parts = [], rd = r.body.getReader();
      return (function pump() {
        return rd.read().then(function (x) {
          if (x.done) { var out = new Uint8Array(got), o = 0; parts.forEach(function (q) { out.set(q, o); o += q.length; }); p.prog = 1; return out.buffer; }
          parts.push(x.value); got += x.value.length; if (total) p.prog = Math.min(0.99, got / total); return pump();
        });
      })();
    }).catch(function () { bodyBuffer.noFetch = true; p.prog = 0; return ctx.assets.buffer(a); });
  }
  // ---- a face for a body without one: shape keys made here, on the mesh's own points (Mixamo "Ch" characters: the face, the
  // eyes and the eyelashes are meshes of their own, in centimetres, y up, z forward). jawOpen: the lower lip, the chin and the
  // lower half of the mouth's inside swing down about a hinge below the ears, fading out over the cheeks and to nothing at the
  // neck's seam; blinkL/R: each upper lid swept down over its eyeball (and its lashes with it); lookL/R/U/D: each eyeball turned
  // about its own centre; smile: the mouth's corners up and back a little
  function faceRig(T, face, eye, lash, P) {
    P = P || {};
    var V = function (a, i) { return new T.Vector3(a.getX(i), a.getY(i), a.getZ(i)); };
    var fp = face.attributes.position, ep = eye.attributes.position, lp = lash ? lash.attributes.position : null;
    function sm(a, b, x) { var t = Math.max(0, Math.min(1, (x - a) / (b - a))); return t * t * (3 - 2 * t); }
    // the face's open edges: the neck seam (the lowest loop) and the two eye openings
    var key = function (v) { return Math.round(v.x * 1e3) + ',' + Math.round(v.y * 1e3) + ',' + Math.round(v.z * 1e3); };
    var wid = [], ids = {}, n = 0, i, k;
    for (i = 0; i < fp.count; i++) { k = key(V(fp, i)); if (ids[k] == null) ids[k] = n++; wid.push(ids[k]); }
    var idx = face.index.array, edges = {};
    for (i = 0; i < idx.length; i += 3) for (k = 0; k < 3; k++) { var a = wid[idx[i + k]], b = wid[idx[i + (k + 1) % 3]], ek = a < b ? a + '_' + b : b + '_' + a; edges[ek] = (edges[ek] || 0) + 1; }
    var onEdge = {}; Object.keys(edges).forEach(function (ek) { if (edges[ek] === 1) ek.split('_').forEach(function (x) { onEdge[x] = true; }); });
    var neck = [], rimL = [], rimR = [];
    for (i = 0; i < fp.count; i++) if (onEdge[wid[i]]) { var v = V(fp, i); if (v.y < 158) neck.push(v); else if (v.y > 163 && Math.abs(v.x) < 6) (v.x > 0 ? rimL : rimR).push(v); }
    // each eyeball: its centre (a sphere through its points, by least squares) and radius
    function sphere(pts) {
      var c = new T.Vector3(); pts.forEach(function (p) { c.add(p); }); c.divideScalar(pts.length);
      for (var it = 0; it < 60; it++) {                      // (a few rounds of moving the centre to make the radii agree)
        var r = 0; pts.forEach(function (p) { r += p.distanceTo(c); }); r /= pts.length;
        var g = new T.Vector3(); pts.forEach(function (p) { var d = p.distanceTo(c); g.add(p.clone().sub(c).multiplyScalar((d - r) / Math.max(d, 1e-6))); });
        c.addScaledVector(g, 1 / pts.length);
      }
      var rr = 0; pts.forEach(function (p) { rr += p.distanceTo(c); }); return { c: c, r: rr / pts.length };
    }
    var eL = [], eR = []; for (i = 0; i < ep.count; i++) { var q = V(ep, i); (q.x > 0 ? eL : eR).push(q); }
    var SL = sphere(eL), SR = sphere(eR);
    // the mouth's seam: the front points along the lips' line (where the most points share one height)
    var hist = {}; for (i = 0; i < fp.count; i++) { var m = V(fp, i); if (Math.abs(m.x) < 2.5 && m.z > 7 && m.y > 156 && m.y < 162) { var hk = m.y.toFixed(1); hist[hk] = (hist[hk] || 0) + 1; } }
    var seamY = +Object.keys(hist).sort(function (x, y) { return hist[y] - hist[x]; })[0];
    var corner = 0; for (i = 0; i < fp.count; i++) { var s2 = V(fp, i); if (Math.abs(s2.y - seamY) < 0.12 && s2.z > 5.5) corner = Math.max(corner, Math.abs(s2.x)); }
    var hinge = new T.Vector3(0, P.hingeY || seamY + 2.8, P.hingeZ || -2.0), JAW = (P.jaw || 11) * Math.PI / 180;
    // the lips are joined by shared points over most of the mouth: the face is cut along the lips' line (each point the two
    // lips share there gets a second copy, for the lower lip's triangles), all but the last few millimetres at each corner
    // (the cut stops where the inside of the mouth ends, so the open mouth always shows its inside, never the head's)
    var cavX = 0; for (i = 0; i < fp.count; i++) { var cv = V(fp, i); if (cv.z < 6.0 && cv.z > 3.0 && Math.abs(cv.y - seamY) < 1.0 && Math.abs(cv.x) < corner) cavX = Math.max(cavX, Math.abs(cv.x)); }
    var lowerLip = {}, cutTo = Math.min(corner - (P.cornerKeep || 0.3), (cavX || corner) - (P.cutBack || 0.65)), ia = face.index.array, tri = ia.length / 3, lowTri = new Uint8Array(tri), touch = {};
    // which lip each triangle by the mouth belongs to: both lips grow over the surface from where each is sure (well above
    // or below the lips' line), always across the gentlest bend first, so they meet where the surface folds sharpest: the
    // line where the lips touch, even on their insides, where both lie at the same height
    var tN = [], tC = [], inLip = new Uint8Array(tri), eT = {};
    for (i = 0; i < tri; i++) {
      var A0 = V(fp, ia[i * 3]), B0 = V(fp, ia[i * 3 + 1]), C0 = V(fp, ia[i * 3 + 2]);
      tN.push(B0.clone().sub(A0).cross(C0.clone().sub(A0)).normalize()); var c0 = A0.add(B0).add(C0).divideScalar(3); tC.push(c0);
      inLip[i] = Math.abs(c0.x) < cutTo && c0.z > 5.0 && Math.abs(c0.y - seamY) < 1.2 ? 1 : 0;
      for (k = 0; k < 3; k++) { var wa = wid[ia[i * 3 + k]], wb2 = wid[ia[i * 3 + (k + 1) % 3]], ekk = wa < wb2 ? wa + '_' + wb2 : wb2 + '_' + wa; (eT[ekk] = eT[ekk] || []).push(i); }
    }
    var tAdj = []; for (i = 0; i < tri; i++) tAdj.push([]);
    Object.keys(eT).forEach(function (ekk) { var L2 = eT[ekk]; for (var x1 = 0; x1 < L2.length; x1++) for (var x2 = 0; x2 < L2.length; x2++) if (x1 !== x2) tAdj[L2[x1]].push(L2[x2]); });
    var hq = [];
    function hpush(it) { hq.push(it); var c = hq.length - 1; while (c > 0) { var pa = (c - 1) >> 1; if (hq[pa][0] <= hq[c][0]) break; var t = hq[pa]; hq[pa] = hq[c]; hq[c] = t; c = pa; } }
    function hpop() { var top = hq[0], last = hq.pop(); if (hq.length) { hq[0] = last; var c = 0; for (;;) { var l = 2 * c + 1, r = l + 1, m = c; if (l < hq.length && hq[l][0] < hq[m][0]) m = l; if (r < hq.length && hq[r][0] < hq[m][0]) m = r; if (m === c) break; var t = hq[m]; hq[m] = hq[c]; hq[c] = t; c = m; } } return top; }
    for (i = 0; i < tri; i++) if (inLip[i] && Math.abs(tC[i].y - seamY) > 0.55) { lowTri[i] = tC[i].y < seamY ? 1 : 2; tAdj[i].forEach(function (j) { if (inLip[j]) hpush([1 - tN[i].dot(tN[j]), j, lowTri[i]]); }); }
    function wrongSide(j, lab) { var dyc = tC[j].y - seamY; return (lab === 2 && dyc < -0.08) || (lab === 1 && dyc > 0.08) ? 1.5 : 0; }   // (a lip reaching across the lips' line: only if nothing else takes it)
    while (hq.length) { var hh = hpop(), tj = hh[1]; if (lowTri[tj]) continue; lowTri[tj] = hh[2]; tAdj[tj].forEach(function (j) { if (inLip[j] && !lowTri[j]) hpush([hh[0] * 0.25 + (1 - tN[tj].dot(tN[j])) + wrongSide(j, hh[2]), j, hh[2]]); }); }
    for (i = 0; i < tri; i++) if (lowTri[i]) for (k = 0; k < 3; k++) { var vi = ia[i * 3 + k]; touch[vi] = (touch[vi] || 0) | lowTri[i]; }
    for (i = 0; i < tri; i++) if (!lowTri[i]) for (k = 0; k < 3; k++) touch[ia[i * 3 + k]] = (touch[ia[i * 3 + k]] || 0) | 4;   // (a point also on the rest of the face: the cut ends before it, so nothing tears at its ends)
    var dup = {}, extra = [];
    Object.keys(touch).forEach(function (vk) { if (touch[vk] === 3) { dup[vk] = fp.count + extra.length; extra.push(+vk); } });
    if (extra.length) {
      Object.keys(face.attributes).forEach(function (nm) {           // (every attribute: the copies appended)
        var at = face.attributes[nm], is = at.itemSize, src = at.array, arr = new src.constructor((at.count + extra.length) * is);
        arr.set(src); extra.forEach(function (o, e) { for (var c = 0; c < is; c++) arr[(at.count + e) * is + c] = src[o * is + c]; });
        face.setAttribute(nm, new T.BufferAttribute(arr, is, at.normalized));
      });
      for (i = 0; i < tri; i++) if (lowTri[i] === 1) for (k = 0; k < 3; k++) { var dv = dup[ia[i * 3 + k]]; if (dv != null) ia[i * 3 + k] = dv; }
      face.index.needsUpdate = true; face.computeBoundingSphere();
      extra.forEach(function (o, e) { lowerLip[fp.count + e] = true; });
      fp = face.attributes.position;
    }
    var cutEnd0 = 0; extra.forEach(function (o) { cutEnd0 = Math.max(cutEnd0, Math.abs(fp.getX(o))); });   // (where the cut really ends)
    // which points belong only to the lower lip's triangles there (they go with the jaw whole)
    var lowOnly = {}; for (i = 0; i < tri; i++) if (lowTri[i] === 1) for (k = 0; k < 3; k++) lowOnly[ia[i * 3 + k]] = true;
    for (i = 0; i < tri; i++) if (lowTri[i] === 2) for (k = 0; k < 3; k++) delete lowOnly[ia[i * 3 + k]];
    // near the mouth the jaw's share goes by the distance over the face (after the cut) to the upper and the lower lip:
    // the lips themselves all or nothing, the inside of the mouth stretched evenly between them, no stray points
    var adj = []; for (i = 0; i < fp.count; i++) adj.push([]);
    for (i = 0; i < ia.length; i += 3) for (k = 0; k < 3; k++) { var e0 = ia[i + k], e1 = ia[i + (k + 1) % 3]; adj[e0].push(e1); adj[e1].push(e0); }
    function inBox(j) { var q = V(fp, j); return Math.abs(q.x) < corner + 0.6 && Math.abs(q.y - seamY) < 3.2 && q.z < 9.5; }
    function geo(seeds) {
      var D = new Float64Array(fp.count).fill(1e9), heap = [];
      function push(j, d) { heap.push([d, j]); var c = heap.length - 1; while (c > 0) { var pa = (c - 1) >> 1; if (heap[pa][0] <= heap[c][0]) break; var t = heap[pa]; heap[pa] = heap[c]; heap[c] = t; c = pa; } }
      function pop() { var top = heap[0], last = heap.pop(); if (heap.length) { heap[0] = last; var c = 0; for (;;) { var l = 2 * c + 1, r = l + 1, m = c; if (l < heap.length && heap[l][0] < heap[m][0]) m = l; if (r < heap.length && heap[r][0] < heap[m][0]) m = r; if (m === c) break; var t = heap[m]; heap[m] = heap[c]; heap[c] = t; c = m; } } return top; }
      seeds.forEach(function (j) { D[j] = 0; push(j, 0); });
      while (heap.length) { var h = pop(), j = h[1]; if (h[0] > D[j]) continue; var pj = V(fp, j);
        adj[j].forEach(function (n2) { if (!inBox(n2)) return; var nd = D[j] + pj.distanceTo(V(fp, n2)); if (nd < D[n2] - 1e-9) { D[n2] = nd; push(n2, nd); } }); }
      return D;
    }
    var upSeeds = extra.slice(), loSeeds = extra.map(function (o, e) { return fp.count - extra.length + e; });
    var dUp = geo(upSeeds), dLo = geo(loSeeds);
    var fn = face.attributes.normal, fuv = face.attributes.uv;
    // the mouth's inside (and teeth), where it is a piece of its own: its lower half goes with the jaw, less toward the
    // corners (where the lips hardly open), so it never shows through the cheeks
    var tpar = new Int32Array(fp.count); for (i = 0; i < fp.count; i++) tpar[i] = i;
    var tf = function (x) { while (tpar[x] !== x) { tpar[x] = tpar[tpar[x]]; x = tpar[x]; } return x; };
    for (i = 0; i < ia.length; i += 3) { tpar[tf(ia[i])] = tf(ia[i + 1]); tpar[tf(ia[i + 1])] = tf(ia[i + 2]); }
    var tsz = {}, tout = {}; for (i = 0; i < fp.count; i++) { var tr = tf(i), tv = V(fp, i); tsz[tr] = (tsz[tr] || 0) + 1; if (Math.abs(tv.x) > corner || Math.abs(tv.y - seamY) > 3) tout[tr] = true; }
    var teeth = new Uint8Array(fp.count); for (i = 0; i < fp.count; i++) { var tr2 = tf(i); if (tsz[tr2] > 20 && tsz[tr2] < 1500 && !tout[tr2]) teeth[i] = 1; }
    var jaw = [], smile = [], bL = [], bR = [];
    function rotX(p, c, ang) { var y = p.y - c.y, z = p.z - c.z, cs = Math.cos(ang), sn = Math.sin(ang); return new T.Vector3(p.x, c.y + y * cs - z * sn, c.z + y * sn + z * cs); }
    function rotY(p, c, ang) { var x = p.x - c.x, z = p.z - c.z, cs = Math.cos(ang), sn = Math.sin(ang); return new T.Vector3(c.x + x * cs + z * sn, p.y, c.z - x * sn + z * cs); }
    function nearest(p, list) { var d = 1e9; list.forEach(function (q) { d = Math.min(d, p.distanceTo(q)); }); return d; }
    // the lids: each point of an eye's opening, whether it is the upper lid's, and how far it must turn about the eye's
    // centre to meet the lower edge at its own place across the eye (so the lid closes all along, corners too)
    function rimInfo(rim, S) {
      return rim.map(function (p) {
        var a0 = Math.atan2(p.y - S.c.y, p.z - S.c.z), top = -1e9, bot = 1e9;
        rim.forEach(function (q) { if (Math.abs(q.x - p.x) > 0.3) return; var aq = Math.atan2(q.y - S.c.y, q.z - S.c.z); top = Math.max(top, aq); bot = Math.min(bot, aq); });
        var upper = a0 > (top + bot) / 2 + 0.02; return { p: p, upper: upper, turn: upper ? (a0 - bot) * 1.02 : 0 };
      });
    }
    var infL = rimInfo(rimL, SL), infR = rimInfo(rimR, SR);
    function nearRim(p, inf) { var best = null, bd = 1e9; inf.forEach(function (r) { var d = p.distanceTo(r.p); if (d < bd) { bd = d; best = r; } }); return { r: best, d: bd }; }
    var turnL = 0, turnR = 0; infL.forEach(function (r) { turnL = Math.max(turnL, r.turn); }); infR.forEach(function (r) { turnR = Math.max(turnR, r.turn); });
    var Wj = new Float32Array(fp.count), fixJ = new Uint8Array(fp.count);
    for (i = 0; i < fp.count; i++) {
      var p = V(fp, i), ax = Math.abs(p.x);
      // the jaw: below the lips' line (lower toward the sides), the cheeks less, nothing at the neck seam
      var line = seamY - 0.55 * Math.max(0, ax - corner) - 0.02;
      var wy = sm(0, 0.12 + 0.9 * sm(corner - 0.6, corner + 1.0, ax), line - p.y);   // (softer past the corners: the cheeks stretch)
      var inside = fuv ? fuv.getX(i) > 0.9 && fuv.getY(i) > 0.9 && ax < corner + 0.2 : p.z < 6.8 && ax < corner + 0.2;   // (the inside of the mouth: its own corner of the picture (Mixamo's faces), else behind the lips)
      if (inBox(i) && dUp[i] < 1e8 && dLo[i] < 1e8 && (inside || Math.min(dUp[i], dLo[i]) < 0.2)) wy = dUp[i] / (dUp[i] + dLo[i] + 1e-6);
      else if (lowerLip[i] || lowOnly[i]) wy = 1;
      // (near the lips the opening narrows toward the corners, so the mouth opens round, not as a slot)
      var nearLip = 1 - sm(0.4, 2.0, seamY - p.y), taper = 1 - sm(0.2 * (cutEnd0 || cutTo), (cutEnd0 || cutTo) + 0.05, ax);   // (nothing at the cut's very ends: the lips stay joined there)
      wy *= 1 - nearLip * (1 - taper) * 0.85;
      var w = wy * (1 - 0.75 * sm(5.5, 8.5, ax)) * sm(0, 2.2, nearest(p, neck)) * sm(-1.0, 2.5, p.z);   // (the back of the head stays)
      if (teeth[i]) w = (1 - sm(seamY - 0.7, seamY + 0.3, p.y)) * (1 - sm(0.1 * (cutEnd0 || cutTo), (cutEnd0 || cutTo) * 0.8, ax)) * sm(-1.0, 2.5, p.z);   // (the mouth's own inside, a piece of its own: its lower half with the jaw, smoothly)
      Wj[i] = w;
      if (teeth[i]) { fixJ[i] = 1; }
      else if (inside) { Wj[i] = w * (1 - sm(0.1 * (cutEnd0 || cutTo), (cutEnd0 || cutTo) * 0.7, ax)); fixJ[i] = 1; }   // (the mouth's inside: still at the corners, so it never shows past them)
      else if (inBox(i) && !inside && (lowerLip[i] || lowOnly[i] || (Math.abs(p.y - seamY) < 0.6 && ax < corner + 0.2 && p.z > 5))) fixJ[i] = 1;   // (the lips: as worked out)
      else if ((p.y > seamY + 0.25 && ax < corner + 0.8) || p.y > seamY + 2.5 || nearest(p, neck) < 0.25 || p.z < -1) { fixJ[i] = 1; Wj[i] = 0; }   // (the upper lip, the face above, the neck's seam: still)
      // the smile: the corners up and back, falling off within 1.6 cm of each corner
      // (the corners most, fading over 2.6 cm; the lips a little, stretched sideways and up; the cheeks lifted under the eyes)
      var dc = Math.hypot(ax - corner, (p.y - seamY) * 1.2), ws = (1 - sm(0.1, 2.6, dc)) * sm(4.5, 6.5, p.z) * sm(-0.5, 0.5, ax - 0.4 * corner);
      var wl = (1 - sm(0.3, 1.4, Math.abs(p.y - seamY))) * (1 - sm(corner * 0.6, corner + 0.4, ax)) * sm(5, 7, p.z);
      var wc = (1 - sm(1.0, 2.4, Math.hypot(ax - (corner + 1.6), (p.y - (seamY + 3.2)) * 0.8))) * sm(3, 6, p.z);
      var sx = Math.sign(p.x) * (0.5 * ws + 0.14 * wl * ax / Math.max(corner, 1e-3)), sy = 0.95 * ws * (1 - 0.35 * sm(0, 1.5, seamY - p.y)) + 0.08 * wl + 0.38 * wc, sz = -0.32 * ws - 0.08 * wc;
      if (ws > 0 || wl > 0 || wc > 0) smile.push(i, sx, sy, sz);
      // the lids: the upper lid, near its opening, turned down about the eye's centre (staying outside the eyeball)
      [[SL, infL, bL, 1], [SR, infR, bR, -1]].forEach(function (E) {
        var S = E[0]; if (Math.sign(p.x) !== E[3] || p.z < S.c.z - 0.3) return;
        var nr = nearRim(p, E[1]); if (nr.d > 1.6 || !nr.r.upper) return;
        var wb = 1 - sm(0.15, 1.5, nr.d); if (wb <= 0) return;
        var q2 = rotX(p, S.c, turnAtX(E[1], nr.r.p.x) * wb), rad = q2.distanceTo(S.c), minR = S.r * 1.03;
        if (rad < minR) q2.sub(S.c).setLength(minR).add(S.c);   // (never into the eyeball)
        var dd = q2.sub(p); E[2].push(i, dd.x, dd.y, dd.z);
      });
    }
    // the jaw's share smoothed over the face (all but the lips and what stays still): no creases where it changes
    var wk = {}, wn = 0, wid2 = new Int32Array(fp.count), origN = fp.count - extra.length;
    for (i = 0; i < fp.count; i++) { var kk2 = key(V(fp, i)) + (i >= origN ? 'c' : ''); if (wk[kk2] == null) wk[kk2] = wn++; wid2[i] = wk[kk2]; }
    var gW = new Float32Array(wn), gF = new Uint8Array(wn), gC = new Float32Array(wn), gA = []; for (i = 0; i < wn; i++) gA.push([]);
    for (i = 0; i < fp.count; i++) { gW[wid2[i]] += Wj[i]; gC[wid2[i]]++; if (fixJ[i]) gF[wid2[i]] = 1; }
    for (i = 0; i < wn; i++) gW[i] /= Math.max(1, gC[i]);
    for (i = 0; i < ia.length; i += 3) for (k = 0; k < 3; k++) { var g0 = wid2[ia[i + k]], g1 = wid2[ia[i + (k + 1) % 3]]; if (g0 !== g1) { gA[g0].push(g1); gA[g1].push(g0); } }
    for (var itr = 0; itr < (P.smooth || 40); itr++) {
      var nW = gW.slice(); for (i = 0; i < wn; i++) { if (gF[i] || !gA[i].length) continue; var sa = 0; gA[i].forEach(function (q) { sa += gW[q]; }); nW[i] = 0.5 * gW[i] + 0.5 * sa / gA[i].length; } gW = nW;
    }
    for (i = 0; i < fp.count; i++) { var wf = fixJ[i] ? Wj[i] : gW[wid2[i]]; if (wf > 0.001) { var pj2 = V(fp, i), dj = rotX(pj2, hinge, JAW * wf).sub(pj2); jaw.push(i, dj.x, dj.y, dj.z); } }
    // the eyelashes: the upper ones go down with their lid
    var lashL = [], lashR = [];
    // (each lash card turns whole with its lid: upper or lower by where its root is; how far by its place across the eye,
    // smoothly, so the lashes keep their shape and stay on the lid's edge)
    function turnAtX(inf, x) { var sw2 = 0, st = 0; inf.forEach(function (r) { if (!r.upper) return; var g2 = Math.exp(-Math.pow((r.p.x - x) / 0.25, 2)); sw2 += g2; st += g2 * r.turn; }); return sw2 > 1e-6 ? st / sw2 : 0; }
    if (lp) {
      var lpar = []; for (i = 0; i < lp.count; i++) lpar.push(i);
      var lf = function (x) { while (lpar[x] !== x) { lpar[x] = lpar[lpar[x]]; x = lpar[x]; } return x; };
      var lia = lash.index ? lash.index.array : null, lkm = {};
      if (lia) for (i = 0; i < lia.length; i += 3) { lpar[lf(lia[i])] = lf(lia[i + 1]); lpar[lf(lia[i + 1])] = lf(lia[i + 2]); }
      for (i = 0; i < lp.count; i++) { var lk = key(V(lp, i)); if (lkm[lk] != null) lpar[lf(i)] = lf(lkm[lk]); else lkm[lk] = i; }
      var card = {};   // (each card: its point nearest its eye's edge (its root), and whether it is above the eye's centre (the upper lid's))
      for (i = 0; i < lp.count; i++) { var lv0 = V(lp, i), S0 = lv0.x > 0 ? SL : SR, nr0 = nearRim(lv0, lv0.x > 0 ? infL : infR), cr = lf(i), cd = card[cr] || (card[cr] = { d: 1e9, y: 0, n: 0 });
        cd.y += lv0.y - S0.c.y; cd.n++; if (nr0.d < cd.d) { cd.d = nr0.d; cd.root = lv0; } }
      for (i = 0; i < lp.count; i++) {
        var lv = V(lp, i), cd2 = card[lf(i)]; if (cd2.y / cd2.n < 0.05) continue;
        var S3 = lv.x > 0 ? SL : SR, Tn = turnAtX(lv.x > 0 ? infL : infR, cd2.root.x);
        // (the root goes down with the lid's edge; the lashes from it turn less, so on the closed lid they point down and out, outside the skin)
        var rt = rotX(cd2.root, S3.c, Tn), off = rotX(lv.clone().sub(cd2.root), new T.Vector3(), Tn * 0.45), lq = rt.add(off).sub(lv);
        (lv.x > 0 ? lashL : lashR).push(i, lq.x, lq.y, lq.z);
      }
    }
    // the eyes: each eyeball turned about its own centre: left/right (yaw) and up/down (pitch)
    var YAW = (P.yaw || 14) * Math.PI / 180, PIT = (P.pitch || 10) * Math.PI / 180, look = { lookL: [], lookR: [], lookU: [], lookD: [] };
    for (i = 0; i < ep.count; i++) {
      var e = V(ep, i), S4 = e.x > 0 ? SL : SR;
      var t1 = rotY(e, S4.c, YAW).sub(e), t2 = rotY(e, S4.c, -YAW).sub(e), t3 = rotX(e, S4.c, -PIT).sub(e), t4 = rotX(e, S4.c, PIT).sub(e);
      look.lookL.push(i, t1.x, t1.y, t1.z); look.lookR.push(i, t2.x, t2.y, t2.z); look.lookU.push(i, t3.x, t3.y, t3.z); look.lookD.push(i, t4.x, t4.y, t4.z);
    }
    function add(geo, name, list) {                         // (a shape key on a mesh: its points' moves, the others still)
      var cnt = geo.attributes.position.count, arr = new Float32Array(cnt * 3);
      for (var j = 0; j < list.length; j += 4) { arr[list[j] * 3] = list[j + 1]; arr[list[j] * 3 + 1] = list[j + 2]; arr[list[j] * 3 + 2] = list[j + 3]; }
      geo.morphAttributes.position = geo.morphAttributes.position || []; geo.morphTargetsRelative = true;   // (moves from where each point is)
      var at = new T.Float32BufferAttribute(arr, 3); at.name = name; geo.morphAttributes.position.push(at);
      return geo.morphAttributes.position.length - 1;
    }
    var out = { face: {}, eye: {}, lash: {}, info: { seamY: seamY, corner: corner, cut: extra.length, cutTo: cutTo, cavX: cavX, eyeL: SL.c.toArray().concat(SL.r), eyeR: SR.c.toArray().concat(SR.r), turn: [turnL, turnR], jaw: jaw.length / 4, blink: [bL.length / 4, bR.length / 4] } };
    out.face.jawOpen = add(face, 'jawOpen', jaw); out.face.blinkL = add(face, 'blinkL', bL); out.face.blinkR = add(face, 'blinkR', bR); out.face.smile = add(face, 'smile', smile);
    Object.keys(look).forEach(function (kk) { out.eye[kk] = add(eye, kk, look[kk]); });
    if (lash) { out.lash.blinkL = add(lash, 'blinkL', lashL); out.lash.blinkR = add(lash, 'blinkR', lashR); }
    return out;
  }

  // the face's shape keys go on a body's template once, when it loads (its meshes shared by every copy of it); for now the
  // Mixamo "Ch47" dancer only: known by its face, eyes and lashes (their meshes and how many points each has)
  var FACE_MESHES = [['Object_10', 4803], ['Object_8', 965], ['Object_12', 703]];
  function faceMeshes(root) {
    var got = FACE_MESHES.map(function (fm) { var o = root.getObjectByName(fm[0]); return o && o.isMesh ? o : null; });
    return got.every(Boolean) ? got : null;
  }
  function faceSetup(t) {
    t.faceKeys = null;
    try {
      var M = faceMeshes(t.gltf.scene); if (!M) return;
      if (!FACE_MESHES.every(function (fm, k) { return M[k].geometry.attributes.position.count === fm[1]; })) return;
      t.faceKeys = faceRig(THREE, M[0].geometry, M[1].geometry, M[2].geometry, {});
      M.forEach(function (m) { m.updateMorphTargets(); });
    } catch (e) { t.faceKeys = null; note('Face rig: ' + (e && e.message || e)); }
  }
  // a face of its own (a Character Creator body): the jaw and the eyes turned by their bones (CC_Base_JawRoot, L_Eye, R_Eye),
  // blinks and smiles by the shapes the usual names name (eyeBlinkLeft, eyeBlinkRight, mouthSmileLeft, mouthSmileRight; jawOpen
  // when there is no jaw bone). The bodies whose face this engine makes itself (the dancer) keep faceFind's.
  var _faceZ = new V3(0, 0, 1), _faceX = new V3(1, 0, 0), _fq1 = new Q4(), _fq2 = new Q4();
  // A body's own face map (avatars.json "face", in the bones' own terms; without one, Character Creator's names):
  //   "jaw": {"bone": "jaw", "axis": [0, 0, -1], "open": 0.6}      turned about axis by open radians at a full open mouth
  //   "eyes": {"bones": ["eye_l", "eye_r"], "side": [0, 1, 0], "up": [0, 0, 1]}   turned about side (left, right) and up
  //   "lids": {"bones": ["eyelid_l", "eyelid_r"], "axis": [0, 0, -1], "close": 0.5}   a blink by bones (else by shapes)
  //   "smile": {"bones": ["mouth_l", "mouth_r"], "move": [[0.7, 0.3, -0.3], [0.7, 0.3, 0.3]]}   the corners moved (else by shapes)
  var FACE_CC = { jaw: { bone: 'JawRoot', axis: [0, 0, 1], open: 0.3 }, eyes: { bones: ['L_Eye', 'R_Eye'], side: [0, 0, 1], up: [-1, 0, 0] } };
  function bfaceFind(root, B, file) {
    var cfg = (avatarMeta[file] && avatarMeta[file].face) || FACE_CC, shapes = [];
    var bone = function (n) { return n && B[n] ? B[n] : null; }, vec = function (a, d) { return Array.isArray(a) && a.length === 3 ? new V3(+a[0] || 0, +a[1] || 0, +a[2] || 0) : d; };
    root.traverse(function (o) {
      if (!o.isMesh || !o.morphTargetDictionary) return;
      var d = o.morphTargetDictionary, k = {}, n = 0;
      ['eyeBlinkLeft', 'eyeBlinkRight', 'mouthSmileLeft', 'mouthSmileRight', 'jawOpen'].forEach(function (nm) { if (d[nm] != null) { k[nm] = d[nm]; n++; } });
      if (n) shapes.push({ m: o, k: k });
    });
    var f = { shapes: shapes, jaw: null, eyes: [], lids: [], smile: [] };
    if (cfg.jaw && bone(cfg.jaw.bone)) { var jb = bone(cfg.jaw.bone); f.jaw = { b: jb, rest: jb.quaternion.clone(), axis: vec(cfg.jaw.axis, new V3(0, 0, 1)).normalize(), open: +cfg.jaw.open || 0.3 }; }
    if (cfg.eyes) { var es = vec(cfg.eyes.side, new V3(0, 0, 1)).normalize(), eu = vec(cfg.eyes.up, new V3(-1, 0, 0)).normalize(); (cfg.eyes.bones || []).forEach(function (n) { var e = bone(n); if (e) f.eyes.push({ b: e, rest: e.quaternion.clone(), side: es, up: eu }); }); }
    if (cfg.lids) { var la = vec(cfg.lids.axis, new V3(0, 0, -1)).normalize(); (cfg.lids.bones || []).forEach(function (n) { var e = bone(n); if (e) f.lids.push({ b: e, rest: e.quaternion.clone(), axis: la, close: +cfg.lids.close || 0.5 }); }); }
    if (cfg.smile) (cfg.smile.bones || []).forEach(function (n, i) { var e = bone(n), mv = cfg.smile.move && cfg.smile.move[i]; if (e && mv) f.smile.push({ b: e, rest: e.position.clone(), move: vec(mv, new V3()) }); });
    if (!f.jaw && !f.eyes.length && !f.lids.length && !f.smile.length && !shapes.length) return null;
    return f;
  }
  function bfaceApply(f, jaw, blink, smile, look) {
    if (!f) return;
    if (f.jaw) f.jaw.b.quaternion.copy(f.jaw.rest).multiply(_fq1.setFromAxisAngle(f.jaw.axis, Math.max(0, jaw) * f.jaw.open));
    var lx = look ? look[0] || 0 : 0, ly = look ? look[1] || 0 : 0;
    f.eyes.forEach(function (e) { e.b.quaternion.copy(e.rest).multiply(_fq1.setFromAxisAngle(e.side, lx * 0.35)).multiply(_fq2.setFromAxisAngle(e.up, ly * 0.3)); });
    f.lids.forEach(function (e) { e.b.quaternion.copy(e.rest).multiply(_fq1.setFromAxisAngle(e.axis, Math.max(0, Math.min(1, blink)) * e.close)); });
    f.smile.forEach(function (e) { e.b.position.copy(e.rest).addScaledVector(e.move, smile * 0.85); });
    f.shapes.forEach(function (S) {
      var inf = S.m.morphTargetInfluences, k = S.k; if (!inf) return;
      if (k.eyeBlinkLeft != null) inf[k.eyeBlinkLeft] = blink; if (k.eyeBlinkRight != null) inf[k.eyeBlinkRight] = blink;
      if (k.mouthSmileLeft != null) inf[k.mouthSmileLeft] = smile * 0.85; if (k.mouthSmileRight != null) inf[k.mouthSmileRight] = smile * 0.85;
      if (k.jawOpen != null && !f.jaw) inf[k.jawOpen] = jaw;
    });
  }
  function bfaceOf(r) {   // (the face map as avatars.json has it now: it may come after the body, or change)
    if (!r || r.face) return null;
    var want = (avatarMeta[r.file] && avatarMeta[r.file].face) || FACE_CC;
    if (r.bfaceCfg !== want) {
      var o = r.bface; if (o) { if (o.jaw) o.jaw.b.quaternion.copy(o.jaw.rest); o.eyes.concat(o.lids).forEach(function (e) { e.b.quaternion.copy(e.rest); }); o.smile.forEach(function (e) { e.b.position.copy(e.rest); }); }
      r.bface = bfaceFind(r.root, r.B, r.file); r.bfaceCfg = want;
    }
    return r.bface;
  }
  function faceFind(root, t) {
    if (!t || !t.faceKeys) return null;
    var M = faceMeshes(root); if (!M) return null;
    M.forEach(function (m) { m.updateMorphTargets(); });
    return { F: M[0], E: M[1], L: M[2], k: t.faceKeys };
  }
  // the assistant's face, each frame: the jaw with its voice (how loud it is just now), blinks, the eyes' small moves, a smile
  function claudeVoiceLevel() {   // (not voiceLevel: that name is the room's voices' own, further on)
    var e = claude.env, cx = e && audioContext(); if (!e || !cx || claude.ttsSrc !== e.src) return null;
    var i = Math.floor((cx.currentTime - e.t0) / e.step); if (i < 0 || i >= e.a.length) return 0;
    return e.a[i];
  }
  function claudeFace(dt, talk) {
    var c = claude, f = c.rig && c.rig.face, bf = bfaceOf(c.rig); if (!f && !bf) return;
    var s = c.face || (c.face = { jaw: 0, blinkAt: 2, blink: 0, look: [0, 0], lookTo: [0, 0], lookAt: 1, smile: 0 });
    var lv = claudeVoiceLevel(), jw = lv != null ? Math.min(1, Math.pow(lv, 0.7) * 1.2) * 0.55 : (talk ? (c.mouth || 0) * 0.45 : 0);   // (wide enough to see from the audience)
    s.lv = lv; s.talk = !!talk;
    var nowP = performance.now(); if (nowP - (s.logT || 0) > 120) {   // (a short record of the face's last seconds: for checking, in look.json)
      s.logT = nowP; var E0 = c.env, cx0 = audioContext();
      (s.log = s.log || []).push([+(nowP / 1000).toFixed(2), talk ? 1 : 0, lv == null ? -1 : +lv.toFixed(2), +s.jaw.toFixed(2), c.ttsSrc ? 1 : 0, E0 ? (c.ttsSrc === E0.src ? 1 : 0) : -1, E0 && cx0 ? +(cx0.currentTime - E0.t0).toFixed(2) : null, E0 ? E0.a.length : null, cx0 ? cx0.state : null]);
      if (s.log.length > 60) s.log.shift();
    }
    s.jaw += (jw - s.jaw) * Math.min(1, dt * (jw > s.jaw ? 30 : 16));
    s.blinkAt -= dt; if (s.blinkAt <= 0) { s.blink = 0.001; s.blinkAt = 2 + Math.random() * 4; if (Math.random() < 0.15) s.blinkAt = 0.25; }   // (now and then a double blink)
    var bl = 0; if (s.blink > 0) { s.blink += dt; var u = s.blink; bl = u < 0.07 ? u / 0.07 : u < 0.13 ? 1 : Math.max(0, 1 - (u - 0.13) / 0.12); if (u >= 0.25) s.blink = 0; }   // (down quickly, a moment closed, up a little slower)
    s.lookAt -= dt; if (s.lookAt <= 0) { s.lookAt = 0.8 + Math.random() * 2.4; s.lookTo = [(Math.random() * 2 - 1) * 0.45, (Math.random() * 2 - 1) * 0.3]; }
    s.look[0] += (s.lookTo[0] - s.look[0]) * Math.min(1, dt * 18); s.look[1] += (s.lookTo[1] - s.look[1]) * Math.min(1, dt * 18);
    var sw = (c.smileUntil || 0) > Date.now() ? 1 : talk ? 0.3 : 0.55; s.smile += (sw - s.smile) * Math.min(1, dt * 3);   // (a smile by default; a broad one when the audience laughs)
    function set(m, k, name, v) { var j = k[name]; if (j != null && m.morphTargetInfluences) m.morphTargetInfluences[j] = v; }
    if (!f) { bfaceApply(bf, s.jaw, bl, s.smile, s.look); return; }   // (a face with bones and shapes of its own: Character Creator)
    set(f.F, f.k.face, 'jawOpen', s.jaw); set(f.F, f.k.face, 'smile', s.smile);
    set(f.F, f.k.face, 'blinkL', bl); set(f.F, f.k.face, 'blinkR', bl); set(f.L, f.k.lash, 'blinkL', bl); set(f.L, f.k.lash, 'blinkR', bl);
    set(f.E, f.k.eye, 'lookL', Math.max(0, s.look[0])); set(f.E, f.k.eye, 'lookR', Math.max(0, -s.look[0]));
    set(f.E, f.k.eye, 'lookU', Math.max(0, s.look[1])); set(f.E, f.k.eye, 'lookD', Math.max(0, -s.look[1]) + bl * 0.3);
  }
  function rigTemplate(file) {                   // the loaded model of a body (loading it the first time it is needed)
    if (!file) return null;
    var t = rigTs[file] || (rigTs[file] = { file: file, gen: 0, checkT: 0 });
    var now = performance.now();
    if (t.loading || now - t.checkT < 1000) return t.gltf ? t : null;
    t.checkT = now;
    var a = ctx.assets.find(file); if (!a || a.id === t.id || a.id === t.failed) return t.gltf ? t : null;
    var GL = THREE.GLTFLoader || (THREE.addons && THREE.addons.GLTFLoader); if (!GL) return null;
    t.loading = true; var id = a.id;
    var isFbx = /\.fbx$/i.test(a.name);           // (an FBX body, as Mixamo gives a character "With Skin": read with the FBX reader)
    (isFbx ? animReader().then(function (L) { return bodyBuffer(a, t).then(function (buf) { var grp = new L().parse(buf, ''); return { scene: grp }; }); }) : bodyBuffer(a, t).then(function (buf) {
      return new Promise(function (res, rej) { var gl = new GL(); try { gl.register(function (parser) { parser.textureLoader = new THREE.TextureLoader(); return { name: 'esasim_images' }; }); gl.register(specGloss); } catch (e) { } gl.parse(buf, '', res, rej); });
    })).then(function (g) {
      t.loading = false; t.id = id; t.gltf = g; t.gen++; t.bakes = {}; t.B = {};
      g.scene.traverse(function (o) {
        if (o.name) o.name = THREE.PropertyBinding.sanitizeNodeName(o.name);   // (so the clips find the bones by name)
        if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; o.frustumCulled = false; var ms = Array.isArray(o.material) ? o.material : [o.material]; ms.forEach(function (m) { if (m.map) m.map.anisotropy = maxAniso; }); }
      });
      var rb = rigBones(g.scene); t.B = rb.B; t.canon = rb.canon; t.matsFrom = null; t.isFbx = isFbx; t.matte = null; t.shineKey = ''; bodyDiag(t, 'loaded'); bodyMaterials(t); bodyShine(t); faceSetup(t);
      if (file === myAvatarFile()) note('Your body: ' + avatarLabel(file));
    }, function (e) { t.loading = false; t.failed = id; note('Body ' + file + ': ' + (e && e.message || e)); });
    return t.gltf ? t : null;
  }
  // a body's look from another model (avatars.json "materials": a GLB with the same model unrigged, as it was before
  // Mixamo rigged it without its pictures): its materials go on the body's meshes, in order (one material: on all)
  var bodyLog = {};                               // (holodeck/bodies.json: how each body was dressed, for Claude)
  function bodyDiag(t, what) {
    if (GUEST || !ctx.assets || typeof ctx.assets.put !== 'function') return;
    var meshes = []; if (t.gltf) t.gltf.scene.traverse(function (o) { if (o.isMesh) { var x = Array.isArray(o.material) ? o.material[0] : o.material;
      meshes.push({ name: o.name, verts: o.geometry.attributes.position.count, uv: !!o.geometry.attributes.uv, mat: x && x.type, map: !!(x && x.map), mapImg: !!(x && x.map && x.map.image), color: x && x.color && x.color.getHexString() }); } });
    bodyLog[t.file] = { at: new Date().toISOString(), fbx: !!t.isFbx, what: what, meshes: meshes.slice(0, 12) };
    try { ctx.assets.put('holodeck/bodies.json', JSON.stringify(bodyLog, null, 1)); } catch (e) { }
  }
  function bodyMaterials(t) {
    var m = avatarMeta[t.file], src = m && m.materials; if (!src || !t.gltf || t.matsFrom === src) return;
    var a = ctx.assets.find(src); if (!a) return;
    t.matsFrom = src;
    var GL = THREE.GLTFLoader || (THREE.addons && THREE.addons.GLTFLoader); if (!GL) return;
    var dress = t.dress = { prog: 0 };
    bodyBuffer(a, dress).then(function (buf) {
      return new Promise(function (res, rej) { var gl = new GL(); try { gl.register(function (parser) { parser.textureLoader = new THREE.TextureLoader(); return { name: 'esasim_images' }; }); gl.register(specGloss); } catch (e) { } gl.parse(buf, '', res, rej); });
    }).then(function (g) {
      var mats = []; g.scene.traverse(function (o) { if (o.isMesh) (Array.isArray(o.material) ? o.material : [o.material]).forEach(function (x) { mats.push(x); }); });
      if (!mats.length || !t.gltf) return;
      // (an FBX body's texture coordinates run up the picture, a GLB's down it: on an FBX body the GLB's pictures are
      // turned over, else they land scrambled)
      var flip = new Map(), up = function (x) {
        if (!t.isFbx) return x; if (flip.has(x)) return flip.get(x);
        var y = x.clone();
        ['map', 'normalMap', 'roughnessMap', 'metalnessMap', 'aoMap', 'emissiveMap', 'alphaMap', 'bumpMap', 'specularMap', 'lightMap'].forEach(function (k) {
          var tx = x[k]; if (!tx) return; var c = tx.clone(); c.offset.set(0, 1); c.repeat.set(1, -1); c.rotation = 0; c.center.set(0, 0); c.matrixAutoUpdate = true; c.needsUpdate = true; y[k] = c;
        });
        if (y.normalScale) y.normalScale = new THREE.Vector2(x.normalScale.x, -x.normalScale.y);   // (its bumps turned over too)
        flip.set(x, y); return y;
      };
      var k = 0; t.gltf.scene.traverse(function (o) { if (o.isMesh) { var x = up(mats[Math.min(k, mats.length - 1)]); k++; if (x.map) x.map.anisotropy = maxAniso; o.material = x; } });
      t.matte = null; t.shineKey = ''; bodyShine(t);
      t.gen++; if (t.dress === dress) t.dress = null;   // (the bodies are made again with it)
      bodyDiag(t, 'dressed from ' + src + ' (' + mats.length + ' materials)');
    }, function (e) { if (t.dress === dress) t.dress = null; note('Body look ' + src + ': ' + (e && e.message || e)); bodyDiag(t, 'materials ' + src + ' failed: ' + (e && e.message || e)); });
  }
  // the grain of burnt skin: a tile of noise (bumps h with their slopes dx and dy, and larger patches), 0 to 1
  function burnNoise(grain) {
    var N = 256, seed = 7, rnd = function () { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
    var layer = function (cells) {                 // (smooth noise that repeats, so the tile has no seams)
      var g = new Float32Array(cells * cells), o = new Float32Array(N * N), i, x, y; for (i = 0; i < g.length; i++) g[i] = rnd();
      for (y = 0; y < N; y++) for (x = 0; x < N; x++) {
        var fx = x * cells / N, fy = y * cells / N, x0 = fx | 0, y0 = fy | 0, a = fx - x0, b = fy - y0, x1 = (x0 + 1) % cells, y1 = (y0 + 1) % cells; a = a * a * (3 - 2 * a); b = b * b * (3 - 2 * b);
        o[y * N + x] = (g[y0 * cells + x0] * (1 - a) + g[y0 * cells + x1] * a) * (1 - b) + (g[y1 * cells + x0] * (1 - a) + g[y1 * cells + x1] * a) * b;
      }
      return o;
    };
    var c = function (n) { return Math.max(4, Math.min(128, Math.round(n / grain))); };
    var A = layer(c(26)), B = layer(c(52)), F = layer(c(104)), P = layer(c(18)), h = new Float32Array(N * N), dx = new Float32Array(N * N), dy = new Float32Array(N * N), i, x, y;
    for (i = 0; i < h.length; i++) { h[i] = 0.4 * (1 - Math.abs(2 * A[i] - 1)) + 0.38 * B[i] + 0.22 * F[i]; P[i] = Math.min(1, Math.max(0, (P[i] - 0.3) / 0.4)); }
    for (y = 0; y < N; y++) for (x = 0; x < N; x++) { i = y * N + x; dx[i] = 2.6 * (h[y * N + (x + N - 1) % N] - h[y * N + (x + 1) % N]); dy[i] = 2.6 * (h[((y + 1) % N) * N + x] - h[((y + N - 1) % N) * N + x]); }
    return { h: h, dx: dx, dy: dy, patch: P };
  }
  // a wet, reflecting skin (avatars.json "shine": {"material": part of the material's name, "skin", "wounds": how much
  // each reflects, 0 to 1, "roughness": how blurred, "noise": how grainy the burns are, 0 to 1, "grain": how coarse,
  // 1 = fine, "bumps": how deep the relief, 1 = as made, "red": how much redder the burns, "contrast": darker darks and
  // lighter lights, 0 to 1}): a clear coat on that material, stronger where the skin is redder
  // than the rest (raw flesh), following its bumps; the coat reflects the world round the body (mirrorLike)
  function bodyShine(t) {
    var m = avatarMeta[t.file], S = m && m.shine, key = S ? JSON.stringify(S) : '';
    if (!t.gltf || (t.shineKey || '') === key) return;
    var done = new Map(), n = 0, kept = t.matte || (t.matte = new Map());   // (the materials as the model came)
    var num = function (v, d) { return v != null && isFinite(+v) ? Math.min(1, Math.max(0, +v)) : d; };
    t.gltf.scene.traverse(function (o) {
      if (!o.isMesh || Array.isArray(o.material)) return;
      var x = kept.get(o) || o.material;
      if (!S || (S.material && String(x.name).toLowerCase().indexOf(String(S.material).toLowerCase()) < 0) || !x.isMeshStandardMaterial) { if (kept.has(o)) { o.material = x; kept.delete(o); n++; } return; }
      var y = done.get(x);
      if (!y) {
        if (x.isMeshPhysicalMaterial) y = x.clone(); else { y = new THREE.MeshPhysicalMaterial(); THREE.MeshStandardMaterial.prototype.copy.call(y, x); y.defines = { STANDARD: '', PHYSICAL: '' }; }
        var skin = num(S.skin, 0.45), wounds = num(S.wounds, 1), rough = num(S.roughness, 0.18), img = x.map && x.map.image;
        y.clearcoat = 1; y.clearcoatRoughness = Math.min(0.2, rough);
        var bumps = S.bumps != null && isFinite(+S.bumps) ? Math.min(4, Math.max(0, +S.bumps)) : 1; if (x.normalMap) y.normalScale = x.normalScale.clone().multiplyScalar(bumps);
        if (x.normalMap) { y.clearcoatNormalMap = x.normalMap; y.clearcoatNormalScale = x.normalScale.clone().multiplyScalar(0.8 * bumps); }
        if (img && img.width) try {
          var noise = num(S.noise, 0), grain = Math.min(4, Math.max(0.5, +S.grain || 1));
          var W = Math.min(1024, img.width), H = Math.max(1, Math.round(W * img.height / img.width)), N = W * H, i;
          var pic = function (im, w, h) { var cv = document.createElement('canvas'); cv.width = w; cv.height = h; var g = cv.getContext('2d', { willReadFrequently: true }); g.imageSmoothingQuality = 'high'; g.drawImage(im, 0, 0, w, h); return { cv: cv, g: g, d: g.getImageData(0, 0, w, h) }; };
          var tex = function (P, from) { P.g.putImageData(P.d, 0, 0); var c = new THREE.CanvasTexture(P.cv); c.flipY = from.flipY; c.channel = from.channel; c.wrapS = from.wrapS; c.wrapT = from.wrapT; c.offset.copy(from.offset); c.repeat.copy(from.repeat); c.anisotropy = maxAniso; c.colorSpace = from.colorSpace; return c; };
          // where the raw flesh is: redder and darker than the skin usually is
          var C = pic(img, W, H), p = C.d.data, red = new Float32Array(N), lum = new Float32Array(N), burn = new Float32Array(N), r0 = [], l0 = [];
          for (i = 0; i < N; i++) { var r = p[i * 4], gg = p[i * 4 + 1], bb = p[i * 4 + 2]; red[i] = (r - (gg + bb) / 2) / Math.max(24, r); lum[i] = 0.3 * r + 0.59 * gg + 0.11 * bb; if (i % 37 === 0) { r0.push(red[i]); l0.push(lum[i]); } }
          var mid = function (l) { l.sort(function (u, v) { return u - v; }); return Math.max(0.01, l[l.length >> 1]); }, mr = mid(r0), ml = mid(l0);
          for (i = 0; i < N; i++) { var w = red[i] < mr ? 0 : Math.min(1, Math.max(0, ((red[i] - mr) / mr + 0.8 * (ml - lum[i]) / ml - 0.12) / 0.35)); burn[i] = w * w * (3 - 2 * w); }
          var T = noise > 0 ? burnNoise(grain) : null, TN = 256;
          for (i = 0; i < N; i++) {                  // (the coat: patchy on the burns, wet here, dry there)
            var k = skin + (wounds - skin) * burn[i];
            var ey = Math.min(1, Math.max(0, (0.65 * mr - red[i]) / (0.25 * mr))); if (k < 0.6) k += (0.6 - k) * ey;   // (the eyes and teeth, not pink, stay wet however dry the skin)
            if (T) k *= 1 - noise * burn[i] * 0.75 * T.patch[(((i / W | 0) * 2) % TN) * TN + ((i % W) * 2) % TN];
            p[i * 4] = Math.round(255 * k); p[i * 4 + 1] = 255; p[i * 4 + 2] = 0; p[i * 4 + 3] = 255;
          }
          y.clearcoatMap = tex(C, x.map); y.clearcoatMap.colorSpace = THREE.NoColorSpace || '';
          var redder = num(S.red, 0), con = num(S.contrast, 0);
          if (T || redder || con) {                  // the burns' grain, twice as fine as the pictures: bumps, and a mottled, redder colour
            var W2 = W * 2, H2 = H * 2, K = pic(img, W2, H2), q = K.d.data, M = T && x.normalMap && x.normalMap.image ? pic(x.normalMap.image, W2, H2) : null, z = M && M.d.data, u, v;
            for (v = 0; v < H2; v++) for (u = 0; u < W2; u++) {
              var j = (v * W2 + u) * 4, b = burn[(v >> 1) * W + (u >> 1)];
              if (con && q[j] > q[j + 2]) { var l = Math.max(1, 0.3 * q[j] + 0.59 * q[j + 1] + 0.11 * q[j + 2]), f = Math.max(0.2, (ml + (l - ml) * (1 + con)) / l); q[j] = q[j] * f; q[j + 1] = q[j + 1] * f; q[j + 2] = q[j + 2] * f; }   // (darker darks, lighter lights, the same hues; not the blue of the eyes)
              if (b < 0.02) continue;
              var ti = (v % TN) * TN + u % TN, rd = redder * b;
              q[j + 1] = q[j + 1] * (1 - 0.5 * rd); q[j + 2] = q[j + 2] * (1 - 0.45 * rd);
              if (!T) continue; b *= noise;
              var e = 1 + b * 0.55 * (T.h[ti] - 0.62), e2 = e - b * 0.1 * T.h[ti];
              q[j] = q[j] * e; q[j + 1] = q[j + 1] * e2; q[j + 2] = q[j + 2] * e2;
              if (z) { z[j] = z[j] + 127 * b * T.dx[ti]; z[j + 1] = z[j + 1] + 127 * b * T.dy[ti]; }
            }
            y.map = tex(K, x.map);
            if (M) { y.normalMap = tex(M, x.normalMap); y.clearcoatNormalMap = y.normalMap; }
          }
        } catch (e) { y.clearcoat = Math.max(0.5, skin); }
        else y.clearcoat = Math.max(0.5, skin);
        done.set(x, y);
      }
      kept.set(o, x); o.material = y; n++;
    });
    t.shineKey = key; if (n) t.gen++;               // (the bodies are made again with it)
  }
  function rigClone(src) {                       // a copy of a skinned model: its own skeleton, the same geometry and pictures
    var map = new Map(), dst = src.clone(true);
    (function walk(a, b) { map.set(a, b); for (var i = 0; i < a.children.length; i++) walk(a.children[i], b.children[i]); })(src, dst);
    src.traverse(function (o) {
      if (!o.isSkinnedMesh) return;
      var c = map.get(o), sk = o.skeleton;
      var bones = sk.bones.map(function (b) { return map.get(b); });
      c.bind(new THREE.Skeleton(bones, sk.boneInverses.map(function (m) { return m.clone(); })), o.bindMatrix.clone());
    });
    return dst;
  }
  // a bone's name as Mixamo calls it, from Mixamo's names or another rig's (hips, L_leg, R_knee, upperarm.l, LeftThigh,
  // spine / chest, thumb1, point2, pink3...), so other skeletons take the same clips
  var RIG_ALIAS = { hips: 'Hips', hip: 'Hips', pelvis: 'Hips', waist: 'Spine', spine01: 'Spine1', spine02: 'Spine2', necktwist01: 'Neck', spine: 'Spine', spine0: 'Spine', spine1: 'Spine1', spine2: 'Spine2', spine3: 'Spine2', chest: 'Spine2', upperchest: 'Spine2',
    neck: 'Neck', neck1: 'Neck', head: 'Head', top: 'HeadTop_End', headtop: 'HeadTop_End', headend: 'HeadTop_End', headtopend: 'HeadTop_End',
    shoulder: 'Shoulder', clavicle: 'Shoulder', collar: 'Shoulder', arm: 'Arm', upperarm: 'Arm', elbow: 'ForeArm', forearm: 'ForeArm', lowerarm: 'ForeArm', wrist: 'Hand', hand: 'Hand',
    leg: 'UpLeg', upleg: 'UpLeg', thigh: 'UpLeg', upperleg: 'UpLeg', knee: 'Leg', shin: 'Leg', calf: 'Leg', lowerleg: 'Leg', ankle: 'Foot', foot: 'FootX', toes: 'ToesX', toe: 'ToesX', toebase: 'ToesX', ball: 'ToesX' };
  var RIG_FINGER = { thumb: 'Thumb', point: 'Index', index: 'Index', middle: 'Middle', mid: 'Middle', ring: 'Ring', pink: 'Pinky', pinky: 'Pinky', little: 'Pinky' };
  function rigName(n) {
    var b = String(n).replace(/^.*mixamorig\d*[:_]?/i, '').replace(/_\d+$/, '').replace(/^(CC_Base_|Bip\d*[_ ]|DEF[-_]|ORG[-_])/i, '');   // (Character Creator, 3ds Max, Rigify)
    if (/^(Left|Right)?(Hips|Spine\d?|Neck|Head|HeadTop_End|Shoulder|Arm|ForeArm|Hand|UpLeg|Leg|Foot|ToeBase|Toe_End|Hand(Thumb|Index|Middle|Ring|Pinky)\d)$/.test(b)) return b;
    var side = '', core = b, m;
    if ((m = /^(l|r|left|right)[_.\s-]+(.+)$/i.exec(b))) { side = m[1]; core = m[2]; }
    else if ((m = /^(.+?)[_.\s-]+(l|r|left|right)$/i.exec(b))) { side = m[2]; core = m[1]; }
    else if ((m = /^(left|right)(.+)$/i.exec(b))) { side = m[1]; core = m[2]; }
    side = side ? (/^l/i.test(side) ? 'Left' : 'Right') : '';
    core = core.toLowerCase().replace(/[^a-z0-9]/g, '');
    if ((m = /^(thumb|point|index|middle|mid|ring|pink|pinky|little)(\d)$/.exec(core))) return side ? side + 'Hand' + RIG_FINGER[m[1]] + m[2] : b;
    var a = RIG_ALIAS[core]; if (!a) return b;
    if (a === 'Hips' || /^Spine|^Neck|^Head/.test(a)) return side ? b : a;
    return side ? side + a : b;
  }
  function rigBones(root) {                      // the bones of a body by their Mixamo names (and each bone's name)
    var B = {}; root.traverse(function (o) { if (o.isBone) { var n = rigName(o.name); if (!B[n]) B[n] = o; } });
    ['Left', 'Right'].forEach(function (sd) {        // (ankle + foot + toes, or foot + toes: which is the ankle, which the ball)
      var fx = B[sd + 'FootX'], tx = B[sd + 'ToesX']; delete B[sd + 'FootX']; delete B[sd + 'ToesX'];
      if (fx) { if (B[sd + 'Foot']) { if (!B[sd + 'ToeBase']) B[sd + 'ToeBase'] = fx; } else B[sd + 'Foot'] = fx; }
      if (tx) { if (!B[sd + 'ToeBase']) B[sd + 'ToeBase'] = tx; else if (!B[sd + 'Toe_End']) B[sd + 'Toe_End'] = tx; }
    });
    var canon = new Map(); Object.keys(B).forEach(function (n) { canon.set(B[n], n); });
    return { B: B, canon: canon };
  }
  var RIG_NEED = ['Hips', 'Spine', 'Spine2', 'LeftArm', 'LeftForeArm', 'LeftHand', 'RightArm', 'RightForeArm', 'RightHand', 'LeftUpLeg', 'LeftLeg', 'LeftFoot', 'LeftToeBase', 'RightUpLeg', 'RightLeg', 'RightFoot', 'RightToeBase'];
  // mirror-like bodies (chrome: metallic and smooth) reflect the world where they are: the world seen from the body
  // (the body itself hidden), captured as it comes and again when it has moved or a while has passed; the one nearest
  // to your eyes decides where (yours, when you are one)
  var mirrorBodies = { list: [], crt: null, cam: null, pmrem: null, rt: null, at: null, t: 0 };
  function mirrorLike(m) { return !!m && ((m.metalness >= 0.85 && m.roughness <= 0.35) || (m.clearcoat >= 0.5 && m.clearcoatRoughness <= 0.2)); }   // (chrome; lacquer, glossy plastic)
  function updateMirrorBodies(now) {
    var L = mirrorBodies.list = mirrorBodies.list.filter(function (b) { return b.outer.parent; });
    if (!L.length) return;
    var eye = headPose().pos, best = null, bd = 1e9;
    L.forEach(function (b) { var d = b.outer.position.distanceTo(eye); if (d < bd) { bd = d; best = b; } });
    var at = best.outer.position.clone(); at.y += 1.15;
    var moved = !mirrorBodies.at || mirrorBodies.at.distanceTo(at) > 1.2;
    if (!(moved && now - mirrorBodies.t > 400) && now - mirrorBodies.t < 6000) return;
    var M = mirrorBodies;
    if (!M.cam) {
      M.crt = new THREE.WebGLCubeRenderTarget(128, { type: THREE.HalfFloatType, generateMipmaps: false });
      M.cam = new THREE.CubeCamera(0.3, 200, M.crt); M.cam.layers.set(0); M.cam.layers.enable(AVATAR_LAYER);
      M.pmrem = new THREE.PMREMGenerator(renderer);
    }
    var t0 = performance.now(), hid = L.map(function (b) { var v = b.outer.visible; b.outer.visible = false; return v; });
    M.cam.position.copy(at); scene.add(M.cam);
    var sau = renderer.shadowMap.autoUpdate; renderer.shadowMap.autoUpdate = false;
    try { M.cam.update(renderer, scene); } catch (e) { } finally { renderer.shadowMap.autoUpdate = sau; scene.remove(M.cam); L.forEach(function (b, i) { b.outer.visible = hid[i]; }); }
    var old = M.rt; M.rt = M.pmrem.fromCubemap(M.crt.texture);
    L.forEach(function (b) { b.outer.traverse(function (o) { if (o.isMesh) (Array.isArray(o.material) ? o.material : [o.material]).forEach(function (m) {   // (the materials it is drawn with now: fading in, it has copies of its own)
      if (!mirrorLike(m)) return; var had = !!m.envMap; m.envMap = M.rt.texture; m.envMapIntensity = 1; if (!had) m.needsUpdate = true; }); }); });
    if (old) old.dispose();
    M.at = at; M.t = now; work('body reflections', Math.round(performance.now() - t0));
  }
  function makeRig(layer, file) {                // a person's body, from its model
    file = file || myAvatarFile();
    var t = rigTemplate(file); if (!t) return null;
    var g = t.gltf;
    var root = rigClone(g.scene), inner = new THREE.Group(), outer = new THREE.Group();
    inner.add(root); outer.add(inner); scene.add(outer); outer.name = 'body';
    var B = rigBones(root).B;
    if (RIG_NEED.some(function (n) { return !B[n]; })) { scene.remove(outer); note('Body ' + file + ': not a Mixamo skeleton'); t.failed = t.id; t.gltf = null; return null; }
    root.traverse(function (o) { if (o.isMesh) { if (layer == null) o.layers.enableAll(); else o.layers.set(layer); } });
    var mirror = [], own = new Map(), isMirror = function (m) { return mirrorLike(m); };   // (its own copies: the picker's preview keeps the plain ones)
    root.traverse(function (o) {
      if (!o.isMesh) return;
      var mine = function (m) { if (!isMirror(m)) return m; if (!own.has(m)) { var c = m.clone(); own.set(m, c); mirror.push(c); } return own.get(m); };
      o.material = Array.isArray(o.material) ? o.material.map(mine) : mine(o.material);
    });
    if (mirror.length) mirrorBodies.list.push({ outer: outer, mats: mirror });
    var W = function (b) { b.updateWorldMatrix(true, false); return new V3().setFromMatrixPosition(b.matrixWorld); };
    outer.updateMatrixWorld(true);
    // which way it faces (from the heels to the toes), and how big (its eyes at a person's eye height)
    var f = W(B.LeftToeBase).add(W(B.RightToeBase)).sub(W(B.LeftFoot)).sub(W(B.RightFoot)).setY(0);
    if (f.lengthSq() < 1e-8) f.set(0, 0, 1); f.normalize();
    inner.rotation.y = Math.PI - Math.atan2(f.x, f.z);   // (turned so its toes point along -z, whichever way it was made facing)
    outer.updateMatrixWorld(true);
    var bb0 = new THREE.Box3().setFromObject(root), minY = bb0.min.y, eye0;   // (no head bone, a robot: the eyes near the top of the model)
    if (B.Head && B.HeadTop_End) { var hd = W(B.Head), top = W(B.HeadTop_End); eye0 = hd.y + (top.y - hd.y) * 0.42; } else if (B.L_Eye && B.R_Eye) eye0 = (W(B.L_Eye).y + W(B.R_Eye).y) / 2; else eye0 = minY + (bb0.max.y - minY) * 0.94;   // (its own eye bones, when it has them: Character Creator)
    var k = 1.65 / Math.max(0.1, eye0 - minY);
    inner.scale.setScalar(k); inner.position.y = -minY * k; outer.updateMatrixWorld(true);
    var rest = {}; Object.keys(B).forEach(function (n) { rest[n] = B[n].quaternion.clone(); });
    var hips = W(B.Hips), eye;
    if (B.Head && B.HeadTop_End) eye = W(B.Head).lerp(W(B.HeadTop_End), 0.42).add(new V3(0, 0, -0.06));
    else if (B.L_Eye && B.R_Eye) eye = W(B.L_Eye).add(W(B.R_Eye)).multiplyScalar(0.5);
    else { var bb1 = new THREE.Box3().setFromObject(root); eye = new V3(hips.x, bb1.min.y + (bb1.max.y - bb1.min.y) * 0.94, hips.z - 0.06); }
    var Q = function (b) { b.updateWorldMatrix(true, false); return new Q4().setFromRotationMatrix(new M4().extractRotation(b.matrixWorld)); };
    var cal = {
      hipsH: hips.y, eyeToHips: hips.clone().sub(eye),
      thigh: W(B.LeftUpLeg).distanceTo(W(B.LeftLeg)), shin: W(B.LeftLeg).distanceTo(W(B.LeftFoot)), ankleH: W(B.LeftFoot).y,
      uarm: W(B.LeftArm).distanceTo(W(B.LeftForeArm)), farm: W(B.LeftForeArm).distanceTo(W(B.LeftHand)),
      hipW: Math.abs(W(B.LeftUpLeg).x - W(B.RightUpLeg).x) / 2,
      sole: [[W(B.LeftFoot).y - outer.position.y, W(B.LeftToeBase).y - outer.position.y], [W(B.RightFoot).y - outer.position.y, W(B.RightToeBase).y - outer.position.y]],   // (the ankles and toes above the ground, standing)
      qHead: B.Head ? Q(B.Head) : null, qNeck: B.Neck ? Q(B.Neck) : null, qFoot: [Q(B.LeftFoot), Q(B.RightFoot)], qToe: [Q(B.LeftToeBase), Q(B.RightToeBase)]
    };
    // which side is its left: the skeleton's LeftUpLeg, seen from behind
    cal.leftSign = W(B.LeftUpLeg).x < W(B.RightUpLeg).x ? -1 : 1;
    return { outer: outer, inner: inner, root: root, B: B, rest: rest, hipsRest: B.Hips.position.clone(), cal: cal, gen: t.gen, tpl: t, file: file, face: faceFind(root, t), bface: faceFind(root, t) ? null : bfaceFind(root, B, file),
      yaw: null, feet: [null, null], step: [null, null], phase: 0, last: null, vel: new V3(), air: 0 };
  }
  function disposeRig(r) { if (r && r.outer) { if (r.mixer) { r.mixer.stopAllAction(); r.mixer.uncacheRoot(r.root); } scene.remove(r.outer); } }
  var _aq = new Q4(), _bq = new Q4(), _pq = new Q4(), _v1 = new V3(), _v2 = new V3();
  function rigAim(bone, end, target, w) {        // turn a bone so its end (a bone further down) points at a target
    bone.updateWorldMatrix(true, false); end.updateWorldMatrix(true, false);
    var bp = new V3().setFromMatrixPosition(bone.matrixWorld), ep = new V3().setFromMatrixPosition(end.matrixWorld);
    _v1.copy(ep).sub(bp); _v2.copy(target).sub(bp); if (_v1.lengthSq() < 1e-10 || _v2.lengthSq() < 1e-10) return;
    _aq.setFromUnitVectors(_v1.normalize(), _v2.normalize()); if (w != null && w < 1) _aq.slerp(new Q4(), 1 - w);
    bone.getWorldQuaternion(_bq); _bq.premultiply(_aq);
    if (bone.parent) bone.parent.getWorldQuaternion(_pq); else _pq.identity();
    bone.quaternion.copy(_pq.invert().multiply(_bq)); bone.updateMatrixWorld(true);
  }
  function rigOrient(bone, worldQ, w) {          // give a bone a world rotation (or part of the way there)
    if (bone.parent) { bone.parent.updateWorldMatrix(true, false); bone.parent.getWorldQuaternion(_pq); } else _pq.identity();
    var lq = _pq.clone().invert().multiply(worldQ);
    if (w != null && w < 1) bone.quaternion.slerp(lq, w); else bone.quaternion.copy(lq);
    bone.updateMatrixWorld(true);
  }
  function rigGround(x, z, yRef) {               // the ground under a point (what you walk on, or the floor)
    var c = walkConf();
    if (!c) return 0;
    var ms = walkMeshList(c, performance.now()), fl = floor.visible && yRef + 0.6 >= 0 ? 0 : null;
    if (!ms.length) return fl != null ? fl : yRef;
    var h = walkHit(new V3(x, yRef + 0.6, z), new V3(0, -1, 0), 4, ms);
    return h ? (fl != null ? Math.max(fl, h.point.y) : h.point.y) : fl;
  }
  // pose a person's body: head (eyes) position and rotation, hand targets (world, or null), hand rotations, the ground
  // under them now (their feet's level), dt, whether they are off the ground
  // a body's own light (avatars.json "light": {"color", "intensity", "distance", "bone"}): a fiery body glows on what
  // is around it, from its chest, flickering a little; it follows the file as it changes
  function bodyGlow(r) {
    var m = avatarMeta[r.file], L = m && m.light;
    if (!L) { if (r.glow) { if (r.glow.parent) r.glow.parent.remove(r.glow); r.glow = null; } return; }
    if (!r.glow) {
      var bone = r.B[L.bone] || r.B.Spine2 || r.B.Spine1 || r.B.Spine || r.B.Hips;
      r.glow = new THREE.PointLight(0xff2a10, 0, 4, 2); r.glow.name = 'body light'; r.glow.layers.enableAll(); bone.add(r.glow);
    }
    r.glow.color.set(L.color || '#ff2a10'); r.glow.distance = +L.distance || 4;
    var t = performance.now() / 1000, sd = r.glowSeed || (r.glowSeed = Math.random() * 50);
    r.glow.intensity = (+L.intensity || 2) * (0.84 + 0.1 * Math.sin(t * 3.1 + sd) + 0.06 * Math.sin(t * 7.3 + sd * 2));
  }
  function poseRig(r, headPos, headQuat, handT, handQ, groundY, dt, air, climb, fly) {
    bodyGlow(r);
    if (rigAnimSetup(r)) return poseRigClips(r, headPos, headQuat, handT, handQ, groundY, dt, !!air, climb || null, !!fly);
    var B = r.B, cal = r.cal;
    Object.keys(r.rest).forEach(function (n) { B[n].quaternion.copy(r.rest[n]); });
    var hy = yawOf(headQuat); if (r.yaw == null) r.yaw = hy;
    var dy = Math.atan2(Math.sin(hy - r.yaw), Math.cos(hy - r.yaw));
    // how fast it moves (to step, swing and lean)
    if (r.last) { var inst = headPos.clone().sub(r.last).setY(0).divideScalar(Math.max(dt, 1e-3)); if (inst.length() > 12) inst.set(0, 0, 0); r.vel.lerp(inst, Math.min(1, dt * 6)); }
    r.last = headPos.clone();
    var speed = r.vel.length();
    if (speed > 0.6) { var my = Math.atan2(-r.vel.x, -r.vel.z), dm = Math.atan2(Math.sin(my - hy), Math.cos(my - hy)); if (Math.abs(dm) < 1.2) dy = Math.atan2(Math.sin(hy + dm * 0.5 - r.yaw), Math.cos(hy + dm * 0.5 - r.yaw)); }
    r.yaw += dy * Math.min(1, dt * (Math.abs(dy) > 0.7 || speed > 0.5 ? 7 : 1.6));   // (the body follows the head, faster when walking)
    var yq = new Q4().setFromAxisAngle(UP, r.yaw), fwd = new V3(0, 0, -1).applyQuaternion(yq), right = new V3(1, 0, 0).applyQuaternion(yq);
    // the hips: below the eyes as in the model, never higher than its straight legs allow
    var hips = headPos.clone().add(cal.eyeToHips.clone().applyQuaternion(yq));
    var air = groundY == null || hips.y - groundY > cal.hipsH + 0.35;
    r.air = air ? r.air + dt : 0;
    if (!air) hips.y = Math.min(hips.y, groundY + cal.hipsH - 0.01);
    r.outer.position.set(hips.x, hips.y - cal.hipsH, hips.z); r.outer.quaternion.copy(yq); r.outer.updateMatrixWorld(true);
    // spine: leaning into the way it walks, and towards the neck (the head may lean ahead of the hips); the head (and
    // half of it in the neck) as yours
    var lean = Math.min(0.12, speed * 0.04);
    var neckTarget = headPos.clone().add(new V3(0, -0.2, 0)).addScaledVector(fwd, -0.05 + lean);
    var hq = headQuat.clone().multiply(cal.qHead), nq = new Q4().slerpQuaternions(yq.clone().multiply(cal.qNeck), headQuat.clone().multiply(cal.qNeck), 0.5);
    // ---- the walk: a gait cycle that goes on with the distance walked (two steps a cycle). Each foot is planted
    // (stance) for part of the cycle and swings for the rest: it lifts with its toes, arcs forward and lands heel first
    // where the body will be when it lands, on the ground there (stairs, slopes: a ray finds it). The hips rise over
    // each planted foot and sway towards it; the arms swing against the legs. Standing still, a foot steps only when
    // the body has left it (turning on the spot)
    var L = cal.leftSign, moving = !air && speed > 0.2, run = speed > 2.7;
    var duty = run ? 0.36 : 0.6, S = run ? Math.min(3.4, 1.4 + speed * 0.5) : Math.min(1.8, 0.8 + speed * 0.55);
    var dir = speed > 1e-3 ? r.vel.clone().normalize() : fwd.clone();
    if (moving) r.phase = (r.phase + speed * dt / S) % 1;
    if (!r.F) r.F = [{}, {}];
    var homes = [], hipJs = [], feetPos = [], pitch = [0, 0], fwdOf = [0, 0];
    ['Left', 'Right'].forEach(function (side, k) {
      var sgn = (k === 0 ? 1 : -1) * L, F = r.F[k];
      var up = B[side + 'UpLeg']; up.updateWorldMatrix(true, false); hipJs[k] = new V3().setFromMatrixPosition(up.matrixWorld);
      var home = hips.clone().addScaledVector(right, cal.hipW * sgn * 1.05); home.y = groundY == null ? hips.y - cal.hipsH : groundY; homes[k] = home;
      if (air) { F.pos = null; F.sw = null; F.idle = null; return; }
      if (!F.pos || Math.hypot(F.pos.x - home.x, F.pos.z - home.z) > 2.2) { var g0 = rigGround(home.x, home.z, home.y); F.pos = new V3(home.x, g0 == null ? home.y : g0, home.z); F.sw = null; F.idle = null; }
      var pk = (r.phase + k * 0.5) % 1, foot;
      if (moving) {
        F.idle = null;
        var inSwing = pk >= duty;
        if (inSwing && !F.sw) F.sw = { from: F.pos.clone(), to: F.pos.clone(), gxz: null, gy: F.pos.y };
        if (!inSwing && F.sw) { F.pos = F.sw.to.clone(); F.sw = null; }
        if (F.sw) {
          var u = Math.min(1, Math.max(0, (pk - duty) / (1 - duty))), tLeft = (1 - pk) * S / Math.max(speed, 0.2);
          var land = home.clone().addScaledVector(r.vel, tLeft).addScaledVector(dir, duty * S * 0.5);
          if (!F.sw.gxz || Math.hypot(land.x - F.sw.gxz.x, land.z - F.sw.gxz.z) > 0.08) {
            var g1 = rigGround(land.x, land.z, Math.max(home.y, F.sw.from.y) + 0.45);
            F.sw.gy = (g1 == null || Math.abs(g1 - home.y) > 0.7) ? home.y : g1; F.sw.gxz = land.clone();
          }
          land.y = F.sw.gy; F.sw.to.copy(land);
          var e = u * u * (3 - 2 * u), climb = Math.max(0, land.y - F.sw.from.y);
          foot = F.sw.from.clone().lerp(land, e);
          foot.y = F.sw.from.y + (land.y - F.sw.from.y) * Math.min(1, e * 1.35) + Math.sin(u * Math.PI) * ((run ? 0.16 : 0.09) + speed * 0.02 + climb * 0.8);
          pitch[k] = u < 0.35 ? -0.5 * (1 - u / 0.35) : 0.22 * Math.sin((u - 0.35) / 0.65 * Math.PI * 0.5);   // (toes leaving, then toes up to land heel first)
        } else {
          foot = F.pos.clone();
          var sp2 = pk / duty;                                                    // (heel strike, flat, heel off)
          pitch[k] = sp2 < 0.15 ? 0.22 * (1 - sp2 / 0.15) : sp2 > 0.7 ? -0.5 * (sp2 - 0.7) / 0.3 : 0;
        }
      } else {
        if (F.sw) { F.sw.u = (F.sw.u || 0) + dt / 0.18; var uu = Math.min(1, F.sw.u); foot = F.sw.from.clone().lerp(F.sw.to, uu); foot.y += Math.sin(uu * Math.PI) * 0.05; if (uu >= 1) { F.pos = F.sw.to.clone(); F.sw = null; } }
        else {
          var other = r.F[1 - k];
          if (!F.idle && Math.hypot(F.pos.x - home.x, F.pos.z - home.z) > 0.2 && !(other && other.idle)) {
            var g2 = rigGround(home.x, home.z, home.y + 0.4); F.idle = { from: F.pos.clone(), to: new V3(home.x, (g2 == null || Math.abs(g2 - home.y) > 0.7) ? home.y : g2, home.z), u: 0 };
          }
          if (F.idle) { F.idle.u += dt / 0.3; var ui = Math.min(1, F.idle.u); foot = F.idle.from.clone().lerp(F.idle.to, ui * ui * (3 - 2 * ui)); foot.y += Math.sin(ui * Math.PI) * 0.07; if (ui >= 1) { F.pos = F.idle.to.clone(); F.idle = null; } }
          else foot = F.pos.clone();
        }
      }
      feetPos[k] = foot; fwdOf[k] = foot.clone().sub(home).dot(fwd);
    });
    // the hips: up over each planted foot, down between steps (a run: the other way), swaying towards the planted foot
    if (moving) {
      var bobA = run ? 0.03 : Math.min(0.03, 0.012 + speed * 0.01), ph = r.phase - duty * 0.5;
      hips.y += (run ? -1 : 1) * bobA * Math.cos(4 * Math.PI * ph) - bobA - 0.02;
      hips.addScaledVector(right, L * Math.cos(2 * Math.PI * ph) * (run ? 0.015 : 0.028));
    } else if (!air) hips.y -= 0.015;
    if (!air && feetPos[0] && feetPos[1]) hips.y = Math.min(hips.y, Math.min(feetPos[0].y, feetPos[1].y) + cal.hipsH + 0.02);   // (down a stair: the hips go with the lower foot)
    r.outer.position.set(hips.x, hips.y - cal.hipsH, hips.z); r.outer.updateMatrixWorld(true);
    if (moving) rigOrient(B.Hips, new Q4().setFromAxisAngle(UP, (fwdOf[1] - fwdOf[0]) * L * 0.18).multiply(B.Hips.getWorldQuaternion(new Q4())), 1);   // (the pelvis turns with the legs)
    rigAim(B.Spine, B.Neck, neckTarget, 0.5); rigAim(B.Spine2, B.Neck, neckTarget, 1);
    rigOrient(B.Neck, nq, 1); rigOrient(B.Head, hq, 1);
    ['Left', 'Right'].forEach(function (side, k) {
      var up = B[side + 'UpLeg']; up.updateWorldMatrix(true, false); var hipJ = new V3().setFromMatrixPosition(up.matrixWorld);
      var foot = air ? hipJ.clone().add(new V3(0, -(cal.thigh + cal.shin) * 0.78, 0)).addScaledVector(fwd, 0.12 + (k ? 0.1 : -0.05)) : feetPos[k];
      var lift = pitch[k] < 0 ? -pitch[k] * 0.16 : 0;                             // (heel up: the ankle rises over the toes)
      var ankle = foot.clone().add(new V3(0, cal.ankleH + lift, 0));
      var pole = hipJ.clone().addScaledVector(fwd, 1).add(new V3(0, -0.3, 0));
      var sol = ik2(hipJ, ankle, cal.thigh, cal.shin, pole);
      rigAim(up, B[side + 'Leg'], sol.joint); rigAim(B[side + 'Leg'], B[side + 'Foot'], sol.end);
      var fq = new Q4().setFromAxisAngle(right, air ? -0.4 : pitch[k]).multiply(yq.clone().multiply(cal.qFoot[k]));
      rigOrient(B[side + 'Foot'], fq, 1);
      if (pitch[k] < -0.05 && B[side + 'ToeBase']) rigOrient(B[side + 'ToeBase'], yq.clone().multiply(cal.qToe[k]), 1);   // (the toes stay on the ground)
    });
    // the arms: to the controllers, else swinging against the legs (the left arm forward with the right leg)
    ['Left', 'Right'].forEach(function (side, k) {
      var s = (k === 0 ? 1 : -1) * L, arm = B[side + 'Arm']; arm.updateWorldMatrix(true, false);
      var sh = new V3().setFromMatrixPosition(arm.matrixWorld), target = handT && handT[k];
      if (!target) {
        var swing = moving ? Math.max(-0.35, Math.min(0.35, -fwdOf[k] * (run ? 0.75 : 0.55))) : 0;
        target = sh.clone().add(new V3(0, -(cal.uarm + cal.farm) * (0.92 - Math.abs(swing) * 0.25 - (run ? 0.18 : 0)), 0)).addScaledVector(right, 0.07 * s).addScaledVector(fwd, 0.05 + swing);
        if (air) target.add(new V3(0, 0.25, 0)).addScaledVector(right, 0.18 * s);
      }
      var pole = sh.clone().addScaledVector(right, 0.3 * s).add(new V3(0, -0.6, 0)).addScaledVector(fwd, -0.45);
      var sol = ik2(sh, target, cal.uarm, cal.farm, pole);
      rigAim(arm, B[side + 'ForeArm'], sol.joint); rigAim(B[side + 'ForeArm'], B[side + 'Hand'], sol.end);
      var mid = B[side + 'HandMiddle1'];
      if (mid && handQ && handQ[k]) rigAim(B[side + 'Hand'], mid, sol.end.clone().add(new V3(0, 0, -0.12).applyQuaternion(handQ[k])));
    });
  }
  // a body that fades (going into a portal, coming out of one): its own copies of its materials, made see-through
  // (now: put together from pieces. The body is cut into small blocks, about 14 cm, each with its own moment, the feet
  // a little sooner than the head; a block flashes amber as it comes, and goes the same way backwards. Its materials:
  // its own copies, with the pieces in their shader, the same shader all along, so nothing new is built mid-way)
  var DIS_FN = 'float holoDisH(vec3 p) { return fract(sin(dot(p, vec3(127.1, 311.7, 74.7))) * 43758.5453); }\n' +
    'float holoDisN(vec3 p) { float piece = holoDisH(floor(p * 34.0)); float up = clamp(p.y / 1.9, 0.0, 1.0); return clamp(piece * 0.8 + up * 0.2, 0.0, 1.0); }\n';
  function dissolveMat(m, U) {
    var prev = m.onBeforeCompile;
    m.onBeforeCompile = function (sh, r) {
      if (prev) prev.call(this, sh, r);
      sh.uniforms.uDis = U.dis; sh.uniforms.uDisO = U.o; sh.uniforms.uDisC = U.c;
      sh.vertexShader = 'varying vec3 vDisP;\n' + sh.vertexShader.replace('#include <project_vertex>', '#include <project_vertex>\n  vDisP = (modelMatrix * vec4(transformed, 1.0)).xyz;');
      sh.fragmentShader = 'varying vec3 vDisP;\nuniform float uDis;\nuniform vec3 uDisO;\nuniform vec3 uDisC;\n' + DIS_FN + sh.fragmentShader
        .replace('#include <clipping_planes_fragment>', '#include <clipping_planes_fragment>\n  float disEdge = 0.0;\n  if (uDis < 0.999) { float dn = holoDisN(vDisP - uDisO); float th = uDis * 1.2 - 0.1; if (dn > th) discard; disEdge = 1.0 - smoothstep(0.0, 0.06, th - dn); }')
        .replace('#include <dithering_fragment>', '#include <dithering_fragment>\n  gl_FragColor.rgb += uDisC * disEdge * 2.2;');
    };
    var pk = m.customProgramCacheKey; m.customProgramCacheKey = function () { return (pk ? pk.call(this) : '') + '|holoDis'; };
    m.needsUpdate = true;
  }
  function fadeGroup(g, f, store) {
    if (store.disG !== g) {                      // (a new body: its materials made ready once)
      store.disG = g; store.fadeLast = null;
      store.U = { dis: { value: 1 }, o: { value: new V3() }, c: { value: new THREE.Color(0.2, 1.0, 0.45) } };   // (the pieces flash green)
      g.traverse(function (m) {
        if (!m.isMesh || !m.material || m.isSprite) return;
        var arr = Array.isArray(m.material) ? m.material : [m.material];
        var cl = arr.map(function (x) { var c = x.clone(); dissolveMat(c, store.U); return c; });
        m.material = Array.isArray(m.material) ? cl : cl[0];
      });
    }
    if (f > 0.001 && f < 0.999) g.getWorldPosition(store.U.o.value);   // (the pieces stay put on the body as it moves)
    if (store.fadeLast === f) return; store.fadeLast = f;
    store.U.dis.value = f; g.visible = f > 0.01;
  }

  // ---------------------------------------------------------------- the animator: motion-capture clips on the bodies
  // The clips are the FBX files in animations/ (Mixamo, "Without Skin"), read with the FBX reader in
  // tools/fbx-loader.js (or GLB files: a file of several clips gives each by its own name). Each file's name says
  // what it is: idle, walking, walking backwards, left / right strafe walk, running, ascending / descending stairs,
  // left / right turn, jump, falling idle, falling to landing (a missing right strafe or right turn is the left one
  // mirrored); any other clip is kept by its name. Each clip is fitted once to each body (retargeting: the motion of
  // every bone, as turns in the world from the clip's own rest pose, put on the body's bones once they are laid as in
  // that rest pose; the hips' rise and fall scaled to the body's height). Then every body has a mixer that blends
  // them by how it moves: idle, walking (forward, back, to the sides, blended by the direction), running, on stairs,
  // turning on the spot, the jump, the fall and the landing, all stepping together (one phase for all the walking
  // clips); its feet reach the ground under them (uneven ground: the hips go down for the lower foot), its head turns
  // with yours, its hands reach the controllers in a headset
  var anim = { lib: {}, gen: 0, reader: null, readerP: null, busy: {}, failed: {}, done: {}, diagT: null };
  // the talking gestures, tuned without reloading: holodeck/gestures.json {"skip": ["Talking"], "strength": 0.7, "seated": 0.5}
  var gest = { skip: [], strength: 1, seated: 1, thigh: 0.085, v: 0 };
  function loadGest() {
    var a = ctx.assets.find ? ctx.assets.find('holodeck/gestures.json') : null; if (!a) return;
    Promise.resolve(ctx.assets.json(a)).then(function (d) {
      d = d || {}; var sk = (Array.isArray(d.skip) ? d.skip : []).map(function (x) { return 'talk-' + String(x).replace(/^.*\//, '').replace(/\.(fbx|glb)$/i, '').toLowerCase().replace(/[^a-z0-9]+/g, '-'); });
      var st = Math.max(0, Math.min(1, d.strength == null ? 1 : +d.strength)), se = Math.max(0, Math.min(1, d.seated == null ? st : +d.seated));
      gest.thigh = d.thigh == null ? 0.085 : Math.max(0, Math.min(0.25, +d.thigh || 0));   // (seated: the hands kept this far from the thigh bone, plus a palm's depth)
      if (sk.join() !== gest.skip.join() || st !== gest.strength || se !== gest.seated) { gest.skip = sk; gest.strength = st; gest.seated = se; gest.v++; }
    }, function () { });
  }
  loadGest(); on('assets', loadGest);
  function animKey(name) {                       // what a clip is, from its file's name
    var n = String(name).replace(/^.*\//, '').replace(/\.(fbx|glb)$/i, '').replace(/\s*\(\d+\)\s*$/, '').toLowerCase();
    if (/stand(ing)?\s*to\s*sit|sit(ting)?\s*down/.test(n)) return 'sitDown';      // (sitting: down into a seat, seated, up again)
    if (/sit(ting)?\s*to\s*stand|stand(ing)?\s*up/.test(n)) return 'standUp';
    if (/sitting|sit\s*idle|seated/.test(n)) return 'sitIdle';
    if (/crouch/.test(n)) return /walk/.test(n) ? 'crouchWalk' : 'crouch';   // (Crouch Idle, Crouched Walking)
    if (/clap/.test(n)) return 'clap';                                       // (Clapping)
    if (/wav(e|ing)|greet/.test(n)) return 'wave';                           // (Waving, Standing Greeting)
    if (/kick/.test(n)) return 'kick';                                       // (Kicking, Mma Kick: played once, from a world script)
    if (/punch|jab|hook|uppercut/.test(n)) return 'punch';                   // (Punching, Cross Punch)
    if (/push|shove/.test(n)) return 'push';                                 // (Pushing, Shove)
    if (/talk|explain|gestur|meeting|argu|speech|convers|discuss/.test(n)) return 'talk-' + n.replace(/[^a-z0-9]+/g, '-');   // (Talking, Explaining, Hand Gesture...: played while it speaks)
    if (/climb|vault|step\s*up|clamber/.test(n)) return 'climb';
    if (/fall.*land|land/.test(n)) return 'land';
    if (/falling\s*idle|fall.*(idle|loop)|^falling$/.test(n)) return 'fall';
    if (/jump/.test(n)) return 'jump';
    if (/ascend|up.*stair|stairs?\s*up/.test(n)) return 'up';
    if (/descend|down.*stair|stairs?\s*down/.test(n)) return 'down';
    if (/strafe/.test(n)) return /right/.test(n) ? 'strafeR' : 'strafeL';
    if (/turn/.test(n) && !/walk|run/.test(n)) return /right/.test(n) ? 'turnR' : 'turnL';
    if (/backward/.test(n)) return /run/.test(n) ? 'runBack' : 'back';
    if (/run/.test(n)) return 'run';
    if (/walk/.test(n)) return 'walk';
    if (/idle/.test(n)) return 'idle';
    return n.replace(/[^a-z0-9]+/g, '-');
  }
  // a clip in a folder of animations/ (animations/male/Walking.fbx) is for the bodies of that style (avatars.json
  // "anims": "male"); the others use the clips at the top of animations/
  // ... or a trailing capital M or F on the clip's name (WalkingM.fbx: male, IdleF.fbx: female), or " male" / "_female"
  function animStyle(name) {
    var m = /^animations\/([^\/]+)\//i.exec(name); if (m) return '@' + m[1].toLowerCase();
    var b = String(name).replace(/^.*\//, '').replace(/\.(fbx|glb)$/i, '').replace(/\s*\(\d+\)\s*$/, '');
    if (/[a-z]M$/.test(b) || /[\s_-]male$/i.test(b)) return '@male';
    if (/[a-z]F$/.test(b) || /[\s_-]female$/i.test(b)) return '@female';
    return '';
  }
  function baseKey(k) { return String(k).split('@')[0]; }
  // how fast each kind of walking clip moves (m/s, its own pace) and which way (only when its stride can't be measured)
  var ANIM_PACE = { walk: [1.4, 'f'], back: [1.15, 'b'], strafeL: [1.05, 'l'], strafeR: [1.05, 'r'], run: [3.7, 'f'], runBack: [3, 'b'], up: [0.9, 'f'], down: [0.9, 'f'] };
  function animReader() {
    if (anim.reader) return Promise.resolve(anim.reader);
    if (anim.readerP) return anim.readerP;
    var a = ctx.assets.find(['tools/fbx-loader.js']) || ctx.assets.list().filter(function (x) { return /(^|\/)fbx-loader\.js$/i.test(x.name); })[0];
    if (!a) { var er = new Error('the FBX reader (tools/fbx-loader.js) is missing'); er.later = true; return Promise.reject(er); }
    anim.readerP = ctx.assets.text(a).then(function (code) { anim.reader = new Function('__T', code)(THREE); return anim.reader; });
    anim.readerP.catch(function () { anim.readerP = null; });
    return anim.readerP;
  }
  function checkAnims() {
    var files = ctx.assets.list().filter(function (a) { return /^animations\/.+\.(fbx|glb)$/i.test(a.name); }).sort(function (x, y) { return x.name.length - y.name.length || (x.name < y.name ? -1 : 1); });
    var want = {}; files.forEach(function (a) { var k = animKey(a.name) + animStyle(a.name); if (want[k] && /^idle(@|$)/.test(k)) k = k.replace(/^idle/, 'idle~' + String(a.name).replace(/^.*\//, '').replace(/\.(fbx|glb)$/i, '').toLowerCase().replace(/[^a-z0-9]+/g, '-')); if (!want[k]) want[k] = a; });   // (several idle files: each a variant, idle~<name>)
    var ids = {}; files.forEach(function (a) { ids[a.id] = 1; });
    Object.keys(anim.lib).forEach(function (k) { if (!ids[anim.lib[k].id] || (want[k] && anim.lib[k].fromPack && want[k].id !== anim.lib[k].id)) { delete anim.lib[k]; anim.gen++; } });
    Object.keys(want).forEach(function (k) {
      var a = want[k], e = anim.lib[k];
      if ((e && e.id === a.id) || anim.busy[k] === a.id || (anim.failed[a.id] && Date.now() - anim.failed[a.id] < 15000) || (anim.done[a.id] && (!e || e.fromPack))) return;
      anim.busy[k] = a.id;
      var read = /\.glb$/i.test(a.name) ? ctx.assets.buffer(a).then(function (buf) {   // (a GLB: its scene and its clips)
        var GL = THREE.GLTFLoader || (THREE.addons && THREE.addons.GLTFLoader);
        return new Promise(function (res, rej) { new GL().parse(buf, '', function (gl) { gl.scene.animations = gl.animations; res(gl.scene); }, rej); });
      }) : animReader().then(function (L) { return ctx.assets.buffer(a).then(function (buf) { return new L().parse(buf, ''); }); });
      read.then(function (g) {
        if (anim.busy[k] !== a.id) return; delete anim.busy[k];
        var clips = (g.animations || []).filter(function (c) { return c.tracks.length > 3; });
        if (!clips.length) throw new Error('no motion in it');
        if (clips.length === 1) anim.lib[k] = animSource(k, a, g, clips[0]);
        else clips.forEach(function (c) {             // (a file of several clips: each by its own name)
          var k2 = animKey(c.name) + animStyle(a.name); if (anim.lib[k2] && !anim.lib[k2].fromPack) return;
          anim.lib[k2] = animSource(k2, a, g, c); anim.lib[k2].fromPack = true;
        });
        anim.done[a.id] = 1; anim.gen++;
        clearTimeout(anim.diagT); anim.diagT = later(animDiag, 1500);
      }).catch(function (e) { delete anim.busy[k]; if (e && e.later) { if (!anim.saidReader) { anim.saidReader = true; note('Animations: ' + e.message); } return; } anim.failed[a.id] = Date.now(); note('Animation ' + a.name + ' (tried again shortly): ' + (e && e.message || e)); });
    });
  }
  on('assets', checkAnims); later(checkAnims, 1500);
  var MAIN_CHILD = { Spine: 'Spine1', Spine1: 'Spine2', Spine2: 'Neck', Neck: 'Head', Head: 'HeadTop_End', Shoulder: 'Arm', Arm: 'ForeArm', ForeArm: 'Hand', Hand: 'HandMiddle1', UpLeg: 'Leg', Leg: 'Foot', Foot: 'ToeBase', ToeBase: 'Toe_End' };
  function mainChild(n, B) {                     // the bone a bone points at (to lay the bodies alike)
    var side = /^(Left|Right)/.exec(n), base = side ? n.slice(side[1].length) : n, c = MAIN_CHILD[base];
    if (c) { c = (side && /^(Arm|ForeArm|Hand|HandMiddle1|Leg|Foot|ToeBase|Toe_End)$/.test(c) ? side[1] : '') + c; if (B[c]) return c; }
    var m = /^(.*?)(\d)$/.exec(n); if (m && B[m[1] + (+m[2] + 1)]) return m[1] + (+m[2] + 1);   // (fingers: Index1 -> Index2 ...)
    if (n === 'Spine' && B.Spine2) return 'Spine2'; if (n === 'Spine1' && B.Neck) return 'Neck';   // (a spine of fewer bones)
    return null;
  }
  function mirrorName(n) { return /^Left/.test(n) ? 'Right' + n.slice(4) : /^Right/.test(n) ? 'Left' + n.slice(5) : n; }
  function animSource(k, asset, g, clip) {       // a clip, with its skeleton at rest: what it needs to be fitted to bodies
    var B = {};
    clip.tracks.forEach(function (tr) {
      var pn = THREE.PropertyBinding.parseTrackName(tr.name), node = THREE.PropertyBinding.findNode(g, pn.nodeName);
      if (node) { var n = rigName(node.name); if (!B[n]) B[n] = node; }
    });
    g.traverse(function (o) { if ((o.isBone || /mixamorig/i.test(o.name)) && !B[rigName(o.name)]) B[rigName(o.name)] = o; });
    var rest = new Map(); g.traverse(function (o) { rest.set(o, [o.position.clone(), o.quaternion.clone(), o.scale.clone()]); });
    var src = { key: k, id: asset.id, file: asset.name, g: g, clip: clip, B: B, rest: rest, dur: clip.duration, meta: {} };
    srcRest(src);
    // where it is in its own space at rest: which way it faces, its left, its height
    var P = function (n) { return B[n] ? new V3().setFromMatrixPosition(B[n].matrixWorld) : new V3(); };
    g.updateMatrixWorld(true);
    var f = P('LeftToeBase').add(P('RightToeBase')).sub(P('LeftFoot')).sub(P('RightFoot')).setY(0); if (f.lengthSq() < 1e-10) f.set(0, 0, 1); f.normalize();
    var left = P('LeftUpLeg').sub(P('RightUpLeg')).setY(0); left.addScaledVector(f, -left.dot(f)); if (left.lengthSq() < 1e-10) left.set(1, 0, 0); left.normalize();
    var foot0 = Math.min(P('LeftToeBase').y, P('RightToeBase').y, P('LeftFoot').y, P('RightFoot').y);
    src.fwd = f; src.left = left; src.hips0 = P('Hips'); src.h = Math.max(1e-4, src.hips0.y - foot0); src.foot0 = foot0;
    // its timing: when the feet leave the ground and land (a jump, a landing), and where the left foot is furthest
    // the way it goes (walks: the start of a step, to keep all the walks in step)
    var N = Math.max(2, Math.ceil(src.dur * 30) + 1), lows = [], lead = [], pace = ANIM_PACE[baseKey(k)], dir = pace ? ({ f: f, b: f.clone().negate(), l: left, r: left.clone().negate() })[pace[1]] : f;
    var fd = [], fy = [], hm = new V3(), hlo = new V3(1e9, 0, 1e9), hhi = new V3(-1e9, 0, -1e9);
    for (var i = 0; i < N; i++) {
      var t = src.dur * i / (N - 1); srcPose(src, t);
      lows.push(Math.min(P('LeftToeBase').y, P('RightToeBase').y, P('LeftFoot').y, P('RightFoot').y) - foot0);
      lead.push(P('LeftFoot').sub(P('Hips')).dot(dir) - P('RightFoot').sub(P('Hips')).dot(dir));
      var hp0 = P('Hips'); hm.add(hp0); hlo.min(hp0); hhi.max(hp0);
      fd.push([P('LeftFoot').sub(hp0).dot(dir), P('RightFoot').sub(hp0).dot(dir)]); fy.push([P('LeftFoot').y, P('RightFoot').y]);
    }
    // the hips' middle place (to keep their sway, so the feet stay where they stand), unless the clip goes somewhere
    src.hipsMean = hm.divideScalar(N); src.hipsMean.y = src.hips0.y;
    src.inPlace = Math.max(hhi.x - hlo.x, hhi.z - hlo.z) < src.h * 0.3;
    // its stride: how far the foot on the ground goes back under the hips in one cycle (so the feet don't slide), in
    // lengths of its leg
    if (pace && B.LeftUpLeg && B.LeftLeg) {
      var trav = 0; for (i = 1; i < N; i++) { var on = fy[i][0] + fy[i - 1][0] < fy[i][1] + fy[i - 1][1] ? 0 : 1, dd = fd[i][on] - fd[i - 1][on]; if (dd < 0) trav -= dd; }
      var legS = P('LeftUpLeg').distanceTo(P('LeftLeg')) + P('LeftLeg').distanceTo(P('LeftFoot'));
      if (legS > 1e-6 && trav / legS > 0.3 && trav / legS < 6) src.meta.stride = trav / legS;
    }
    srcRest(src);
    var lo = Math.min.apply(null, lows), hiI = lows.indexOf(Math.max.apply(null, lows)), th = src.h * 0.05;
    var take = 0; for (i = 0; i < N; i++) if (lows[i] > lo + th) { take = i; break; }
    var imp = 0; for (i = hiI; i < N; i++) if (lows[i] <= lo + th * 0.6) { imp = i; break; }
    src.meta.takeoff = Math.max(0, take - 3) / (N - 1) * src.dur;
    src.meta.impact = Math.max(0, imp - 2) / (N - 1) * src.dur;
    src.meta.lead = lead.indexOf(Math.max.apply(null, lead)) / (N - 1);
    src.meta.air = Math.max.apply(null, lows) / src.h;
    return src;
  }
  function srcRest(s) { s.rest.forEach(function (v, o) { o.position.copy(v[0]); o.quaternion.copy(v[1]); o.scale.copy(v[2]); }); s.g.updateMatrixWorld(true); }
  function srcPose(s, t) {                       // the clip's skeleton as it is at time t
    if (!s.interp) {
      s.interp = [];
      s.clip.tracks.forEach(function (tr) {
        var pn = THREE.PropertyBinding.parseTrackName(tr.name), node = THREE.PropertyBinding.findNode(s.g, pn.nodeName);
        if (node && (pn.propertyName === 'quaternion' || pn.propertyName === 'position')) s.interp.push([node, pn.propertyName, tr.createInterpolant()]);
      });
    }
    s.interp.forEach(function (x) { var v = x[2].evaluate(t); if (x[1] === 'quaternion') x[0].quaternion.fromArray(v).normalize(); else x[0].position.fromArray(v); });
    s.g.updateMatrixWorld(true);
  }
  var _m4 = new M4(), _dp = new V3(), _ds = new V3(), _dq = new Q4();
  function worldQ(o, inv) { _m4.multiplyMatrices(inv, o.matrixWorld).decompose(_dp, _dq, _ds); return _dq.clone(); }
  function worldP(o, inv) { return new V3().setFromMatrixPosition(_m4.multiplyMatrices(inv, o.matrixWorld)); }
  // a clip fitted to a body: its own copy of the motion, for that body's bones (mirror: left and right swapped)
  function bakeFor(t, k, mirror) {
    var s = anim.lib[k]; if (!s || !t || !t.gltf) return null;
    var key = k + (mirror ? '~m' : '') + '@' + s.id;
    if (t.bakes[key]) return t.bakes[key];
    var T = t.gltf.scene, TB = t.B;
    T.updateMatrixWorld(true); var invT = new M4().copy(T.matrixWorld).invert();
    srcRest(s); var invS = new M4().copy(s.g.matrixWorld).invert();
    var names = Object.keys(TB).filter(function (n) { return s.B[mirror ? mirrorName(n) : n]; });
    // the body, in its own space at rest: its bones' turns (WT), which way it faces, its height
    var WT = {}, PT = {}; Object.keys(TB).forEach(function (n) { WT[n] = worldQ(TB[n], invT); PT[n] = worldP(TB[n], invT); });
    var fT = PT.LeftToeBase.clone().add(PT.RightToeBase).sub(PT.LeftFoot).sub(PT.RightFoot).setY(0); if (fT.lengthSq() < 1e-10) fT.set(0, 0, 1); fT.normalize();
    var C = new Q4().setFromUnitVectors(s.fwd, fT), Ci = C.clone().invert();
    var hT = PT.Hips.y - Math.min(PT.LeftToeBase.y, PT.RightToeBase.y, PT.LeftFoot.y, PT.RightFoot.y), kH = hT / s.h;
    // the clip's skeleton at rest: its bones' turns and places (WS, PS); mir: a turn seen in the mirror (left <-> right)
    var WS = {}, PS = {}; Object.keys(s.B).forEach(function (n) { WS[n] = worldQ(s.B[n], invS); PS[n] = worldP(s.B[n], invS); });
    var L = s.left, mir = function (q) { var v = new V3(q.x, q.y, q.z), a = v.dot(L); v.addScaledVector(L, -2 * a).negate(); return new Q4(v.x, v.y, v.z, q.w); };
    // the body laid as the clip's skeleton is at rest (each bone pointing the same way): A[n], in the clip's space
    var A = {};
    names.forEach(function (n) {
      var sn = mirror ? mirrorName(n) : n, c = mainChild(n, TB), sc = c && (mirror ? mirrorName(c) : c);
      if (!c || !s.B[sc] || n === 'Hips') { A[n] = new Q4(); return; }
      var dT = PT[c].clone().sub(PT[n]).applyQuaternion(Ci), dS = PS[sc].clone().sub(PS[sn]);
      if (mirror) dS.addScaledVector(L, -2 * dS.dot(L));
      if (dT.lengthSq() < 1e-12 || dS.lengthSq() < 1e-12) { A[n] = new Q4(); return; }
      A[n] = new Q4().setFromUnitVectors(dT.normalize(), dS.normalize());
    });
    // the bones in order (parents first), and the hips' parent at rest
    var order = []; T.traverse(function (o) { if (o.isBone) order.push(o); });
    var hipsB = TB.Hips, hipsParInv = new M4().multiplyMatrices(invT, hipsB.parent.matrixWorld).invert();
    var N = Math.max(2, Math.ceil(s.dur * 30) + 1), times = new Float32Array(N), qv = {}, pv = new Float32Array(N * 3);
    names.forEach(function (n) { qv[n] = new Float32Array(N * 4); });
    var AT = new Map(), tmp = new Q4(), D = new Q4();
    var bk = baseKey(k), riseY = 0;   // (the stairs: the clip's hips climb (or go down) a step or two over a cycle, its feet staying on their steps)
    if (bk === 'up' || bk === 'down') { srcPose(s, 0); var yS = worldP(s.B.Hips, invS).y; srcPose(s, s.dur * 0.95); riseY = (worldP(s.B.Hips, invS).y - yS) / 0.95; }   // (its last frame is its first again (a loop): the climb measured just before it, over the whole cycle)
    // a turn on the spot (turnL, turnR): the clip's own turn taken out (its hips' yaw, from every bone), so the body keeps
    // facing where it faces and only the steps remain: the body itself turns as its person does, and the clip's time
    // follows the angle turned (clip.turnTotal: how far the clip turns), so a foot on the ground stays where it is
    var isTurn = bk === 'turnL' || bk === 'turnR', ySt = new Q4(), y0T = null, yPrev = null, yAcc = 0;
    for (var i = 0; i < N; i++) {
      var time = s.dur * i / (N - 1); times[i] = time; srcPose(s, time);
      AT.clear();
      if (isTurn && s.B.Hips && WS.Hips) {
        var Dh = worldQ(s.B.Hips, invS).multiply(tmp.copy(WS.Hips).invert()); if (mirror) Dh = mir(Dh);
        var fz = new V3(0, 0, 1).applyQuaternion(Dh), yT = Math.atan2(fz.x, fz.z);
        if (yPrev != null) yAcc += Math.atan2(Math.sin(yT - yPrev), Math.cos(yT - yPrev)); yPrev = yT; if (y0T == null) y0T = yT;
        ySt.setFromAxisAngle(new V3(0, 1, 0), -(y0T + yAcc));
      }
      order.forEach(function (b) {
        var n = t.canon.get(b), par = b.parent, pq = par && AT.has(par) ? AT.get(par) : (par ? worldQ(par, invT) : new Q4());
        if (TB[n] !== b || !qv[n]) { AT.set(b, pq.clone().multiply(b.quaternion)); return; }
        var sn = mirror ? mirrorName(n) : n;
        D.copy(worldQ(s.B[sn], invS)).multiply(tmp.copy(WS[sn]).invert());          // how the clip's bone turned from its rest
        if (mirror) D.copy(mir(D));
        if (isTurn) D.premultiply(ySt);
        var at = C.clone().multiply(D).multiply(A[n]).multiply(Ci).multiply(WT[n]);   // the same turn, on the body laid as the clip
        AT.set(b, at);
        var lq = pq.clone().invert().multiply(at);
        if (i && qv[n][(i - 1) * 4] * lq.x + qv[n][(i - 1) * 4 + 1] * lq.y + qv[n][(i - 1) * 4 + 2] * lq.z + qv[n][(i - 1) * 4 + 3] * lq.w < 0) lq.set(-lq.x, -lq.y, -lq.z, -lq.w);
        lq.toArray(qv[n], i * 4);
      });
      // the hips: up and down as in the clip (scaled to the body), not across (the body goes where its person goes)
      var dp = worldP(s.B.Hips, invS).sub(s.hips0);
      var hp = PT.Hips.clone(); if (baseKey(k) !== 'climb') hp.y += dp.y * kH;   // (a climb: the body itself goes up)
      if (baseKey(k) !== 'climb' && s.inPlace && s.hipsMean) {   // (its sway, about its middle: the feet stay put)
        var sw = worldP(s.B.Hips, invS).sub(s.hipsMean).setY(0); if (mirror) sw.addScaledVector(L, -2 * sw.dot(L));
        hp.addScaledVector(sw.applyQuaternion(C), kH);
      }
      hp.applyMatrix4(hipsParInv).toArray(pv, i * 3);
    }
    srcRest(s);
    var tracks = names.filter(function (n) { return qv[n]; }).map(function (n) { return new THREE.QuaternionKeyframeTrack(TB[n].name + '.quaternion', times, qv[n]); });
    tracks.push(new THREE.VectorKeyframeTrack(hipsB.name + '.position', times, pv));
    var clip = new THREE.AnimationClip(k + (mirror ? '-mirror' : ''), s.dur, tracks);
    clip.rise = riseY * kH;   // (the stairs: how far its hips climb (or go down) in one cycle, for this body)
    if (isTurn) clip.turnTotal = Math.abs(yAcc) > 0.3 ? Math.abs(yAcc) : Math.PI / 2;
    t.bakes[key] = clip; return clip;
  }
  function rigAnimSetup(r) {                     // a body's mixer, with every clip fitted to it
    if (r.animGen === anim.gen) return !!r.mixer;
    r.animGen = anim.gen;
    if (r.mixer) { r.mixer.stopAllAction(); r.mixer.uncacheRoot(r.root); Object.keys(r.rest).forEach(function (n) { r.B[n].quaternion.copy(r.rest[n]); }); r.B.Hips.position.copy(r.hipsRest); }
    r.mixer = null; r.acts = {};
    if (!r.tpl || !anim.lib.idle || !anim.lib.walk) return false;
    var mixer = new THREE.AnimationMixer(r.root), acts = {};
    var add = function (k, src, mirror) {
      var c = bakeFor(r.tpl, src, mirror); if (!c) return;
      var a = mixer.clipAction(c); a.play(); a.setEffectiveWeight(0); a.timeScale = 0;
      acts[k] = { a: a, dur: c.duration, meta: anim.lib[src].meta, mirror: !!mirror, src: src, rise: c.rise || 0, turnTotal: c.turnTotal || 0 };
    };
    try {
      var sty = avatarMeta[r.file] && (avatarMeta[r.file].anims || avatarMeta[r.file].style), suf = sty ? '@' + String(sty).toLowerCase() : null;
      Object.keys(anim.lib).forEach(function (k) {   // (the body's own style of each clip, if there is one)
        if (/^idle~/.test(k)) return;   // (idle variants: one of them below)
        if (k.indexOf('@') < 0) add(k, suf && anim.lib[k + suf] ? k + suf : k, false);
        else if (suf && k.slice(-suf.length) === suf && !anim.lib[baseKey(k)]) add(baseKey(k), k, false);
      });
      var iv = Object.keys(anim.lib).filter(function (k) { return k === 'idle' || /^idle~[^@]*$/.test(k); }).sort();   // (each person their own idle: one of the idle files, kept for that body)
      if (iv.length > 1) { if (r.idleSeed == null) r.idleSeed = Math.random(); var ik = iv[Math.floor(r.idleSeed * iv.length) % iv.length]; if (ik !== 'idle') add('idle', ik, false); r.idleClip = ik; }
      if (!acts.strafeR && anim.lib.strafeL) add('strafeR', 'strafeL', true);
      if (!acts.strafeL && anim.lib.strafeR) add('strafeL', 'strafeR', true);
      if (anim.lib.turnR) add('turnL', 'turnR', true);   // (a right turn there: the left one is its mirror image, the same steps both ways)
      else if (anim.lib.turnL) add('turnR', 'turnL', true);
      Object.keys(acts).forEach(function (k) {   // (each talking clip also mirrored (left and right swapped), and a second copy of each: a stretch of a clip can fade into another stretch of the same one)
        if (!/^talk-/.test(k) || k.indexOf('~') >= 0) return;
        add(k + '~m', acts[k].src, true);
        [k, k + '~m'].forEach(function (kk) { var x = acts[kk]; if (!x) return; var c2 = x.a.getClip().clone(); c2.name = c2.name + '-2'; var a2 = mixer.clipAction(c2); a2.play(); a2.setEffectiveWeight(0); a2.timeScale = 0; acts[kk + '~2'] = { a: a2, dur: x.dur, meta: x.meta, mirror: x.mirror, src: x.src, rise: 0 }; });
      });
      Object.keys(acts).forEach(function (k) {   // (the talking clips' upper body alone: for talking seated, the legs left to the seat)
        if (!/^talk-/.test(k) || k.indexOf('~') >= 0) return;
        var c0 = acts[k].a.getClip(), tr = c0.tracks.filter(function (t) { return /(Spine|Neck|Shoulder|Arm|Hand|Thumb|Index|Middle|Ring|Pinky)/.test(t.name) && !/position|Hips/.test(t.name); });
        if (!tr.length) return;
        var cu = new THREE.AnimationClip(c0.name + '-upper', c0.duration, tr), au = mixer.clipAction(cu); au.play(); au.setEffectiveWeight(0); au.timeScale = 0;
        acts['U' + k] = { a: au, dur: c0.duration, meta: acts[k].meta, mirror: false, src: acts[k].src, rise: 0 };
      });
    } catch (e) { note('Animations: ' + (e && e.message || e)); return false; }
    r.talkKs = null; r.talkK = null; r.talkPrev = null; r.talkSK = null;
    r.mixer = mixer; r.acts = acts; r.ph = 0; r.slope = 0; r.airW = 0; r.vy = 0; r.fo = [0, 0]; r.foG = [0, 0]; r.clW = 0; r.cont = 0; r.lkW = 0; r.lk = [null, null];
    return true;
  }
  function animDiag() {                          // what the clips are (holodeck/anim.json, for Claude)
    if (GUEST || !ctx.assets || typeof ctx.assets.put !== 'function') return;
    var d = { updated: new Date().toISOString(), clips: {} };
    Object.keys(anim.lib).forEach(function (k) {
      var s = anim.lib[k];
      d.clips[k] = { file: s.file, seconds: +s.dur.toFixed(3), tracks: s.clip.tracks.length, bones: Object.keys(s.B).length, height: +s.h.toFixed(3),
        facing: s.fwd.toArray().map(function (v) { return +v.toFixed(2); }), left: s.left.toArray().map(function (v) { return +v.toFixed(2); }),
        takeoff: +s.meta.takeoff.toFixed(3), impact: +s.meta.impact.toFixed(3), lead: +s.meta.lead.toFixed(3), lift: +s.meta.air.toFixed(3) };
    });
    var r = avatar && avatar.rig; if (r) d.body = { file: r.file, clips: r.acts ? Object.keys(r.acts) : [] };
    try { ctx.assets.put('holodeck/anim.json', JSON.stringify(d, null, 1)); } catch (e) { }
  }
  function smooth01(a, b, x) { var t = Math.max(0, Math.min(1, (x - a) / (b - a))); return t * t * (3 - 2 * t); }
  // a body with clips: from the head (position, rotation), the hands (world, or null), the ground under it, whether
  // it is off the ground
  function poseRigClips(r, headPos, headQuat, handT, handQ, groundY, dt, air, climb, fly) {
    var B = r.B, cal = r.cal, A = r.acts; dt = Math.min(Math.max(dt, 1e-4), 0.1);
    var hy = yawOf(headQuat); if (r.yaw == null) r.yaw = hy;
    if (r.last) {
      var inst = headPos.clone().sub(r.last).divideScalar(dt), ivy = inst.y; inst.setY(0);
      if (inst.length() > 12) inst.set(0, 0, 0);
      r.vel.lerp(inst, Math.min(1, dt * 8)); r.vy += (Math.max(-20, Math.min(20, ivy)) - r.vy) * Math.min(1, dt * 10);
    }
    r.last = headPos.clone();
    var speed = r.vel.length(), moving = speed > 0.25;
    // the body turns with the head: at once when walking, on the spot (stepping round) when it is far behind
    var dy = Math.atan2(Math.sin(hy - r.yaw), Math.cos(hy - r.yaw)), turn = 0;
    if (moving || air || fly) { turn = dy * Math.min(1, dt * 4.5); r.turning = false; }
    else if (r.bodyYaw != null) {   // (the cast: the body's own facing is given (already eased): followed smoothly, all the way, no stop-and-start; the head turns on top of it)
      var dB = Math.atan2(Math.sin(r.bodyYaw - r.yaw), Math.cos(r.bodyYaw - r.yaw)); turn = dB * Math.min(1, dt * 6); r.turning = Math.abs(dB) > 0.04;
    }
    else {
      if (Math.abs(dy) > 0.85) r.turning = true; else if (Math.abs(dy) < 0.06) r.turning = false;
      if (r.turning) turn = Math.sign(dy) * Math.min(Math.abs(dy), dt * Math.min(1.8, 0.5 + Math.abs(dy) * 1.6));   // (a turn on the spot: slower as it ends)
    }
    var sp = r.sitPose;
    if (sp && sp.yawW > 0) { var dS = Math.atan2(Math.sin(sp.yaw - r.yaw), Math.cos(sp.yaw - r.yaw)); turn = turn * (1 - sp.yawW) + dS * Math.min(1, dt * 8) * sp.yawW; r.turning = false; }   // (in a seat: facing out of it)
    r.yaw += turn; var yawRate = turn / dt;
    r.yawRate = (r.yawRate || 0) + (yawRate - (r.yawRate || 0)) * Math.min(1, dt * 8);
    var yq = new Q4().setFromAxisAngle(UP, r.yaw), fwd = new V3(0, 0, -1).applyQuaternion(yq), right = new V3(1, 0, 0).applyQuaternion(yq);
    // where it stands: under the head; on the ground (in the air: hanging from the head)
    var base = headPos.clone().add(cal.eyeToHips.clone().applyQuaternion(yq));
    var y0 = air || climb || fly || groundY == null ? headPos.y - 1.65 : groundY;
    // stairs and slopes: the ground a little ahead, the way it goes
    if (!air && moving && groundY != null) {
      var ah = base.clone().addScaledVector(r.vel.clone().normalize(), 0.45), ga = rigGround(ah.x, ah.z, groundY + 0.5);
      var sl = ga == null || Math.abs(ga - groundY) > 0.6 ? 0 : (ga - groundY) / 0.45;
      r.slope += (sl - r.slope) * Math.min(1, dt * 6);
    } else r.slope += (0 - r.slope) * Math.min(1, dt * 6);
    // ---- the weights: on the ground (idle, the walks, the run, the stairs, a turn), in the air (jump, fall), landing
    var vF = r.vel.dot(fwd), vR = r.vel.dot(right);
    var m = smooth01(0.12, 0.45, speed), ang = Math.atan2(vR, vF), c = Math.cos(ang), s = Math.sin(ang);
    var w = { walk: c > 0 ? c * c : 0, back: c < 0 ? c * c : 0, strafeR: s > 0 ? s * s : 0, strafeL: s < 0 ? s * s : 0 };
    if (!A.back) { w.walk += w.back; w.back = 0; }
    if (!A.strafeL || !A.strafeR) { w.walk += w.strafeL + w.strafeR; w.strafeL = w.strafeR = 0; }
    var runW = A.run ? smooth01(2.1, 3.1, speed) : 0, stK = r.slope > 0 ? 'up' : 'down', stairW = A[stK] ? smooth01(0.22, 0.4, Math.abs(r.slope)) : 0;
    // on stairs, it stays on stairs (the slope jumps at every step's edge): in at once, out only once the ground has been flat a moment
    var slA = Math.abs(r.slope);
    if (r.procStairs) { r.onStairs = false; r.stairWS = 0; }
    if (!r.procStairs && !r.onStairs && slA > 0.2 && !air && moving) { r.onStairs = true; r.stairDir = r.slope > 0 ? 'up' : 'down'; r.stairQuiet = 0; }
    else if (r.onStairs) { r.stairQuiet = slA < 0.06 ? (r.stairQuiet || 0) + dt : 0; if (r.stairQuiet > 0.35 || air || !moving) r.onStairs = false; }
    r.stairWS = (r.stairWS || 0) + ((r.onStairs ? 1 : 0) - (r.stairWS || 0)) * Math.min(1, dt * (r.onStairs ? 10 : 5));
    if (r.onStairs || r.stairWS > 0.01) stK = r.stairDir || stK;
    stairW = A[stK] ? r.stairWS : 0;
    var fw = w.walk; w.walk = fw * (1 - runW) * (1 - stairW); w.run = fw * runW * (1 - stairW); w[stK] = fw * stairW;
    if (A.runBack && w.back) { var rb = smooth01(2.1, 3.1, speed); w.runBack = w.back * rb; w.back *= 1 - rb; }
    Object.keys(w).forEach(function (k) { w[k] *= m; });
    w.idle = 1 - m;
    var tk = r.yawRate > 0 ? 'turnL' : 'turnR';
    if (A[tk]) {   // (a turn on the spot: its steps, eased in and out; the side it turns to faded across, not switched)
      r.turnWL = (r.turnWL || 0) + (((r.yawRate > 0 ? 1 : 0) * smooth01(0.12, 0.7, Math.abs(r.yawRate)) * (1 - m)) - (r.turnWL || 0)) * Math.min(1, dt * 5);
      r.turnWR = (r.turnWR || 0) + (((r.yawRate < 0 ? 1 : 0) * smooth01(0.12, 0.7, Math.abs(r.yawRate)) * (1 - m)) - (r.turnWR || 0)) * Math.min(1, dt * 5);
      if (A.turnL) { w.turnL = r.turnWL; w.idle -= r.turnWL; } if (A.turnR) { w.turnR = r.turnWR; w.idle -= r.turnWR; }
      if (!moving) r.turnAcc = (r.turnAcc || 0) + Math.abs(turn);
    }
    else if (A.walk) { var tw2 = smooth01(0.25, 1.0, Math.abs(r.yawRate)) * (1 - m) * 0.85; if (tw2 > 1e-3) { w.walk = (w.walk || 0) + tw2; w.idle -= tw2; r.turnStep = tw2; } else r.turnStep = 0; }   // (no turn clip: it steps round on the spot, the feet lifted and put down, not sliding)
    // in the air: the jump (from when its feet leave the ground) going into the fall
    if (air && !r.wasAir) { r.airT = 0; r.jumpT = r.vy > 1 && A.jump ? 0 : null; r.landT = null; }
    if (air) { r.airT += dt; if (r.jumpT != null) r.jumpT += dt; }
    if (!air && r.wasAir && r.airT > 0.3 && A.land) r.landT = 0;
    r.wasAir = air;
    r.airW += ((air ? 1 : 0) - r.airW) * Math.min(1, dt * (air ? 9 : 14));
    var jw = 0; if (r.jumpT != null && A.jump) jw = r.jumpT < 0.3 ? 1 : Math.max(0, 1 - (r.jumpT - 0.3) / 0.3);
    var lw = 0; if (r.landT != null) { r.landT += dt; lw = (r.landT < 0.3 ? 1 : Math.max(0, 1 - (r.landT - 0.3) / 0.4)) * (1 - 0.75 * m); if (lw <= 0) r.landT = null; }
    var g = (1 - r.airW) * (1 - lw);
    Object.keys(w).forEach(function (k) { w[k] *= g; });
    if (A.fall) w.fall = r.airW * (1 - jw); else w.idle += r.airW * (1 - jw);
    w.jump = r.airW * jw; w.land = lw;
    // climbing: the climb clip (else the jump's take-off, else the stairs) over everything
    r.clW += ((climb ? 1 : 0) - (r.clW || 0)) * Math.min(1, dt * 12); if (!(r.clW >= 0)) r.clW = 0;
    var ck = A.climb ? 'climb' : A.jump ? 'jump' : A.up ? 'up' : null;
    if (ck && r.clW > 1e-3) {
      Object.keys(w).forEach(function (k) { w[k] *= 1 - r.clW; });
      w[ck] = (w[ck] || 0) + r.clW;
      if (climb) r.clK = climb.k;
    }
    // in a seat: its clips over everything else
    if (sp) {
      var kS = 0; ['sitDown', 'sitIdle', 'standUp'].forEach(function (k) { if (A[k]) kS += sp.w[k] || 0; }); kS = Math.min(1, kS);
      Object.keys(w).forEach(function (k) { w[k] *= 1 - kS; });
      ['sitDown', 'sitIdle', 'standUp'].forEach(function (k) { if (A[k]) w[k] = sp.w[k] || 0; });
    }
    // crouching: its own idle (and walk, if there is one) in place of the standing ones
    if (r.crouch && A.crouch) {
      w.crouch = (w.idle || 0) + (A.crouchWalk ? 0 : 0); w.idle = 0;
      if (A.crouchWalk) ['walk', 'back', 'strafeL', 'strafeR', 'run', 'runBack', 'up', 'down'].forEach(function (k) { if (w[k]) { w.crouchWalk = (w.crouchWalk || 0) + w[k]; w[k] = 0; } });
    }
    // talking (r.talkOn, set for whoever speaks): the talking clips in place of the standing idle, one after another,
    // each faded into the next; standing only (walking, seated, a wave or a clap: not)
    if (r.talkKs == null || r.talkKsV !== gest.v) { r.talkKsV = gest.v; r.talkKs = Object.keys(A).filter(function (k) { return /^talk-/.test(k) && gest.skip.indexOf(k.split('~')[0]) < 0; }); if (r.talkK && r.talkKs.indexOf(r.talkK) < 0) r.talkK = null; if (r.talkSK && r.talkKs.indexOf(r.talkSK) < 0) r.talkSK = null; r.talkPrev = null; }
    if (r.talkKs.length) {
      var tOn = !!r.talkOn && speed < 0.15 && !sp && !air && !r.emote && !r.crouch;
      r.talkW = (r.talkW || 0) + ((tOn ? 1 : 0) - (r.talkW || 0)) * Math.min(1, dt * 2);
      if (r.talkW > 1e-3) {
        var tK = r.talkK, tX = tK && A[tK];
        var talkGo = function (x) { x.tt = Math.random() * x.dur; x.rate = (Math.random() < 0.35 ? -1 : 1) * (0.85 + Math.random() * 0.25); r.talkSeg = 2.2 + Math.random() * 2.3; r.talkT = 0; };   // (a stretch: anywhere in the clip, forward or backward, a little faster or slower)
        if (!tX) { tK = r.talkK = r.talkKs[Math.floor(Math.random() * r.talkKs.length)]; tX = A[tK]; talkGo(tX); }
        else if (r.talkKs.length > 1 && !r.talkPrev && (r.talkT = (r.talkT || 0) + dt) > (r.talkSeg || 3)) {
          var nK = tK, guard = 0; while ((nK === tK || nK.split('~')[0] + (nK.indexOf('~m') >= 0 ? 'm' : '') === tK.split('~')[0] + (tK.indexOf('~m') >= 0 ? 'm' : '') && Math.random() < 0.5) && guard++ < 20) nK = r.talkKs[Math.floor(Math.random() * r.talkKs.length)];
          if (nK === tK) nK = r.talkKs[(r.talkKs.indexOf(tK) + 1) % r.talkKs.length];
          r.talkPrev = tK; r.talkPrevW = 1; r.talkK = tK = nK; tX = A[nK]; talkGo(tX);
        }
        var iW = w.idle || 0, tW = iW * r.talkW * gest.strength; w.idle = iW - tW;
        var pW = 0; if (r.talkPrev) { r.talkPrevW -= dt / 0.9; if (r.talkPrevW <= 0 || !A[r.talkPrev]) r.talkPrev = null; else pW = r.talkPrevW * r.talkPrevW * (3 - 2 * r.talkPrevW); }   // (eased: no sudden change)
        w[tK] = (w[tK] || 0) + tW * (1 - pW); if (r.talkPrev) w[r.talkPrev] = (w[r.talkPrev] || 0) + tW * pW;
      } else { r.talkK = null; r.talkPrev = null; }
      // seated and talking: the talking clips' upper body over the seated pose (about half of it), the legs in the seat
      var sOn = !!r.talkOn && sp && sp.w && (sp.w.sitIdle || 0) > 0.9 && !r.emote;
      var sW0 = r.talkSW || 0; r.talkSW = sW0 + ((sOn ? 1 : 0) - sW0) * Math.min(1, dt * 2);
      if (r.talkSW > 1e-3) {
        if (!r.talkSK || !A['U' + r.talkSK] || (sOn && sW0 < 0.02)) { var bK = r.talkKs.filter(function (k) { return k.indexOf('~') < 0; }); r.talkSK = bK.length ? bK[Math.floor(Math.random() * bK.length)] : r.talkKs[0]; if (A['U' + r.talkSK]) A['U' + r.talkSK].tt = 0; }
        if (A['U' + r.talkSK]) w['U' + r.talkSK] = r.talkSW * gest.seated;
      }
    }
    // a clap or a wave: one go of its clip over the rest, standing still (walking off ends it)
    r.emoteW = 0;
    if (r.emote && A[r.emote.k]) {
      var ex = A[r.emote.k], et = (performance.now() - r.emote.t0) / 1000;
      var once = r.emote.k === 'punch' || r.emote.k === 'kick' || r.emote.k === 'push';   /* (a punch or a kick: at once, even walking, and only once) */
      if (!r.emote.go) { if (air || sp || performance.now() - r.emote.t0 > 5000) r.emote = null; else if (speed < (once ? 0.9 : 0.15)) { r.emote.go = true; r.emote.t0 = performance.now(); et = 0; } }   // (it waits until it stands still, then plays all of it)
      if (r.emote && !r.emote.go) { }
      // (a short clip is a cycle (the wave: 0.5 s of the hand going side to side, the arm up all along): it loops for a while, the arm
      // raised slowly into it and lowered slowly out of it; a long one plays once)
      var cyc = ex.dur < 1.25 && !once, tot = cyc ? Math.max(2.6, ex.dur * 4) : ex.dur, rin = once ? 0.1 : cyc ? 0.45 : 0.25, rout = once ? 0.25 : cyc ? 0.5 : 0.35;
      if (r.emote && r.emote.go && (et >= tot || speed > 0.9 || air || sp)) r.emote = null;
      else if (r.emote && r.emote.go) { var ew = Math.max(0, Math.min(1, et / rin, (tot - et) / rout)); ew = ew * ew * (3 - 2 * ew); Object.keys(w).forEach(function (k) { w[k] *= 1 - ew; }); w[r.emote.k] = ew; r.emoteW = ew; r.emoteT = cyc ? et % ex.dur : et; }
    }
    // the walks step together: one phase, going on with the distance walked
    var tot = 0, rate = 0;
    // flying (the editor): the body hangs upright, arms out, feet down (its own rest pose: no clip)
    r.flyW = (r.flyW || 0) + ((fly ? 1 : 0) - (r.flyW || 0)) * Math.min(1, dt * 6);
    if (r.flyW > 1e-3) Object.keys(w).forEach(function (k) { w[k] *= 1 - r.flyW; });
    // (one cycle of a walk goes as far as its stride, measured on the clip and scaled to this body's legs)
    var cyc = function (k) { var x = A[k]; return x.meta.stride ? x.meta.stride * (cal.thigh + cal.shin) : ANIM_PACE[k][0] * x.dur; };
    Object.keys(ANIM_PACE).forEach(function (k) { if (A[k] && w[k] > 0) { tot += w[k]; rate += w[k] / cyc(k); } });
    if (tot > 1e-4) r.ph = (r.ph + dt * Math.max(speed, 0.3, (r.turnStep || 0) > 0.05 ? Math.min(0.9, Math.abs(r.yawRate || 0) * 0.45) : 0) * rate / tot) % 1;   // (stepping round: the steps keep pace with the turn)
    // stairs: the clip goes by how far the body has climbed (or gone down), not by time: one cycle of it is the two steps it
    // climbs, so a foot that has landed stays on its step while the body rises over it, until the other foot lands on the next
    if (stairW > 0.02 && groundY != null && !air) { if (r.stairAnchor == null || r.stairK !== stK) { r.stairAnchor = groundY; r.stairK = stK; } } else r.stairAnchor = null;
    r.outer.updateMatrixWorld(true); var rsc = new V3().setFromMatrixScale(r.root.matrixWorld).y || 1;   // (the clip's climb is in the model's own units: in metres, at this body's scale)
    Object.keys(A).forEach(function (k) {
      var x = A[k], wk = Math.max(0, w[k] || 0), t;
      if ((k === 'up' || k === 'down') && x.rise && Math.abs(x.rise) > 0.05 && r.stairAnchor != null && k === r.stairK) { var fr = (groundY - r.stairAnchor) / (x.rise * rsc); t = (((fr % 1) + 1) % 1) * x.dur; }
      else if (sp && sp.time[k] != null) t = k === 'sitIdle' ? sp.time[k] % x.dur : Math.min(x.dur - 1e-3, sp.time[k]);
      else if (ANIM_PACE[k]) t = ((r.ph + x.meta.lead + 1) % 1) * x.dur;
      else if (k === 'climb') t = Math.min(1, r.clK || 0) * x.dur;
      else if (k === 'jump' && ck === 'jump' && r.clW > 0.5) t = Math.min(x.dur, Math.max(0, x.meta.takeoff - 0.25) + (r.clK || 0) * 0.6);
      else if (k === 'jump') t = Math.min(x.dur, x.meta.takeoff + (r.jumpT || 0));
      else if (k === 'land') t = Math.min(x.dur, x.meta.impact + (r.landT || 0));
      else if (k === 'fall') t = (r.airT || 0) % x.dur;
      else if (k === 'turnL' || k === 'turnR') { t = x.turnTotal ? (((r.turnAcc || 0) / x.turnTotal) % 1) * x.dur : ((x.tt = ((x.tt || 0) + dt * Math.min(1.6, Math.abs(r.yawRate) / 1.4)) % x.dur)); }   // (by the angle turned: the steps go with the turn)
      else if (r.emote && k === r.emote.k) t = Math.min(x.dur - 1e-3, r.emoteT || 0);
      else { if (x.tt == null) { x.tt = Math.random() * x.dur; x.rate = 0.9 + Math.random() * 0.2; } x.tt = (((x.tt + dt * (x.rate || 1)) % x.dur) + x.dur) % x.dur; t = x.tt; }   // (each body breathes in its own time)
      x.a.time = t; x.a.setEffectiveWeight(wk); x.a.enabled = wk > 1e-3;
    });
    var so = 0; ['up', 'down'].forEach(function (k) { var x = A[k]; if (x && x.rise && (w[k] || 0) > 1e-3) so += w[k] * x.rise * rsc * (x.a.time / x.dur); });
    if (r.onStairs) r.stairOff = so; else r.stairOff = (r.stairOff || 0) * (1 - Math.min(1, dt * 6));   // (off the stairs: the body settles, no snap)
    y0 -= r.stairOff || 0;   // (on stairs: the clip lifts the body over the foot on the step, the feet stay put; the body's place is where the cycle began)
    r.outer.position.set(base.x, y0, base.z); r.outer.quaternion.copy(yq);
    r.mixer.update(0);
    // ---- no pose ever changes at once: whatever the clips give (a clip ending, another starting, a weight that jumps, a
    // talking stretch, a seat, a wave), each bone goes from where it was toward it, eased (a time constant: about 0.12 s
    // standing or seated, shorter walking or clapping, so steps and claps keep their beat); the corrections after this
    // (feet on the ground, hands, aiming) are made on the eased pose
    var tauW = r.emote || air ? 0.035 : smooth01(0.15, 0.8, speed) > 0.5 ? 0.045 : 0.12;
    r.smTau = r.smTau == null ? tauW : r.smTau + (tauW - r.smTau) * Math.min(1, dt * 4);
    var kS = 1 - Math.exp(-dt / Math.max(0.02, r.smTau)), SQ = r.smQ || (r.smQ = {});
    if (!r.smSet || r.smSetGen !== r.animGen) {   // (only the bones the clips move: the jaw, the eyes and the rest posed by hand afterwards are left alone)
      r.smSetGen = r.animGen; r.smSet = {}; r.smQ = SQ = {};
      Object.keys(A).forEach(function (k) { A[k].a.getClip().tracks.forEach(function (t) { if (/\.quaternion$/.test(t.name)) r.smSet[t.name.replace(/\.quaternion$/, '')] = 1; }); });
    }
    Object.keys(B).forEach(function (n) {
      var b = B[n]; if (!b || !b.quaternion || !r.smSet[b.name]) return;
      var p = SQ[n]; if (!p || r.smReset) { SQ[n] = b.quaternion.clone(); return; }
      if (p.dot(b.quaternion) < 0) p.set(-p.x, -p.y, -p.z, -p.w);
      p.slerp(b.quaternion, kS); b.quaternion.copy(p);
    });
    if (B.Hips) { if (!r.smHP || r.smReset) r.smHP = B.Hips.position.clone(); else { r.smHP.lerp(B.Hips.position, kS); B.Hips.position.copy(r.smHP); } }
    r.smReset = false;
    r.outer.updateMatrixWorld(true);
    r.dbg = { y0: +y0.toFixed(3), slope: +r.slope.toFixed(2), speed: +speed.toFixed(2), up: +(w.up || 0).toFixed(2), down: +(w.down || 0).toFixed(2), walk: +(w.walk || 0).toFixed(2), idle: +(w.idle || 0).toFixed(2), scale: +(new V3().setFromMatrixScale(r.root.matrixWorld).y).toFixed(3), riseUp: A.up ? +(A.up.rise || 0).toFixed(3) : null, riseDown: A.down ? +(A.down.rise || 0).toFixed(3) : null, durUp: A.up ? +A.up.dur.toFixed(2) : null, durDown: A.down ? +A.down.dur.toFixed(2) : null };   // (for look.json: what the body is doing)
    // ---- high heels (avatars.json "heels": degrees): the clips' feet are flat (people walking barefoot); each foot is
    // tilted toes-down by that much, its toes staying as they were (flat on the ground): the heel stands on its spike
    var heel = avatarMeta[r.file] && +avatarMeta[r.file].heels;
    if (heel) {
      var hax = new V3().crossVectors(UP, fwd).normalize(), hq = new Q4().setFromAxisAngle(hax, heel * Math.PI / 180);
      ['Left', 'Right'].forEach(function (sd) {
        var ft = B[sd + 'Foot'], toe = B[sd + 'ToeBase']; if (!ft) return;
        var tq = toe ? toe.getWorldQuaternion(new Q4()) : null, fq = ft.getWorldQuaternion(new Q4());
        rigOrient(ft, hq.clone().multiply(fq), 1); if (tq) rigOrient(toe, tq, 1);
      });
      r.outer.updateMatrixWorld(true);
    }
    // ---- the soles on the ground: the lower foot (its ankle or its toes, as high as they are standing) down to it,
    // not floating above it or sunk into it
    var grounded = !air && !climb && !fly && groundY != null && r.airW < 0.3 && r.flyW < 0.3;
    if (cal.sole && B.LeftToeBase && B.RightToeBase) {
      var cont = 0;
      if (grounded) {
        var Y = function (b) { return new V3().setFromMatrixPosition(b.matrixWorld).y - y0; };
        cont = Math.min(Y(B.LeftFoot) - cal.sole[0][0], Y(B.LeftToeBase) - cal.sole[0][1], Y(B.RightFoot) - cal.sole[1][0], Y(B.RightToeBase) - cal.sole[1][1]);
        cont = Math.max(-0.15, Math.min(0.15, cont)) * (1 - r.airW) * (1 - (w.jump || 0)) * (1 - (w.land || 0));
      }
      r.cont += (cont - r.cont) * Math.min(1, dt * 10);
      if (r.dbg) { r.dbg.cont = +r.cont.toFixed(3); var gL = rigGround(new V3().setFromMatrixPosition(B.LeftFoot.matrixWorld).x, new V3().setFromMatrixPosition(B.LeftFoot.matrixWorld).z, y0 + 0.6), gR = rigGround(new V3().setFromMatrixPosition(B.RightFoot.matrixWorld).x, new V3().setFromMatrixPosition(B.RightFoot.matrixWorld).z, y0 + 0.6); r.dbg.footL = +(new V3().setFromMatrixPosition(B.LeftFoot.matrixWorld).y - r.cont).toFixed(3); r.dbg.footR = +(new V3().setFromMatrixPosition(B.RightFoot.matrixWorld).y - r.cont).toFixed(3); r.dbg.groundL = gL == null ? null : +gL.toFixed(3); r.dbg.groundR = gR == null ? null : +gR.toFixed(3); var nowT = performance.now(); if (speed > 0.1 && nowT - (r.traceT || 0) > 100) { r.traceT = nowT; (r.trace = r.trace || []).push([+(nowT / 1000).toFixed(2), r.dbg.y0, r.dbg.slope, r.dbg.up, r.dbg.down, r.dbg.walk, r.dbg.footL, r.dbg.groundL, r.dbg.footR, r.dbg.groundR]); if (r.trace.length > 120) r.trace.shift(); } }
      if (Math.abs(r.cont) > 0.002) { r.outer.position.y -= r.cont; r.outer.updateMatrixWorld(true); }
    }
    // ---- the feet on the ground under them (stairs, slopes, a step's edge): the hips go down for the lower foot
    if (!r.procStairs && !air && !climb && !fly && groundY != null && r.airW < 0.3 && r.flyW < 0.3 && stairW < 0.5) {   // (the feet on the ground under them; on stairs the stepper places them)
      var offs = [0, 0], still = speed < 0.05 && r.foT && performance.now() - r.foT < 400;   // (standing still: the ground under the feet is known)
      if (!still) r.foT = performance.now();
      ['Left', 'Right'].forEach(function (side, k) {
        if (!still) {
          var p = new V3().setFromMatrixPosition(B[side + 'Foot'].matrixWorld), gg = rigGround(p.x, p.z, y0 + 0.45);
          r.foG[k] = gg == null || Math.abs(gg - y0) > 0.45 ? 0 : gg - y0;
        }
        r.fo[k] += (r.foG[k] - r.fo[k]) * Math.min(1, dt * 12); offs[k] = r.fo[k];
      });
      var drop = Math.min(0, offs[0], offs[1]);
      if (drop < -0.003) { r.outer.position.y += drop; r.outer.updateMatrixWorld(true); }
      ['Left', 'Right'].forEach(function (side, k) {
        var need = offs[k] - drop; if (need < 0.008) return;
        var up = B[side + 'UpLeg'], leg = B[side + 'Leg'], foot = B[side + 'Foot'];
        var hipJ = new V3().setFromMatrixPosition(up.matrixWorld), knee = new V3().setFromMatrixPosition(leg.matrixWorld), ank = new V3().setFromMatrixPosition(foot.matrixWorld);
        var fq = foot.getWorldQuaternion(new Q4()), target = ank.clone(); target.y += need;
        var pole = knee.clone().multiplyScalar(3).sub(hipJ).sub(ank).add(fwd.clone().multiplyScalar(0.2));
        var sol = ik2(hipJ, target, cal.thigh, cal.shin, pole);
        rigAim(up, leg, sol.joint); rigAim(leg, foot, sol.end); rigOrient(foot, fq, 1);
      });
    }
    // ---- standing: each foot stays where it stands (the body leaning, swaying, the head moving: the feet don't
    // slide); when the body has gone too far from a foot, it takes a short step to its new place
    var stand = !r.procStairs && grounded && speed < 0.15 && !r.turning && stairW < 0.5 && (w.idle || 0) > 0.6;
    r.lkW += ((stand ? 1 : 0) - r.lkW) * Math.min(1, dt * (stand ? 6 : 14));
    if (r.lkW < 0.02 && !stand) r.lk = [null, null];
    else ['Left', 'Right'].forEach(function (side, k) {
      var up = B[side + 'UpLeg'], leg = B[side + 'Leg'], foot = B[side + 'Foot'];
      var ank = new V3().setFromMatrixPosition(foot.matrixWorld), L = r.lk[k];
      if (!L) { r.lk[k] = { p: ank.clone(), to: null, t: 0 }; return; }
      var o = r.lk[1 - k], far = Math.hypot(ank.x - L.p.x, ank.z - L.p.z);
      if (!L.to && far > 0.28 && !(o && o.to)) { L.to = ank.clone(); L.t = 0; }
      var tg = L.p.clone();
      if (L.to) {
        L.t += dt / 0.3; var e = Math.min(1, L.t), es = e * e * (3 - 2 * e);
        tg.lerp(L.to, es); tg.y += Math.sin(Math.PI * e) * 0.07;
        if (e >= 1) { L.p.copy(L.to); L.to = null; }
      }
      tg.lerp(ank, 1 - r.lkW);
      if (tg.distanceToSquared(ank) < 1e-6) return;
      var hipJ = new V3().setFromMatrixPosition(up.matrixWorld), knee = new V3().setFromMatrixPosition(leg.matrixWorld);
      var fq = foot.getWorldQuaternion(new Q4());
      var pole = knee.clone().multiplyScalar(3).sub(hipJ).sub(ank).add(fwd.clone().multiplyScalar(0.2));
      var sol = ik2(hipJ, tg, cal.thigh, cal.shin, pole);
      rigAim(up, leg, sol.joint); rigAim(leg, foot, sol.end); rigOrient(foot, fq, 1);
    });
    // ---- in a seat: the hips on it (across and down, as far as the seat's pose says), the feet staying on the floor
    if (sp && B.Hips && (sp.wH > 1e-3 || sp.wV > 1e-3)) {
      var hb = new V3().setFromMatrixPosition(B.Hips.matrixWorld), sx = (sp.hip.x - hb.x) * sp.wH, sz = (sp.hip.z - hb.z) * sp.wH, sy = Math.max(-0.25, Math.min(0.25, sp.hip.y - hb.y)) * sp.wV;
      var ankS = ['Left', 'Right'].map(function (side) { return B[side + 'Foot'] ? new V3().setFromMatrixPosition(B[side + 'Foot'].matrixWorld) : null; });
      r.outer.position.x += sx; r.outer.position.y += sy; r.outer.position.z += sz; r.outer.updateMatrixWorld(true);
      if (Math.abs(sy) > 0.004) ['Left', 'Right'].forEach(function (side, k) {
        var up = B[side + 'UpLeg'], leg = B[side + 'Leg'], foot = B[side + 'Foot']; if (!up || !leg || !foot || !ankS[k]) return;
        var tg = ankS[k].clone(); tg.x += sx; tg.z += sz;
        var hipJ = new V3().setFromMatrixPosition(up.matrixWorld), knee = new V3().setFromMatrixPosition(leg.matrixWorld), ank = new V3().setFromMatrixPosition(foot.matrixWorld);
        var fq = foot.getWorldQuaternion(new Q4()), pole = knee.clone().multiplyScalar(3).sub(hipJ).sub(ank).add(fwd.clone().multiplyScalar(0.2));
        var sol = ik2(hipJ, tg, cal.thigh, cal.shin, pole);
        rigAim(up, leg, sol.joint); rigAim(leg, foot, sol.end); rigOrient(foot, fq, 1);
      });
    }
    // ---- flying: the body hangs from its chest and swings there with how you move, as a pendulum (a little past,
    // then settling): going forward it leans into it (head forward, feet trailing behind), going back the other way;
    // going sideways only the legs swing out, away from where you go. Arms out in a T
    if (r.flyW > 0.01) {
      var fl = r.flyL || (r.flyL = { p: 0, pv: 0, s: 0, sv: 0 });
      var tP = 0.42 * Math.tanh(vF / 3.5), tS = 0.6 * Math.tanh(vR / 2.5);
      fl.pv += (30 * (tP - fl.p) - 5.5 * fl.pv) * dt; fl.p += fl.pv * dt;
      fl.sv += (26 * (tS - fl.s) - 5 * fl.sv) * dt; fl.s += fl.sv * dt;
      fl.p = Math.max(-0.7, Math.min(0.7, fl.p)); fl.s = Math.max(-0.7, Math.min(0.7, fl.s));
      var axP = new V3().crossVectors(UP, fwd).normalize();                       // (turning about it: the head goes forward)
      var chestB = B.Spine2 || B.Spine1 || B.Spine || B.Hips, piv = new V3().setFromMatrixPosition(chestB.matrixWorld);
      var qp = new Q4().setFromAxisAngle(axP, fl.p * r.flyW);
      r.outer.position.sub(piv).applyQuaternion(qp).add(piv); r.outer.quaternion.premultiply(qp); r.outer.updateMatrixWorld(true);
      // the legs: down the body, trailing a little more than it leans, and out to the side away from where it goes
      var legD = new V3(0, -1, 0).applyQuaternion(new Q4().setFromAxisAngle(fwd, fl.s * r.flyW)).applyQuaternion(new Q4().setFromAxisAngle(axP, fl.p * 1.4 * r.flyW));
      var la = new V3().setFromMatrixPosition(B.LeftArm.matrixWorld), ra = new V3().setFromMatrixPosition(B.RightArm.matrixWorld), side = la.clone().sub(ra).setY(0);
      if (side.lengthSq() < 1e-8) side.copy(right).multiplyScalar(-cal.leftSign); side.normalize();
      [['Left', la, 1], ['Right', ra, -1]].forEach(function (x) {
        var d = side.clone().multiplyScalar(x[2]);
        rigAim(B[x[0] + 'Arm'], B[x[0] + 'ForeArm'], x[1].clone().addScaledVector(d, cal.uarm), r.flyW);
        rigAim(B[x[0] + 'ForeArm'], B[x[0] + 'Hand'], x[1].clone().addScaledVector(d, cal.uarm + cal.farm), r.flyW);
        var hj = new V3().setFromMatrixPosition(B[x[0] + 'UpLeg'].matrixWorld);
        rigAim(B[x[0] + 'UpLeg'], B[x[0] + 'Leg'], hj.clone().addScaledVector(legD, cal.thigh), r.flyW);
        rigAim(B[x[0] + 'Leg'], B[x[0] + 'Foot'], hj.clone().addScaledVector(legD, cal.thigh + cal.shin), r.flyW);
        var ft = B[x[0] + 'Foot'], toe = B[x[0] + 'ToeBase']; ft.updateWorldMatrix(true, false);   // (the feet pointing along the legs, toes down)
        var ap = new V3().setFromMatrixPosition(ft.matrixWorld);
        if (toe) rigAim(ft, toe, ap.clone().addScaledVector(legD, 0.14).addScaledVector(fwd, 0.04), r.flyW);
      });
    } else r.flyL = null;
    // ---- relaxed shoulders (r.relax, radians: the assistant's): each collarbone turned so the shoulder sits lower, the arm hanging from it as the clip has it
    var relaxK = r.relax ? r.relax * (1 - (r.emote && r.emote.k === 'clap' ? (r.emoteW || 0) : 0)) : 0;   // (clapping: the shoulders as the clip has them, so the hands can meet)
    if (relaxK > 0.002 && B.LeftShoulder && B.RightShoulder && B.LeftArm && B.RightArm) ['Left', 'Right'].forEach(function (side) {
      var sb = B[side + 'Shoulder'], ab = B[side + 'Arm']; sb.updateWorldMatrix(true, false); ab.updateWorldMatrix(true, false);
      var sp = new V3().setFromMatrixPosition(sb.matrixWorld), ap = new V3().setFromMatrixPosition(ab.matrixWorld), L = ap.distanceTo(sp); if (L < 1e-4) return;
      rigAim(sb, ab, ap.clone().add(new V3(0, -L * Math.sin(relaxK), 0)));
      // (and the upper arm a little away from the body, so the hands hang beside the thighs, not in them)
      var fb = B[side + 'ForeArm']; if (!fb || !B.Hips) return;
      ab.updateWorldMatrix(true, false); fb.updateWorldMatrix(true, false); B.Hips.updateWorldMatrix(true, false);
      var ap2 = new V3().setFromMatrixPosition(ab.matrixWorld), fp2 = new V3().setFromMatrixPosition(fb.matrixWorld), hp2 = new V3().setFromMatrixPosition(B.Hips.matrixWorld);
      var outD = ap2.clone().sub(hp2).setY(0); if (outD.lengthSq() < 1e-8) return; outD.normalize();
      var hang = Math.max(0, Math.min(1, ((ap2.y - fp2.y) / Math.max(1e-4, fp2.distanceTo(ap2)) - 0.6) / 0.3));   // (only while the arm hangs: not in a clap or a wave)
      if (hang > 0) rigAim(ab, fb, fp2.clone().addScaledVector(outD, fp2.distanceTo(ap2) * Math.sin(relaxK * 0.55) * hang));
    });
    // ---- a clap whose hands do not meet on this body (other arms than the clip's): each beat brought in by what is missing,
    // the clip's own rhythm kept (the closest the hands come, over the clap, becomes a touch)
    if (r.emote && r.emote.k === 'clap' && (r.emoteW || 0) > 0.05 && B.LeftHand && B.RightHand && B.LeftForeArm && B.RightForeArm) {
      if (r.clapId !== r.emote.t0) { r.clapId = r.emote.t0; r.clapMin = 9; }
      B.LeftHand.updateWorldMatrix(true, false); B.RightHand.updateWorldMatrix(true, false);
      var lhP = new V3().setFromMatrixPosition(B.LeftHand.matrixWorld), rhP = new V3().setFromMatrixPosition(B.RightHand.matrixWorld), gapH = lhP.distanceTo(rhP);
      if (gapH < 0.7) {
        r.clapMin = Math.min(r.clapMin, gapH);
        var shiftH = Math.max(0, Math.min(0.3, (r.clapMin - 0.06) / 2)) * r.emoteW;
        if (shiftH > 0.002) [['Left', lhP, rhP], ['Right', rhP, lhP]].forEach(function (sd) {
          var fbH = B[sd[0] + 'ForeArm'], hbH = B[sd[0] + 'Hand']; fbH.updateWorldMatrix(true, false);
          var dirH = sd[2].clone().sub(sd[1]); if (dirH.lengthSq() < 1e-8) return; dirH.normalize();
          rigAim(fbH, hbH, sd[1].clone().addScaledVector(dirH, shiftH));
          hbH.updateWorldMatrix(true, false);
        });
      }
    }
    // ---- seated: hands resting on the thighs kept on top of them, not in them (bodies with fuller legs than the clip's);
    // the palm (wrist to the middle knuckle) lifted off the thigh bone to gest.thigh + a palm's depth, by turning the forearm
    if (r.sitPose && gest.thigh > 0 && B.LeftUpLeg && B.RightUpLeg && B.LeftLeg && B.RightLeg) ['Left', 'Right'].forEach(function (side) {
      var hb = B[side + 'Hand'], fb = B[side + 'ForeArm'], mid = B[side + 'HandMiddle1']; if (!hb || !fb) return;
      var need = gest.thigh + 0.025;
      for (var it = 0; it < 2; it++) {
        hb.updateWorldMatrix(true, false); if (mid) mid.updateWorldMatrix(true, false);
        var wp = new V3().setFromMatrixPosition(hb.matrixWorld), pp = mid ? wp.clone().lerp(new V3().setFromMatrixPosition(mid.matrixWorld), 0.6) : wp.clone();
        var best = null;
        ['Left', 'Right'].forEach(function (ls) {
          var ub = B[ls + 'UpLeg'], kb = B[ls + 'Leg']; ub.updateWorldMatrix(true, false); kb.updateWorldMatrix(true, false);
          var A = new V3().setFromMatrixPosition(ub.matrixWorld), K = new V3().setFromMatrixPosition(kb.matrixWorld), AK = K.clone().sub(A), L2 = AK.lengthSq(); if (L2 < 1e-6) return;
          var tt = Math.max(0.1, Math.min(1, pp.clone().sub(A).dot(AK) / L2)), C = A.clone().addScaledVector(AK, tt), dd = pp.distanceTo(C);
          if (!best || dd < best.d) best = { d: dd, C: C };
        });
        if (!best || best.d >= need) break;
        var nrm = pp.clone().sub(best.C); if (nrm.lengthSq() < 1e-8) nrm.set(0, 1, 0); nrm.normalize(); if (nrm.y < 0.3) { nrm.y = 0.3; nrm.normalize(); }
        rigAim(fb, hb, wp.clone().addScaledVector(nrm, need - best.d));
      }
    });
    // ---- the head (and half of it in the neck) as yours
    // (flying: the head level, looking straight ahead the way the body faces, both eyes horizontal)
    var hq = r.flyW > 0.01 ? headQuat.clone().slerp(yq, r.flyW) : headQuat;
    if (B.Neck && cal.qNeck) { var nNow = B.Neck.getWorldQuaternion(new Q4()); rigOrient(B.Neck, nNow.slerp(hq.clone().multiply(cal.qNeck), 0.45), 1); }
    if (B.Head && cal.qHead) rigOrient(B.Head, hq.clone().multiply(cal.qHead), 1);
    // ---- the hands to the controllers (in a headset)
    ['Left', 'Right'].forEach(function (side, k) {
      var target = handT && handT[k]; if (!target) return;
      var sg = (k === 0 ? 1 : -1) * cal.leftSign, arm = B[side + 'Arm']; arm.updateWorldMatrix(true, false);
      var sh = new V3().setFromMatrixPosition(arm.matrixWorld);
      var pole = sh.clone().addScaledVector(right, 0.3 * sg).add(new V3(0, -0.6, 0)).addScaledVector(fwd, -0.45);
      var sol = ik2(sh, target, cal.uarm, cal.farm, pole);
      rigAim(arm, B[side + 'ForeArm'], sol.joint); rigAim(B[side + 'ForeArm'], B[side + 'Hand'], sol.end);
      var mid = B[side + 'HandMiddle1'];
      if (mid && handQ && handQ[k]) rigAim(B[side + 'Hand'], mid, sol.end.clone().add(new V3(0, 0, -0.12).applyQuaternion(handQ[k])));
    });
  }

  // ---------------------------------------------------------------- choosing your body before you go in: when the
  // Holodeck opens (you and your guests), a window shows the bodies there are, each turning slowly in its idle
  // motion; pick one and Enter (the gear's "Your body" changes it later)
  // the splash: from the first moment, the body picker's dark backdrop with the EsaSim logo in the middle (nothing of the
  // world behind it, empty or loading); the picker comes on top of it, and it goes when you go in
  var splash = null;
  var preEntry = !HOT || !!(hotState && hotState.pre);   // (a new version while you were still choosing: still choosing)
  (function () {
    if (!preEntry) return;
    var s = document.createElement('div'); s.style.cssText = 'position:absolute;inset:0;z-index:55;display:flex;align-items:center;justify-content:center;background:radial-gradient(ellipse at 50% 40%,#1c2436,#07090f 75%);transition:opacity .5s';
    var cv = document.createElement('canvas'); cv.style.cssText = 'width:min(220px,32vw);height:auto;opacity:0;transition:opacity .6s;filter:drop-shadow(0 6px 24px rgba(0,0,0,.6))';
    s.appendChild(cv); el.appendChild(s);
    ['pointerdown', 'pointerup', 'click', 'wheel', 'contextmenu'].forEach(function (t) { s.addEventListener(t, function (e) { e.stopPropagation(); }); });
    splash = { el: s, cv: cv, asking: false, done: false };
  })();
  function splashLogo() {
    if (!splash || splash.done || splash.asking) return;
    var a = ctx.assets.find ? ctx.assets.find('textures/esacode-logo.png') : null; if (!a) return;
    splash.asking = true; var sp = splash;
    ctx.assets.buffer(a).then(function (buf) { return createImageBitmap(new Blob([buf], { type: 'image/png' })); }).then(function (bm) {
      sp.done = true; sp.cv.width = bm.width; sp.cv.height = bm.height; sp.cv.getContext('2d').drawImage(bm, 0, 0); sp.cv.style.opacity = '0.95';
    }, function () { sp.asking = false; });
  }
  splashLogo(); on('assets', function () { splashLogo(); });
  function splashEnd() {
    if (!splash) return; var s = splash; splash = null;
    s.el.style.opacity = '0'; setTimeout(function () { if (s.el.parentNode) s.el.parentNode.removeChild(s.el); }, 550);
  }
  later(function () { if (splash && !picker.shown && !avatarFiles().length) splashEnd(); }, 10000);   // (no bodies to choose from: straight in)
  var picker = { shown: !preEntry || REC, el: null, rd: null, sc: null, cam: null, obj: null, mixer: null, sel: null, raf: 0, t: 0 };
  function maybePicker() {
    if (picker.shown) return;
    var l = avatarFiles(); if (!l.length) return;
    if (SHARE && GUEST.avatar && l.indexOf(GUEST.avatar) >= 0) { myAvatar = GUEST.avatar; picker.shown = true; splashEnd(); return; }   // (visiting a world shared with you: in your own body)
    if (!GUEST && myAvatar && l.indexOf(myAvatar) >= 0) { picker.shown = true; splashEnd(); return; }   // (the host chose a body before: that one, no picker (Settings › Your body changes it); guests always choose)
    picker.shown = true; showPicker(l);
  }
  on('assets', function () { later(maybePicker, 300); }); later(maybePicker, 1800);
  function showPicker(list) {
    var ov = document.createElement('div');
    ov.style.cssText = 'position:absolute;inset:0;z-index:60;display:flex;align-items:center;justify-content:center;font:14px system-ui,sans-serif;color:#e8ebf2;' +
      'background:radial-gradient(ellipse 34% 9% at 50% 71%,rgba(140,165,240,.30),rgba(140,165,240,0) 100%),radial-gradient(ellipse 75% 30% at 50% 74%,rgba(60,78,130,.45),rgba(60,78,130,0) 100%),linear-gradient(to bottom,#03050a 0%,#080b14 45%,#111829 62%,#1a2339 70%,#0d1220 86%,#05070c 100%)';   // (a room: dark above, the floor lit below, a pool of light where the body stands)
    var box = document.createElement('div');
    box.style.cssText = 'display:flex;flex-direction:column;align-items:center;gap:8px;text-shadow:0 2px 10px rgba(0,0,0,.8)';   // (no dialog: straight on the room)
    var h = document.createElement('div'); h.textContent = 'Choose your avatar'; h.style.cssText = 'font-size:22px;font-weight:600;letter-spacing:.02em;margin-bottom:26px'; box.appendChild(h);
    var H = Math.max(260, Math.min(520, Math.round(el.clientHeight * 0.5))), W = Math.max(260, Math.min(Math.round(el.clientWidth * 0.5), Math.round(H * 0.85)));
    var row = document.createElement('div'); row.style.cssText = 'display:flex;align-items:center;gap:14px';
    var arrow = function (txt, d) {
      var b = document.createElement('button'); b.title = d < 0 ? 'Previous (←)' : 'Next (→)'; b.setAttribute('aria-label', b.title);
      b.innerHTML = '<svg width="30" height="72" viewBox="0 0 30 72" aria-hidden="true"><path d="' + (d < 0 ? 'M24 6 L6 36 L24 66' : 'M6 6 L24 36 L6 66') + '" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>';   // (a tall thin chevron, no circle)
      b.style.cssText = 'width:60px;height:110px;border:0;padding:0;background:transparent;color:rgba(210,220,255,.5);cursor:pointer;flex:none;display:flex;align-items:center;justify-content:center;transition:color .15s,transform .15s;filter:drop-shadow(0 2px 6px rgba(0,0,0,.7));outline:none';
      b.onmouseenter = function () { b.style.color = '#ffffff'; b.style.transform = 'translateX(' + (d * 4) + 'px)'; }; b.onmouseleave = function () { b.style.color = 'rgba(210,220,255,.5)'; b.style.transform = ''; };
      b.onclick = function () { pickStep(d); }; return b;
    };
    var stage = document.createElement('div'); stage.style.cssText = 'position:relative;width:' + W + 'px;height:' + H + 'px;border-radius:12px;overflow:hidden;cursor:grab;touch-action:none;background:transparent';
    // while the body comes: a turning ring, and how much of it has come
    if (!document.getElementById('holo-spin-css')) { var css = document.createElement('style'); css.id = 'holo-spin-css'; css.textContent = '@keyframes holoSpin{to{transform:rotate(360deg)}}'; document.head.appendChild(css); }
    var wait = document.createElement('div'); wait.style.cssText = 'position:absolute;inset:0;display:none;flex-direction:column;align-items:center;justify-content:center;gap:12px;pointer-events:none;z-index:2';
    var ring = document.createElement('div'); ring.style.cssText = 'width:64px;height:64px;border-radius:50%;border:5px solid rgba(120,140,200,.22);border-top-color:#e0900a;animation:holoSpin .9s linear infinite';
    var pct = document.createElement('div'); pct.style.cssText = 'font-size:15px;font-weight:600;color:#c9d3f2;letter-spacing:.04em;min-height:18px';
    wait.appendChild(ring); wait.appendChild(pct); stage.appendChild(wait);
    // turning it with the mouse (or a finger): drag across; let go and it keeps turning a moment, then goes on slowly
    stage.addEventListener('pointerdown', function (e) { picker.drag = { x: e.clientX, t: performance.now() }; picker.dragV = 0; stage.style.cursor = 'grabbing'; try { stage.setPointerCapture(e.pointerId); } catch (er) { } });
    stage.addEventListener('pointermove', function (e) {
      var d = picker.drag; if (!d) return;
      var now = performance.now(), dx = e.clientX - d.x, da = dx * 0.012;
      if (picker.obj) picker.obj.rotation.y += da; picker.spin = (picker.spin || 0) + da;
      picker.dragV = da / Math.max(0.008, (now - d.t) / 1000); d.x = e.clientX; d.t = now;
    });
    var endDrag = function () { if (!picker.drag) return; if (performance.now() - picker.drag.t > 120) picker.dragV = 0; picker.drag = null; stage.style.cursor = 'grab'; };
    stage.addEventListener('pointerup', endDrag); stage.addEventListener('pointercancel', endDrag);
    row.appendChild(arrow('‹', -1)); row.appendChild(stage); row.appendChild(arrow('›', 1)); box.appendChild(row);
    var name = document.createElement('div'); name.style.cssText = 'font-size:20px;font-weight:600;margin-top:4px'; box.appendChild(name);
    var credit = document.createElement('div'); credit.style.cssText = 'display:none';   // (the models' credits go in the readme, not here)
    var count = document.createElement('div'); count.style.cssText = 'color:#b8c2da;font-size:13px;letter-spacing:.08em'; box.appendChild(count);
    // the card: (a guest) whose guest you are and in which world, and Enter
    var card = document.createElement('div');
    card.style.cssText = 'margin-top:14px;display:flex;flex-direction:column;align-items:center;gap:14px;min-width:300px;padding:18px 26px 20px;border-radius:14px;background:rgba(14,18,30,.72);border:1px solid rgba(120,140,200,.22);box-shadow:0 12px 40px rgba(0,0,0,.45);text-shadow:none';
    var who = document.createElement('div'); who.style.cssText = 'text-align:center;line-height:1.5;font-size:15px;color:#dfe5f5'; card.appendChild(who);
    var go = document.createElement('button'); go.textContent = 'Enter';
    go.style.cssText = 'padding:11px 56px;border-radius:10px;border:0;background:#e0900a;color:#1a1205;font-weight:700;font-size:16px;cursor:pointer';   // (EsaSim amber: every button on the way in)
    go.onmouseenter = function () { go.style.background = '#f0a21e'; }; go.onmouseleave = function () { go.style.background = '#e0900a'; };
    go.onclick = function () { pickEnter(); }; card.appendChild(go); box.appendChild(card);
    var esc = function (s) { return String(s).replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; }); };
    var whoText = function () {
      if (!GUEST) { who.style.display = 'none'; return; }
      var hn = ''; Object.keys((room && room.peers) || {}).some(function (id) { var a = room.peers[id]; if (a.powner && a.pname) { hn = a.pname; return true; } return false; });
      var wn = world ? world.name : (GUEST.label || '');
      var t = 'You are a guest' + (hn ? ' of <b>' + esc(hn) + '</b>' : '') + (wn ? '<br>In the world <b>“' + esc(wn) + '”</b>' : '');
      if (who.innerHTML !== t) who.innerHTML = t;
    };
    whoText(); var whoT = setInterval(function () { if (!ov.parentNode) { clearInterval(whoT); return; } whoText(); }, 500);
    ov.appendChild(box);
    ['pointerdown', 'pointerup', 'click', 'wheel', 'contextmenu'].forEach(function (t) { ov.addEventListener(t, function (e) { e.stopPropagation(); }); });
    el.appendChild(ov);
    picker.el = ov; picker.list = list; picker.ui = { name: name, credit: credit, count: count, wait: wait, pct: pct };
    picker.key = function (e) {                    // (the arrow keys and Enter, while the window is open)
      if (!picker.el) return;
      if (e.key === 'ArrowLeft') { pickStep(-1); e.preventDefault(); e.stopPropagation(); }
      else if (e.key === 'ArrowRight') { pickStep(1); e.preventDefault(); e.stopPropagation(); }
      else if (e.key === 'Enter') { pickEnter(); e.preventDefault(); e.stopPropagation(); }
    };
    window.addEventListener('keydown', picker.key, true);
    // the preview: its own picture, a body turning slowly under three lights
    try {
      var rd = new THREE.WebGLRenderer({ antialias: true, alpha: true }); rd.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2)); rd.setSize(W, H);
      if ('outputColorSpace' in rd && THREE.SRGBColorSpace) rd.outputColorSpace = THREE.SRGBColorSpace; rd.toneMapping = THREE.ACESFilmicToneMapping;
      stage.appendChild(rd.domElement);
      var sc = new THREE.Scene(); sc.add(new THREE.HemisphereLight(0xdfe8ff, 0x302820, 1.4));
      var dl = new THREE.DirectionalLight(0xfff2e0, 2.2); dl.position.set(2, 3, 2.5); sc.add(dl);
      var rim = new THREE.DirectionalLight(0x9fb8ff, 1.4); rim.position.set(-2, 2, -2.5); sc.add(rim);
      var dcv = document.createElement('canvas'); dcv.width = dcv.height = 128; var dg = dcv.getContext('2d'), grd = dg.createRadialGradient(64, 64, 0, 64, 64, 64);
      grd.addColorStop(0, 'rgba(150,175,255,0.55)'); grd.addColorStop(0.45, 'rgba(110,135,220,0.22)'); grd.addColorStop(1, 'rgba(90,110,200,0)'); dg.fillStyle = grd; dg.fillRect(0, 0, 128, 128);
      var dtex = new THREE.CanvasTexture(dcv); dtex.colorSpace = THREE.SRGBColorSpace;
      var disc = new THREE.Mesh(new THREE.CircleGeometry(0.55, 48), new THREE.MeshBasicMaterial({ map: dtex, transparent: true, depthWrite: false, toneMapped: false })); disc.rotation.x = -Math.PI / 2; sc.add(disc);   // (a soft pool of light on the floor, where the body stands)
      var cam = new THREE.PerspectiveCamera(28, W / H, 0.05, 50), dist = 0.95 / Math.tan(14 * Math.PI / 180) * Math.max(1, (H / W) * 0.62);
      cam.position.set(0, 0.95, dist); cam.lookAt(0, 0.82, 0);
      picker.rd = rd; picker.sc = sc; picker.cam = cam;
    } catch (e) { stage.textContent = ''; }
    var cur = myAvatarFile(), i0 = list.indexOf(cur); picker.idx = i0 >= 0 ? i0 : 0;
    pickSelect(list[picker.idx]);
    var last = performance.now();
    (function tick() {
      if (!picker.el) return;
      picker.raf = requestAnimationFrame(tick);
      var now = performance.now(), dt = Math.min(0.05, (now - last) / 1000); last = now;
      if (picker.obj && picker.tpl && picker.gen !== picker.tpl.gen) { picker.sc.remove(picker.obj); picker.obj = null; picker.mixer = null; }   // (its materials came after it: again, dressed)
      if (!picker.obj && picker.sel) pickBuild();
      else if (picker.obj && !picker.mixer && anim.lib.idle && !picker.triedIdle) { picker.triedIdle = true; pickIdle(); }   // (the clips came after the body)
      pickWait();
      var sp = 0.5; if (picker.drag) sp = 0; else if (picker.dragV) { picker.dragV *= Math.exp(-dt * 2.2); if (Math.abs(picker.dragV) < 0.5) picker.dragV = 0; sp = picker.dragV || 0.5; }   // (turned by hand: its own way, slowing; then slowly again)
      if (picker.obj) { picker.obj.rotation.y += dt * sp; picker.spin = picker.obj.rotation.y; if (picker.mixer) { picker.t += dt; var a = picker.act; if (a) { a.time = picker.t % a.getClip().duration; } picker.mixer.update(0); } }
      if (picker.rd) picker.rd.render(picker.sc, picker.cam);
    })();
  }
  function pickWait() {                          // (the ring and the % while the chosen body comes, and its look)
    var u = picker.ui; if (!u || !u.wait) return;
    var t = rigTs[picker.sel], txt = null;
    if (t && t.failed && !t.gltf) txt = 'Could not load this body';
    else if (!picker.obj) txt = t && t.prog >= 1 ? 'Preparing…' : Math.round(100 * (t && t.prog || 0)) + '%';
    else if (t && t.dress) txt = 'Dressing… ' + Math.round(100 * (t.dress.prog || 0)) + '%';
    if (txt === u.txt) return; u.txt = txt;
    u.wait.style.display = txt ? 'flex' : 'none'; u.pct.textContent = txt || '';
    u.wait.firstChild.style.display = t && t.failed && !t.gltf ? 'none' : '';
  }
  function pickStep(d) { var n = picker.list.length; if (!n) return; picker.idx = (picker.idx + d + n) % n; pickSelect(picker.list[picker.idx]); }
  function pickEnter() { if (picker.sel) setMyAvatar(picker.sel); closePicker(); }
  function pickLabels() {                        // (the name, the credit, n / total: again once avatars/avatars.json has come)
    if (!picker.ui || !picker.sel) return;
    var f = picker.sel;
    picker.ui.name.textContent = avatarLabel(f);
    picker.ui.credit.textContent = avatarMeta[f] && avatarMeta[f].credit || '';
    picker.ui.count.textContent = (picker.idx + 1) + ' / ' + picker.list.length;
  }
  function pickSelect(f) {
    picker.sel = f; pickLabels();
    if (picker.obj) { picker.sc.remove(picker.obj); picker.obj = null; } picker.mixer = null; picker.act = null;
  }
  function pickBuild() {                         // the chosen body in the preview (once its model has loaded)
    var t = rigTemplate(picker.sel); if (!t || !picker.sc) return;
    var root = rigClone(t.gltf.scene), g = new THREE.Group(); g.add(root);
    var bones = function () { var b = new THREE.Box3(); g.updateMatrixWorld(true); root.traverse(function (o) { if (o.isBone) b.expandByPoint(new V3().setFromMatrixPosition(o.matrixWorld)); }); return b; };   // (by its bones: a skinned mesh's own box can be far off)
    var bb = bones(), size = bb.getSize(new V3()), k = 1.5 / Math.max(1e-4, size.y);
    root.scale.multiplyScalar(k); bb = bones();
    var mb = new THREE.Box3().setFromObject(root), mh = mb.getSize(new V3()).y, bh = bb.getSize(new V3()).y;
    if (mh > bh * 0.8 && mh < bh * 2.5) { root.scale.multiplyScalar(1.75 / mh); bb = new THREE.Box3().setFromObject(root); }   // (the model's own box, when it is sound: the whole of it in the picture)
    else bb = bones();
    var c = bb.getCenter(new V3());
    root.position.x -= c.x; root.position.z -= c.z; root.position.y -= bb.min.y;
    root.traverse(function (o) { if (o.isMesh) { o.frustumCulled = false; o.layers.enableAll(); } });
    picker.sc.add(g); picker.obj = g; g.rotation.y = picker.spin || 0;
    picker.root = root; picker.tpl = t; picker.gen = t.gen; picker.triedIdle = false; pickIdle();
  }
  function pickIdle() {
    try { var clip = anim.lib.idle && bakeFor(picker.tpl, 'idle'); if (clip) { picker.mixer = new THREE.AnimationMixer(picker.root); picker.act = picker.mixer.clipAction(clip); picker.act.play(); picker.act.timeScale = 0; picker.t = 0; } } catch (e) { }
  }
  function closePicker() {
    cancelAnimationFrame(picker.raf); if (picker.key) window.removeEventListener('keydown', picker.key, true);
    if (picker.el && picker.el.parentNode) picker.el.parentNode.removeChild(picker.el);
    if (picker.rd) { try { picker.rd.dispose(); picker.rd.forceContextLoss(); } catch (e) { } }
    picker.el = null; picker.rd = null; picker.obj = null; picker.mixer = null;
    splashEnd();                                   // (in you go: the world, or its loading screen)
  }

  // ---------------------------------------------------------------- Claude's avatar (world/claude.json, written by Claude)
  // { "at": "user" | "P1" | "<object id>" | [x, y, z], "look": "user" | "P1" | "<object id>" | [x, y, z],
  //   "gesture": "idle" | "wave" | "point" | "present" | "think" | "build", "target": what to point at or present,
  //   "say": "text", "say_seconds": 10 }
  var claude = (function () {
    var g = new THREE.Group(); g.name = 'claude'; scene.add(g);
    var coral = new THREE.MeshStandardMaterial({ color: 0xd97757, roughness: 0.42, emissive: 0x6a2a12, emissiveIntensity: 0.35 });
    var cream = new THREE.MeshStandardMaterial({ color: 0xf1ebe1, roughness: 0.62 });
    var ink = new THREE.MeshBasicMaterial({ color: 0x2a1d17 });
    function add(parent, m) { m.castShadow = true; parent.add(m); return m; }
    var body = new THREE.Group(); g.add(body);
    var robe = add(body, new THREE.Mesh(new THREE.LatheGeometry([[0.02, 0], [0.25, 0.03], [0.23, 0.32], [0.18, 0.7], [0.13, 0.92], [0.06, 1.0], [0.0, 1.02]].map(function (p) { return new THREE.Vector2(p[0], p[1]); }), 40), cream));
    robe.position.y = 0.22;
    var collar = add(body, new THREE.Mesh(new THREE.TorusGeometry(0.11, 0.022, 10, 32), coral)); collar.rotation.x = Math.PI / 2; collar.position.y = 1.2;
    var head = new THREE.Group(); head.position.y = 1.42; body.add(head);
    add(head, new THREE.Mesh(new THREE.SphereGeometry(0.17, 32, 24), coral));
    var eyes = [-1, 1].map(function (sx) { var e = add(head, new THREE.Mesh(new THREE.SphereGeometry(0.022, 14, 10), ink)); e.position.set(sx * 0.058, 0.03, -0.152); e.scale.set(1, 1.45, 0.6); return e; });
    var smile = add(head, new THREE.Mesh(new THREE.TorusGeometry(0.048, 0.008, 8, 24, Math.PI), ink)); smile.position.set(0, -0.045, -0.158); smile.rotation.z = Math.PI;
    var handsC = [-1, 1].map(function () { var hg = new THREE.Group(); add(hg, new THREE.Mesh(new THREE.SphereGeometry(0.055, 18, 14), coral)); g.add(hg); return hg; });
    var glow = new THREE.Mesh(new THREE.RingGeometry(0.18, 0.34, 40), new THREE.MeshBasicMaterial({ color: 0xd97757, transparent: true, opacity: 0.28, side: THREE.DoubleSide, depthWrite: false }));
    glow.rotation.x = -Math.PI / 2; glow.position.y = 0.006; glow.name = 'claude-ring'; g.add(glow);   // (the ring under the robot: only the robot has it)
    var tag = labelSprite('AI Assistant', '#c4623f'); tag.scale.set(0.3, 0.11, 1); tag.position.y = 1.72; body.add(tag);
    var bubbleCanvas = document.createElement('canvas'); bubbleCanvas.width = 640; bubbleCanvas.height = 320;
    var bubbleTex = new THREE.CanvasTexture(bubbleCanvas); if (THREE.SRGBColorSpace) bubbleTex.colorSpace = THREE.SRGBColorSpace;
    var bubble = new THREE.Sprite(new THREE.SpriteMaterial({ map: bubbleTex, transparent: true, depthTest: false })); bubble.renderOrder = 12; bubble.visible = false; bubble.material.visible = false; g.add(bubble);   // (never drawn: no captions over its head)
    g.position.set(-1.6, 0, 2.2);
    var simple = [robe, collar, head].concat(handsC);   // (the drawn body: hidden when the avatar model is there)
    return { group: g, body: body, head: head, eyes: eyes, hands: handsC, bubble: bubble, simple: simple, tag: tag, bubbleCanvas: bubbleCanvas, bubbleTex: bubbleTex, def: null, sayUntil: 0, base: g.position.clone(), yaw: 0, t: 0, handPos: [new V3(), new V3()], fileId: null };
  })();
  // Claude's voice: what it says (claude.json "say"), spoken too, in the browser's own speech, low and even (a robot's).
  // Not an old line found when a world opens (only one written in the last minute: "say_t"), not while sounds are off
  // ---- a neural voice (claude.json "voice": "F1" ... "F5", "M1" ... "M5"): Supertonic 3, from the project's TTS folder, made on
  // this computer (ctx.voice: the host's page); each line made once and kept, the next part of a recital made while this one is
  // said; inline tags such as <laugh>, <sigh>, <breath> are spoken. Its sound comes from where it stands (on the stage: through
  // the speakers, with the stage's echo). Anything that fails: the browser's own voice
  var tts = ctx._holoTts && !(ctx._holoTts.st === 'failed') ? ctx._holoTts : (ctx._holoTts = { st: 'idle', p: null, styles: {}, cache: {}, keys: [] });   // (kept across the engine's own updates: the voice loads once a page)
  function claudeNeural() { return /^[FM][1-5]$/.test(String((claude.def && claude.def.voice) || '')); }
  function claudeTTSVoice() { var v = String((claude.def && claude.def.voice) || ''); return !GUEST && ctx.voice && ctx.assets && ctx.assets.whole && /^[FM][1-5]$/.test(v) ? v : null; }
  function ttsJson(name) { return ctx.assets.whole(name).then(function (b) { return JSON.parse(new TextDecoder().decode(b)); }); }
  function ttsReady() {   // (not while the page opens: only once you are in the world (past choosing your body, the veil gone) and a few seconds
    if (tts.p) return tts.p;   // later, its files one after another, so what you see first (the bodies, the world) is never slowed by it)
    tts.st = 'waiting';
    var inWorld = function () { return new Promise(function (res) { var t0 = 0; (function chk() { var animsIn = Object.keys(anim.lib).length > 0 || !ctx.assets.list().some(function (a) { return /^animations\//i.test(a.name); }); if (gateOpen === true && animsIn) { if (!t0) t0 = Date.now(); if (Date.now() - t0 > 4000) { res(); return; } } else t0 = 0; setTimeout(chk, 500); })(); }); };
    var names = ['TTS/duration_predictor.onnx', 'TTS/text_encoder.onnx', 'TTS/vector_estimator.onnx', 'TTS/vocoder.onnx'], got = [];
    var chain = inWorld().then(function () { tts.st = 'loading'; note('Loading the assistant\'s voice (Supertonic 3)'); return ttsJson('TTS/tts.json'); }).then(function (j) { got.cfg = j; return ttsJson('TTS/unicode_indexer.json'); }).then(function (j) { got.indexer = j; });
    names.forEach(function (n) { chain = chain.then(function () { return ctx.assets.whole(n); }).then(function (b) { if (!b || !b.byteLength) throw new Error(n + ' was already handed to the voice: reload the page'); got.push(b); }); });
    tts.p = chain
      .then(function () { var dv = (claude.def && claude.def.tts_device) || 'auto'; tts.want = dv; return ctx.voice.load({ dp: got[0], enc: got[1], est: got[2], voc: got[3], cfg: got.cfg, indexer: got.indexer }, { device: dv === 'webgpu' ? undefined : 'wasm' }); })   // (the processor unless asked: on the graphics card it sounds metallic)
      .then(function (r) { tts.st = 'ready'; tts.device = r.device; note('The assistant\'s voice is ready (on the ' + (r.device === 'webgpu' ? 'graphics card' : 'processor') + ')'); return r; },
        function (er) { tts.st = 'failed'; tts.err = String((er && er.message) || er); note('The assistant\'s voice could not load: ' + ((er && er.message) || er)); throw er; });
    return tts.p;
  }
  function ttsStyle(v) {
    if (!tts.styles[v]) { tts.styles[v] = ttsReady().then(function () { return ctx.assets.whole('TTS/' + v + '.json'); }).then(function (b) { return ctx.voice.style(v, new TextDecoder().decode(b)); }); tts.styles[v].catch(function () { delete tts.styles[v]; }); }
    return tts.styles[v];
  }
  function ttsMake(text, v) {
    var cd = claude.def || {}, speed = cd.rate != null ? +cd.rate : 1.05, key = v + '|' + speed + '|' + text;
    if (tts.cache[key]) return tts.cache[key];
    var p = tts.cache[key] = ttsStyle(v).then(function () { return ctx.voice.say(text, { voice: v, speed: speed, steps: cd.steps || 8 }); });
    p.then(function (o) { tts.made = (tts.made || 0) + 1; tts.lastOut = o; var a = o.pcm, mx = 0, sq = 0; for (var i = 0; i < a.length; i += 7) { var x = Math.abs(a[i]); if (x > mx) mx = x; sq += x * x; } tts.last = { voice: v, chars: text.length, secs: +(a.length / o.rate).toFixed(2), rate: o.rate, ms: o.ms, device: o.device, peak: +mx.toFixed(3), rms: +Math.sqrt(sq / Math.max(1, a.length / 7)).toFixed(4) }; },
      function (er) { tts.lastErr = String((er && er.message) || er); delete tts.cache[key]; });
    tts.keys.push(key); if (tts.keys.length > 40) delete tts.cache[tts.keys.shift()];
    return p;
  }
  function ttsPlay(out, done) {
    if (!alive) return;   // (an engine copy an update replaced: silent, the new one speaks)
    var cx = audioContext(); if (!cx || !out || !out.pcm || !out.pcm.length) { if (done) later(done, 300); return; }
    var pk = 0, sq = 0, pcm = out.pcm; for (var i = 0; i < pcm.length; i++) { var x = Math.abs(pcm[i]); if (x > pk) pk = x; sq += x * x; }
    var rms = Math.sqrt(sq / Math.max(1, pcm.length)), sc = pk > 0.98 ? 0.98 / pk : 1;   // (as it is made: no level change, only never clipped)   // (every line as loud: about the same loudness, never more than 8x)
    var buf = cx.createBuffer(1, pcm.length, out.rate), ch = buf.getChannelData(0); for (var j = 0; j < pcm.length; j++) ch[j] = pcm[j] * sc;
    var src = cx.createBufferSource(); src.buffer = buf;
    var onStage = !!zoneAt(claude.base.x, claude.base.z, 'speaker'), cdv = claude.def || {};
    var g = cx.createGain(); g.gain.value = (cdv.volume != null ? +cdv.volume : 1) * (onStage ? (cdv.stage_volume != null ? +cdv.stage_volume : 2) : 1); src.connect(g);   // (off the stage: the voice as it is made; on the stage: louder, through the speakers, with the room's echo)
    var sw = cx.createGain(); sw.gain.value = soundsOn ? 1 : 0; sw.connect(audioOut()); tts.sw = sw;   // (for now: the Sound button silences it too)
    var head = claude.base.clone().add(new V3(0, 1.5, 0));
    g.connect(sw);   // (on the stage too: through the speakers, as loud for everyone)
    if (!GUEST && !(claude.def && claude.def.share === false)) { var mx = voiceMix(cx); if (mx) { g.connect(mx.cl); try { mx.mg.gain.cancelScheduledValues(cx.currentTime); mx.mg.gain.setTargetAtTime(0, cx.currentTime, 0.02); } catch (er) { } } }   // (the guests hear it too, sent with your microphone; your microphone itself left out while it speaks: it would pick the voice up from your speakers, an echo for them)
    var wa = voiceEcho(head); if (wa > 0 && soundsOn) { var wet = cx.createGain(); wet.gain.value = wa; g.connect(wet); wet.connect(voiceBus(cx)); }   // (the room's echo: the stage)
    if (claude.ttsSrc) { try { claude.ttsSrc.stop(); } catch (er) { } }
    if (tts.src && tts.src !== claude.ttsSrc) { try { tts.src.stop(); } catch (er) { } }   // (one voice on the page: whatever copy of the engine started the last)
    tts.src = src; tts.plays = (tts.plays || 0) + 1;
    claude.ttsSrc = src; claude.talking = true; claude.talkUntil = Date.now() + buf.duration * 1000;
    src.onended = function () { if (claude.ttsSrc === src) { claude.ttsSrc = null; claude.talking = false; claude.ttsNear = null; var M2 = voice.mix; if (M2 && M2.mg) { try { M2.mg.gain.setTargetAtTime(1, cx.currentTime + 0.25, 0.1); } catch (er) { } } } if (done) { var d0 = done; done = null; later(d0, 350); } };
    var STEP = 0.025, ns = Math.max(1, Math.round(out.rate * STEP)), nw = Math.ceil(pcm.length / ns), env = new Float32Array(nw), srt = [];   // (how loud, every 25 ms: the jaw follows it)
    for (var w0 = 0; w0 < nw; w0++) { var s0 = 0, e0 = Math.min(pcm.length, (w0 + 1) * ns); for (var q0 = w0 * ns; q0 < e0; q0++) s0 += pcm[q0] * pcm[q0]; env[w0] = Math.sqrt(s0 / Math.max(1, e0 - w0 * ns)); srt.push(env[w0]); }
    srt.sort(function (a, b) { return a - b; }); var top = srt[Math.floor(srt.length * 0.93)] || 1; for (var w1 = 0; w1 < nw; w1++) env[w1] = Math.min(1, Math.max(0, env[w1] / top - 0.08) / 0.92);
    src.start(); claude.env = { a: env, step: STEP, t0: cx.currentTime, src: src };
  }
  function claudeSpeak(text, done, noNeural) {   // (done: called when the line has been said, or would have been; noNeural: the browser's own voice)
    if (/<laugh>|\bha ?ha\b/i.test(String(text))) claude.smileUntil = Date.now() + 3500;   // (a laugh in the line: a big smile with it)
    text = String(text).replace(/\bEsaSim\b/gi, 'Essa sim').replace(/\besacode\b/gi, 'Essa code');   // (said "esa - sim": the words written stay as they are)
    var fallback = function () { if (done) later(done, 1000 * Math.max(2, String(text).length / 14)); };
    if (!soundsOn || !claudeVoiceOn() || !window.speechSynthesis || typeof SpeechSynthesisUtterance === 'undefined') { fallback(); return; }
    if (gateOpen === false) { if (done) { fallback(); return; } speakLater = { text: text, t: performance.now() }; return; }   // (said once the world is there)
    if (!alive) return;
    if (GUEST && claudeNeural()) { if (done) fallback(); return; }   // (a guest: the host's own voice comes over the call)
    if (hostStandby()) { if (done) fallback(); return; }   // (another page hosts: it speaks, not this one)
    var tv = !noNeural && claudeTTSVoice();
    if (tv) { var tx = text; ttsMake(tx, tv).then(function (out) { tts.played = (tts.played || 0) + 1; ttsPlay(out, done); }, function () { tts.fellBack = (tts.fellBack || 0) + 1; claudeSpeak(tx, done, true); }); return; }   // (a Supertonic voice)
    try {
      var s = window.speechSynthesis, u = new SpeechSynthesisUtterance(String(text).replace(/<[a-z_]+>/gi, ' ').slice(0, 600));
      var vd = String((claude.def && claude.def.voice) || 'robot'), fem = /^(female|woman|f|f[1-5])$/i.test(vd);   // (claude.json "voice": "robot" (the default), "male", "female", or a voice's name)
      var vs = s.getVoices() || [], pick = null, pref = fem ? [/Google UK English Female/i, /Microsoft (Aria|Jenny|Libby|Sonia|Zira)/i, /Samantha/i, /Victoria|Karen|Moira|Tessa|Serena/i, /female/i, /Google US English/i, /^en[-_]/i] : [/Google UK English Male/i, /Daniel/i, /Microsoft (Guy|David|Mark)/i, /Alex/i, /Google US English/i, /^en[-_]/i];
      if (!/^(robot|male|female|woman|man|f|m|[fm][1-5])$/i.test(vd)) pref.unshift(new RegExp(vd.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), 'i'));
      for (var i = 0; i < pref.length && !pick; i++) { var re = pref[i]; pick = vs.filter(function (v) { return re.test(v.name) || re.test(v.lang); })[0] || null; }
      var cd = claude.def || {}, robot = /^robot$/i.test(vd);
      if (pick) u.voice = pick; u.lang = pick ? pick.lang : 'en-US'; u.pitch = cd.pitch != null ? +cd.pitch : (robot ? 0.3 : 1); u.rate = cd.rate != null ? +cd.rate : (robot ? 0.95 : 1); u.volume = 1;   // ("pitch", "rate": its own; the robot's low and even)
      u.onstart = function () { claude.talking = true; claude.talkUntil = 0; };
      u.onboundary = function () { claude.bump = 1; };
      u.onend = u.onerror = function () { claude.talking = false; claude.talkUntil = 0; if (done) { var d0 = done; done = null; later(d0, 650); } };
      s.cancel(); s.speak(u);
    } catch (e) { fallback(); }
  }
  try { if (window.speechSynthesis) window.speechSynthesis.getVoices(); } catch (e) { }   // (the voices come in a moment after they are first asked for)
  // the one Claude stays with: the host. A guest sees the host's assistant by the host (guests have none of their own);
  // null for a guest while the host is not in this world
  function claudeUser() {
    if (!GUEST) { var h0 = headPose(); return { pos: h0.pos.clone(), fwd: h0.fwd.clone(), feet: rig.position.y }; }
    var r = null;
    Object.keys((room && room.peers) || {}).some(function (id) {
      var a = room.peers[id], p = a.p || a.tp; if (!a.powner || !p) return false;
      var q = a.q || a.tq; r = { pos: p.clone(), fwd: new V3(0, 0, -1).applyQuaternion(q), feet: a.gY != null ? a.gY : p.y - 1.65 }; return true;
    });
    return r;
  }
  function whereIs(t, near) {                // a point in the world for "user" (the host), a pin, an object, or [x, y, z]
    if (Array.isArray(t)) return new V3(+t[0] || 0, +t[1] || 0, +t[2] || 0);
    if (t == null || t === 'user' || t === 'me' || t === 'you') { var h = claudeUser(); return h ? h.pos.clone() : headPose().pos.clone(); }
    if (t === 'director' || t === 'director-camera') return director.prop.position.clone();
    var mk = markerByLabel(t); if (mk) return new V3().fromArray(mk.pos).add(new V3(0, 0.2, 0));
    var o = objects[t]; if (o) return new THREE.Box3().setFromObject(o.root).getCenter(new V3());
    return null;
  }
  function claudeStandSpot(def) {            // where Claude stands: by you, beside a pin or an object, or at a point
    var at = def && def.at != null ? def.at : 'user', h = claudeUser() || { pos: headPose().pos.clone(), fwd: headPose().fwd.clone(), feet: rig.position.y }, user = h.pos.clone().setY(0);
    if (Array.isArray(at)) return new V3(+at[0] || 0, at.length > 2 ? +at[1] || 0 : 0, +at[at.length > 2 ? 2 : 1] || 0);   // ([x, y, z]: at that height, a stage; [x, z]: on the ground)
    if (at === 'user' || at === 'me' || at === 'you') {
      var f = h.fwd.clone().setY(0); if (f.lengthSq() < 1e-6) f.set(0, 0, -1); f.normalize();
      var tries = [1.35, -1.35, 1.9, -1.9, 0.95, -0.95, 2.5];
      for (var ti = 0; ti < tries.length; ti++) {                                  // at your side, a couple of metres away, a little behind (where there is ground)
        var sp0 = user.clone().addScaledVector(f.clone().applyAxisAngle(UP, tries[ti]), 2.3), gy = claudeGround(sp0);
        if (gy !== null) { sp0.y = gy; return sp0; }
      }
      return user.clone().setY(h.feet);
    }
    var p = whereIs(at); if (!p) return claude.base.clone();
    var r = 0.7, o = objects[at];
    var sized = o ? [o] : objList.filter(function (x) { var b = new THREE.Box3().setFromObject(x.root); return p.x > b.min.x - 0.2 && p.x < b.max.x + 0.2 && p.z > b.min.z - 0.2 && p.z < b.max.z + 0.2; });
    sized.forEach(function (x) { var b = new THREE.Box3().setFromObject(x.root), c = b.getCenter(new V3()); r = Math.max(r, Math.max(b.max.x - b.min.x, b.max.z - b.min.z) / 2 + 0.7 + Math.hypot(c.x - p.x, c.z - p.z)); });
    var toUser = user.clone().sub(p.clone().setY(0)); if (toUser.lengthSq() < 1e-4) toUser.set(1, 0, 0); toUser.normalize();
    return p.clone().setY(0).addScaledVector(toUser.applyAxisAngle(UP, 0.5), r);   // beside it, on your side
  }
  function claudeGround(p) {                 // the ground under a spot near you (null: a drop, where Claude would not stand)
    var c = walkConf(); if (!c) return rig.position.y;
    var gy = rigGround(p.x, p.z, rig.position.y + 0.6);
    return gy != null && Math.abs(gy - rig.position.y) < 1.0 ? gy : null;
  }
  // ---------------------------------------------------------------- Claude's body: a model from the assets (an AI's
  // avatar: models/AI_Assistant.glb, or claude.json "avatar"), its idle animation playing, the AI's logo on the square
  // in its chest (claude.json "logo", else textures/logos/claude.png, else its name)
  var avatarM = { id: null, root: null, mixer: null, logo: null, logoId: null, loading: false };
  function avatarLogoTexture(cb) {
    var a = ctx.assets.find((claude.def && claude.def.logo) || ['textures/logos/assistant.png', 'textures/logos/assistant.jpg', 'textures/logos/assistant.webp']);
    var key = a ? a.id : 'name';
    if (key === avatarM.logoId) return; avatarM.logoId = key;
    function named() {
      var c = document.createElement('canvas'); c.width = c.height = 256; var g = c.getContext('2d');
      g.fillStyle = '#f4efe6'; roundRect(g, 8, 8, 240, 240, 34); g.fill();
      g.fillStyle = '#c4623f'; g.font = '600 62px Georgia, "Times New Roman", serif'; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText('AI', 128, 132);
      var t = new THREE.CanvasTexture(c); if (THREE.SRGBColorSpace) t.colorSpace = THREE.SRGBColorSpace; cb(t);
    }
    if (!a) { named(); return; }
    ctx.assets.url(a).then(function (u) {
      new THREE.TextureLoader().load(u, function (t) { if (THREE.SRGBColorSpace) t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = maxAniso; cb(t); }, undefined, named);
    }, named);
  }
  function avatarSetLogo(t) {                // the logo painted into the body's own colour picture, on its chest plate
    var L = avatarM.logo; if (!L || !t || !t.image) return;
    var c = L.canvas, g = c.getContext('2d');
    g.setTransform(1, 0, 0, 1, 0, 0); g.drawImage(L.base, 0, 0, c.width, c.height);
    var M = L.M; g.setTransform(M[0], M[1], M[2], M[3], M[4], M[5]);
    g.save(); g.beginPath(); roundRect(g, 0, 0, 1, 1, 0.08); g.clip(); g.drawImage(t.image, 0, 0, 1, 1); g.restore();
    g.setTransform(1, 0, 0, 1, 0, 0);
    L.tex.needsUpdate = true; if (t !== L.tex) t.dispose();
  }
  function checkClaudeAvatar() {
    var a = ctx.assets.find((claude.def && claude.def.avatar && !claudeRigWanted(claude.def) && claude.def.avatar) || ['models/AI Assistant.glb', 'models/AI_Assistant.glb', 'models/ai-assistant.glb']);
    if (avatarM.root) avatarLogoTexture(avatarSetLogo);
    if (!a || a.id === avatarM.id || avatarM.loading || (avatarM.pending && avatarM.pending.id === a.id)) return;
    var GL = THREE.GLTFLoader || (THREE.addons && THREE.addons.GLTFLoader); if (!GL) return;
    avatarM.loading = true; var id = a.id;
    ctx.assets.buffer(a).then(function (buf) {
      return new Promise(function (res, rej) { var gl = new GL(); try { gl.register(function (parser) { parser.textureLoader = new THREE.TextureLoader(); return { name: 'esasim_images' }; }); gl.register(specGloss); } catch (e) { } gl.parse(buf, '', res, rej); });
    }).then(function useGltf(gltf, now) {
      avatarM.loading = false;
      if (!now && avatarM.root && claude.fade > 0.02) { avatarM.pending = { fn: useGltf, gltf: gltf, id: id }; claude.swapOut = true; return; }   // (another body: the one it has comes apart first, then this one is put together)
      avatarM.id = id;
      if (avatarM.root) { claude.body.remove(avatarM.root); avatarM.root = null; avatarM.mixer = null; avatarM.logo = null; }
      var root = gltf.scene, holder = new THREE.Group(); holder.name = 'claude avatar'; holder.add(root);
      root.updateMatrixWorld(true);
      var box = new THREE.Box3().setFromObject(root), hgt = box.max.y - box.min.y, tall = +(claude.def && claude.def.height) || 1.45, k = hgt > 0.01 ? tall / hgt : 1;   // (claude.json "height": its height in metres; 1.45, the robot's)
      root.scale.multiplyScalar(k); root.updateMatrixWorld(true);
      box.setFromObject(root); var ctr = box.getCenter(new V3()); root.position.sub(new V3(ctr.x, box.min.y, ctr.z));
      root.updateMatrixWorld(true);
      // which way it faces (Claude's own body faces -z)
      var fwd = new V3(0, 0, 1), sk0 = null; root.traverse(function (o) { if (o.isSkinnedMesh && !sk0) sk0 = o; });
      if (sk0) { fwd = new V3(0, 0, 1).transformDirection(sk0.matrixWorld).setY(0); if (fwd.lengthSq() < 1e-8) fwd.set(0, 0, 1); fwd.normalize(); }   // (its eyes look along +z of its own mesh)
      holder.rotation.y = Math.atan2(fwd.x, fwd.z) - Math.PI;   // (turned so it looks along -z)
      var skinned = null;
      root.traverse(function (o) {
        if (!o.isMesh) return;
        o.castShadow = true; o.receiveShadow = true; o.frustumCulled = false; o.userData.claude = true;
        if (o.isSkinnedMesh && !skinned) skinned = o;
        var ms = Array.isArray(o.material) ? o.material : [o.material];
        ms.forEach(function (m) { if (m.isMeshStandardMaterial) { m.envMapIntensity = 1.0; if (m.emissiveMap) m.emissiveIntensity = Math.max(m.emissiveIntensity, 1.2); if (m.map) m.map.anisotropy = maxAniso; if (m.normalMap) m.normalMap.anisotropy = maxAniso; m.needsUpdate = true; } });
      });
      claude.body.add(holder); holder.updateMatrixWorld(true);
      // the logo: on the square in its chest (the plate that stands out most there), carried by the bone that moves it
      if (skinned) {
        var g = skinned.geometry, P = g.attributes.position, bb = new THREE.Box3().setFromBufferAttribute(P), ext = bb.getSize(new V3());
        skinned.skeleton && skinned.skeleton.update();
        // the torso's middle
        var band = [], zmin = Infinity;
        for (var i = 0; i < P.count; i++) { var y = P.getY(i); if (y > bb.min.y + ext.y * 0.45 && y < bb.min.y + ext.y * 0.7 && Math.abs(P.getX(i)) < ext.x * 0.12) { band.push(i); zmin = Math.min(zmin, P.getZ(i)); } }
        // its chest: the front of the torso (the side of the eyes, +z here) between the rings of the upper body. Where the
        // chest is in the colour picture: (u, v) from (x, y) there, fitted on the chest's own vertices
        var yc = bb.min.y + ext.y * 0.5625, half = 0.064 * ext.y / 1.45, UVa = g.attributes.uv, mat = Array.isArray(skinned.material) ? skinned.material[0] : skinned.material;
        var zf = -Infinity; band.forEach(function (i) { if (Math.abs(P.getX(i)) < ext.x * 0.04) zf = Math.max(zf, P.getZ(i)); });
        var pts = band.filter(function (i) { return P.getZ(i) > zf - ext.z * 0.08 && Math.abs(P.getX(i)) < half * 1.5 && Math.abs(P.getY(i) - yc) < half * 1.25; });
        if (UVa && mat && mat.map && mat.map.image && pts.length >= 6 && !(claude.def && claude.def.logo === false)) {   // (claude.json "logo": false: none on this body)
          var S = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], Bu = [0, 0, 0], Bv = [0, 0, 0];
          pts.forEach(function (i) { var r = [P.getX(i), P.getY(i), 1], u = UVa.getX(i), v = UVa.getY(i); for (var a1 = 0; a1 < 3; a1++) { Bu[a1] += r[a1] * u; Bv[a1] += r[a1] * v; for (var b1 = 0; b1 < 3; b1++) S[a1][b1] += r[a1] * r[b1]; } });
          var solve = function (A, B) { var m3 = A.map(function (r, k) { return r.concat([B[k]]); }); for (var c3 = 0; c3 < 3; c3++) { var pv = c3; for (var r3 = c3 + 1; r3 < 3; r3++) if (Math.abs(m3[r3][c3]) > Math.abs(m3[pv][c3])) pv = r3; var tmp = m3[c3]; m3[c3] = m3[pv]; m3[pv] = tmp; for (var r4 = 0; r4 < 3; r4++) if (r4 !== c3) { var f = m3[r4][c3] / m3[c3][c3]; for (var k3 = c3; k3 < 4; k3++) m3[r4][k3] -= f * m3[c3][k3]; } } return [m3[0][3] / m3[0][0], m3[1][3] / m3[1][1], m3[2][3] / m3[2][2]]; };
          var cu = solve(S, Bu), cv = solve(S, Bv), img = mat.map.image, W = img.width, H = img.height;
          var fy = mat.map.flipY ? -1 : 1, x0 = -half, y0 = yc + half, sz = half * 2;
          var uAt = function (x, y) { return cu[0] * x + cu[1] * y + cu[2]; }, vAt = function (x, y) { var v = cv[0] * x + cv[1] * y + cv[2]; return fy > 0 ? v : 1 - v; };
          var cnv = document.createElement('canvas'); cnv.width = W; cnv.height = H;
          var base = document.createElement('canvas'); base.width = W; base.height = H; base.getContext('2d').drawImage(img, 0, 0);
          var tex = new THREE.CanvasTexture(cnv); tex.flipY = mat.map.flipY; tex.colorSpace = mat.map.colorSpace; tex.wrapS = mat.map.wrapS; tex.wrapT = mat.map.wrapT; tex.anisotropy = maxAniso; tex.channel = mat.map.channel || 0;
          // the logo's corner (its left, its top) and its two sides, in the picture's pixels
          var M = [W * (uAt(x0 + sz, y0) - uAt(x0, y0)), H * (vAt(x0 + sz, y0) - vAt(x0, y0)), W * (uAt(x0, y0 - sz) - uAt(x0, y0)), H * (vAt(x0, y0 - sz) - vAt(x0, y0)), W * uAt(x0, y0), H * vAt(x0, y0)];
          avatarM.logo = { canvas: cnv, base: base, M: M, tex: tex };
          cnv.getContext('2d').drawImage(base, 0, 0); mat.map = tex; mat.needsUpdate = true; avatarM.logoId = null;
        }
      }
      if (gltf.animations && gltf.animations.length) { avatarM.mixer = new THREE.AnimationMixer(root); var act = avatarM.mixer.clipAction(gltf.animations[0]); act.play(); avatarM.mixer.update(0); }
      // its eyes follow what it looks at (not its neck: turning it opens a gap like a mouth under the head)
      holder.updateMatrixWorld(true);
      var fw = sk0 ? new V3(0, 0, 1).transformDirection(sk0.matrixWorld) : new V3(0, 0, -1);
      avatarM.aims = [['Eye_Rotate_L_018', 1, 0.7], ['Eye_Rotate_R_021', 1, 0.7]].map(function (a2) {
        var b = root.getObjectByName(a2[0]); if (!b) return null;
        var bi2 = sk0 && sk0.skeleton ? sk0.skeleton.bones.indexOf(b) : -1, lf;
        if (bi2 >= 0) lf = new V3(0, 0, 1).transformDirection(sk0.skeleton.boneInverses[bi2].clone().multiply(sk0.bindMatrix));   // (its mesh's forward, in the bone's own frame as it was bound)
        else lf = fw.clone().applyQuaternion(b.getWorldQuaternion(new Q4()).invert());
        return { bone: b, fwd: lf, w: a2[1], max: a2[2] };
      }).filter(Boolean);
      // its mouth: the head lifts on the neck's hinge at the back, opening a gap under it (the eyes give its sideways axis)
      var jb = root.getObjectByName('Neck_016'), jl = root.getObjectByName('Eyeball_L_017'), jr = root.getObjectByName('Eyeball_R_020');
      avatarM.jaw = jb && jl && jr ? { bone: jb, eL: jl, eR: jr, last: null, lastD: null } : null;
      avatarM.root = holder;
      claude.simple.forEach(function (o) { o.visible = false; });
      claude.tag.position.y = 1.68;
      claude.group.traverse(function (x) { if (x.isMesh && x.userData.claude && pickables.indexOf(x) < 0) pickables.push(x); });
      avatarLogoTexture(avatarSetLogo);
      note(presenterName() + ' has a new body');
    }, function (e) { avatarM.loading = false; avatarM.id = id; note(presenterName() + '\'s body: ' + (e && e.message || e)); });
  }
  on('assets', checkClaudeAvatar);
  later(checkClaudeAvatar, 1500);
  function drawBubble(text) {
    var c = claude.bubbleCanvas, g = c.getContext('2d'); g.clearRect(0, 0, c.width, c.height);
    g.font = '30px system-ui,sans-serif';
    var words = String(text).split(/\s+/), lines = [], line = '';
    words.forEach(function (w) { var t = line ? line + ' ' + w : w; if (g.measureText(t).width > 580 && line) { lines.push(line); line = w; } else line = t; });
    if (line) lines.push(line); lines = lines.slice(0, 7);
    var h = 28 + lines.length * 38;
    g.fillStyle = 'rgba(255,252,247,.96)'; roundRect(g, 4, 4, 632, h, 28); g.fill();
    g.strokeStyle = '#d97757'; g.lineWidth = 4; g.stroke();
    g.fillStyle = '#2a1d17'; lines.forEach(function (l, i) { g.fillText(l, 26, 46 + i * 38); });
    claude.bubbleTex.needsUpdate = true;
    claude.bubble.scale.set(1.3, 0.65, 1); claude.bubble.center.set(0.5, 1 - (h + 8) / 320);   // the bubble's bottom edge sits on its position
  }
  function specGloss(parser) {                 // old spec-gloss models (KHR_materials_pbrSpecularGlossiness): drawn as standard materials
    var ext = function (i) { var m = parser.json.materials && parser.json.materials[i]; return m && m.extensions && m.extensions.KHR_materials_pbrSpecularGlossiness; };
    return {
      name: 'KHR_materials_pbrSpecularGlossiness',
      getMaterialType: function (i) { return ext(i) ? THREE.MeshStandardMaterial : null; },
      extendMaterialParams: function (i, p) {
        var x = ext(i); if (!x) return Promise.resolve();
        var f = Array.isArray(x.diffuseFactor) ? x.diffuseFactor : [1, 1, 1, 1];
        p.color = new THREE.Color().setRGB(f[0], f[1], f[2], THREE.LinearSRGBColorSpace); p.opacity = f[3];
        p.metalness = 0; p.roughness = Math.max(0.35, 1 - (x.glossinessFactor != null ? x.glossinessFactor : 0.5));
        return x.diffuseTexture ? parser.assignTexture(p, 'map', x.diffuseTexture, THREE.SRGBColorSpace) : Promise.resolve();
      }
    };
  }
  // ============================================================================================================
  // Walking from motion capture (motion matching). The speakers and the assistant walk with real motion capture
  // (holodeck/motion/db.json + db.bin: 100STYLE, Mason et al. 2022, CC BY 4.0, fitted to any Mixamo body when it loads):
  // eight times a second the captured frame that best fits the body's pose and the next second of its way is found and
  // played on, each change blended out (inertialization). Each foot is put on the ground under it and held while it is
  // planted (the heel, then the toes), and lifted, never dragged, when it has to move. On stairs (the treads found from
  // the ground itself, as stairPlan finds them) the legs step tread by tread: toes first, the heel down as the weight
  // comes on, the heel first on push-off; the arms and body from the capture, chosen in step with the legs. Only while
  // walking (and a moment after): standing, talking, sitting, waving keep the clips, the change blended both ways.
  // Off in this browser (localStorage holodeck.walk = "clips"), or the files missing: the clips as before.
  // ============================================================================================================
  var MM = { db: null, loading: false, failed: false, on: true, ms: 0 };
  try { MM.on = localStorage.getItem('holodeck.walk') !== 'clips'; } catch (e) { }
  function mmSetOn(v) { MM.on = !!v; try { localStorage.setItem('holodeck.walk', v ? 'mocap' : 'clips'); } catch (e) { } }
  function mmLoad() {
    if (MM.db || MM.loading || MM.failed || !MM.on) return;
    var aj = ctx.assets.find(['holodeck/motion/db.json']), ab = ctx.assets.find(['holodeck/motion/db.bin']);
    if (!aj || !ab) return;
    MM.loading = true;
    Promise.all([ctx.assets.json(aj), ctx.assets.buffer(ab)]).then(function (r) {
      MM.loading = false;
      try { MM.db = mmDb(r[0], r[1]); } catch (e) { MM.failed = true; note('Walking from motion capture: ' + (e.message || e)); }
    }, function (e) { MM.loading = false; MM.failed = true; });
  }
  function mmDb(meta, buf) {
    var N = meta.frames, J = meta.joints.length, F = meta.features, o = 0, d = { meta: meta, N: N, J: J, F: F };
    if (!meta.bind || buf.byteLength < N * (J * 8 + 24 + F * 4 + 1)) throw new Error('the database is from an older build');
    d.q = new Int16Array(buf, o, N * J * 4); o += N * J * 8;
    d.hp = new Float32Array(buf.slice(o, o + N * 12)); o += N * 12;
    d.rt = new Float32Array(buf.slice(o, o + N * 12)); o += N * 12;
    d.f = new Float32Array(buf.slice(o, o + N * F * 4)); o += N * F * 4;
    d.c = new Uint8Array(buf, o, N);
    d.ok = new Uint8Array(N); d.end = new Int32Array(N); d.start = new Int32Array(N);
    meta.ranges.forEach(function (rg) { for (var i = rg[0]; i < rg[1]; i++) { d.end[i] = rg[1]; d.start[i] = rg[0]; d.ok[i] = i < rg[1] - 32 ? 1 : 0; } });
    d.bindA = meta.joints.map(function (n) { var b = meta.bind[n]; return new Q4(b[0], b[1], b[2], b[3]); });
    d.bindAinv = d.bindA.map(function (q) { return q.clone().invert(); });
    d.parents = meta.parents;
    d.w = new Float32Array(F); for (var k = 0; k < F; k++) d.w[k] = 1;
    return d;
  }
  function mmQuat(d, i, j, out) { var b = (i * d.J + j) * 4, s = 1 / 32767; return out.set(d.q[b] * s, d.q[b + 1] * s, d.q[b + 2] * s, d.q[b + 3] * s).normalize(); }
  function mmPhaseCost(bits, ph) { return ph.k * (((bits >> ph.swing) & 1) + (((bits >> (1 - ph.swing)) & 1) ? 0 : 1)); }
  function mmSearch(d, q, ph) {
    var F = d.F, f = d.f, w = d.w, best = -1, bc = 1e30;
    for (var i = 0; i < d.N; i++) {
      if (!d.ok[i]) continue;
      var o = i * F, c = ph ? mmPhaseCost(d.c[i], ph) : 0;
      for (var k = 0; k < F; k++) { var e = f[o + k] - q[k]; c += e * e * w[k]; if (c >= bc) break; }
      if (c < bc) { bc = c; best = i; }
    }
    return [best, bc];
  }
  function mmCost(d, i, q, ph) { var F = d.F, o = i * F, c = ph ? mmPhaseCost(d.c[i], ph) : 0; for (var k = 0; k < F; k++) { var e = d.f[o + k] - q[k]; c += e * e * d.w[k]; } return c; }
  function mmDamper(x, v, goal, hl, dt) { var y = 1.3862944 / (hl + 1e-5), j0 = x - goal, j1 = v + j0 * y, e = Math.exp(-y * dt); return [e * (j0 + j1 * dt) + goal, e * (v - j1 * y * dt)]; }
  function mmWrap(a) { while (a > Math.PI) a -= 2 * Math.PI; while (a < -Math.PI) a += 2 * Math.PI; return a; }
  function mmSm(t) { t = Math.max(0, Math.min(1, t)); return t * t * (3 - 2 * t); }
  function mmLog(q, out) { var w = q.w, x = q.x, y = q.y, z = q.z; if (w < 0) { w = -w; x = -x; y = -y; z = -z; } var s = Math.sqrt(x * x + y * y + z * z); if (s < 1e-8) return out.set(2 * x, 2 * y, 2 * z); var a = 2 * Math.atan2(s, w) / s; return out.set(x * a, y * a, z * a); }
  function mmExp(v, out) { var a = v.length(); if (a < 1e-8) return out.set(v.x / 2, v.y / 2, v.z / 2, 1).normalize(); var s = Math.sin(a / 2) / a; return out.set(v.x * s, v.y * s, v.z * s, Math.cos(a / 2)); }
  function mmDecay(off, vel, hl, dt) {
    var y = 1.3862944 / (hl + 1e-5), e = Math.exp(-y * dt), jx = vel.x + off.x * y, jy = vel.y + off.y * y, jz = vel.z + off.z * y;
    off.set(e * (off.x + jx * dt), e * (off.y + jy * dt), e * (off.z + jz * dt)); vel.set(e * (vel.x - jx * y * dt), e * (vel.y - jy * y * dt), e * (vel.z - jz * y * dt));
  }
  var _mq1 = new Q4(), _mq2 = new Q4(), _mv1 = new V3(), _mv2 = new V3(), _mv3 = new V3();
  // the ground under a point, as rigGround finds it (a ray into the world), kept a few seconds in 5 cm cells: the
  // feet ask many times a frame, and the world's ground seldom changes
  var MMG = { m: new Map(), t: 0 };
  function mmGround(x, z, yRef) {
    var now = performance.now(); if (now - MMG.t > 3000 || MMG.m.size > 6000) { MMG.m.clear(); MMG.t = now; }
    var ix = Math.round(x / 0.05), iz = Math.round(z / 0.05), iy = Math.round(yRef / 0.25), k = ix + ',' + iz + ',' + iy;
    if (MMG.m.has(k)) return MMG.m.get(k);
    var g = rigGround(ix * 0.05, iz * 0.05, iy * 0.25); MMG.m.set(k, g); return g;
  }
  // ---- a body's fitting to the data: its own standing pose (rest), measured once
  function mmFit(r) {
    var d = MM.db, B = r.B, names = new Map(); Object.keys(B).forEach(function (n) { names.set(B[n], n); });
    var restQ = function (o) { var n = names.get(o); return n && r.rest[n] ? r.rest[n] : o.quaternion; };
    var restPos = function (o) { return o === B.Hips ? r.hipsRest : o.position; };
    var rootQ = function (o) { if (!o || o === r.root) return new Q4(); return rootQ(o.parent).multiply(restQ(o)); };
    var rootM = function (o) { if (!o || o === r.root) return new M4(); return rootM(o.parent).multiply(new M4().compose(restPos(o), restQ(o), o.scale)); };
    var jn = d.meta.joints, F = {};
    F.bones = jn.map(function (n) { return B[n] || null; });
    if (!F.bones[0]) return null;
    // a body whose own pose in its file is a moment of an animation (a step, a bent knee: the Renderpeople "Animated" ones):
    // its skin's binding pose instead, the one it was made standing in
    var skinM = null; r.root.traverse(function (o) { if (!skinM && o.isSkinnedMesh && o.skeleton && o.skeleton.bones.indexOf(B.Hips) >= 0) skinM = o; });
    var bindM = function (o) { if (!skinM) return null; var i = skinM.skeleton.bones.indexOf(o); return i < 0 ? null : rootM(skinM).multiply(skinM.skeleton.boneInverses[i].clone().invert()); };
    var useBind = false;
    if (skinM) ['LeftUpLeg', 'RightUpLeg', 'LeftLeg', 'RightLeg', 'LeftFoot', 'RightFoot'].forEach(function (n) {
      var bm = B[n] && bindM(B[n]); if (!bm) return; var qb = new Q4().setFromRotationMatrix(new M4().extractRotation(bm)), qr = rootQ(B[n]);
      if (2 * Math.acos(Math.min(1, Math.abs(qb.dot(qr)))) > 0.14) useBind = true;
    });
    F.useBind = useBind;
    var poseM = function (o) { var bm = useBind && bindM(o); return bm || rootM(o); };
    F.bindT = jn.map(function (n) { return B[n] ? (useBind && bindM(B[n]) ? new Q4().setFromRotationMatrix(new M4().extractRotation(bindM(B[n]))) : rootQ(B[n])) : null; });
    F.names = names; F.restQ = restQ;
    var k = r.inner.scale.x || 1, minY = -r.inner.position.y / k;
    var hipsRoot = new V3().setFromMatrixPosition(rootM(B.Hips));   // (the hips where this body stands in its file: its place)
    // (the hips' standing height: from the legs' length and the lower ankle, not from the hips in this body's own pose,
    // which can be a step or a bent knee)
    var pos = function (n) { return B[n] ? new V3().setFromMatrixPosition(poseM(B[n])) : null; };
    var legs = ['Left', 'Right'].map(function (sd) { var a = pos(sd + 'UpLeg'), b = pos(sd + 'Leg'), c = pos(sd + 'Foot'); return a && b && c ? { L: a.distanceTo(b) + b.distanceTo(c), ank: c.y - minY, up: a.y - pos('Hips').y } : null; }).filter(Boolean);
    var standH = legs.length ? Math.max.apply(null, legs.map(function (l) { return l.L; })) * 0.985 + Math.min.apply(null, legs.map(function (l) { return l.ank; })) - legs[0].up : hipsRoot.y - minY;
    F.restH = hipsRoot.y - minY; standH = Math.max(standH, F.restH); F.standH = standH;   // (a body standing straight keeps its own)
    F.hipsScale = standH / d.meta.bind_hips[1]; F.minY = minY;
    F.hipsParentInv = rootM(B.Hips.parent).invert();
    F.hipsParentQinv = rootQ(B.Hips.parent).invert();
    F.Rf = new Q4().setFromAxisAngle(UP, Math.PI - r.inner.rotation.y); F.RfInv = F.Rf.clone().invert();
    // a body whose own standing pose is not the captured body's (arms down in an A instead of out in a T, legs apart): each
    // bone's standing direction turned onto the captured body's first, so the same change from it gives the same pose
    // (the captured body's bones run along their own y, as Mixamo's do; this body's along the line to their child)
    var pref = { Hips: 'Spine', Spine2: 'Neck', LeftHand: 'LeftHandMiddle1', RightHand: 'RightHandMiddle1' };
    F.align = [];
    jn.forEach(function (n, j) {
      if (!F.bones[j]) return;
      var kids = []; for (var k = 0; k < jn.length; k++) if (d.parents[k] === j && F.bones[k]) kids.push(k);
      if (!kids.length) return;
      var c = kids.filter(function (k) { return jn[k] === pref[n]; })[0]; if (c == null) c = kids[0];
      var pj = new V3().setFromMatrixPosition(poseM(F.bones[j])), pc = new V3().setFromMatrixPosition(poseM(F.bones[c])), dT = pc.sub(pj);
      if (dT.lengthSq() < 1e-10) return; dT.normalize();
      var dA = new V3(0, 1, 0).applyQuaternion(d.bindA[j]).applyQuaternion(F.Rf).normalize();
      if (/Foot$|ToeBase$/.test(n)) { dT.y = 0; dA.y = 0; if (dT.lengthSq() < 1e-8 || dA.lengthSq() < 1e-8) return; dT.normalize(); dA.normalize(); }   // (the feet: only turned to point the same way; each body's own feet stand flat at their own slope)
      var R = new Q4().setFromUnitVectors(dT, dA); F.align[j] = 2 * Math.acos(Math.min(1, Math.abs(R.w)));
      F.bindT[j] = R.multiply(F.bindT[j]);
    });
    F.s = F.hipsScale * k;   // (metres in the world per unit of the data)
    r.inner.updateMatrix();
    F.ball = ['Left', 'Right'].map(function (sd) {
      var a = new V3().setFromMatrixPosition(poseM(B[sd + 'Foot'])).applyMatrix4(r.inner.matrix), t = new V3().setFromMatrixPosition(poseM(B[sd + 'ToeBase'])).applyMatrix4(r.inner.matrix);
      return t.sub(a);
    });
    // the feet flat (as the captured body's stand) and their heights standing: from the fitting when the file's pose is a
    // step (one foot up), else as the body's own calibration has them
    var cal = r.cal;
    if (useBind) {
      r.outer.updateMatrixWorld(true);
      var qOR = r.outer.getWorldQuaternion(new Q4()).invert().multiply(r.root.getWorldQuaternion(new Q4()));
      var jF = [jn.indexOf('LeftFoot'), jn.indexOf('RightFoot')], jT = [jn.indexOf('LeftToeBase'), jn.indexOf('RightToeBase')];
      F.qFoot = [0, 1].map(function (i) { return F.bindT[jF[i]] ? qOR.clone().multiply(F.bindT[jF[i]]) : cal.qFoot[i]; });
      F.qToe = [0, 1].map(function (i) { return F.bindT[jT[i]] ? qOR.clone().multiply(F.bindT[jT[i]]) : cal.qToe[i]; });
      // (heights: the toes as low as either foot's in the file; the ankle above them as the standing pose has it)
      var t0 = Math.min(cal.sole[0][1], cal.sole[1][1]);
      F.sole = ['Left', 'Right'].map(function (sd) {
        var fa = B[sd + 'Foot'] && bindM(B[sd + 'Foot']), ft = B[sd + 'ToeBase'] && bindM(B[sd + 'ToeBase']);
        var dy = fa && ft ? (new V3().setFromMatrixPosition(fa).y - new V3().setFromMatrixPosition(ft).y) * k : cal.sole[0][0] - cal.sole[0][1];
        return [t0 + dy, t0];
      });
    } else { F.qFoot = cal.qFoot; F.qToe = cal.qToe; F.sole = cal.sole; }
    F.tip = ['Left', 'Right'].map(function (sd) { return B[sd + 'Toe_End'] || null; });
    return F;
  }
  // ---- the pose of a data frame on this body: each joint turned from its standing pose as the captured body's was
  function mmPoseAt(r, M, i0, a, outQ, outH) {
    var d = MM.db, F = M.fit, J = d.J, G = M.G || (M.G = []), i1 = Math.min(i0 + 1, d.end[i0] - 1);
    for (var j = 0; j < J; j++) {
      mmQuat(d, i0, j, _mq1); mmQuat(d, i1, j, _mq2); _mq1.slerp(_mq2, a);
      var p = d.parents[j]; G[j] = (G[j] || new Q4()).copy(p < 0 ? _mq1 : _mq2.copy(G[p]).multiply(_mq1));
    }
    for (j = 0; j < J; j++) {
      var bone = F.bones[j]; if (!bone) continue;
      // (the change from the captured body's standing pose, in its model; turned to this body's model; on this body's standing pose)
      var D = G[j].clone().multiply(d.bindAinv[j]); D.premultiply(F.Rf).multiply(F.RfInv);
      var T = D.multiply(F.bindT[j]);
      outQ[j] = (outQ[j] || new Q4()).copy(T);   // (in the body's model frame; made local below)
    }
    var h = outH || new V3(), b0 = i0 * 3, b1 = i1 * 3;
    h.set(d.hp[b0] * (1 - a) + d.hp[b1] * a, d.hp[b0 + 1] * (1 - a) + d.hp[b1 + 1] * a, d.hp[b0 + 2] * (1 - a) + d.hp[b1 + 2] * a);
    return h;
  }
  function mmLocal(r, M, modelQ, out) {   // model-frame rotations of the joints -> each bone's own rotation
    var F = M.fit, d = MM.db, cache = new Map();
    var rootQof = function (o) {   // (a bone's rotation in the model, as this frame poses it)
      if (!o || o === r.root) return new Q4();
      if (cache.has(o)) return cache.get(o);
      var q = rootQof(o.parent).multiply(o.quaternion); cache.set(o, q); return q;
    };
    for (var j = 0; j < d.J; j++) {
      var bone = F.bones[j]; if (!bone) continue;
      var pq = j === 0 ? F.hipsParentQinv.clone().invert() : rootQof(bone.parent);
      out[j] = (out[j] || new Q4()).copy(pq).invert().multiply(modelQ[j]);
      bone.quaternion.copy(out[j]); cache.set(bone, modelQ[j].clone());
    }
  }
  // ---- one body walking: called each frame in place of the clips while it walks
  function mmUse(r, moving) {   // (true: this body walks from the capture now)
    if (!MM.on || !MM.db || !r || !r.B || r.emote || r.sitPose) return false;
    if (r.mmBad && performance.now() - r.mmBad < 5000) return false;
    if (!r.mmFit) { r.mmFit = mmFit(r) || false; }
    if (!r.mmFit) return false;
    var M = r.mm;
    if (moving) { if (M) M.idleT = 0; return true; }
    if (M && M.active) { M.idleT = (M.idleT || 0); return M.idleT < 0.7; }   // (a moment after it stops: the feet settle)
    return false;
  }
  function mmFail(r, e, who) {   // (a mistake walking: the clips for 5 s, then the capture tried again, its fitting made anew)
    r.mm = null; r.mmFit = null; r.mmBad = performance.now(); r.mmErrs = (r.mmErrs || 0) + 1;
    try { console.error('Walking from motion capture (' + who + ')', e); } catch (x) { }
    if (r.mmErrs <= 3) note('Walking from motion capture: ' + (e && e.message || e) + ' (' + who + ': the clips for a moment)');
  }
  function mmStart(r, drv) {
    var d = MM.db, F = r.mmFit, M = r.mm = { fit: F, t: 0, since: 1, active: true, idleT: 0, pos: new THREE.Vector2(drv.x, drv.z), yaw: drv.yawE + Math.PI,
      off: [], offV: [], src: [], loc: [], hOff: new V3(), hOffV: new V3(), hSrc: new V3(), bodyY: drv.groundY, bodyYV: 0, fl: null, q: new Float32Array(d.F), stair: null, par: null };
    for (var j = 0; j < d.J; j++) { M.off.push(new V3()); M.offV.push(new V3()); }
    // the first frame: what fits the way ahead; blended from the pose the body has now
    mmQuery(r, M, drv, true); var res = mmSearch(d, M.q, null); M.t = Math.max(0, res[0]);
    var shown = F.bones.map(function (b) { return b ? b.quaternion.clone() : null; });
    mmPoseAt(r, M, Math.floor(M.t), 0, M.src, M.hSrc); mmLocal(r, M, M.src, M.loc);
    for (j = 0; j < d.J; j++) if (shown[j]) mmLog(_mq1.copy(shown[j]).multiply(_mq2.copy(M.loc[j]).invert()), M.off[j]);
    M.hOff.copy(r.B.Hips.position).sub(mmHipsLocal(r, M, M.hSrc, _mv1));
    return M;
  }
  function mmStop(r) {   // (back to the clips: their first frames blended from the last pose)
    var M = r.mm; if (!M) return;
    var B = r.B, keep = {}; Object.keys(B).forEach(function (n) { keep[n] = B[n].quaternion.clone(); });
    r.mmOut = { t0: performance.now(), q: keep, hips: B.Hips.position.clone(), pos: r.outer.position.clone(), quat: r.outer.quaternion.clone() };
    r.yaw = M.yaw - Math.PI; r.last = null; r.vel.set(0, 0, 0); r.lk = [null, null]; r.mm = null;
    r.smReset = true;   // (the clips' own easing starts from their pose now, not from one they left long ago: a seat, the last talk)
  }
  function mmAfterClips(r) {   // (the clips' pose, eased in from where the capture left the body)
    var o = r.mmOut; if (!o) return;
    var w = 1 - mmSm((performance.now() - o.t0) / 350); if (w <= 0.001) { r.mmOut = null; return; }
    var B = r.B; Object.keys(o.q).forEach(function (n) { if (B[n]) B[n].quaternion.slerp(o.q[n], w); });
    B.Hips.position.lerp(o.hips, w); r.outer.position.lerp(o.pos, w); r.outer.quaternion.slerp(o.quat, w); r.outer.updateMatrixWorld(true);
  }
  function mmHipsLocal(r, M, hp, out) {   // (the data's hips, in the root frame, to the hips' own parent space)
    var F = M.fit; out.copy(hp).multiplyScalar(F.hipsScale).applyQuaternion(F.Rf); out.y += F.minY;
    return out.applyMatrix4(F.hipsParentInv);
  }
  function mmQuery(r, M, drv, first) {   // (the pose the body has (as the data has it), and where it goes in 1/3, 2/3 and 1 s)
    var d = MM.db, mt = d.meta, q = M.q, i = Math.floor(M.t), o = i * d.F, F = M.fit;
    for (var k = 0; k < 15; k++) q[k] = first ? 0 : d.f[o + k];
    var c = Math.cos(M.yaw), s = Math.sin(M.yaw), sw = M.stairW || 0;
    for (var n = 0; n < 3; n++) {
      var fu = drv.future[n], dx = (fu.x - M.pos.x) / F.s, dz = (fu.z - M.pos.y) / F.s;
      if (sw > 0) { var dd = 0.95 * (n + 1) / 3, fy = drv.yawE + Math.PI; dx = dx * (1 - sw) + Math.sin(fy) * dd * sw; dz = dz * (1 - sw) + Math.cos(fy) * dd * sw; }   // (on stairs: an ordinary walk, for the arms)
      var lx = c * dx - s * dz, lz = s * dx + c * dz, a = fu.yawE + Math.PI - M.yaw;
      q[15 + n * 2] = (lx - mt.mean[15 + n * 2]) / mt.std[15 + n * 2]; q[16 + n * 2] = (lz - mt.mean[16 + n * 2]) / mt.std[16 + n * 2];
      q[21 + n * 2] = (Math.sin(a) - mt.mean[21 + n * 2]) / mt.std[21 + n * 2]; q[22 + n * 2] = (Math.cos(a) - mt.mean[22 + n * 2]) / mt.std[22 + n * 2];
    }
  }
  function mmJump(r, M, to) {   // (to another frame: what is shown stays, the difference fades)
    var d = MM.db, J = d.J, from = Math.floor(M.t), fps = d.meta.fps;
    var shown = [], vOld = [], src0 = [], src1 = [], loc0 = [], loc1 = [], h0 = new V3(), h1 = new V3();
    for (var j = 0; j < J; j++) shown[j] = M.loc[j] ? mmExp(M.off[j], new Q4()).multiply(M.loc[j]) : null;
    var hShown = mmHipsLocal(r, M, M.hSrc, new V3()).add(M.hOff);
    // (the old and new frames' joint speeds, on this body)
    var vel = function (i, loc, src, hh) { var n1 = Math.min(i + 1, d.end[i] - 1), p0 = n1 > i ? i : i - 1; mmPoseAt(r, M, p0, 0, src, hh); var a = []; mmLocal(r, M, src, a); var b2 = []; mmPoseAt(r, M, n1, 0, src, hh); mmLocal(r, M, src, b2); for (var k = 0; k < J; k++) loc[k] = a[k] && b2[k] ? mmLog(b2[k].clone().multiply(a[k].clone().invert()), new V3()).multiplyScalar(fps) : new V3(); };
    vel(from, vOld, src0, h0); var vNew = []; vel(to, vNew, src1, h1);
    M.t = to; mmPoseAt(r, M, to, 0, M.src, M.hSrc); mmLocal(r, M, M.src, M.loc);
    for (j = 0; j < J; j++) { if (!shown[j]) continue; mmLog(_mq1.copy(shown[j]).multiply(_mq2.copy(M.loc[j]).invert()), M.off[j]); M.offV[j].add(vOld[j]).sub(vNew[j]); }
    M.hOff.copy(hShown).sub(mmHipsLocal(r, M, M.hSrc, new V3()));
  }
  // drv: {x, z (where the walk has it now), groundY, yawE (the way it means to face, the rig's yaw), speed, future: [{x, z, yawE} x3], goal: V3, headYaw}
  function mmPose(r, drv, dt) {
    var t0 = performance.now(), d = MM.db, fps = d.meta.fps, J = d.J;
    try { bodyGlow(r); } catch (e) { }
    dt = Math.min(Math.max(dt, 1e-4), 0.1);
    var M = r.mm && r.mm.active ? r.mm : mmStart(r, drv), F = M.fit, B = r.B;
    if (drv.speed < 0.05) M.idleT += dt; else M.idleT = 0;
    M.clock = (M.clock || 0) + dt;
    M.since += dt;
    // 1. now and then (or when the take ends), the frame that fits best
    var cur = Math.floor(M.t), force = M.t + dt * fps >= d.end[cur] - 2;
    if (M.since >= 0.12 || force) {
      M.since = 0; mmQuery(r, M, drv, false);
      var ph = M.stairW > 0.5 && M.stairSwing >= 0 ? { swing: M.stairSwing, k: 8 } : null;
      var curC = d.ok[cur] ? mmCost(d, cur, M.q, ph) : 1e30, res = mmSearch(d, M.q, ph);
      var near = res[0] >= 0 && d.start[res[0]] === d.start[cur] && Math.abs(res[0] - cur) < 4;
      if (res[0] >= 0 && !near && (res[1] < curC * 0.9 - 0.01 || force)) mmJump(r, M, res[0]);
    }
    // 2. play on (on stairs a little slower, to the stepping)
    var told = M.t; M.t = Math.min(M.t + dt * fps * (1 - 0.15 * (M.stairW || 0)), d.end[Math.floor(M.t)] - 1.001);
    var i0 = Math.floor(M.t), a = M.t - i0;
    mmPoseAt(r, M, i0, a, M.src, M.hSrc);
    for (var j = 0; j < J; j++) mmDecay(M.off[j], M.offV[j], 0.17, dt);
    mmDecay(M.hOff, M.hOffV, 0.17, dt);
    // 3. the body goes as the captured body went, held gently near the walk's own way
    var rootAt = function (t) { var i = Math.floor(t), al = t - i, n = Math.min(i + 1, d.end[i] - 1); return [d.rt[i * 3] * (1 - al) + d.rt[n * 3] * al, d.rt[i * 3 + 1] * (1 - al) + d.rt[n * 3 + 1] * al, d.rt[i * 3 + 2] * (1 - al) + d.rt[n * 3 + 2] * al]; };
    var r0 = rootAt(told), r1 = rootAt(M.t), dxw = (r1[0] - r0[0]) * F.s, dzw = (r1[1] - r0[1]) * F.s, c0 = Math.cos(-r0[2]), s0 = Math.sin(-r0[2]);
    var lx = c0 * dxw + s0 * dzw, lz = -s0 * dxw + c0 * dzw, cy = Math.cos(M.yaw), sy = Math.sin(M.yaw);
    M.pos.x += cy * lx + sy * lz; M.pos.y += -sy * lx + cy * lz; M.yaw += mmWrap(r1[2] - r0[2]);
    var stepLen = Math.sqrt(lx * lx + lz * lz), want = new THREE.Vector2(drv.x - M.pos.x, drv.z - M.pos.y);
    var corr = want.clone().multiplyScalar(1 - Math.exp(-dt / 0.3)), maxC = 0.12 * stepLen + 0.03 * dt; if (corr.length() > maxC) corr.setLength(maxC); M.pos.add(corr);
    var dd = M.pos.distanceTo(new THREE.Vector2(drv.x, drv.z)); if (dd > 0.45) M.pos.lerp(new THREE.Vector2(drv.x, drv.z), 1 - 0.45 / dd);
    var turn = Math.abs(mmWrap(r1[2] - r0[2])), wantY = drv.yawE + Math.PI, yErr = mmWrap(wantY - M.yaw);
    var yC = yErr * (1 - Math.exp(-dt / 0.2)), maxY = 0.25 * turn + 0.2 * stepLen + 0.06 * dt; M.yaw += Math.max(-maxY, Math.min(maxY, yC));
    if (Math.abs(yErr) > 0.9) M.yaw += mmWrap(yErr - Math.sign(yErr) * 0.9);
    if (M.stairW > 0) { M.yaw += mmWrap(wantY - M.yaw) * Math.min(1, M.stairW * dt * 12); M.pos.lerp(new THREE.Vector2(drv.x, drv.z), Math.min(1, M.stairW * dt * 5)); }
    // 4. the pose on the body
    r.outer.position.set(M.pos.x, M.bodyY, M.pos.y); r.outer.quaternion.setFromAxisAngle(UP, M.yaw - Math.PI);
    mmLocal(r, M, M.src, M.loc);
    for (j = 0; j < J; j++) { var bone = F.bones[j]; if (!bone) continue; mmExp(M.off[j], bone.quaternion).multiply(M.loc[j]); }
    B.Hips.position.copy(mmHipsLocal(r, M, M.hSrc, _mv1)).add(M.hOff);
    // the head turned to what it looks at, on top (half in the neck)
    if (drv.headYaw != null && B.Head) {
      var hdy = Math.max(-1.1, Math.min(1.1, mmWrap(drv.headYaw - (M.yaw - Math.PI))));
      M.hdy = (M.hdy || 0) + (hdy - (M.hdy || 0)) * Math.min(1, dt * 5);
      r.outer.updateMatrixWorld(true);
      [[B.Neck, 0.4], [B.Head, 0.6]].forEach(function (e) { if (!e[0]) return; var wq = e[0].getWorldQuaternion(new Q4()); wq.premultiply(new Q4().setFromAxisAngle(UP, M.hdy * e[1])); rigOrient(e[0], wq); });
    }
    // 5. the feet on the ground, and the stairs
    mmFeet(r, M, drv, dt);
    mmArms(r, M, dt);
    mmWave(r, M, drv, dt);
    MM.ms = MM.ms * 0.95 + (performance.now() - t0) * 0.05;
    r.posed = true;
  }
  // ---- stairs on the way: the treads as stairPlan finds them from the ground; the legs step tread by tread
  function mmStairs(r, M, drv, fwd) {
    var S = M.stair, here = new V3(M.pos.x, drv.groundY, M.pos.y);
    if (S) {   // (still on them? the way along the stairs from where they start)
      var u = here.clone().sub(S.O).dot(S.dir), along = fwd.x * S.dir.x + fwd.z * S.dir.z;
      if (u > S.span + 0.95 || u < -1.3 || along < 0.3) S = M.stair = null; else S.u = u;
    }
    if (!S && drv.speed > 0.1 && (!M.stNo || performance.now() > M.stNo)) {
      var hl = Math.hypot(fwd.x, fwd.z), ah = mmGround(M.pos.x + fwd.x * 0.6, M.pos.y + fwd.z * 0.6, drv.groundY + 0.5);
      if (ah != null && Math.abs(ah - drv.groundY) > 0.08) {
        var nx = drv.next && drv.next.clone().setY(0).sub(here.clone().setY(0)), goal;   // (toward the next point of its way (the stairs' top or foot), a little beyond it)
        if (nx && nx.length() > 0.8 && nx.clone().normalize().dot(fwd) > 0.5) goal = here.clone().add(nx.multiplyScalar(1 + 1.5 / nx.length())); else goal = here.clone().addScaledVector(fwd, 5);
        var P = stairPlan(here.clone(), goal.clone());
        if (P && P.tr.length >= 2) {
          var tr = P.tr.slice(0, -1), n = tr.length, dir = P.dir.clone().setY(0).normalize(), dep = 0.3;
          if (n >= 2) dep = Math.max(0.2, Math.min(0.5, tr[n - 1].p.clone().sub(tr[0].p).dot(dir) / (n - 1)));
          var O = tr[0].p.clone().addScaledVector(dir, -dep / 2); O.y = 0;
          S = M.stair = { dir: dir, up: P.up, tr: tr, n: n, dep: dep, O: O, h0: P.h0, h1: P.tr[P.tr.length - 1].h, span: n * dep, u: here.clone().sub(O).dot(dir), right: new V3(-dir.z, 0, dir.x) };
          M.par = null;
        } else M.stNo = performance.now() + 500;
      }
    }
    if (!S) return null;
    S.w = Math.min(mmSm((S.u + 0.45) / 0.35), mmSm((S.span + 0.55 - S.u) / 0.35));
    return S;
  }
  function mmTreadH(S, j) { return j < 0 ? S.h0 : j < S.n ? S.tr[j].h : S.h1; }
  function mmTreadP(S, j, side, h0) {
    var p = S.O.clone().addScaledVector(S.dir, S.dep * (j + 0.5) - (S.up ? 0.05 : 0.02)).addScaledVector(S.right, side);
    p.y = mmTreadH(S, j) + h0; return p;
  }
  function mmFeet(r, M, drv, dt) {
    var F = M.fit, B = r.B, cal = r.cal, d = MM.db, cbits = d.c[Math.floor(M.t)];
    var legs = [['LeftUpLeg', 'LeftLeg', 'LeftFoot', 'LeftToeBase'], ['RightUpLeg', 'RightLeg', 'RightFoot', 'RightToeBase']];
    if (!M.fl) M.fl = [0, 1].map(function () { return { on: false, toe: false, at: new V3(), toeAt: new V3(), off: new V3(), offV: new V3(), off0: 0, lift: false, h: 0, hV: 0, ws: 0, ffs: 0, press: 0 }; });
    var fwd = new V3(Math.sin(M.yaw), 0, Math.cos(M.yaw)), right = new V3(-Math.cos(M.yaw), 0, Math.sin(M.yaw));
    var S = mmStairs(r, M, drv, fwd), wS = S ? S.w : 0; M.stairW = wS;
    var ground = function (p) { if (S && wS > 0) { var u = p.clone().sub(S.O).dot(S.dir); if (u > -0.05 && u < S.span) return mmTreadH(S, Math.floor(u / S.dep)); } var g = mmGround(p.x, p.z, M.bodyY + 0.6); return g == null ? drv.groundY : g; };
    if (!S) M.par = null;
    else if (M.par == null) {   // (which foot steps first: the one that fits the feet as they are)
      var best = 0, bd = 1e9;
      for (var pp = 0; pp < 2; pp++) {
        var ds = 0; for (var ii = 0; ii < 2; ii++) { var k2 = ii ^ pp, ph2 = S.u / S.dep - 0.5, m2 = Math.floor((ph2 - 0.9 - k2) / 2), j2 = k2 + 2 * m2, tp = mmTreadP(S, j2 + 2, 0, 0), fw = B[legs[ii][2]].getWorldPosition(new V3()); ds += Math.abs(fw.clone().sub(tp).dot(S.dir)); }
        if (ds < bd) { bd = ds; best = pp; }
      }
      M.par = best;
    }
    M.prevSwing = M.stairSwing; M.stairSwing = -1;
    // the body's height: low enough for the lower foot to reach its ground; on stairs the stairs' slope, knees a little bent
    r.outer.updateMatrixWorld(true);
    var gs = legs.map(function (ch) { return Math.max(ground(B[ch[2]].getWorldPosition(new V3())), ground(B[ch[3]].getWorldPosition(new V3()))); });
    var want = Math.min(gs[0], gs[1], Math.max(drv.groundY, Math.min(gs[0], gs[1])));
    if (S) { var ji = S.u / S.dep - 0.5, jf = Math.floor(ji), rr = mmTreadH(S, jf) + (mmTreadH(S, jf + 1) - mmTreadH(S, jf)) * (ji - jf), lo = Math.min(S.h0, S.h1), hi = Math.max(S.h0, S.h1); var crouch = 0.13 * cal.hipsH / 1.0 * Math.max(0, Math.min(1, (rr - lo) / 0.3, (hi - rr) / 0.3)); want = want * (1 - wS) + (rr - crouch) * wS; }
    var rb = mmDamper(M.bodyY, M.bodyYV, want, 0.12, dt); M.bodyY = rb[0]; M.bodyYV = rb[1];
    var bobT = 0, swayT = 0;
    if (S && M.prevSwing >= 0) swayT = (M.prevSwing === 0 ? 1 : -1) * 0.025;
    if (S && M.landed != null) { bobT = -0.022; M.landed = null; }
    var rb2 = mmDamper(M.bob || 0, M.bobV || 0, bobT * wS, 0.09, dt); M.bob = rb2[0]; M.bobV = rb2[1];
    var rs = mmDamper(M.sway || 0, M.swayV || 0, swayT * wS, 0.16, dt); M.sway = rs[0]; M.swayV = rs[1];
    r.outer.position.y = M.bodyY + M.bob; r.outer.position.addScaledVector(right, M.sway); r.outer.updateMatrixWorld(true);
    var holderQ = r.outer.quaternion.clone(), standing = drv.speed < 0.12;
    legs.forEach(function (ch, i) {
      var L = M.fl[i], foot = B[ch[2]], toe = B[ch[3]], h0 = F.sole[i][0], t0 = F.sole[i][1];
      var aw = foot.getWorldPosition(new V3()), tw = toe.getWorldPosition(new V3());
      var relA = aw.y - M.bodyY, relT = tw.y - M.bodyY, heel = relA < h0 + 0.025, toeDown = relT < t0 + 0.025;
      var planted = ((cbits >> i) & 1) === 1 || (standing && (heel || toeDown));
      var g = Math.max(ground(aw), ground(tw)); if (!planted) g = Math.max(g, ground(aw.clone().addScaledVector(fwd, 0.22)));
      var rh = mmDamper(L.h, L.hV, g - M.bodyY, planted ? 0.035 : 0.06, dt); L.h = rh[0]; L.hV = rh[1];
      var fp = aw.clone(), toeP = tw.clone(); fp.y += L.h; toeP.y += L.h;
      var goal, flat = 0, ff = 0;
      if (L.ws > 0.5) { L.on = false; L.toe = false; L.lift = false; L.off.set(0, 0, 0); L.offV.set(0, 0, 0); goal = fp.clone(); }
      else {
        var held = L.toe ? L.toeAt.clone().add(fp).sub(toeP) : L.at;
        if (L.on && (!planted || (!heel && !toeDown))) release(L, fp, held, false, drv.speed < 0.35);
        else if (L.on && held.distanceTo(fp) > (standing ? 0.14 : 0.24)) release(L, fp, held, true, true);
        else if (!L.on && !L.lift && planted && (heel || toeDown) && L.off.length() < 0.03) { L.on = true; L.toe = !heel && !standing; L.at.copy(fp).add(L.off); L.toeAt.copy(toeP).add(L.off); L.press = 0; if (L.ws < 0.5) mmStep(M, i, fp, drv); }
        if (L.on && !L.toe && !heel && toeDown && !standing) { L.toe = true; L.toeAt.copy(L.at).add(toeP).sub(fp); }
        if (L.on && L.toe && standing) { L.toe = false; L.at.copy(L.toeAt).add(fp).sub(toeP); L.press = 0; }
        if (L.on) {
          L.press = Math.min(1, L.press + dt * 10);
          if (!L.toe) { L.at.y += (ground(L.at) + h0 - L.at.y) * L.press; goal = L.at.clone(); }
          else { L.toeAt.y += (ground(L.toeAt) + t0 - L.toeAt.y) * L.press; goal = L.toeAt.clone().add(fp).sub(toeP); }
        } else {
          mmDecay(L.off, L.offV, L.lift ? 0.07 : 0.1, dt); goal = fp.clone().add(L.off);
          if (L.lift && L.off0 > 0) { var kk = Math.max(0, Math.min(1, 1 - L.off.length() / L.off0)); goal.y += Math.sin(Math.PI * kk) * Math.min(0.06, 0.4 * L.off0); if (kk > 0.97) L.lift = false; }
        }
      }
      // on stairs: tread by tread, rolling over the ball of the foot
      var inAir = !planted || !(heel || toeDown), pg = null, swinging = false, Rq = null;
      if (S) {
        var pi = i ^ (M.par || 0), phi = S.u / S.dep - 0.5, D = 0.9, W = 0.85, m = Math.floor((phi - D - pi) / 2), j = pi + 2 * m, t = phi - (j + D);
        var side = i === 0 ? -0.1 : 0.1, A0 = mmTreadP(S, j, side, h0), th = 0, TL = (S.up ? 14 : 24) * Math.PI / 180, TO = (S.up ? 28 : 16) * Math.PI / 180;
        if (t < W) {
          swinging = true; M.stairSwing = i;
          var e = t / W, Bp = mmTreadP(S, j + 2, side, h0), top = Math.max(A0.y, Bp.y, mmTreadH(S, j + 1) + h0) + 0.05;
          var ex = mmSm((e - 0.12) / 0.76), rise = mmSm(e / 0.45), fall = mmSm((e - 0.72) / 0.28);
          pg = A0.clone().lerp(Bp, ex); pg.y = (A0.y + (top - A0.y) * rise) * (1 - fall) + Bp.y * fall;
          th = TO * (1 - mmSm(e / 0.4)) + TL * mmSm((e - 0.55) / 0.45);
        } else { var qq = (t - W) / (2 - W); pg = mmTreadP(S, j + 2, side, h0); if (qq < 0.3) M.landed = i; if (L.landJ !== j && L.ws > 0.5) { L.landJ = j; mmStep(M, i, pg, drv); } th = TL * (1 - mmSm(qq / 0.22)) + TO * mmSm((qq - 0.72) / 0.28); }
        flat = 1;
        var fb = F.ball[i].clone().applyQuaternion(holderQ); Rq = new Q4().setFromAxisAngle(right.clone().negate(), th);
        pg.add(fb).sub(fb.clone().applyQuaternion(Rq));
      }
      if (inAir || swinging || Math.abs(wS - L.ws) < 0.02) L.ws += (wS - L.ws) * Math.min(1, dt * 8);
      if (L.ws > 0.001 && pg) { goal.lerp(pg, L.ws); flat *= L.ws; } else flat = 0;
      L.ffs += (((L.on && !L.toe) ? 0.55 : 0) - L.ffs) * Math.min(1, dt * 7); ff = L.ffs;
      var stairFlat = flat; flat = Math.max(flat, ff * (1 - L.ws));
      if (goal.distanceToSquared(aw) > 1e-8 || flat > 0.01) {
        var fq = null; if (flat > 0.01) { var flq = holderQ.clone().multiply(F.qFoot[i]); if (Rq && stairFlat > 0.01) flq.premultiply(Rq); fq = foot.getWorldQuaternion(new Q4()).slerp(flq, flat); }
        mmTwoBone(B[ch[0]], B[ch[1]], foot, goal, fwd, fq);
      }
      if (L.ws > 0.001) {   // (on stairs: toes flat on the tread, and never inside a step)
        var toeW = holderQ.clone().multiply(F.qToe[i]), footW = foot.getWorldQuaternion(new Q4());
        toe.quaternion.slerp(footW.invert().multiply(toeW), L.ws); toe.updateMatrixWorld(true);
        var low = 1; [toe, F.tip[i]].forEach(function (o) { if (!o) return; var q = o.getWorldPosition(new V3()); low = Math.min(low, q.y - ground(q)); });
        var hq = foot.getWorldPosition(new V3()); low = Math.min(low, hq.y - h0 + 0.02 - ground(hq));
        if (low < 0.004) { goal.y += 0.004 - low; mmTwoBone(B[ch[0]], B[ch[1]], foot, goal, fwd, foot.getWorldQuaternion(new Q4())); }
      }
    });
    function release(L, fp, held, step, slow) { L.on = false; L.toe = false; L.off.subVectors(held, fp); L.offV.set(0, 0, 0); L.off0 = L.off.length(); L.lift = step ? L.off0 > 0.03 : (slow && L.off0 > 0.025); }
  }
  // a footstep heard where the foot lands (the same sounds as everyone's), each foot at most every 0.25 s; only walking
  function mmStep(M, i, p, drv) {
    var now = M.clock || 0; M.stepT = M.stepT || [-1, -1];
    if (now - M.stepT[i] < 0.25 || drv.speed < 0.15) return; M.stepT[i] = now;
    try { if (typeof footAt === 'function') footAt(new V3(p.x, drv.groundY, p.z), false); } catch (e) { }
  }
  // ---- the hands and fingers as the body was made (straight): its skin's binding pose, else its own standing pose
  var MM_FING = /^(Left|Right)Hand(Thumb|Index|Middle|Ring|Pinky)\d$/;
  function mmBindLocal(r) {
    if (r._bindL) return r._bindL;
    var B = r.B, L = new Map(), skin = null;
    r.root.traverse(function (o) { if (!skin && o.isSkinnedMesh && o.skeleton && B.Hips && o.skeleton.bones.indexOf(B.Hips) >= 0) skin = o; });
    var bw = function (o) { if (!skin) return null; var i = skin.skeleton.bones.indexOf(o); if (i < 0) return null; return new Q4().setFromRotationMatrix(new M4().extractRotation(skin.skeleton.boneInverses[i].clone().invert())); };
    Object.keys(B).forEach(function (n) {
      if (!(MM_FING.test(n) || /^(Left|Right)Hand$/.test(n))) return;
      var b = B[n], q = bw(b), qp = b.parent && bw(b.parent);
      L.set(b, q && qp ? qp.invert().multiply(q) : (r.rest && r.rest[n] ? r.rest[n].clone() : b.quaternion.clone()));
    });
    r._bindL = L; return L;
  }
  function mmFingers(r, side, w, hand) {   // (the fingers straightened, w of the way; hand: the wrist too)
    if (!r || !r.B || w <= 0.001) return; var L = mmBindLocal(r), B = r.B;
    Object.keys(B).forEach(function (n) {
      if (side && n.indexOf(side) !== 0) return;
      if (!(MM_FING.test(n) || (hand && /^(Left|Right)Hand$/.test(n)))) return;
      var q = L.get(B[n]); if (q) B[n].quaternion.slerp(q, Math.min(1, w));
    });
  }
  // ---- the arms of a body unlike the captured one: the wrists straight with the forearms (the captured wrist turns do
  // not carry over to a body whose hand bones point their own way), and the hands kept clear of the legs (a body with
  // wider hips or thighs than the captured one): the upper arm turned out just enough, eased
  function mmArms(r, M, dt) {
    var F = M.fit, B = r.B; if (!F) return;
    var jL = MM.db.meta.joints.indexOf('LeftArm'), unlike = F.useBind || (F.align && F.align[jL] > 0.17);
    if (typeof window !== 'undefined' && window.NOARMS) return;
    if (unlike) { var L = mmBindLocal(r); ['LeftHand', 'RightHand'].forEach(function (n) { var q = B[n] && L.get(B[n]); if (q) B[n].quaternion.slerp(q, 0.85); }); }
    if (!unlike) return;   // (the captured body itself, and bodies like it: as captured)
    r.outer.updateMatrixWorld(true);
    var yaw = M.yaw, right = new V3(-Math.cos(yaw), 0, Math.sin(yaw)), s = r.cal && r.cal.thigh ? r.cal.thigh / 0.45 : 1;
    M.abd = M.abd || [0, 0];
    ['Left', 'Right'].forEach(function (sd, i) {
      var A = B[sd + 'Arm'], H = B[sd + 'Hand'], U = B[sd + 'UpLeg'], K = B[sd + 'Leg']; if (!A || !H || !U || !K) return;
      var out = sd === 'Right' ? right.clone() : right.clone().negate();
      var h = H.getWorldPosition(new V3()), u = U.getWorldPosition(new V3()), k = K.getWorldPosition(new V3());
      var seg = k.clone().sub(u), t = Math.max(0, Math.min(1, h.clone().sub(u).dot(seg) / Math.max(1e-6, seg.lengthSq()))), c = u.clone().addScaledVector(seg, t);
      var need = 0;
      if (h.y < u.y + 0.12 * s && h.y > k.y - 0.05 * s) {
        var lat = h.clone().sub(c).dot(out), req = 0.13 * s;   // (thigh's half width and the hand's own)
        if (lat < req) { var aL = A.getWorldPosition(new V3()).distanceTo(h); need = Math.min(0.35, Math.atan2(req - lat, Math.max(0.2, aL))); }
      }
      M.abd[i] += (need - M.abd[i]) * Math.min(1, dt * (need > M.abd[i] ? 10 : 3));
      if (M.abd[i] < 0.005) return;
      var down = h.clone().sub(A.getWorldPosition(new V3())).normalize(), axis = new V3().crossVectors(down, out); if (axis.lengthSq() < 1e-8) return; axis.normalize();
      var pq = A.parent.getWorldQuaternion(new Q4()), wq = A.getWorldQuaternion(new Q4()); wq.premultiply(new Q4().setFromAxisAngle(axis, M.abd[i]));
      A.quaternion.copy(pq.invert().multiply(wq)); A.updateMatrixWorld(true);
    });
  }
  // ---- a wave while it walks (drv.wave: on its way to its seat, to the audience at drv.lookAt): the arm on the audience's
  // side raised, the hand going side to side, the fingers straight; eased in and out over the walk's own pose
  function mmWave(r, M, drv, dt) {
    var on = !!drv.wave && !!drv.lookAt && (M.stairW || 0) < 0.2;
    M.waveW = (M.waveW || 0) + ((on ? 1 : 0) - (M.waveW || 0)) * Math.min(1, dt * (on ? 3 : 4));
    if (M.waveW < 0.01 || !drv.lookAt) return;
    var B = r.B, yaw = M.yaw, fwd = new V3(Math.sin(yaw), 0, Math.cos(yaw)), right = new V3(-Math.cos(yaw), 0, Math.sin(yaw));
    var toA = drv.lookAt.clone().setY(0).sub(new V3(M.pos.x, 0, M.pos.y)); if (toA.lengthSq() < 1e-6) return; toA.normalize();
    if (M.waveSide == null || !on) M.waveSide = toA.dot(right) >= 0 ? 'Right' : 'Left';
    var sd = M.waveSide, A = B[sd + 'Arm'], F2 = B[sd + 'ForeArm'], H = B[sd + 'Hand']; if (!A || !F2 || !H) return;
    var keep = [A.quaternion.clone(), F2.quaternion.clone(), H.quaternion.clone()];
    r.outer.updateMatrixWorld(true);
    var sh = A.getWorldPosition(new V3()), s = r.cal && r.cal.uarm ? (r.cal.uarm + r.cal.farm) / 0.55 : 1;
    M.waveT = (M.waveT || 0) + dt;
    var out = toA.clone().add(sd === 'Right' ? right : right.clone().negate()).normalize();
    var tgt = sh.clone().add(new V3(0, 0.36 * s, 0)).addScaledVector(out, 0.2 * s).addScaledVector(fwd, 0.06 * s).addScaledVector(fwd, Math.sin(M.waveT * Math.PI * 3.2) * 0.07 * s);
    var hint = out.clone().multiplyScalar(0.6).add(new V3(0, -1, 0)).normalize();
    mmTwoBone(A, F2, H, tgt, hint, null);
    var wq = [A.quaternion.clone(), F2.quaternion.clone()];
    A.quaternion.copy(keep[0]).slerp(wq[0], M.waveW); F2.quaternion.copy(keep[1]).slerp(wq[1], M.waveW); H.quaternion.copy(keep[2]);
    mmFingers(r, sd, M.waveW, true);
  }
  function mmTwoBone(A, Bn, Cn, target, fwd, footRot) {   // the ankle to target, the knee toward the body's front; the foot's rotation kept (or the one given)
    var footQ = footRot || Cn.getWorldQuaternion(new Q4());
    var a = A.getWorldPosition(new V3()), b = Bn.getWorldPosition(new V3()), c = Cn.getWorldPosition(new V3());
    var lab = a.distanceTo(b), lcb = b.distanceTo(c), eps = 0.002, lat = Math.max(Math.abs(lab - lcb) + eps, Math.min(a.distanceTo(target), lab + lcb - eps));
    var ac = c.clone().sub(a), ab = b.clone().sub(a), acos = function (x) { return Math.acos(Math.max(-1, Math.min(1, x))); };
    var ac_ab0 = acos(ac.clone().normalize().dot(ab.clone().normalize())), ba_bc0 = acos(a.clone().sub(b).normalize().dot(c.clone().sub(b).normalize()));
    var ac_ab1 = acos((lcb * lcb - lab * lab - lat * lat) / (-2 * lab * lat)), ba_bc1 = acos((lat * lat - lab * lab - lcb * lcb) / (-2 * lab * lcb));
    var hint = fwd.clone().sub(ac.clone().multiplyScalar(fwd.dot(ac) / Math.max(1e-8, ac.lengthSq()))), hl = hint.length(); if (hl < 1e-4) return; hint.multiplyScalar(1 / hl);
    var axis = new V3().crossVectors(ac, hint).normalize(); if (axis.lengthSq() < 1e-8) return;
    var rotW = function (bone, q) { var pq = bone.parent.getWorldQuaternion(new Q4()), wq = bone.getWorldQuaternion(new Q4()); wq.premultiply(q); bone.quaternion.copy(pq.invert().multiply(wq)); bone.updateMatrixWorld(true); };
    rotW(A, new Q4().setFromAxisAngle(axis, ac_ab1 - ac_ab0)); rotW(Bn, new Q4().setFromAxisAngle(axis, ba_bc1 - ba_bc0));
    c = Cn.getWorldPosition(new V3()); a = A.getWorldPosition(new V3());
    rotW(A, new Q4().setFromUnitVectors(c.sub(a).normalize(), target.clone().sub(a).normalize()));
    var pq2 = Cn.parent.getWorldQuaternion(new Q4()); Cn.quaternion.copy(pq2.invert().multiply(footQ)); Cn.updateMatrixWorld(true);
  }
  function mmStairPace(a) { return a === Infinity ? Infinity : Math.sqrt(0.25 + 1.2 * Math.max(0, a)); }   // (0.5 m/s on the stairs, slowing gently toward them)
  // ---- the next second of a walk (a cast member's or the assistant's): its way, at its own pace, as its walk will go
  function mmFuture(p, route, spd, yawE, vmax, stA) {
    var went = 0;
    var pts = (route && route.length ? route : []).map(function (q) { return q.clone(); }), x = p.x, z = p.z, s = spd || 0, out = [], yaw = yawE, dt = 1 / 30;
    for (var n = 1; n <= 30; n++) {
      var tg = pts[0];
      if (tg) {
        var dx = tg.x - x, dz = tg.z - z, dist = Math.hypot(dx, dz), remain = dist;
        for (var k = 1; k < pts.length; k++) remain += Math.hypot(pts[k].x - pts[k - 1].x, pts[k].z - pts[k - 1].z);
        var vWant = Math.min(vmax, mmStairPace(stA == null ? Infinity : stA - went), Math.sqrt(2 * 1.2 * Math.max(0, remain - 0.03)) + 0.08); if (remain < 0.02) vWant = 0;
        s += Math.max(-2.6 * dt, Math.min(1.5 * dt, vWant - s));
        var stp = Math.min(dist, Math.max(0, s) * dt);
        if (dist > 1e-4) { x += dx / dist * stp; z += dz / dist * stp; yaw = Math.atan2(-dx, -dz); went += stp; }
        if (dist - stp < 0.1 && pts.length > 1) pts.shift();
      }
      if (n % 10 === 0) out.push({ x: x, z: z, yawE: yaw });
    }
    return out;
  }

  every(mmLoad, 2000); later(mmLoad, 300);
  // the way the face looks, flat (the head bone's own forward: of its six axes, the one nearest the body's way), followed slowly
  // as a camera operator would: a glance does not move the cameras, a head held turned does (no jitter with every head move)
  function claudeDefaults(d) { return d; }   // (no body named: the AI Assistant model, models/AI Assistant.glb, else the drawn robot)
  function applyClaude(def) {
    var old = claude.def; claude.def = claudeDefaults(def || {});
    if (def && def.mics != null && !GUEST) micsWant = String(def.mics) === 'host' ? 'host' : 'open';   // (the guests' microphones: until a file says otherwise)
    if (def && def.say && (!old || old.say !== def.say || old.say_id !== def.say_id) && (!GUEST || claudeToAll(def))) {   // (a guest: only what it says to everyone)
      drawBubble(def.say); claude.bubble.visible = true;
      claude.sayUntil = Date.now() + 1000 * (def.say_seconds || Math.min(30, 6 + def.say.length / 12));
      note(presenterName() + ': ' + def.say);
      if (def.say_t && Math.abs(Date.now() - Date.parse(def.say_t)) < 60000) { claude.talkUntil = claudeNeural() ? 0 : Date.now() + 1000 * Math.min(25, 1 + def.say.length / 13); claudeSpeak(def.say); if (!GUEST && chat) claudeChat(String(def.say).slice(0, 600), claudeToAll(def)); }   // (its mouth moves for as long as the line takes, till the speech itself says when)
    }
    if (!def || !def.say) claude.sayUntil = 0;
    var tv0 = claudeTTSVoice(); if (tv0) ttsStyle(tv0);   // (a neural voice: loaded now, before it is needed)
    claude.spot = null;   // (where it stands is worked out again first: a recital that waits to be there waits for the new spot)
    claude.walkHome = false; claude.afterBody = false; claude.point = null;
    claude.spot = null;
  }
  function checkClaudeFile() {
    var a = ctx.assets.find(world ? world.claudeFile : LOBBY_CLAUDE);
    if (!a) {
      if (!claude.def) applyClaude(world
        ? { at: 'user', gesture: 'wave', say: 'Welcome to ' + world.name + '. Right-click to drop a pin and tell me what to build.', say_seconds: 10 }
        : { at: 'user', gesture: 'wave', say: "Hi! Pick a world to go to, or start a new one and I'll build it with you.", say_seconds: 12 });
      return;
    }
    if (a.id === claude.fileId) return;
    claude.fileId = a.id;
    ctx.assets.json(a).then(applyClaude, function (e) { note(presenterName() + ' file: ' + (e && e.message || e)); });
  }
  on('assets', checkClaudeFile);
  // ---- routes (worlds/<world>/routes.json): how anyone walking goes between a stage and the floor. Its form:
  //   { "stairs": [ { "top": [x, y, z], "bottom": [x, y, z] }, ... ],   (the side stairs: the only way up and down)
  //     "around": [[x, y, z], ...] }                                    (a path on the floor round the stage's front, in order)
  // the presenter and the cast, walking from the stage to the floor or back, go by the nearest of the stairs, and on the
  // floor round the stage, never across it or down its front steps. Without the file: straight, as before
  var routesDef = null, routesId = null;
  function checkRoutes() {
    var a = world ? ctx.assets.find('worlds/' + world.slug + '/routes.json') : null, id = a ? a.id : null;
    if (id === routesId) return; routesId = id;
    if (!a) { routesDef = null; return; }
    ctx.assets.json(a).then(function (d) { routesDef = d && Array.isArray(d.stairs) && d.stairs.length ? d : null; }, function () { routesDef = null; });
  }
  on('assets', checkRoutes); every(checkRoutes, 3000);
  function onStageAt(p) { return p.y > 0.45 && !!zoneAt(p.x, p.z, 'speaker'); }
  function crossesStage(a, b) { for (var i = 1; i < 16; i++) { var t = i / 16; if (zoneAt(a.x + (b.x - a.x) * t, a.z + (b.z - a.z) * t, 'speaker')) return true; } return false; }
  // along a path (routes.json "around" or "deck", in order): from the point on it nearest to where you are to the point on it
  // nearest to where you go (not its corners beyond them: nobody walks past where they turn off)
  function pathProj(R, p) {
    var best = null;
    for (var i = 0; i < R.length - 1; i++) {
      var a = R[i], b = R[i + 1], dx = b.x - a.x, dz = b.z - a.z, L2 = dx * dx + dz * dz || 1e-9;
      var t = Math.max(0, Math.min(1, ((p.x - a.x) * dx + (p.z - a.z) * dz) / L2)), q = new V3(a.x + dx * t, a.y + (b.y - a.y) * t, a.z + dz * t);
      var dd = Math.hypot(q.x - p.x, q.z - p.z); if (!best || dd < best.d) best = { seg: i, t: t, pt: q, d: dd };
    }
    return best;
  }
  function pathAlong(R, a, b) {
    var pa = pathProj(R, a), pb = pathProj(R, b), out = [pa.pt];
    if (pa.seg + pa.t < pb.seg + pb.t) for (var i = pa.seg + 1; i <= pb.seg; i++) out.push(R[i].clone()); else for (var j = pa.seg; j > pb.seg; j--) out.push(R[j].clone());
    out.push(pb.pt); return out;
  }
  function floorRoute(a, b) {   // on the floor from a to b: straight, or round the stage by "around"
    var R = routesDef && Array.isArray(routesDef.around) ? routesDef.around.map(function (q) { return v3(q, 0); }) : [];
    if (R.length < 2 || !(crossesStage(a, b) || (Math.hypot(b.x - a.x, b.z - a.z) > 2 && pathProj(R, a).d < 4 && pathProj(R, b).d < 4))) return [];   // (both ends near the stage: by its path, round what stands beside the stage)
    return pathAlong(R, a, b);
  }
  // on the stage: a straight line, unless it goes through a seat (the panel's chairs): then along "deck" (a walkway in
  // front of them, in order) from the place on it nearest to where you are to the one nearest to where you go
  function seatsInWay(a, b) {
    var hit = false;
    objList.forEach(function (o) {
      if (hit || !o.root || o.root.position.y < -1 || Math.abs(o.root.position.y - a.y) > 1.2) return; var sts = seatsOf(o); if (!sts) return; var c = sts[0].p;   // (a chair parked under the stage is not in the way; where its seat is)
      if (Math.hypot(c.x - a.x, c.z - a.z) < 0.9 || Math.hypot(c.x - b.x, c.z - b.z) < 0.9) return;   // (the seat you leave or go to)
      for (var i = 1; i < 30; i++) { var t = i / 30; if (Math.hypot(a.x + (b.x - a.x) * t - c.x, a.z + (b.z - a.z) * t - c.z) < 1.05) { hit = true; return; } }
    });
    return hit;
  }
  function deckRoute(a, b) {
    var R = routesDef && Array.isArray(routesDef.deck) ? routesDef.deck.map(function (q) { return v3(q, 0); }) : [];
    if (R.length < 2 || !seatsInWay(a, b)) return [];
    return pathAlong(R, a, b);
  }
  function routeTo(from, to) {  // the places to walk through, the last one "to"
    if (!routesDef || !world) return [to.clone()];
    var sa = onStageAt(from), sb = onStageAt(to);
    if (sa && sb) return deckRoute(from, to).concat([to.clone()]);
    if (!sa && !sb) return floorRoute(from, to).concat([to.clone()]);
    var best = null, bd = 1e9;
    routesDef.stairs.forEach(function (st) {
      if (!Array.isArray(st.top) || !Array.isArray(st.bottom)) return;
      var tp = v3(st.top, 0), bt = v3(st.bottom, 0), dd = sa ? from.distanceTo(tp) + bt.distanceTo(to) : from.distanceTo(bt) + tp.distanceTo(to);
      if (dd < bd) { bd = dd; best = { t: tp, b: bt }; }
    });
    if (!best) return [to.clone()];
    return sa ? deckRoute(from, best.t).concat([best.t, best.b], floorRoute(best.b, to), [to.clone()]) : floorRoute(from, best.b).concat([best.b, best.t], deckRoute(best.t, to), [to.clone()]);
  }
  // the assistant appears and goes like everyone: put together from green pieces, taken apart the same way
  // a human body for the assistant (claude.json "avatar": a Mixamo-rigged person, unless "rig": false): moved by the
  // same clips as everyone's: idle, walking at its pace, turning on the spot; "gesture": "clap" or "wave" once,
  // "crouch": true while asked. "dance": true plays the body's own clip instead (the dancer's dance)
  function claudeRigWanted(d) { return !!(d && d.avatar && d.rig !== false && !d.dance); }
  function claudeRigPrep(file) {                // a new body made ready before the old one goes: its clips fitted (one a frame), then its
    var c = claude;                              // shaders made and pictures sent to the graphics card, hidden: the change itself never stalls
    if (c.rigNext && c.rigNext.file !== file) { disposeRig(c.rigNext); c.rigNext = null; }
    var t = rigTemplate(file); if (!t || !t.gltf) return false;
    var P = c.prep && c.prep.file === file ? c.prep : (c.prep = { file: file, keys: null, i: 0, done: false });
    if (P.done) return true;
    if (!P.keys) {
      P.keys = Object.keys(anim.lib).map(function (k) { return [k, false]; });
      ['strafeL', 'strafeR', 'turnL', 'turnR'].forEach(function (k) { if (anim.lib[k]) P.keys.push([k, true]); });
    }
    if (P.i < P.keys.length) { try { bakeFor(t, P.keys[P.i][0], P.keys[P.i][1]); } catch (e) { } P.i++; return false; }
    if (P.compiling) { if (performance.now() - P.compT > 4000) { P.compiling = false; P.done = true; } return false; }   // (never waits long for the graphics card)
    if (!c.rigNext) {
      c.rigNext = makeRig(null, file); if (!c.rigNext) { P.done = true; return true; }
      c.rigNextFade = {}; var o = c.rigNext.outer; o.position.copy(c.base);
      try { rigAnimSetup(c.rigNext); } catch (e) { }
      fadeGroup(o, 0.5, c.rigNextFade);
      o.traverse(function (m) { if (!m.isMesh) return; (Array.isArray(m.material) ? m.material : [m.material]).forEach(function (x) { ['map', 'normalMap', 'roughnessMap', 'metalnessMap', 'emissiveMap', 'aoMap'].forEach(function (k) { if (x && x[k] && renderer.initTexture) { try { renderer.initTexture(x[k]); } catch (e) { } } }); }); });
      P.compiling = true; P.compT = performance.now(); var n = 0, end = function () { if (++n === 2) { P.compiling = false; P.done = true; } };
      var run = function () { try { if (renderer.compileAsync) renderer.compileAsync(o, camera, scene).then(end, end); else { renderer.compile(o, camera, scene); end(); } } catch (e) { end(); } };
      o.visible = true; run(); fadeGroup(o, 1, c.rigNextFade); o.visible = true; run();
      fadeGroup(o, 0, c.rigNextFade);
      return false;
    }
    P.done = true; return true;
  }
  function claudeRigFrame(d, lookAt, dt) {
    var c = claude, want = claudeRigWanted(d), file = want ? String(d.avatar) : null;
    if (c.rig && !want && c.spot && c.base.distanceTo(c.spot) > 1.2) { want = true; file = c.rig.file; }   // (back to its own body only once it has walked to where it goes: down from the stage first)
    var other = (c.rig ? c.rig.file : null) !== file, gone = c.fade == null || c.fade <= 0.02;
    var ready = !want || !other || claudeRigPrep(file);   // (the new body ready first: the old one stays, still, until it is)
    c.rigWaiting = !ready;
    if (c.rig && ((other && gone && ready) || (!other && c.rig.tpl && c.rig.gen !== c.rig.tpl.gen))) { disposeRig(c.rig); c.rig = null; c.rigFade = {}; }
    if (want && !c.rig && gone && ready) { if (c.rigNext && c.rigNext.file === file) { c.rig = c.rigNext; c.rigFade = c.rigNextFade || {}; c.rigNext = null; } else { var t = rigTemplate(file); if (t && t.gltf) { c.rig = makeRig(null, file); c.rigFade = {}; } } }
    c.bodySwap = ready && (c.rig ? c.rig.file : null) !== file;   // (another body wanted: the one it has comes apart first, then the new one is put together; never both at once)
    c.rigOn = !!c.rig;
    if (!c.rig) return;
    var gk = (d.gesture || '') + '|' + (d.say_t || '');
    if (gk !== c.rigGest) { c.rigGest = gk; c.rigPend = d.gesture === 'clap' || d.gesture === 'wave' ? d.gesture : null; }
    if (c.rigPend && c.rig.acts && c.rig.acts[c.rigPend]) { c.rig.emote = { k: c.rigPend, t0: performance.now() }; c.rigPend = null; }
    c.rig.crouch = !!d.crouch;
    c.rig.relax = d.relax != null ? +d.relax : 0.22;   // (its shoulders down a little: at ease)
    var hp = c.base.clone().add(new V3(0, 1.65, 0)), ld = lookAt.clone().sub(hp), pitch = Math.atan2(ld.y, Math.hypot(ld.x, ld.z));
    var hq = new Q4().setFromEuler(new THREE.Euler(Math.max(-0.5, Math.min(0.5, pitch)), headToward(c, c.yaw, hp, c.partner, dt), 0, 'YXZ'));   // (with someone on the stage: the head turned to them)
    var pT = [null, null]; c.pointW = (c.pointW || 0) + ((c.point ? 1 : 0) - (c.pointW || 0)) * Math.min(1, dt * 4);   // (pointing: the right arm reaches out towards it, and back down)
    if (c.point) c.pointAt = new V3(+c.point[0], +c.point[1], +c.point[2]);
    if (!c.point && c.pointW < 0.03) c.pointSide = null;
    var arms = [c.rig.B.LeftArm, c.rig.B.RightArm];
    if (c.pointW > 0.02 && c.pointAt && arms[0] && arms[1]) {   // (the arm nearer to it)
      arms.forEach(function (a) { a.updateWorldMatrix(true, false); });
      if (c.pointSide == null) c.pointSide = new V3().setFromMatrixPosition(arms[0].matrixWorld).distanceTo(c.pointAt) < new V3().setFromMatrixPosition(arms[1].matrixWorld).distanceTo(c.pointAt) ? 0 : 1;
      var sh = new V3().setFromMatrixPosition(arms[c.pointSide].matrixWorld), reach = (c.rig.cal.uarm + c.rig.cal.farm) * 0.96;
      var ext = sh.clone().addScaledVector(c.pointAt.clone().sub(sh).normalize(), reach), rest = sh.clone().add(new V3(0, -reach * 0.92, 0)).addScaledVector(ext.clone().sub(sh).setY(0).normalize(), 0.08);
      pT[c.pointSide] = rest.lerp(ext, c.pointW);
    }
    if (c.fade != null && c.fade <= 0.01 && c.rig.posed) { c.rigSkip = (c.rigSkip || 0) + dt; return; }   // (hidden, all faded out: not posed; its time caught up when it shows again)
    c.rig.talkOn = !!(c.ttsSrc || c.talking || (c.talkUntil || 0) > Date.now());   // (speaking: its talking clips, if it has them)
    try {
      var dtC = Math.min(0.1, dt + (c.rigSkip || 0)), mvA = (c.spd || 0) > 0.05 && !c.st, mmA = !c.point && c.pointW < 0.05 && mmUse(c.rig, mvA);
      if (mmA) mmPose(c.rig, { x: c.base.x, z: c.base.z, groundY: c.base.y, yawE: c.yaw || 0, speed: Math.max(0, c.spd || 0), future: mmFuture(c.base, c.route && c.route.length ? c.route : (c.spot ? [c.spot] : []), c.spd, c.yaw || 0, 1.3), goal: c.spot, next: c.route && c.route.length ? c.route[0] : c.spot, headYaw: yawOf(hq) }, dtC);
      else { if (c.rig.mm) mmStop(c.rig); poseRig(c.rig, hp, hq, pT, null, c.base.y, dtC, false, null, false); mmAfterClips(c.rig); if (c.st && c.rig) stairLegs(c.rig, c.st); }
      c.rig.posed = true; c.rigSkip = 0;
    } catch (e) { if (c.rig && (c.rig.mm || mmA)) { mmFail(c.rig, e, 'the assistant'); return; } disposeRig(c.rig); c.rig = null; c.rigOn = false; c.st = null; }
  }
  function claudeFadeTo(to, dt) {
    var c = claude; if (c.fade == null) c.fade = to;
    c.fade = to > c.fade ? Math.min(to, c.fade + dt / 1.4) : Math.max(to, c.fade - dt * 1.8);
    var f = Math.round(c.fade * 100) / 100;
    if (!c.rigOn && c.wasRigOn && c.fadeStore) c.fadeStore.fadeLast = null;   // (back to its own body: shown again)
    c.wasRigOn = !!c.rigOn;
    if (avatarM.root) { if (c.rigOn) avatarM.root.visible = false; else fadeGroup(avatarM.root, f, c.fadeStore || (c.fadeStore = {})); }
    if (c.rig) fadeGroup(c.rig.outer, f, c.rigFade || (c.rigFade = {}));
    if (!c.ringM) c.ringM = c.group.getObjectByName('claude-ring'); if (c.ringM) c.ringM.visible = !c.rigOn;   // (a human body (Ada, a speaker): no ring under it)
    c.group.visible = f > 0.01;
  }
  // ---- stairs on the real steps (a body with legs): the steps on its way found from the ground itself; one foot onto the
  // next step, the other staying where it stands while the body rises (or lowers) over the new one; then the other foot to the
  // step after: foot over foot, until the steps end, the last foot closing beside the first
  function stairPlan(from, to) {
    var dir = to.clone().sub(from).setY(0), len = dir.length(); if (len < 0.5) return null; dir.divideScalar(len);
    var pts = [], y = from.y;
    for (var s = 0; s <= Math.min(len + 0.4, 9); s += 0.03) { var g = rigGround(from.x + dir.x * s, from.z + dir.z * s, y + 0.5); if (g == null || Math.abs(g - y) > 0.4) break; pts.push([s, g]); y = g; }
    if (pts.length < 4) return null;
    var runs = [], cur = { a: pts[0][0], b: pts[0][0], h: pts[0][1] };
    for (var i = 1; i < pts.length; i++) { if (Math.abs(pts[i][1] - cur.h) < 0.025) cur.b = pts[i][0]; else { runs.push(cur); cur = { a: pts[i][0], b: pts[i][0], h: pts[i][1] }; } }
    runs.push(cur);
    runs = runs.filter(function (r, i) { return i === 0 || i === runs.length - 1 || r.b - r.a >= 0.1; });   // (not the slivers at a step's edge)
    if (runs.length < 3) return null;   // (one change of level is a kerb, not stairs)
    var P = function (m, h) { return new V3(from.x + dir.x * m, h, from.z + dir.z * m); };
    var tr = runs.slice(1, -1).map(function (r) { return { p: P((r.a + r.b) / 2, r.h), h: r.h }; });
    var last = runs[runs.length - 1]; tr.push({ p: P(Math.min(last.b, last.a + 0.28), last.h), h: last.h, floor: true });
    return { dir: dir, tr: tr, h0: runs[0].h, up: last.h > runs[0].h };
  }
  function stairStart(P) {
    var r = claude.rig, B = r.B; r.outer.updateMatrixWorld(true);
    var fl = new V3().setFromMatrixPosition(B.LeftFoot.matrixWorld), fr = new V3().setFromMatrixPosition(B.RightFoot.matrixWorld);
    var ah = Math.max(0.05, Math.min(0.16, Math.min(fl.y, fr.y) - P.h0));
    var feet = [fl.clone().setY(P.h0), fr.clone().setY(P.h0)];
    return { P: P, right: new V3(-P.dir.z, 0, P.dir.x), ah: ah, feet: feet, now: [feet[0].clone(), feet[1].clone()], j: 0, u: 0,
      swing: fl.dot(P.dir) < fr.dot(P.dir) ? 0 : 1, closing: false, fq: [B.LeftFoot.getWorldQuaternion(new Q4()), B.RightFoot.getWorldQuaternion(new Q4())] };
  }
  function stairStep(dt) {                       // (one frame of it: true while on the stairs)
    var c = claude, S = c.st, P = S.P, sm = function (x) { x = Math.max(0, Math.min(1, x)); return x * x * (3 - 2 * x); };
    if (S.u === 0) {
      var side = S.swing === 0 ? -0.1 : 0.1;
      if (S.closing) S.to = S.closeTo.clone(); else { var t = P.tr[S.j]; S.to = t.p.clone().addScaledVector(S.right, side); S.to.y = t.h; }
      S.from = S.feet[S.swing].clone(); S.bFrom = c.base.clone();
      var other = S.feet[1 - S.swing];
      S.bTo = S.closing ? S.to.clone().add(other).multiplyScalar(0.5) : S.to.clone().addScaledVector(S.right, -side).addScaledVector(P.dir, -0.06);
      S.bTo.y = S.to.y; S.T = P.up ? 0.75 : 0.65;
    }
    S.u = Math.min(1, S.u + dt / S.T);
    var u = S.u, f = S.from, to = S.to, sw = new V3();
    if (P.up) {   // (up: the foot lifts, then goes over the edge and down onto the step; the body rises once it is there)
      sw.x = f.x + (to.x - f.x) * sm((u - 0.12) / 0.7); sw.z = f.z + (to.z - f.z) * sm((u - 0.12) / 0.7);
      sw.y = f.y + (to.y - f.y) * sm(u / 0.5) + Math.sin(Math.PI * Math.min(1, u / 0.82)) * 0.07;
      var lin = function (x) { return Math.max(0, Math.min(1, x)); };   // (steady: no stop on every step)
      var by = S.bFrom.y + (S.bTo.y - S.bFrom.y) * lin((u - 0.22) / 0.78), bx = u;
    } else {      // (down: the foot goes out over the edge, then down onto the step; the body lowers with it)
      sw.x = f.x + (to.x - f.x) * sm(u / 0.6); sw.z = f.z + (to.z - f.z) * sm(u / 0.6);
      sw.y = f.y + (to.y - f.y) * sm((u - 0.25) / 0.6) + Math.sin(Math.PI * Math.min(1, u / 0.8)) * 0.05;
      var by = S.bFrom.y + (S.bTo.y - S.bFrom.y) * Math.max(0, Math.min(1, (u - 0.1) / 0.85)), bx = u;
    }
    S.now[S.swing] = sw; S.now[1 - S.swing] = S.feet[1 - S.swing].clone();
    c.base.set(S.bFrom.x + (S.bTo.x - S.bFrom.x) * bx, by, S.bFrom.z + (S.bTo.z - S.bFrom.z) * bx);
    if (S.u >= 1) {
      S.feet[S.swing] = to.clone(); S.u = 0; footAt(to, false);   // (the foot lands on its step: heard)
      if (S.closing) { c.st = null; if (c.rig) c.rig.procStairs = false; return false; }
      var tr = P.tr[S.j];
      if (tr.floor) { S.closing = true; var ns = 1 - S.swing; S.closeTo = tr.p.clone().addScaledVector(S.right, ns === 0 ? -0.1 : 0.1); S.closeTo.y = tr.h; S.swing = ns; }
      else { S.j++; S.swing = 1 - S.swing; }
    }
    return true;
  }
  function stairLegs(r, S) {                     // (the legs to where the feet are: each ankle at its foot's place, the knees forward)
    var B = r.B, cal = r.cal; r.outer.updateMatrixWorld(true);
    ['Left', 'Right'].forEach(function (side, k) {
      var up = B[side + 'UpLeg'], leg = B[side + 'Leg'], foot = B[side + 'Foot']; if (!up || !leg || !foot) return;
      var hipJ = new V3().setFromMatrixPosition(up.matrixWorld), target = S.now[k].clone(); target.y += S.ah;
      var pole = hipJ.clone().add(target).multiplyScalar(0.5).addScaledVector(S.P.dir, 0.6);
      var sol = ik2(hipJ, target, cal.thigh, cal.shin, pole);
      rigAim(up, leg, sol.joint); rigAim(leg, foot, sol.end); rigOrient(foot, S.fq[k], 1);
    });
    r.outer.updateMatrixWorld(true);
  }
  function updateClaude(dt) {
    var c = claude, d = c.def || {}, now = Date.now();
    var cu = claudeUser();
    if (c.swapOut && avatarM.pending && (c.fade == null || c.fade <= 0.02)) { var pd = avatarM.pending; avatarM.pending = null; c.swapOut = false; pd.fn(pd.gltf, true); }   // (the old body gone: the new one, to be put together)
    var showC = !(GUEST && !cu) && !hostStandby() && !(trip && trip.phase !== 'in') && !c.jumpOut && !c.swapOut && !c.bodySwap && !d.hidden;   // ("hidden": true (or a recital's "hide"): off, as when the host sits in a panel as one of the cast)   // (gone with the host, behind a trip, or jumping far)
    claudeFadeTo(showC ? 1 : 0, dt);
    if (GUEST && !cu) return;   // (a guest: the host's assistant, only where the host is)
    if (!cu) cu = { pos: headPose().pos.clone(), fwd: headPose().fwd.clone(), feet: rig.position.y };
    c.t += dt;
    // where to stand: follow you loosely, or stay where asked
    var want = c.wantT && now - c.wantT < 250 ? c.want : (c.want = claudeStandSpot(d), c.wantT = now, c.want);   // (a few times a second: it looks for ground)
    if (want.y === 0 && walkConf()) { var gy2 = claudeGround(want); want.y = gy2 !== null ? gy2 : cu.feet; }
    var followU = d.at == null || d.at === 'user' || d.at === 'me' || d.at === 'you', hu = cu.pos;
    var dU = c.spot ? Math.hypot(c.spot.x - hu.x, c.spot.z - hu.z) : 0;
    if (!c.spot || (followU ? (dU > 3.6 || dU < 1.1 || Math.abs(c.spot.y - cu.feet) > 1.2) : want.distanceTo(c.spot) > 0.05)) c.spot = want;   // (with you: it keeps its place until you are far off, or too close)
    if (GUEST) {   // (a guest: where the host's page has it, not a place worked out here: the same for everyone)
      var hA = null, hct = false, hBest = -1; Object.keys((room && room.peers) || {}).forEach(function (id) { var a = room.peers[id]; if (a.powner && (+a.hs || 0) > hBest) { hBest = +a.hs || 0; hA = a.as ? a.as.clone() : null; hct = !!a.ct; } });   // (two host pages: the newest one's assistant)
      if (claudeNeural()) c.talking = hct;   // (its mouth: while the host's page has it speaking)
      if (hA) { c.spot = hA; if (!c.syncd || c.base.distanceTo(hA) > 3) { c.base.copy(hA); c.syncd = true; c.placed = true; } }
    }
    if (!c.placed) { c.placed = true; c.base.copy(c.spot); }   // (the page just opened: it is simply there)
    // (walking: the way there by the routes, each place reached, the next; the host's page only, the guests follow it)
    var ck = c.spot.x.toFixed(2) + ',' + c.spot.y.toFixed(2) + ',' + c.spot.z.toFixed(2);
    if (!GUEST && (d.walk || c.walkHome)) { if (ck !== c.rKey) { c.rKey = ck; c.route = routeTo(c.base, c.spot); } while (c.route && c.route.length > 1 && Math.hypot(c.route[0].x - c.base.x, c.route[0].z - c.base.z) < 0.12) c.route.shift(); } else { c.route = null; c.rKey = null; }
    var wpt = c.route && c.route.length ? c.route[0] : c.spot;
    var to = wpt.clone().sub(c.base), dist = to.length(), step = Math.min(dist, Math.min(4, Math.max(1.4, dist * 1.2)) * dt);   // (keeps up with you: faster the further behind)
    if (c.walkHome || d.walk) {   // (at a walk, as people do: turning to the way, getting going, slowing down to arrive)
      var remC = c.spot ? Math.hypot(c.spot.x - c.base.x, c.spot.z - c.base.z) : dist, alC = 1;
      if (remC > 1.6 && dist > 0.6) { var wyC = Math.atan2(-to.x, -to.z), erC = Math.abs(Math.atan2(Math.sin(wyC - (c.yaw || 0)), Math.cos(wyC - (c.yaw || 0)))); alC = Math.max(0.12, Math.cos(Math.min(erC, 1.45))); }
      var vwC = Math.min(1.5 * alC, Math.sqrt(2 * 1.2 * Math.max(0, remC - 0.03)) + 0.08);
      c.spd = (c.spd || 0) + Math.max(-2.6 * dt, Math.min(1.5 * dt, vwC - (c.spd || 0))); if (dist < 1e-3) c.spd = 0;
      step = Math.min(dist, Math.max(0, c.spd) * dt); if (c.walkHome && dist < 1) c.walkHome = false;
    }   // ("walk": true: there at a walk, never in a jump)
    if (c.bodySwap || c.rigWaiting || c.swapOut || (!c.jumpOut && c.fade != null && c.fade > 0.02 && c.fade < 0.98)) { step = 0; dist = Math.min(dist, 25); }   // (changing body: where it is, until all of the new one is there)   // (changing body: where it is, then off)
    if (c.rig && c.rig.emote && !c.st) step = 0;   // (a wave or a clap: played to its end before it walks off)
    if (!c.walkHome && c.afterBody) { c.afterBody = false; ['avatar', 'voice', 'pitch', 'rate', 'logo', 'height', 'rig', 'dance'].forEach(function (k) { delete d[k]; }); claudeDefaults(d); checkClaudeAvatar(); }   // ("after_body": "default": back in its own body, beside you)
    if (dist > 25 && !c.walkHome && !d.walk) {                              // (far away, as after a portal: it comes apart here, and together there)
      if (!c.jumpOut && c.fade > 0.02) c.jumpOut = true;
      else if (c.fade <= 0.02) { c.base.copy(c.spot); dist = 0; c.jumpOut = false; }
    } else if (c.jumpOut && c.fade <= 0.02) c.jumpOut = false;   // (far away, as after a portal: it is just there)
    if (c.st && (!c.rig || c.bodySwap || c.rigWaiting)) { c.st = null; if (c.rig) c.rig.procStairs = false; }
    if (c.st) { stairStep(dt); step = 1e-3; dist = Math.max(0.61, c.spot.clone().sub(c.base).length()); }   // (on the stairs: a step at a time, on the steps themselves)
    else if (dist > 1e-3) {
      var gNow = walkConf() ? rigGround(c.base.x, c.base.z, c.base.y + 0.5) : null;
      if (gNow != null && Math.abs(gNow - c.base.y) < 0.6) {   // (on walkable ground: it walks level, its height following the ground under it gently: on stairs a smooth rise, its feet finding each step)
        var hz = to.clone().setY(0), hl = hz.length();
        var ahead = hl > 1e-3 ? rigGround(c.base.x + hz.x / hl * 0.5, c.base.z + hz.z / hl * 0.5, c.base.y + 0.5) : null;
        if (ahead != null && Math.abs(ahead - gNow) > 0.06) step *= 0.45;   // (slower on stairs: a step at a time)
        if (c.rig && c.rig.acts && step > 0 && ahead != null && Math.abs(ahead - gNow) > 0.08 && !c.stNo && !(MM.on && MM.db && c.rig.mmFit !== false && !c.rig.emote)) { var SP = stairPlan(c.base.clone().setY(gNow), c.spot); if (SP) { c.st = stairStart(SP); c.rig.procStairs = true; } else c.stNo = 0.5; }   // (stairs ahead: from here, step by step)
        if (c.stNo) c.stNo = Math.max(0, c.stNo - dt);
        var pT = performance.now(); if (pT - (c.ptT || 0) > 100) { c.ptT = pT; (c.ptrace = c.ptrace || []).push([+(pT / 1000).toFixed(2), +c.base.x.toFixed(2), +c.base.y.toFixed(3), +gNow.toFixed(3), ahead == null ? null : +ahead.toFixed(3), +(step / Math.max(dt, 1e-4)).toFixed(2)]); if (c.ptrace.length > 120) c.ptrace.shift(); }
        if (hl > 1e-3) c.base.addScaledVector(hz.divideScalar(hl), Math.min(step, hl));
        var gB = rigGround(c.base.x + hz.x * 0.2, c.base.z + hz.z * 0.2, c.base.y + 0.5), gH = rigGround(c.base.x, c.base.z, c.base.y + 0.5);   // (the ground a step ahead: the body rises with the stairs, not after them)
        if (gB == null || Math.abs(gB - c.base.y) > 0.6) gB = gH;
        c.base.y += ((gB != null && Math.abs(gB - c.base.y) < 0.6 && hl > 0.02 ? gB : c.spot.y) - c.base.y) * Math.min(1, dt * 7);
      } else c.base.addScaledVector(to.normalize(), step);
    }
    c.group.position.copy(c.base);
    c.body.position.y = avatarM.root ? 0 : 0.04 + Math.sin(c.t * 1.7) * 0.025;
    if (avatarM.mixer && d.animate !== false) avatarM.mixer.update(dt);   // (claude.json "animate": false: its own clip held still, a pose)
    // face what it looks at (you, by default)
    var lookAt = whereIs(d.look != null ? d.look : (d.gesture === 'point' || d.gesture === 'present') && d.target != null ? d.target : 'user') || cu.pos;
    c.partner = null;   // (someone standing with it on the stage: they talk to each other, face to face)
    if (!c.partner && c.ttsSrc && !c.point && d.gesture !== 'point' && c.base && zoneAt(c.base.x, c.base.z, 'speaker') && dist < 0.6) lookAt = claudeGaze(lookAt, dt); else if (c.gaze) c.gaze.p = null;   // (talking on a stage: looking at the people in the audience, one after another)
    var flat = lookAt.clone().sub(c.base).setY(0);
    if (dist > 0.6 && step > 1e-4) flat = c.spot.clone().sub(c.base).setY(0);   // (walking: it faces the way it goes, and turns to what it looks at once there)
    if (flat.lengthSq() > 1e-4) { var yaw = Math.atan2(-flat.x, -flat.z), dy = Math.atan2(Math.sin(yaw - c.yaw), Math.cos(yaw - c.yaw)); c.yawV = (c.yawV || 0) + (Math.sign(dy) * Math.min(1.7, Math.abs(dy) * 2.2) - (c.yawV || 0)) * Math.min(1, dt * 3); c.yaw += Math.abs(c.yawV * dt) > Math.abs(dy) ? dy : c.yawV * dt; }   // (eased, at most about 100 degrees a second)
    c.body.rotation.y = c.yaw;
    claudeRigFrame(d, lookAt, dt);                  // (a human body: moved by everyone's clips)
    // talking: the mouth opens and closes with the syllables, a little wider on each new word
    var talk = c.talking || (c.talkUntil || 0) > now;
    var mt = talk ? 0.3 + 0.7 * Math.abs(Math.sin(c.t * 10.7)) * (0.5 + 0.5 * Math.abs(Math.sin(c.t * 2.9 + 0.7))) : 0;
    if (c.bump) { if (talk) mt = Math.max(mt, c.bump); c.bump = Math.max(0, c.bump - dt * 7); }
    c.mouth = (c.mouth || 0) + (mt - (c.mouth || 0)) * Math.min(1, dt * 22);
    claudeFace(dt, talk);   // (a body with a face: its jaw, lids, eyes and smile)
    var J = avatarM.jaw;
    if (J) {
      var jbq = J.bone.quaternion;
      if (J.last && jbq.equals(J.last)) jbq.premultiply(J.lastD.clone().invert());   // (not set again by its animation: take last frame's opening off first)
      J.last = null;
      if (c.mouth > 0.003) {
        c.group.updateMatrixWorld(true);
        var sideW = J.eL.getWorldPosition(new V3()).sub(J.eR.getWorldPosition(new V3())).normalize();
        var jpq = J.bone.parent ? J.bone.parent.getWorldQuaternion(new Q4()).invert() : new Q4();
        var jd = new Q4().setFromAxisAngle(sideW.applyQuaternion(jpq).normalize(), -0.16 * c.mouth);
        jbq.premultiply(jd); J.last = jbq.clone(); J.lastD = jd;
        J.bone.updateMatrixWorld(true);
      }
    }
    if (avatarM.aims && avatarM.aims.length) {        // its eyes on you (or on what it looks at), the neck turning a little with them
      c.group.updateMatrixWorld(true);
      var bq = new Q4(), pq = new Q4(), bp = new V3(), rq = new Q4(), I4 = new Q4();
      avatarM.aims.forEach(function (A) {
        var b = A.bone; b.updateWorldMatrix(true, false); b.getWorldQuaternion(bq); b.getWorldPosition(bp);
        var cur = A.fwd.clone().applyQuaternion(bq), want = lookAt.clone().sub(bp); if (want.lengthSq() < 1e-6) return; want.normalize();
        rq.setFromUnitVectors(cur, want); var ang = 2 * Math.acos(Math.min(1, Math.abs(rq.w)));
        var k = ang > 1e-4 ? Math.min(A.w, A.max / ang) : 0; rq.copy(I4).slerp(new Q4().setFromUnitVectors(cur, want), k);
        if (b.parent) b.parent.getWorldQuaternion(pq); else pq.identity();
        b.quaternion.copy(pq.invert().multiply(rq).multiply(bq)); b.updateMatrixWorld(true);
      });
    }
    c.head.updateMatrixWorld();
    var hw = new V3(); c.head.getWorldPosition(hw);
    var ld = lookAt.clone().sub(hw), pitch = Math.atan2(ld.y, Math.hypot(ld.x, ld.z));
    c.head.rotation.set(Math.max(-0.6, Math.min(0.6, pitch)), 0, d.gesture === 'think' ? 0.18 : Math.sin(c.t * 0.9) * 0.04);
    // blink
    var blink = (c.t % 4.2) < 0.12 ? 0.15 : 1; c.eyes.forEach(function (e) { e.scale.y = 1.45 * blink * (d.gesture === 'think' ? 0.6 : 1); });
    // hands
    var bq = new Q4().setFromAxisAngle(UP, c.yaw), base = c.base.clone().add(new V3(0, c.body.position.y, 0));
    function local(x, y, z) { return base.clone().add(new V3(x, y, z).applyQuaternion(bq)); }
    var tgt = d.target != null ? whereIs(d.target) : null, g = d.gesture || 'idle', want2 = [null, null];
    [-1, 1].forEach(function (s, k) {
      var sh = local(0.2 * s, 1.18, 0), p;
      if (g === 'wave' && s > 0) p = local(0.34 + Math.sin(c.t * 9) * 0.07, 1.58, -0.04);
      else if (g === 'point' && s > 0 && tgt) p = sh.clone().addScaledVector(tgt.clone().sub(sh).normalize(), 0.5);
      else if (g === 'present' && tgt) p = sh.clone().addScaledVector(tgt.clone().sub(sh).setY(0).normalize(), 0.36).add(new V3(0, -0.12, 0)).add(new V3(0.14 * s, 0, 0).applyQuaternion(bq));
      else if (g === 'think' && s > 0) p = local(0.05, 1.3, -0.2);
      else if (g === 'build') { var a = c.t * 3 + k * Math.PI; p = local(Math.cos(a) * 0.16, 1.05 + Math.sin(a) * 0.1, -0.38); }
      else p = local(0.3 * s, 0.86 + Math.sin(c.t * 1.3 + k) * 0.02, -0.06);
      want2[k] = p;
    });
    c.hands.forEach(function (hg, k) { if (!c.handPos[k].lengthSq()) c.handPos[k].copy(want2[k]); c.handPos[k].lerp(want2[k], Math.min(1, dt * 7)); hg.position.copy(c.handPos[k]).sub(c.group.position); });   // (the group holds the hands: world → its own frame)
    // the speech bubble, above its head
    c.bubble.material.visible = false;   // (no captions over its head: what it says is heard)
    c.tag.position.y = c.rigOn ? 2.02 : avatarM.root ? 1.68 : 1.72;
    c.tag.visible = !zoneAt(c.base.x, c.base.z, 'speaker');   // (on the stage: no name tag)
    if (c.bubble.visible) {
      c.bubble.position.set(0, c.body.position.y + 2.0, 0);
      var left = c.sayUntil - now; c.bubble.material.opacity = Math.max(0, Math.min(1, left / 800));
      if (left <= 0) c.bubble.visible = false;
    }
  }

  // ---------------------------------------------------------------- physics
  var engine = null, bodyOf = [], handBodies = {}, bodyCount = 0, physicsPaused = false, readSerial = 0, overrideSerial = {};
  var handSample = C.sampleModel({ parts: [{ shape: 'sphere', radius: 0.05 }] }, 1, 0.1, { mass: 1 });
  function startPhysics() {
    var opts = { substeps: SUBSTEPS, cpuSubsteps: Math.min(SUBSTEPS, 6) };
    var cpu = function (why) { engine = new C.CpuEngine(opts); info.physics = 'processor' + (why ? ' (' + why + ')' : ''); structural(); };
    if (PHYS_MODE === 'off') { info.physics = 'off'; return; }
    if (PHYS_MODE === 'cpu') { cpu(); return; }
    C.GpuEngine.create(opts).then(function (e) {
      engine = e; info.physics = 'WebGPU';
      e.onLost = function (i) { note('WebGPU device lost (' + (i && i.message || '') + '): physics on the processor'); cpu('graphics card lost'); };
      structural();
    }, function (err) { note('WebGPU physics unavailable: ' + (err && err.message || err)); cpu('no WebGPU'); });
  }
  var rebuildQueued = false;
  function structural() { refreshPickables(); if (!rebuildQueued) { rebuildQueued = true; Promise.resolve().then(rebuild); } }
  function rebuild() {
    rebuildQueued = false; if (!engine) return;
    var list = [];
    bodyOf = [];
    objList.forEach(function (o) {
      var s = sampleFor(o.modelKey || o.assetId, o.def, o.scale);
      o.body = list.length; bodyOf.push(o); o.sampledScale = o.scale;
      o.root.updateMatrixWorld();
      list.push({ pos: o.root.position.toArray(), q: o.root.quaternion.toArray(), v: o.v || [0, 0, 0], w: o.w || [0, 0, 0], kinematic: !o.dynamic || o.held.length > 0, sample: s });
    });
    ['left', 'right'].forEach(function (k) { handBodies[k] = list.length; bodyOf.push(null); list.push({ pos: [0, -10 - list.length, 0], q: [0, 0, 0, 1], kinematic: true, sample: handSample }); });
    bodyCount = list.length;
    info.bodies = objList.length; info.particles = list.reduce(function (a, b) { return a + b.sample.count; }, 0);
    engine.load(list);
    overrideSerial = {};
  }
  function setKinematic(o, v, w) {
    if (!engine || o.body == null) return;
    engine.setBody(o.body, o.root.position.toArray(), o.root.quaternion.toArray(), v || [0, 0, 0], w || [0, 0, 0], true);
    overrideSerial[o.body] = engine.serial + 1;
  }
  function setDynamic(o, v, w) {
    if (!engine || o.body == null) return;
    engine.setBody(o.body, o.root.position.toArray(), o.root.quaternion.toArray(), v || [0, 0, 0], w || [0, 0, 0], !o.dynamic);
    overrideSerial[o.body] = engine.serial + 1;
  }
  function onPoses(B, serial) {
    readSerial = serial;
    for (var i = 0; i < bodyOf.length; i++) {
      var o = bodyOf[i]; if (!o || o.held.length || !o.dynamic) continue;
      if (overrideSerial[i] && serial < overrideSerial[i]) continue;
      var b = i * C.BODY_F;
      if (!isFinite(B[b]) || B[b + 1] < -60) { note(o.id + ' fell out of the world: put back'); var pl = entryPlacement(o.entry); placeObject(o, pl.base, pl.q, o.scale); setDynamic(o); continue; }
      o.root.position.set(B[b], B[b + 1], B[b + 2]); o.root.quaternion.set(B[b + 4], B[b + 5], B[b + 6], B[b + 7]);
      o.v = [B[b + 8], B[b + 9], B[b + 10]]; o.w = [B[b + 12], B[b + 13], B[b + 14]];
    }
  }

  // ---------------------------------------------------------------- grabbing and moving with your hands
  function handMatrix(h, useRay) { var g = useRay ? h.ctrl : h.grip; g.updateMatrixWorld(); return g.matrixWorld.clone(); }
  function handPos(h) { var p = new V3(); h.grip.getWorldPosition(p); return p; }
  function grabTarget(h) {                     // the object your hand touches, else the one the ray points at
    var hp = handPos(h), best = null, bestD = 0.06;
    objList.forEach(function (o) {
      var box = new THREE.Box3().setFromObject(o.inner); var d = box.distanceToPoint(hp);
      if (d < bestD) { bestD = d; best = o; }
    });
    var db = new THREE.Box3().setFromObject(director.prop.children[0]).distanceToPoint(hp);
    if (db < Math.min(bestD, 0.08)) return { kind: 'director', ray: false };
    if (best) return { kind: 'object', obj: best, ray: false };
    var hit = h.hit;
    if (hit && hit.obj) return { kind: 'object', obj: hit.obj, ray: true };
    if (hit && hit.director) return { kind: 'director', ray: true };
    return null;
  }
  function grab(h) {
    var t = grabTarget(h); if (!t) return;
    if (SHARE && !SHARE.perms.move) { shareNo('move'); return; }
    var hm = handMatrix(h, t.ray);
    if (t.kind === 'director') {
      director.prop.updateMatrixWorld();
      h.held = { kind: 'director', ray: t.ray, offset: hm.clone().invert().multiply(director.prop.matrixWorld) };
      director.held.push(h); director.mode = 'fixed'; note('Director camera in your hand'); return;
    }
    var o = t.obj; if (fixedPart(o)) { note(o.id + ' is part of the world: it stays put (Editor mode to move it)'); return; }
    buzz(h, 0.35, 25); o.root.updateMatrixWorld();
    h.held = { kind: 'object', obj: o, ray: t.ray, offset: hm.clone().invert().multiply(o.root.matrixWorld), hist: [] };
    o.held.push(h);
    if (o.held.length === 2) startTwoHands(o);
    setKinematic(o);
    sendEvent({ type: 'grab', id: o.id, hand: h.side, far: t.ray });
  }
  function buzz(h, strength, ms) { try { var a = h.src && h.src.gamepad && h.src.gamepad.hapticActuators && h.src.gamepad.hapticActuators[0]; if (a && a.pulse) a.pulse(strength, ms); } catch (e) { } }
  function startTwoHands(o) {
    var a = o.held[0], b = o.held[1];
    o.two = { p0: handPos(a), p1: handPos(b), m0: o.root.matrixWorld.clone(), s0: o.scale };
  }
  function releaseHand(h) {
    var held = h.held; h.held = null; if (!held) return;
    if (held.kind === 'director') { director.held.splice(director.held.indexOf(h), 1); markDirty(); saveSoon(); return; }
    var o = held.obj; o.held.splice(o.held.indexOf(h), 1);
    if (o.held.length === 1) {                 // the other hand keeps it
      var other = o.held[0]; o.root.updateMatrixWorld(); other.held.offset = handMatrix(other, other.held.ray).invert().multiply(o.root.matrixWorld); o.two = null; return;
    }
    o.two = null;
    var vel = velocityOf(held.hist);
    if (GUEST) { guestReleased(o, vel); o.netTarget = { p: o.root.position.clone(), q: o.root.quaternion.clone(), s: o.scale }; }
    if (Math.abs(o.scale - (o.sampledScale || 1)) > 1e-4) { o.v = o.dynamic ? vel.v : [0, 0, 0]; o.w = o.dynamic ? vel.w : [0, 0, 0]; structural(); }   // scaled with two hands: new collision particles
    else if (o.dynamic) setDynamic(o, vel.v, vel.w); else setKinematic(o);
    sendEvent({ type: 'release', id: o.id, hand: h.side, base: r3(baseOf(o).toArray()), yaw: Math.round(yawOf(o.root.quaternion) / C.DEG), scale: +o.scale.toFixed(3), thrown: o.dynamic ? r3(vel.v) : null });
    if (!o.local) markDirty();
    saveSoon();
  }
  function releaseObjectFromHands(o) { o.held.slice().forEach(function (h) { h.held = null; }); o.held = []; o.two = null; if (typeof centerHold !== 'undefined' && centerHold && centerHold.obj === o) centerHold = null; }
  function velocityOf(hist) {
    if (!hist || hist.length < 2) return { v: [0, 0, 0], w: [0, 0, 0] };
    var a = hist[0], b = hist[hist.length - 1], dt = Math.max(1e-3, (b.t - a.t) / 1000);
    var v = b.p.clone().sub(a.p).divideScalar(dt);
    var dq = b.q.clone().multiply(a.q.clone().invert()); if (dq.w < 0) { dq.x = -dq.x; dq.y = -dq.y; dq.z = -dq.z; dq.w = -dq.w; }
    var ang = 2 * Math.acos(Math.min(1, dq.w)), s = Math.sqrt(Math.max(1e-9, 1 - dq.w * dq.w));
    var w = ang > 1e-4 ? new V3(dq.x / s, dq.y / s, dq.z / s).multiplyScalar(ang / dt) : new V3();
    return { v: v.toArray(), w: w.toArray() };
  }
  function updateHeld(h, dt) {
    var held = h.held; if (!held) return;
    // far grab: the right stick pulls the object in or pushes it away along the ray
    if (held.ray && h.src && h.src.gamepad) {
      var ay = h.src.gamepad.axes[3] || 0;
      if (Math.abs(ay) > 0.2) { var t = new V3().setFromMatrixPosition(held.offset); var d = Math.max(0.2, t.length() * (1 + ay * dt * 1.5)); held.offset.setPosition(t.normalize().multiplyScalar(d)); }
    }
    var target = handMatrix(h, held.ray).multiply(held.offset);
    if (held.kind === 'director') { target.decompose(director.prop.position, director.prop.quaternion, new V3()); return; }
    var o = held.obj;
    if (o.held.length === 2) { if (o.held[0] !== h) return; target = twoHandMatrix(o); }
    var p = new V3(), q = new Q4(), s = new V3(); target.decompose(p, q, s);
    o.root.position.copy(p); o.root.quaternion.copy(q); o.root.scale.setScalar(s.x); o.scale = s.x;
    held.hist.push({ t: performance.now(), p: p.clone(), q: q.clone() }); if (held.hist.length > 6) held.hist.shift();
    var vel = velocityOf(held.hist);
    setKinematic(o, vel.v, vel.w);
  }
  function twoHandMatrix(o) {
    var a = handPos(o.held[0]), b = handPos(o.held[1]), T = o.two;
    var v0 = T.p1.clone().sub(T.p0), v1 = b.clone().sub(a), mid0 = T.p0.clone().add(T.p1).multiplyScalar(0.5), mid1 = a.clone().add(b).multiplyScalar(0.5);
    var k = Math.max(0.05, Math.min(40, v1.length() / Math.max(1e-3, v0.length())));
    if (P.two_hand_scale === false || P.two_hand_scale === 'false') k = 1;
    var q = new Q4().setFromUnitVectors(v0.clone().normalize(), v1.clone().normalize());
    var M = new M4().makeTranslation(mid1.x, mid1.y, mid1.z).multiply(new M4().makeRotationFromQuaternion(q)).multiply(new M4().makeScale(k, k, k)).multiply(new M4().makeTranslation(-mid0.x, -mid0.y, -mid0.z)).multiply(T.m0);
    return M;
  }
  // the world's own building: what you walk on ("walk": {"collide"}) or anything wider than a room. A stray button
  // must not pick it up or let it fall (a hall carried round by the camera, a cave falling away with you on it): it
  // moves only in Editor mode, or from its own menu (a right click on it)
  function fixedPart(o) {
    if (!o || editMode) return false;
    var c = walkConf(); if (c && Array.isArray(c.collide) && c.collide.indexOf(o.id) >= 0) return true;
    var sz = new THREE.Box3().setFromObject(o.root).getSize(new V3()); return Math.max(sz.x, sz.z) > 6;
  }
  function toggleDynamic(o) {
    if (!o) return;
    if (fixedPart(o)) { note(o.id + ' is part of the world: it stays put (Editor mode, G, to change it)'); return; }
    o.dynamic = !o.dynamic;
    if (!o.held.length) { if (o.dynamic) setDynamic(o, [0, 0, 0], [0, 0, 0]); else setKinematic(o); }
    note(o.id + (o.dynamic ? ' is physical' : ' is static')); sendEvent({ type: o.dynamic ? 'dynamic' : 'static', id: o.id }); if (!o.local) markDirty(); saveSoon();
  }
  var testCubeDef = { parts: [{ shape: 'box', size: [0.2, 0.2, 0.2], pos: [0, 0.1, 0], color: '#e0a030', roughness: 0.5 }], physics: { mass: 2 } };
  var testCount = 0;
  function spawnTestCube(at, q) {
    var id = 'test-' + (++testCount), asset = { id: 'local:testcube', name: 'test cube' };
    var o = makeObject(id, { id: id }, { def: testCubeDef, visual: buildVisual(testCubeDef) }, asset); o.local = true;
    placeObject(o, at.clone().add(new V3(0, -0.1, 0)), q || new Q4(), 1);
    structural(); note('Test cube ' + id); return o;
  }

  // ---------------------------------------------------------------- rays: what you point at and look at
  // Big meshes (the hall's walls, the gardens: hundreds of thousands of triangles) are tested in blocks of 128
  // triangles with a box around each block, so a ray checks a few thousand boxes and only the triangles in the boxes
  // it crosses (testing every triangle took 140 ms, four times a second, as soon as the view moved)
  var rayBoth = { on: false };                     // (walking: a surface counts from either side, whichever way its triangles were made)
  (function () {
    var MP = THREE.Mesh.prototype; if (MP.__holoRay) { MP.__holoBoth = rayBoth; return; }
    MP.__holoBoth = rayBoth;
    var orig = MP.raycast, inv = new THREE.Matrix4(), lray = new THREE.Ray(), va = new V3(), vb = new V3(), vc = new V3(), hitP = new V3(), wp = new V3(), bx = new THREE.Box3(), sp = new THREE.Sphere(), K = 128;
    function chunks(g) {
      var pos = g.attributes.position, idx = g.index, key = pos.version + ':' + (idx ? idx.version : -1) + ':' + pos.count;
      if (g.userData.__rc && g.userData.__rc.key === key) return g.userData.__rc;
      var n = idx ? idx.count / 3 | 0 : pos.count / 3 | 0, nb = Math.ceil(n / K), box = new Float32Array(nb * 6), p = pos.array, st = pos.itemSize || 3, ia = idx ? idx.array : null;
      if (pos.isInterleavedBufferAttribute) return null;
      for (var b = 0; b < nb; b++) {
        var x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity, e = Math.min(n, (b + 1) * K) * 3;
        for (var i = b * K * 3; i < e; i++) { var v = (ia ? ia[i] : i) * st, x = p[v], y = p[v + 1], z = p[v + 2]; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; if (z < z0) z0 = z; if (z > z1) z1 = z; }
        box[b * 6] = x0; box[b * 6 + 1] = y0; box[b * 6 + 2] = z0; box[b * 6 + 3] = x1; box[b * 6 + 4] = y1; box[b * 6 + 5] = z1;
      }
      return (g.userData.__rc = { key: key, n: n, nb: nb, box: box });
    }
    MP.raycast = function (rc, out) {
      var g = this.geometry, m = this.material;
      if (this.isInstancedMesh || this.isSkinnedMesh || !g || !g.attributes || !g.attributes.position || g.morphAttributes.position || g.drawRange.count !== Infinity || g.drawRange.start) return orig.call(this, rc, out);
      var n = g.index ? g.index.count / 3 : g.attributes.position.count / 3;
      if (n < 2000 || m === undefined) return orig.call(this, rc, out);
      if (!g.boundingSphere) g.computeBoundingSphere();
      sp.copy(g.boundingSphere).applyMatrix4(this.matrixWorld); if (!rc.ray.intersectsSphere(sp)) return;
      var C = chunks(g); if (!C) return orig.call(this, rc, out);
      inv.copy(this.matrixWorld).invert(); lray.copy(rc.ray).applyMatrix4(inv);
      var cull = !rayBoth.on && !Array.isArray(m) && m.side === THREE.FrontSide, back = !rayBoth.on && !Array.isArray(m) && m.side === THREE.BackSide;
      var pos = g.attributes.position, ia = g.index ? g.index.array : null, best = null;
      for (var b = 0; b < C.nb; b++) {
        var o = b * 6; bx.min.set(C.box[o], C.box[o + 1], C.box[o + 2]); bx.max.set(C.box[o + 3], C.box[o + 4], C.box[o + 5]);
        if (!lray.intersectsBox(bx)) continue;
        var e = Math.min(C.n, (b + 1) * K);
        for (var t = b * K; t < e; t++) {
          var a = ia ? ia[t * 3] : t * 3, bb = ia ? ia[t * 3 + 1] : t * 3 + 1, c = ia ? ia[t * 3 + 2] : t * 3 + 2;
          va.fromBufferAttribute(pos, a); vb.fromBufferAttribute(pos, bb); vc.fromBufferAttribute(pos, c);
          var r = back ? lray.intersectTriangle(vc, vb, va, true, hitP) : lray.intersectTriangle(va, vb, vc, cull, hitP);
          if (!r) continue;
          wp.copy(hitP).applyMatrix4(this.matrixWorld); var d = rc.ray.origin.distanceTo(wp);
          if (d < rc.near || d > rc.far) continue;
          if (!best || d < best.distance) {
            var nrm = new V3(); THREE.Triangle.getNormal(va, vb, vc, nrm);
            best = { distance: d, point: wp.clone(), object: this, face: { a: a, b: bb, c: c, normal: nrm, materialIndex: 0 }, faceIndex: t };
          }
        }
      }
      if (best) out.push(best);
    };
    MP.__holoRay = orig;
    cleanups.push(function () { MP.raycast = orig; delete MP.__holoRay; });
  })();
  var raycaster = new THREE.Raycaster(); raycaster.layers.enable(PROP_LAYER); raycaster.far = 60;
  function castRay(origin, dir) {
    raycaster.set(origin, dir);
    var hits = raycaster.intersectObjects(pickables, false);
    for (var i = 0; i < hits.length; i++) {
      var x = hits[i], o = x.object;
      if (!shown(o)) continue;
      var n = x.face ? x.face.normal.clone().transformDirection(o.matrixWorld) : new V3(0, 1, 0);
      if (o.userData.ui) return { ui: o.userData.ui, uv: x.uv, point: x.point, normal: n, dist: x.distance };
      if (o.userData.marker) return { marker: o.userData.marker, point: x.point, normal: n, dist: x.distance };
      if (o.userData.obj) return { obj: o.userData.obj, point: x.point, normal: n, dist: x.distance };
      if (o.userData.director) return { director: true, point: x.point, normal: n, dist: x.distance };
      if (o.userData.claude) return { claude: true, point: x.point, normal: n, dist: x.distance };
      if (o.userData.floor) return { floor: true, point: x.point, normal: new V3(0, 1, 0), dist: x.distance };
    }
    return null;
  }
  function shown(o) { for (var x = o; x; x = x.parent) if (!x.visible) return false; return true; }
  function describeHit(h) {
    if (!h) return null;
    if (h.ui) return { ui: h.ui === 'menu' ? 'the menu' : 'the wrist panel', dist: +h.dist.toFixed(2) };
    var d = { point: r3(h.point.toArray()), dist: +h.dist.toFixed(2) };
    if (h.obj) d.object = h.obj.id; if (h.marker) d.pin = h.marker.label; if (h.director) d.object = 'director-camera'; if (h.claude) d.object = 'claude'; if (h.floor) d.floor = true;
    return d;
  }

  // ---------------------------------------------------------------- controller input, every frame
  function pressed(h, idx) { var gp = h.src && h.src.gamepad, b = gp && gp.buttons[idx]; return !!(b && (b.pressed || b.value > 0.75)); }
  function value(h, idx) { var gp = h.src && h.src.gamepad, b = gp && gp.buttons[idx]; return b ? b.value || (b.pressed ? 1 : 0) : 0; }
  function edge(h, key, now) { var was = h.prev[key]; h.prev[key] = now; return now && !was; }
  function fall(h, key, now) { var was = h.prev[key]; h.prev[key] = now; return !now && was; }
  var snapArmed = true;
  function updateHands(dt) {
    ['left', 'right'].forEach(function (side) {
      var h = hands[side]; if (!h || !h.connected) return;
      var src = h.src, gp = src.gamepad;
      // the ray and what it hits
      h.ctrl.updateMatrixWorld();
      var o = new V3().setFromMatrixPosition(h.ctrl.matrixWorld), d = new V3(0, 0, -1).transformDirection(h.ctrl.matrixWorld);
      h.hit = h.held && h.held.ray ? null : castRay(o, d);
      h.ray.scale.z = h.hit ? h.hit.dist : 4;
      h.ray.material.opacity = h.held && h.held.ray ? 0.9 : (value(h, 0) > 0.05 ? 0.85 : 0.35);
      if (h.hit) { h.reticle.visible = true; h.reticle.position.copy(h.hit.point).addScaledVector(h.hit.normal, 0.004); h.reticle.lookAt(h.hit.point.clone().add(h.hit.normal)); }
      else h.reticle.visible = false;
      // tracked hands: a pinch is a grip
      var grip = value(h, 1), trig = value(h, 0), pinch = false;
      if (src.hand && h.xhand && h.xhand.joints) {
        var tip = h.xhand.joints['index-finger-tip'], th = h.xhand.joints['thumb-tip'];
        if (tip && th) { pinch = tip.position.distanceTo(th.position) < 0.025; grip = pinch ? 1 : 0; }
        drawJoints(h);
      }
      if (h.model) {
        h.model.group.visible = !src.hand;
        var touched = gp && gp.buttons.slice(3, 6).some(function (b) { return b && b.touched; });
        poseHand(h.model, grip, trig, touched, gp && gp.buttons[0] && !gp.buttons[0].touched);
        h.model.meshes.forEach(function (m) { m.material = h.held ? SKIN_HELD : SKIN; });
      }
      var gripOn = grip > 0.6, trigOn = trig > 0.75;
      if (edge(h, 'grip', gripOn)) grab(h);
      if (fall(h, 'gripR', gripOn)) releaseHand(h);
      h.prev.gripR = gripOn;
      if (h.hit && h.hit.ui === 'menu') menuHover(h.hit);
      if (edge(h, 'trig', trigOn) && !h.held) {
        if (h.hit && h.hit.ui) { if (!(h.uiPress && performance.now() - h.uiPress < 400)) uiClick(h.hit); }   // (if the event did not already)
        else if (!world) { }
      }
      if (edge(h, 'a', pressed(h, 4))) toggleDynamic(h.held && h.held.obj ? h.held.obj : h.hit && h.hit.obj);
      if (edge(h, 'b', pressed(h, 5))) ping(h);
      if (edge(h, 'stick', pressed(h, 3))) {
        if (side === 'left') { wrist.visible = !wrist.visible; lastStat = ''; note(wrist.visible ? 'Wrist monitor on' : 'Wrist monitor off'); }
        else { var c = spawnTestCube(handPos(h).add(new V3(0, 0, 0)), null); }
      }
      if (gp && gp.axes.length >= 4) {
        var ax = gp.axes[2] || 0, ay = gp.axes[3] || 0;
        if (side === 'left') {
          if (Math.abs(ax) > 0.15 || Math.abs(ay) > 0.15) {
            var hp = headPose(), f = hp.fwd.clone().setY(0).normalize(), r = new V3(-f.z, 0, f.x);
            rig.position.addScaledVector(f, -ay * MOVE_SPEED * dt).addScaledVector(r, ax * MOVE_SPEED * dt);
          }
        } else if (!(h.held && h.held.ray)) {
          if (snapArmed && Math.abs(ax) > 0.7) { snapTurn(ax > 0 ? -SNAP : SNAP); snapArmed = false; }
          if (Math.abs(ax) < 0.3) snapArmed = true;
        }
      }
      updateHeld(h, dt);
      // the hand's own body: it pushes things
      if (engine && handBodies[side] != null) {
        var hpw = handPos(h), last = h.lastPos || hpw, v = hpw.clone().sub(last).divideScalar(Math.max(dt, 1e-3)); h.lastPos = hpw;
        engine.setBody(handBodies[side], h.held ? [0, -20 - handBodies[side], 0] : hpw.toArray(), [0, 0, 0, 1], h.held ? [0, 0, 0] : v.toArray(), [0, 0, 0], true);
      }
    });
  }
  var jointMat = new THREE.MeshStandardMaterial({ color: 0xd9a98c, roughness: 0.6 });
  function drawJoints(h) {
    if (!h.joints) { h.joints = {}; }
    Object.keys(h.xhand.joints).forEach(function (k) {
      var j = h.xhand.joints[k];
      if (!h.joints[k]) { var m = new THREE.Mesh(new THREE.SphereGeometry(k.indexOf('tip') >= 0 ? 0.008 : 0.01, 10, 8), jointMat); m.castShadow = true; j.add(m); h.joints[k] = m; }
    });
  }
  function snapTurn(a) {
    var hp = headPose();
    rig.position.sub(hp.pos).applyAxisAngle(UP, a).add(hp.pos); rig.rotation.y += a;
    saveSoon();
  }
  function ping(h) {
    var hp = headPose(), what = h ? describeHit(h.hit) : describeHit(mouseHit);
    sendEvent({ type: 'ping', hand: h ? h.side : 'mouse', pointing: what, head: r3(hp.pos.toArray()), looking: describeHit(castRay(hp.pos, hp.fwd)) });
    note('Sent to ' + presenterName() + ': ' + (what ? (what.object || what.pin || (what.floor ? 'the floor at ' + what.point.join(', ') : '')) : 'where you are'));
  }

  // ---------------------------------------------------------------- mouse and keys (no headset)
  var keys = {}, mouse = { x: 0, y: 0, down: false, moved: false, btn: 0 }, mouseHit = null, drag = null;
  var cv = renderer.domElement;
  function mouseRay(e) {
    var r = cv.getBoundingClientRect(), nd = new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    var rc = new THREE.Raycaster(); rc.setFromCamera(nd, viewCam()); return rc.ray;
  }
  // the right-click menu: drop a pin where you clicked, remove the pin you clicked, or remove them all
  var ctxMenu = document.createElement('div');
  ctxMenu.style.cssText = 'position:absolute;display:none;z-index:8;min-width:170px;padding:5px;border-radius:10px;background:rgba(18,21,30,.96);border:1px solid #333a4d;box-shadow:0 8px 24px rgba(0,0,0,.5);font:13px system-ui,sans-serif;color:#e8ebf2';
  canvasWrap.appendChild(ctxMenu);
  function hideCtxMenu() { ctxMenu.style.display = 'none'; ctxMenu.innerHTML = ''; }
  function ctxItem(text, fn) {
    var b = document.createElement('div'); b.textContent = text;
    b.style.cssText = 'padding:7px 10px;border-radius:6px;cursor:pointer;white-space:nowrap';
    b.onmouseenter = function () { b.style.background = '#2f4ae0'; }; b.onmouseleave = function () { b.style.background = 'none'; };
    b.onpointerdown = function (ev) { ev.stopPropagation(); }; b.onclick = function (ev) { ev.stopPropagation(); hideCtxMenu(); fn(); };
    ctxMenu.appendChild(b);
  }
  // ---- the host's material panel (the right-click menu: Materials…): the meshes under the mouse, nearest first (the
  // world script's own too, which clicks otherwise pass through), and their materials' settings as sliders, live, for
  // this page only; "Send to AI Assistant" writes what was changed to holodeck/materials.json, to be made permanent
  var matP = { el: null, hits: [], sel: 0, orig: new Map(), changed: {} };
  function matKey(o, m) { return (o.name || o.parent && o.parent.name || o.type) + ' / ' + (m.name || m.type); }
  function matPick(cx, cy) {
    var r = cv.getBoundingClientRect(), rc = new THREE.Raycaster(), hits = [], seen = new Set();
    rc.setFromCamera(new THREE.Vector2(((cx - r.left) / r.width) * 2 - 1, -((cy - r.top) / r.height) * 2 + 1), viewCam());
    scene.traverseVisible(function (o) {
      if (!o.isMesh || !o.material || o === matP.el) return;
      try { if (o.isInstancedMesh) o.raycast(rc, hits); else THREE.Mesh.prototype.raycast.call(o, rc, hits); } catch (e) { }
    });
    hits.sort(function (a, b) { return a.distance - b.distance; });
    return hits.filter(function (h) { if (seen.has(h.object)) return false; seen.add(h.object); return true; }).slice(0, 8);
  }
  function matOpen(cx, cy) {
    matP.hits = matPick(cx, cy); matP.sel = 0;
    if (!matP.hits.length) { note('Nothing under the mouse to show the materials of'); return; }
    if (!matP.el) {
      var p = matP.el = document.createElement('div');
      p.style.cssText = 'position:absolute;right:12px;top:60px;bottom:70px;width:310px;z-index:9;overflow:auto;padding:10px 12px;border-radius:12px;background:rgba(18,21,30,.95);border:1px solid #333a4d;box-shadow:0 10px 30px rgba(0,0,0,.5);font:12px system-ui,sans-serif;color:#e8ebf2';
      ownClicks(p); ['keydown', 'keyup'].forEach(function (t) { p.addEventListener(t, function (ev) { ev.stopPropagation(); }); });
      canvasWrap.appendChild(p);
    }
    matP.el.style.display = 'block'; matDraw();
  }
  var MAT_HELP = {   /* (what each setting does, shown when the mouse rests on it) */
    color: 'The base colour of the surface, as lit by the lights (multiplied with the colour map, if there is one).',
    emissive: 'Light the surface gives off by itself, whatever the lighting: neon, screens, glowing edges. Black: none.',
    emissiveIntensity: 'How bright the emissive colour is. Above about 1 it starts to bloom (glow around it).',
    roughness: 'How rough the surface is: 0 a perfect mirror-like gloss, 1 fully matt (reflections spread out and disappear).',
    metalness: '0: a non-metal (plastic, paint, cloth): white highlights. 1: a metal: its reflections take its colour, no diffuse colour.',
    envMapIntensity: 'How strongly it reflects the surroundings (the environment picture), on top of the lights.',
    clearcoat: 'A thin clear varnish layer on top (car paint, lacquer): a second, sharp reflection. 0: none.',
    clearcoatRoughness: 'How rough the varnish layer is: 0 sharp reflections, 1 blurred.',
    sheen: 'A soft velvet-like shine at grazing angles, as on cloth and carpets.',
    sheenColor: 'The colour of the velvet shine.',
    shininess: 'The size of the highlight (older Phong materials): higher, smaller and sharper.',
    specular: 'The colour of the highlights (older Phong materials).',
    opacity: 'How opaque it is: 1 solid, 0 invisible.',
    normalScale: 'How strongly the normal map bumps the surface (its fine relief in the light). 0: flat.',
    bumpScale: 'How strongly the bump map raises the surface.',
    aoMapIntensity: 'How dark the occlusion map makes the creases and corners.',
    'u.uK': 'The carpet: overall strength of its reflection (everything it mirrors).',
    'u.uBlur': 'The carpet: how blurred the reflection is (a level of the mirror picture: higher, softer and dimmer).',
    'u.uStrength': 'Set by the floor mirror each frame (0 when this view has no mirror picture): changing it has no lasting effect.',
    'u.zLo': 'The carpet: reflection strength in the matt patches.',
    'u.zHi': 'The carpet: reflection strength in the glossy patches.',
    'u.zBig': 'The carpet: how many large glossy/matt patches per metre (smaller: bigger patches).',
    'u.zSmall': 'The carpet: how many small smudges per metre (smaller: bigger smudges).',
    'u.zScuff': 'The carpet: how strong the scuff marks along the walking direction are.',
    'u.zLane': 'The carpet: how much duller the worn lane along the red carpet is.',
    'u.zLaneW': 'The carpet: how far either side of the red carpet the worn lane reaches (m).',
    'u.zRough': 'The carpet: how much more blurred the reflection is in the matt patches.',
    'u.zBase': 'The carpet: the faint grey of the matt patches, lit by the room (0: pure black there).',
    'u.zFibre': 'The carpet: how strong the fine grain of the matt patches is.',
    'u.zRad': 'The carpet: the size of the soft blur over the mirror picture (larger: softer, steadier reflections).',
    'u.zLod': 'The carpet: how much sharper a level of the mirror picture the soft blur starts from (higher: sharper, more flicker).',
    'tex.repeat': 'How many times the picture repeats across the surface (higher: smaller pattern). Shared by every material using this picture.',
    'tex.rotation': 'Turns the picture on the surface (radians).',
    'tex.offset': 'Slides the picture across the surface.',
    map: 'The colour picture (texture) of the surface.', emissiveMap: 'Where it glows, and in what colour.', roughnessMap: 'Where it is rough or glossy (green channel).',
    metalnessMap: 'Where it is metal (blue channel).', normalMap: 'The fine relief of the surface, as it catches the light.', bumpMap: 'A height picture: raises the surface where it is lighter.',
    aoMap: 'Ambient occlusion: darkens creases and corners.', alphaMap: 'Where it is see-through (dark: transparent).', lightMap: 'Light baked into a picture.',
    sheenColorMap: 'Where the velvet shine is, and its colour.', clearcoatNormalMap: 'The relief of the varnish layer.'
  };
  function matHelp(k, m) { var own = m && m.userData && m.userData.help, kk = String(k).replace(/^u\./, ''); if (own && own[kk]) return own[kk]; return MAT_HELP[k] || (String(k).indexOf('u.') === 0 ? 'A number of this shader (' + String(k).slice(2) + ').' : ''); }
  function matNum(v) { return Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(3); }
  function matDraw() {
    var p = matP.el; p.innerHTML = '';
    var head = document.createElement('div'); head.style.cssText = 'display:flex;align-items:center;gap:6px;margin-bottom:8px';
    var t = document.createElement('b'); t.textContent = 'Materials'; t.style.cssText = 'flex:1;font-size:14px';
    var send = document.createElement('button'); send.textContent = 'Send to AI Assistant'; send.title = 'Write what you changed to holodeck/materials.json';
    var x = document.createElement('button'); x.textContent = '\u2715'; x.title = 'Close (the changes stay until the page reloads)';
    [send, x].forEach(function (b) { b.style.cssText = 'padding:4px 8px;border-radius:7px;border:1px solid #3a4260;background:#232a3d;color:#e8ebf2;cursor:pointer;font:12px system-ui'; });
    send.onclick = function () {
      var n = Object.keys(matP.changed).length; if (!n) { note('No material changed yet'); return; }
      ctx.assets.put('holodeck/materials.json', JSON.stringify({ t: new Date().toISOString(), world: world ? world.slug : null, changes: matP.changed }, null, 1)).then(function () { note('Sent ' + n + ' changed material' + (n > 1 ? 's' : '') + ' to the AI Assistant'); }, function (e) { note('Could not save: ' + (e && e.message || e)); });
    };
    x.onclick = function () { p.style.display = 'none'; };
    head.appendChild(t); head.appendChild(send); head.appendChild(x); p.appendChild(head);
    var list = document.createElement('div'); list.style.cssText = 'display:flex;flex-wrap:wrap;gap:4px;margin-bottom:8px';
    matP.hits.forEach(function (h, i) {
      var b = document.createElement('button'); b.textContent = (h.object.name || h.object.parent && h.object.parent.name || h.object.type).slice(0, 34);
      b.title = 'At ' + h.distance.toFixed(1) + ' m';
      b.style.cssText = 'padding:3px 7px;border-radius:6px;border:1px solid ' + (i === matP.sel ? '#5b7cff' : '#333a4d') + ';background:' + (i === matP.sel ? '#2f4ae0' : '#1b2030') + ';color:#e8ebf2;cursor:pointer;font:11px system-ui';
      b.onclick = function () { matP.sel = i; matDraw(); };
      list.appendChild(b);
    });
    p.appendChild(list);
    var o = matP.hits[matP.sel].object, mats = Array.isArray(o.material) ? o.material : [o.material];
    mats.forEach(function (m) { matSection(p, o, m); });
  }
  function matSection(p, o, m) {
    var key = matKey(o, m), box = document.createElement('div');
    box.style.cssText = 'border-top:1px solid #2a3046;padding-top:7px;margin-top:6px';
    var tt = document.createElement('div'); tt.textContent = key + '  (' + m.type + ')'; tt.style.cssText = 'color:#9aa3b8;margin-bottom:6px;word-break:break-all';
    box.appendChild(tt);
    if (!matP.orig.has(m)) matP.orig.set(m, {});
    var orig = matP.orig.get(m);
    var mark = function (k, v) { if (!(k in orig)) orig[k] = null; var ch = (matP.changed[key] = matP.changed[key] || { type: m.type }); if (v === undefined) delete ch[k]; else ch[k] = v; };
    var row = function (label, input, out, k) { var r = document.createElement('div'); r.style.cssText = 'display:flex;align-items:center;gap:6px;margin:4px 0'; var l = document.createElement('span'); l.textContent = label; l.style.cssText = 'width:96px;flex:none;color:#c9cfdc;cursor:help'; var hp = matHelp(k, m); if (hp) { r.title = hp; l.textContent = label + ' \u24d8'; } r.appendChild(l); r.appendChild(input); if (out) r.appendChild(out); box.appendChild(r); return r; };
    var slider = function (label, get, set, lo, hi, k) {
      var v0 = get(); if (typeof v0 !== 'number' || !isFinite(v0)) return;
      if (!(k in orig)) orig[k] = v0;
      var s = document.createElement('input'); s.type = 'range'; s.min = lo; s.max = Math.max(hi, v0); s.step = (Math.max(hi, v0) - lo) / 400; s.value = v0; s.style.cssText = 'flex:1;min-width:0';
      var out = document.createElement('input'); out.type = 'number'; out.value = matNum(v0); out.step = 'any'; out.style.cssText = 'width:58px;background:#11151f;color:#e8ebf2;border:1px solid #333a4d;border-radius:5px;font:11px system-ui;padding:2px 3px';
      s.oninput = function () { var v = +s.value; set(v); out.value = matNum(v); mark(k, +v.toFixed(4)); };
      out.onchange = function () { var v = +out.value; if (!isFinite(v)) return; if (v > +s.max) s.max = v; s.value = v; set(v); mark(k, v); };
      row(label, s, out, k);
    };
    var color = function (label, c, k) {
      if (!c || !c.isColor) return; if (!(k in orig)) orig[k] = '#' + c.getHexString();
      var i = document.createElement('input'); i.type = 'color'; i.value = '#' + c.getHexString(); i.style.cssText = 'width:46px;height:22px;border:none;background:none;padding:0';
      var hx = document.createElement('span'); hx.textContent = i.value; hx.style.color = '#9aa3b8';
      i.oninput = function () { c.set(i.value); hx.textContent = i.value; mark(k, i.value); };
      row(label, i, hx, k);
    };
    var prop = function (label, k, lo, hi) { slider(label, function () { return m[k]; }, function (v) { m[k] = v; if (k === 'opacity') { m.transparent = v < 1 || m.transparent; m.needsUpdate = true; } }, lo, hi, k); };
    color('Colour', m.color, 'color'); color('Emissive', m.emissive, 'emissive');
    prop('Emissive power', 'emissiveIntensity', 0, 10);
    prop('Roughness', 'roughness', 0, 1); prop('Metalness', 'metalness', 0, 1);
    prop('Reflections', 'envMapIntensity', 0, 5); prop('Clearcoat', 'clearcoat', 0, 1); prop('Clearcoat rough', 'clearcoatRoughness', 0, 1);
    prop('Sheen', 'sheen', 0, 1); prop('Shininess', 'shininess', 0, 200); prop('Opacity', 'opacity', 0, 1);
    color('Sheen colour', m.sheenColor, 'sheenColor'); color('Specular colour', m.specular, 'specular');
    if (m.normalScale && m.normalScale.isVector2) slider('Normal strength', function () { return m.normalScale.x; }, function (v) { m.normalScale.set(v, v * Math.sign(m.normalScale.y || 1)); }, 0, 3, 'normalScale');
    prop('Bump strength', 'bumpScale', 0, 5); prop('Occlusion', 'aoMapIntensity', 0, 2);
    /* (its pictures: each slot, the picture in it (or none, or one of the project's pictures), and how it lies on the surface) */
    var SLOTS = [['map', 'Colour map', true], ['emissiveMap', 'Emissive map', true], ['roughnessMap', 'Roughness map'], ['metalnessMap', 'Metalness map'], ['normalMap', 'Normal map'], ['bumpMap', 'Bump map'], ['aoMap', 'Occlusion map'], ['alphaMap', 'Opacity map'], ['lightMap', 'Light map'], ['sheenColorMap', 'Sheen map', true], ['clearcoatNormalMap', 'Clearcoat normals']];
    var pics = null, picList = function () { return pics || (pics = ctx.assets.list().filter(function (a) { return /\.(png|jpe?g|webp)$/i.test(a.name) && !/^(holodeck|photos?)\//i.test(a.name); }).map(function (a) { return a.name; }).sort()); };
    var texH = document.createElement('div'); texH.textContent = 'Textures'; texH.style.cssText = 'margin:8px 0 2px;color:#9aa3b8;font-weight:600';
    var anyTex = false;
    SLOTS.forEach(function (S) {
      if (!(S[0] in m)) return; anyTex = true;
      if (!(('tex.' + S[0]) in orig)) orig['tex.' + S[0]] = { t: m[S[0]] || null };
      var cur = m[S[0]], sel = document.createElement('select'); sel.style.cssText = 'flex:1;min-width:0;background:#11151f;color:#e8ebf2;border:1px solid #333a4d;border-radius:5px;font:11px system-ui';
      var opt = function (v, t) { var o2 = document.createElement('option'); o2.value = v; o2.textContent = t; sel.appendChild(o2); return o2; };
      opt('', '(none)');
      var curPath = cur && cur.userData && cur.userData.matPath;
      if (cur && !curPath) opt('#keep', '(its own: ' + (cur.name || (cur.image && cur.image.width ? cur.image.width + '\u00d7' + cur.image.height : 'picture')) + ')').selected = true;
      picList().forEach(function (n) { var o2 = opt(n, n); if (n === curPath) o2.selected = true; });
      var th = document.createElement('canvas'); th.width = th.height = 22; th.style.cssText = 'width:22px;height:22px;border-radius:4px;background:#000;flex:none';
      try { var im = cur && cur.image; if (im && (im.width || im.videoWidth)) th.getContext('2d').drawImage(im, 0, 0, 22, 22); } catch (e) { }
      sel.onchange = function () {
        var v = sel.value; if (v === '#keep') { m[S[0]] = orig['tex.' + S[0]].t; }
        else if (!v) m[S[0]] = null;
        else { var t2 = imageMap(v, !!S[2]); t2.userData.matPath = v; m[S[0]] = t2; }
        m.needsUpdate = true; mark('tex.' + S[0], v === '#keep' ? undefined : (v || null)); setTimeout(matDraw, 300);
      };
      if (!texH.parentNode) box.appendChild(texH);
      row(S[1], sel, th, S[0]);
      var tx = m[S[0]]; if (!tx || !tx.isTexture) return;
      if (!(('tex.' + S[0] + '.place') in orig)) orig['tex.' + S[0] + '.place'] = { r: [tx.repeat.x, tx.repeat.y], o: [tx.offset.x, tx.offset.y], a: tx.rotation };
      var upd = function () { tx.wrapS = tx.wrapT = THREE.RepeatWrapping; tx.needsUpdate = true; mark('tex.' + S[0] + '.place', { repeat: [+tx.repeat.x.toFixed(3), +tx.repeat.y.toFixed(3)], offset: [+tx.offset.x.toFixed(3), +tx.offset.y.toFixed(3)], rotation: +tx.rotation.toFixed(3) }); };
      slider('\u2003repeat \u2194', function () { return tx.repeat.x; }, function (v) { tx.repeat.x = v; upd(); }, 0, Math.max(10, tx.repeat.x * 3), 'tex.repeat');
      slider('\u2003repeat \u2195', function () { return tx.repeat.y; }, function (v) { tx.repeat.y = v; upd(); }, 0, Math.max(10, tx.repeat.y * 3), 'tex.repeat');
      slider('\u2003offset \u2194', function () { return tx.offset.x; }, function (v) { tx.offset.x = v; upd(); }, -1, 1, 'tex.offset');
      slider('\u2003offset \u2195', function () { return tx.offset.y; }, function (v) { tx.offset.y = v; upd(); }, -1, 1, 'tex.offset');
      slider('\u2003rotation', function () { return tx.rotation; }, function (v) { tx.rotation = v; upd(); }, -3.1416, 3.1416, 'tex.rotation');
    });
    if (m.uniforms) Object.keys(m.uniforms).forEach(function (u) { var U = m.uniforms[u]; if (U && U.value && U.value.isTexture) { if (!texH.parentNode) box.appendChild(texH); var sp = document.createElement('span'); sp.textContent = (U.value.name || 'picture') + (U.value.image && U.value.image.width ? ' ' + U.value.image.width + '\u00d7' + U.value.image.height : ''); sp.style.color = '#9aa3b8'; row(u, sp, null, 'u.' + u); } });
    if (m.uniforms) Object.keys(m.uniforms).forEach(function (u) {   /* (a shader's own numbers: each a slider) */
      var U = m.uniforms[u]; if (!U) return;
      if (typeof U.value === 'number') slider(u, function () { return U.value; }, function (v) { U.value = v; }, Math.min(0, U.value * 2), Math.max(1, Math.abs(U.value) * 4), 'u.' + u);
      else if (U.value && U.value.isColor) color(u, U.value, 'u.' + u);
    });
    var reset = document.createElement('button'); reset.textContent = 'Reset this material';
    reset.style.cssText = 'margin-top:6px;padding:4px 8px;border-radius:7px;border:1px solid #3a4260;background:#1b2030;color:#c9cfdc;cursor:pointer;font:11px system-ui';
    reset.onclick = function () {
      Object.keys(orig).forEach(function (k) { var v = orig[k]; if (v == null) return; if (k.indexOf('tex.') === 0) { if (/\.place$/.test(k)) { var tx = m[k.slice(4, -6)]; if (tx && tx.isTexture) { tx.repeat.set(v.r[0], v.r[1]); tx.offset.set(v.o[0], v.o[1]); tx.rotation = v.a; } } else m[k.slice(4)] = v.t; return; } if (k.indexOf('u.') === 0) { var U = m.uniforms[k.slice(2)]; if (U && U.value && U.value.isColor) U.value.set(v); else if (U) U.value = v; } else if (m[k] && m[k].isColor) m[k].set(v); else if (m[k] && m[k].isVector2) m[k].set(v, v * Math.sign(m[k].y || 1)); else m[k] = v; });
      m.needsUpdate = true; delete matP.changed[key]; matDraw();
    };
    box.appendChild(reset);
    matP.el.appendChild(box);
  }
  listen(cv, 'contextmenu', function (e) {
    e.preventDefault(); hideCtxMenu();
    if (!world || xrOn() || manip || objMenu.style.display !== 'none') return;   // (an object's own menu has the pin too)
    var ray = mouseRay(e), hit = castRay(ray.origin, ray.direction);
    if (hit && (hit.obj || hit.director)) return;
    if (hit && hit.marker) { var mk = hit.marker; ctxItem('Remove pin ' + mk.label, function () { removeMarker(mk); }); }
    else if (hit && (hit.floor || hit.obj)) { var hp = hit.point.clone(), hn = hit.normal ? hit.normal.clone() : null, ho = hit.obj || null; ctxItem('Drop a pin here' + (ho ? ' (on ' + ho.id + ')' : ''), function () { addMarker(hp, hn, ho); }); }
    if (markerList.length) ctxItem('Remove all pins (' + markerList.length + ')', function () { clearMarkers(); note('All pins removed'); });
    var mcx = e.clientX, mcy = e.clientY; if (!GUEST) ctxItem('Materials\u2026', function () { matOpen(mcx, mcy); });   /* (the host: the materials of what is under the mouse) */
    if (!ctxMenu.children.length) return;
    var r = canvasWrap.getBoundingClientRect();
    ctxMenu.style.left = Math.min(e.clientX - r.left, r.width - 190) + 'px'; ctxMenu.style.top = Math.min(e.clientY - r.top, r.height - 40 * ctxMenu.children.length - 10) + 'px';
    ctxMenu.style.display = 'block';
  });
  listen(cv, 'pointerdown', function (e) { if (e.button !== 2) hideCtxMenu(); });
  listen(window, 'keydown', function (e) { if (e.key === 'Escape') hideCtxMenu(); });
  // the right button on an object: a small menu (Move, Rotate, Scale); the chosen action follows the mouse until a
  // left click puts it down (Esc or the right button: back as it was)
  var objMenu = document.createElement('div'), manip = null;
  objMenu.style.cssText = 'position:absolute;z-index:9;display:none;min-width:130px;background:rgba(18,21,30,.96);border:1px solid #39415c;border-radius:10px;padding:5px;box-shadow:0 10px 30px rgba(0,0,0,.5);font:13px system-ui,sans-serif';
  el.appendChild(objMenu);
  function hideObjMenu() { objMenu.style.display = 'none'; }
  function showObjMenu(e, hit) {
    var o = hit.obj || null, isDir = !o, r = el.getBoundingClientRect();
    objMenu.innerHTML = '';
    var title = document.createElement('div'); title.textContent = o ? o.id : 'Director camera';
    title.style.cssText = 'padding:5px 10px 6px;color:#9aa3b8;font-size:12px;border-bottom:1px solid #2a3046;margin-bottom:4px;white-space:nowrap';
    objMenu.appendChild(title);
    var items = isDir ? [] : [['pin', 'Drop a pin here']];
    if (markerList.length) items.push(['clearpins', 'Remove all pins (' + markerList.length + ')']);
    if (!GUEST) items.push(['mat', 'Materials\u2026']);
    items.forEach(function (it) {
      var b = document.createElement('div'); b.textContent = it[1];
      b.style.cssText = 'padding:7px 12px;border-radius:7px;color:#e8ebf2;cursor:pointer;white-space:nowrap';
      b.onmouseenter = function () { b.style.background = '#2f4ae0'; }; b.onmouseleave = function () { b.style.background = ''; };
      b.onpointerdown = function (ev) { ev.stopPropagation(); ev.preventDefault(); hideObjMenu(); if (it[0] === 'pin') addMarker(hit.point.clone(), hit.normal ? hit.normal.clone() : null, o); else if (it[0] === 'mat') matOpen(e.clientX, e.clientY); else { clearMarkers(); note('All pins removed'); } };
      objMenu.appendChild(b);
    });
    (isDir ? [['move', 'Move'], ['rotate', 'Rotate']] : [['move', 'Move'], ['rotate', 'Rotate'], ['scale', 'Scale']]).forEach(function (it) {
      var b = document.createElement('div'); b.textContent = it[1];
      b.style.cssText = 'padding:7px 12px;border-radius:7px;color:#e8ebf2;cursor:pointer';
      b.onmouseenter = function () { b.style.background = '#2f4ae0'; }; b.onmouseleave = function () { b.style.background = ''; };
      b.onpointerdown = function (ev) { ev.stopPropagation(); ev.preventDefault(); hideObjMenu(); startManip(it[0], o, hit.point, e.clientX, e.clientY); };
      objMenu.appendChild(b);
    });
    objMenu.style.left = Math.min(e.clientX - r.left, r.width - 200) + 'px'; objMenu.style.top = Math.min(e.clientY - r.top, r.height - 220) + 'px';
    objMenu.style.display = '';
  }
  function startManip(mode, o, point, x, y) {
    var target = o ? o.root : director.prop;
    manip = { mode: mode, obj: o, target: target, start: point.clone(), x: x, y: y, pos: target.position.clone(), quat: target.quaternion.clone(), scale: o ? o.scale : 1, moved: false };
    if (o) { o.held.push(manip); setKinematic(o); } else director.mode = 'fixed';
    note(mode === 'move' ? 'Move: the mouse carries it (Shift: up/down) · click to put it down · Esc to cancel'
      : mode === 'rotate' ? 'Rotate: move the mouse left/right · click to keep it · Esc to cancel'
      : 'Scale: move the mouse up/down · click to keep it · Esc to cancel');
  }
  function updateManip(e) {
    var m = manip; if (!m) return;
    var ray = mouseRay(e), dx = e.clientX - m.x, dy = e.clientY - m.y; m.moved = true;
    if (m.mode === 'move') {
      var p;
      if (e.shiftKey) { var n = camera.getWorldDirection(new V3()).setY(0).normalize().negate(); p = ray.intersectPlane(new THREE.Plane().setFromNormalAndCoplanarPoint(n, m.start), new V3()); if (p) m.target.position.set(m.pos.x, m.pos.y + (p.y - m.start.y), m.pos.z); }
      else { p = ray.intersectPlane(new THREE.Plane(new V3(0, 1, 0), -m.start.y), new V3()); if (p) m.target.position.set(m.pos.x + p.x - m.start.x, m.pos.y, m.pos.z + p.z - m.start.z); }
    } else if (m.mode === 'rotate') {
      m.target.quaternion.copy(new Q4().setFromAxisAngle(UP, dx * 0.012).multiply(m.quat));
    } else if (m.mode === 'scale' && m.obj) {
      var k = Math.max(0.05, Math.min(40, m.scale * Math.exp(-dy * 0.006))), o = m.obj;
      var base = baseOf(o); o.scale = k; o.root.scale.setScalar(k);
      var com = new V3().fromArray(o.comUnit).multiplyScalar(k).applyQuaternion(o.root.quaternion);   // (it grows from its base)
      var b0 = m.base || (m.base = base.clone()); o.root.position.copy(b0).add(com);
    }
    if (m.obj) setKinematic(m.obj);
  }
  function endManip(keep) {
    var m = manip; if (!m) return; manip = null;
    if (!keep) { m.target.position.copy(m.pos); m.target.quaternion.copy(m.quat); if (m.obj) { m.obj.scale = m.scale; m.obj.root.scale.setScalar(m.scale); } }
    var o = m.obj;
    if (o) {
      o.held.splice(o.held.indexOf(m), 1);
      if (GUEST) { guestReleased(o, { v: [0, 0, 0], w: [0, 0, 0] }); o.netTarget = { p: o.root.position.clone(), q: o.root.quaternion.clone(), s: o.scale }; }
      if (Math.abs(o.scale - (o.sampledScale || 1)) > 1e-4) { o.v = [0, 0, 0]; o.w = [0, 0, 0]; structural(); }
      else if (o.dynamic) setDynamic(o, [0, 0, 0], [0, 0, 0]); else setKinematic(o);
      if (keep && m.moved) { sendEvent({ type: 'release', id: o.id, hand: 'mouse', base: r3(baseOf(o).toArray()), yaw: Math.round(yawOf(o.root.quaternion) / C.DEG), scale: +o.scale.toFixed(3) }); if (!o.local) markDirty(); }
    } else if (keep && m.moved) markDirty();
    note(keep ? (o ? o.id : 'Director camera') + ' put down' : 'Cancelled'); saveSoon();
  }
  listen(cv, 'pointerdown', function (e) {
    cv.focus();
    if (manip) { e.preventDefault(); endManip(e.button === 0); return; }       // left: keep it; right: as it was
    hideObjMenu();
    cv.setPointerCapture(e.pointerId);
    mouse.down = true; mouse.moved = false; mouse.x = e.clientX; mouse.y = e.clientY; mouse.btn = e.button;
    var ray = mouseRay(e), hit = castRay(ray.origin, ray.direction);
    if (e.button === 2 && hit && (hit.obj || hit.director)) { mouse.down = false; showObjMenu(e, hit); }   // the right button: what to do with it
  });
  listen(cv, 'pointermove', function (e) {
    var dx = e.clientX - mouse.x, dy = e.clientY - mouse.y;
    var ray = mouseRay(e); mouseHit = castRay(ray.origin, ray.direction);
    if (manip) { updateManip(e); return; }
    if (!mouse.down) return;
    if (Math.abs(dx) + Math.abs(dy) > 3) mouse.moved = true;
    if (drag) {
      var target = drag.obj ? drag.obj.root : director.prop, p;
      if (e.shiftKey) { var n = camera.getWorldDirection(new V3()).setY(0).normalize().negate(); var pl = new THREE.Plane().setFromNormalAndCoplanarPoint(n, drag.start); p = ray.intersectPlane(pl, new V3()); if (p) target.position.set(drag.from.x, drag.from.y + (p.y - drag.start.y), drag.from.z); }
      else { var pl2 = new THREE.Plane(new V3(0, 1, 0), -drag.start.y); p = ray.intersectPlane(pl2, new V3()); if (p) target.position.set(drag.from.x + p.x - drag.start.x, drag.from.y, drag.from.z + p.z - drag.start.z); }
      if (drag.obj) { var now = performance.now(), lp = drag.lastP || target.position.clone(), lt = drag.lastT || now; var v = target.position.clone().sub(lp).divideScalar(Math.max(1e-3, (now - lt) / 1000)); drag.v = v.toArray(); drag.lastP = target.position.clone(); drag.lastT = now; setKinematic(drag.obj, drag.v); }
      return;
    }
    look.yaw -= dx * 0.004; look.pitch = Math.max(-1.45, Math.min(1.45, look.pitch - dy * 0.004));
    mouse.x = e.clientX; mouse.y = e.clientY;
  });
  listen(cv, 'pointerup', function (e) {
    mouse.down = false;
    if (drag) {
      var o = drag.obj;
      if (o) { o.held.splice(o.held.indexOf(drag), 1); if (o.dynamic) setDynamic(o, [0, 0, 0]); else setKinematic(o); if (mouse.moved) { sendEvent({ type: 'release', id: o.id, hand: 'mouse', base: r3(baseOf(o).toArray()), yaw: Math.round(yawOf(o.root.quaternion) / C.DEG) }); if (!o.local) markDirty(); } }
      else if (mouse.moved) markDirty();
      drag = null; saveSoon();
      if (mouse.moved) return;
    }
    // (a click no longer drops a pin: pins come from the right-click menu)
  });
  listen(cv, 'wheel', function (e) {
    e.preventDefault();
    if (manip) return;
    if (drag && drag.obj) { drag.obj.root.rotateOnWorldAxis(UP, (e.deltaY > 0 ? 1 : -1) * 15 * C.DEG); setKinematic(drag.obj); return; }
    if (drag && drag.director) { director.prop.rotateOnWorldAxis(UP, (e.deltaY > 0 ? 1 : -1) * 5 * C.DEG); return; }
    var f = new V3(-Math.sin(look.yaw + rig.rotation.y), 0, -Math.cos(look.yaw + rig.rotation.y));
    if (editMode && !xrOn()) {                       // (editor: the wheel flies you the way you look, up and down too)
      var st = e.deltaY < 0 ? 0.6 : -0.6, cp = Math.cos(look.pitch);
      rig.position.addScaledVector(f, st * cp); camera.position.y = Math.max(0.3, Math.min(80, camera.position.y + st * Math.sin(look.pitch)));
      return;
    }
    rig.position.addScaledVector(f, e.deltaY < 0 ? 0.6 : -0.6);
  }, { passive: false });
  listen(cv, 'keydown', function (e) {
    if (e.code === 'Escape' && (manip || objMenu.style.display !== 'none')) { hideObjMenu(); endManip(false); return; }
    keys[e.code] = true;
    var target = mouseHit && mouseHit.obj;
    if (e.code === 'KeyF') toggleDynamic(target);
    if (e.code === 'KeyP') ping(null);
    if (e.code === 'KeyC') takePhoto();
    if (e.code === 'KeyV') toggleView();
    if (e.code === 'Digit1') doEmote('clap');
    if (e.code === 'Digit2') doEmote('wave');
    if (e.code === 'Digit3') toggleCrouch();
    if (e.code === 'KeyG') setHostMode(hostMode === 'play' ? 'edit' : hostMode === 'edit' ? 'camera' : 'play');
    if (e.code === 'KeyT') { var hp = headPose(); spawnTestCube(hp.pos.clone().addScaledVector(hp.fwd, 1.2), null); }
    if (e.code === 'KeyX') { objList.filter(function (o) { return o.local; }).forEach(removeObject); structural(); note('Test cubes cleared'); }
    if (e.code === 'Space') { if (e.shiftKey || !walkJump()) togglePause(); e.preventDefault(); }   // (Space: a jump; Shift+Space: pause physics)
    if ((e.code === 'Delete' || e.code === 'Backspace') && mouseHit && mouseHit.marker) removeMarker(mouseHit.marker);
    if (e.code === 'KeyR' && target) { target.root.rotateOnWorldAxis(UP, 15 * C.DEG); if (target.dynamic) setDynamic(target); else setKinematic(target); if (!target.local) markDirty(); }
  });
  listen(cv, 'keyup', function (e) { keys[e.code] = false; });
  listen(cv, 'blur', function () { keys = {}; });
  function updateDesktop(dt) {
    if (xrOn()) return;
    if (goToFrame(dt)) { camera.rotation.set(look.pitch, look.yaw, 0, 'YXZ'); return; }   // (walking you over to someone)
    camera.rotation.set(look.pitch, look.yaw, 0, 'YXZ');
    var f = new V3(-Math.sin(look.yaw), 0, -Math.cos(look.yaw)).applyAxisAngle(UP, rig.rotation.y), r = new V3(-f.z, 0, f.x), sp = (keys.ShiftLeft || keys.ShiftRight ? 2.5 : 1) * MOVE_SPEED * dt;
    // the director's view (third person): the keys go the way the camera looks (W away from it, S towards it, A and
    // D across it) and you turn to face the way you walk
    if (!editMode && viewMode === 'director' && director.mode === 'follow' && director.def && director.def.third) {
      var cf = new V3(); director.cam.getWorldDirection(cf); cf.setY(0);
      if (cf.lengthSq() > 1e-6) {
        cf.normalize(); var cr = new V3(-cf.z, 0, cf.x), mv = new V3();
        if (keys.KeyW || keys.ArrowUp) mv.add(cf); if (keys.KeyS || keys.ArrowDown) mv.sub(cf);
        if (keys.KeyD || keys.ArrowRight) mv.add(cr); if (keys.KeyA || keys.ArrowLeft) mv.sub(cr);
        if (mv.lengthSq() > 1e-6) {
          mv.normalize(); rig.position.addScaledVector(mv, sp);
          var wy = Math.atan2(-mv.x, -mv.z) - rig.rotation.y, dyw = Math.atan2(Math.sin(wy - look.yaw), Math.cos(wy - look.yaw));
          look.yaw += dyw * Math.min(1, dt * 10);
        }
        return;
      }
    }
    var fp = editMode ? Math.cos(look.pitch) : 1, fy = editMode ? Math.sin(look.pitch) : 0;   // (editor: W/S fly the way you look)
    if (keys.KeyW || keys.ArrowUp) { rig.position.addScaledVector(f, sp * fp); if (fy) camera.position.y = Math.max(0.3, Math.min(80, camera.position.y + sp * fy)); }
    if (keys.KeyS || keys.ArrowDown) { rig.position.addScaledVector(f, -sp * fp); if (fy) camera.position.y = Math.max(0.3, Math.min(80, camera.position.y - sp * fy)); }
    if (keys.KeyD || keys.ArrowRight) rig.position.addScaledVector(r, sp);
    if (keys.KeyA || keys.ArrowLeft) rig.position.addScaledVector(r, -sp);
    if (editMode && keys.KeyE) camera.position.y = Math.min(80, camera.position.y + sp * 1.5);   // (flying: the editor only)
    if (editMode && keys.KeyQ) camera.position.y = Math.max(0.3, camera.position.y - sp * 1.5);
  }

  // ---------------------------------------------------------------- without a headset: a 3D mouse or a gamepad
  // Both move you as you walk (eye height), look around, and aim with the crosshair in the middle of the picture: a pin,
  // a grab (the object stays in front of you until you let go), static/physical, a ping. Menus: D-pad and A.
  var SM = { t: [0, 0, 0], r: [0, 0, 0], at: 0, seen: false }, GP = { pad: null, at: 0, focus: 0 }, centerHold = null, crossAt = 0;
  var cross = document.createElement('div');
  cross.style.cssText = 'position:absolute;left:50%;top:50%;width:22px;height:22px;margin:-11px 0 0 -11px;border:2px solid rgba(255,255,255,.9);border-radius:50%;box-shadow:0 0 4px #000;pointer-events:none;display:none;z-index:2';
  canvasWrap.appendChild(cross);
  on('spacemouse', function (m) {
    SM.t = m.t || [0, 0, 0]; SM.r = m.r || [0, 0, 0]; SM.at = crossAt = performance.now();
    if (!GUEST) { var Dg = SM.diag || (SM.diag = { n: 0, pk: [0, 0, 0, 0, 0, 0], s: [] }), vv = SM.t.concat(SM.r); Dg.n++; vv.forEach(function (x, i) { if (Math.abs(x) > Math.abs(Dg.pk[i])) Dg.pk[i] = +(+x).toFixed(2); }); if (Dg.n % 6 === 0 && Dg.s.length < 40) Dg.s.push(vv.map(function (x) { return +(+x).toFixed(2); })); if (Date.now() - (Dg.at || 0) > 4000 && Dg.s.length) { Dg.at = Date.now(); try { ctx.assets.put('holodeck/sm-diag.json', JSON.stringify({ t: new Date().toISOString(), order: 'tx ty tz rx ry rz', peak: Dg.pk, samples: Dg.s })); } catch (e) { } Dg.pk = [0, 0, 0, 0, 0, 0]; Dg.s = []; } }   /* (3D mouse readout for Claude: holodeck/sm-diag.json) */
    if (!SM.seen) { SM.seen = true; smBtn.textContent = '3D mouse connected ✓'; note('3D mouse connected: push and lift the cap to walk, twist and tilt it to look; left button: pin, right button: grab'); }
    if (xrOn()) return;
    // (its buttons count only with the cap at rest, one press every half second: pushing or twisting the cap can come
    // with button reports, which would drop a trail of pins and pick up whatever the circle is on)
    var smNow = performance.now(), smMag = Math.max.apply(null, (m.t || [0]).concat(m.r || [0]).map(Math.abs));
    if (smMag > 0.02) SM.movedAt = smNow; if (smMag > 0.08) SM.busyAt = smNow;   /* (busy: really moved, past its resting jitter) */
    if (smNow - (SM.movedAt || 0) < 350 || smNow - (SM.pressAt || 0) < 500) return;
    (m.pressed || []).slice(0, 1).forEach(function (b) { SM.pressAt = smNow; if (b === 0) centerAction(menu.open ? 'menu' : 'pin'); else if (b === 1) centerAction('grab'); });
  });
  on('gamepad', function (m) {
    GP.raw = m.pads || []; GP.n = (GP.n || 0) + 1; GP.rawAt = performance.now(); if ((m.pressed || []).length) GP.lastPress = { t: new Date().toISOString(), p: m.pressed };   /* (for look.json: what the page passes in) */
    var pads = (m.pads || []).filter(function (p) { return !/3dconnexion|spacemouse|spacenavigator|space navigator|spacepilot|256f|046d.*c6[23]/i.test(String(p.id || '')); });   /* (a 3D mouse also shows up as a gamepad: it comes through its own channel) */
    GP.pad = pads.filter(function (p) { return p.mapping === 'standard'; })[0] || pads[0] || null; GP.at = performance.now();
    if (!GP.pad || xrOn()) return;
    if (!GP.seen) { GP.seen = true; note('Gamepad connected: left stick walk, right stick look, A pin, RB grab, Y ping · press ? for all'); }
    (m.pressed || []).forEach(function (p) { if (p.pad === GP.pad.index) gamepadButton(p.button); });
  });
  try { ctx.gamepad(); } catch (e) { }
  var editBtn = GUEST ? null : button(hostMode === 'camera' ? 'Camera' : hostMode === 'edit' ? 'Edit' : 'Play', 'Play: walk like everyone · Edit: fly through the world and build (Q/E, the 3D mouse) · Camera: no body, a free camera (gamepad, 3D mouse) for the recording (G: next mode)', function () { setHostMode(hostMode === 'play' ? 'edit' : hostMode === 'edit' ? 'camera' : 'play'); });
  var smBtn = document.createElement('button'); smBtn.className = 'vr-btn'; smBtn.textContent = 'Connect 3D mouse';   // (in the settings, General: for the host and the guests)
  smBtn.title = 'Connect a 3D mouse (3Dconnexion SpaceMouse): walk and look with the cap';
  smBtn.onclick = function (ev) { if (ev) ev.stopPropagation(); try { ctx.spacemouse(); } catch (e) { note('3D mouse: ' + e.message); } };
  function centerHit() { var hp = headPose(); return castRay(hp.pos, hp.fwd); }
  function centerAction(kind) {
    crossAt = performance.now();
    if (kind === 'menu') { var b = menuButtons()[GP.focus]; if (b) b.click(); return; }
    if (kind === 'grab') {
      if (centerHold) { releaseCenter(); return; }
      var hg = centerHit(); if (!hg || !hg.obj) { note('Aim the circle at an object to grab it'); return; }
      if (fixedPart(hg.obj)) { note(hg.obj.id + ' is part of the world: it stays put (Editor mode, G, to move it)'); return; }
      camera.updateMatrixWorld(); hg.obj.root.updateMatrixWorld();
      centerHold = { kind: 'object', obj: hg.obj, offset: camera.matrixWorld.clone().invert().multiply(hg.obj.root.matrixWorld), hist: [], side: 'center' };
      hg.obj.held.push(centerHold); setKinematic(hg.obj); note('Holding ' + hg.obj.id + ' (grab again to let go)');
      sendEvent({ type: 'grab', id: hg.obj.id, hand: 'center' });
      return;
    }
    var h = centerHit();
    mouseHit = h;
    if (kind === 'ping') { ping(null); return; }
    if (kind === 'toggle') { toggleDynamic(h && h.obj); return; }
    if (!world) return;
    if (kind === 'unpin') { if (h && h.marker) removeMarker(h.marker); return; }
    if (h && h.marker) removeMarker(h.marker); else if (h && (h.floor || h.obj)) addMarker(h.point, h.normal, h.obj || null);
  }
  function releaseCenter() {
    var c = centerHold; centerHold = null; if (!c) return;
    var o = c.obj; o.held.splice(o.held.indexOf(c), 1);
    var vel = velocityOf(c.hist);
    if (o.dynamic) setDynamic(o, vel.v, vel.w); else setKinematic(o);
    sendEvent({ type: 'release', id: o.id, hand: 'center', base: r3(baseOf(o).toArray()), yaw: Math.round(yawOf(o.root.quaternion) / C.DEG) });
    if (!o.local) markDirty();
  }
  function menuButtons() { return Array.prototype.slice.call(menuHtml.querySelectorAll('.vr-card')); }
  function focusMenu(i) {
    var bs = menuButtons(); if (!bs.length) return;
    GP.focus = Math.max(0, Math.min(bs.length - 1, i)); bs[GP.focus].focus();
  }
  function gamepadButton(b) {
    crossAt = performance.now();
    if (menu.open) {                                // menus: D-pad to choose, A to press, B to close a question
      var bs = menuButtons(), cols = 1;
      if (menu.layout === 'grid' && bs.length > 1) { var top = bs[0].offsetTop; cols = bs.filter(function (x) { return x.offsetTop === top; }).length || 1; }
      if (b === 12) focusMenu(GP.focus - cols); else if (b === 13) focusMenu(GP.focus + cols);
      else if (b === 14) focusMenu(GP.focus - 1); else if (b === 15) focusMenu(GP.focus + 1);
      else if (b === 0) centerAction('menu');
      else if (b === 1 && menu.kind === 'leave') hideMenu();
      return;
    }
    if (b === 0) centerAction('pin');
    else if (b === 1) centerAction('unpin');
    else if (b === 2) centerAction('toggle');
    else if (b === 3) centerAction('ping');
    else if (b === 5) centerAction('grab');
    else if (b === 11) takePhoto();
    else if (b === 4 && walkJump()) { }
    else if (b === 4) { var hp = headPose(); spawnTestCube(hp.pos.clone().addScaledVector(hp.fwd, 1.2), null); }
    else if (b === 9) { if (world) saveWorld(); else newWorld(); }
    else if (b === 8) { if (world) leaveWorld(); else showLobbyMenu(); }
  }
  function dz(v, d) { v = +v || 0; return Math.abs(v) < (d || 0.15) ? 0 : (v - Math.sign(v) * (d || 0.15)) / (1 - (d || 0.15)); }
  function updateNav(dt) {
    if (xrOn()) { cross.style.display = 'none'; return; }
    var now = performance.now(), mx = 0, mz = 0, my = 0, yaw = 0, pitch = 0, fast = 1;
    if (now - SM.at < 400) {                         // 3D mouse: x right, z back (y), up (-z); twist: yaw, tilt: pitch
      mx += SM.t[0]; mz += SM.t[1]; my += -SM.t[2];
      // (pushing the cap tilts it a little too: a tilt or twist counts only past that, so walking does not turn your look up or down)
      var smT = Math.min(1, Math.hypot(SM.t[0], SM.t[1], SM.t[2])), smD = Math.min(0.85, 0.1 + 0.6 * smT);
      yaw += -dz(SM.r[2], smD) * 1.6; pitch += dz(SM.r[0], smD) * 1.2;
    }
    var p = GP.pad;
    if (p && now - GP.at < 1200 && !menu.open && !(now - (SM.busyAt || 0) < 1500)) {   /* (not while the 3D mouse moves) */      // gamepad (standard): sticks, triggers down/up, left stick press runs
      var ax = p.axes || [], bt = p.buttons || [];
      mx += dz(ax[0]); mz += dz(ax[1]); yaw += -dz(ax[2]) * 2.2; pitch += -dz(ax[3]) * 1.6;
      my += ((bt[7] && bt[7].value) || 0) - ((bt[6] && bt[6].value) || 0);
      if (bt[10] && bt[10].pressed) fast = 2.5;
    }
    if (mx || mz || my || yaw || pitch) {
      look.yaw += yaw * dt; look.pitch = Math.max(-1.45, Math.min(1.45, look.pitch + pitch * dt));
      var f = new V3(-Math.sin(look.yaw), 0, -Math.cos(look.yaw)).applyAxisAngle(UP, rig.rotation.y), r = new V3(-f.z, 0, f.x), sp = MOVE_SPEED * 1.5 * fast * dt;
      rig.position.addScaledVector(r, mx * sp).addScaledVector(f, -mz * sp);
      var smUp = now - SM.at < 400 ? -SM.t[2] : 0;
      walk.smLift = smUp > 0.3 ? (walk.smLift || 0) + dt : 0;   // (a real lift of the cap, held a moment: not the cap's jitter)
      if (!GUEST && !editMode && walk.smLift > 0.3) walk.smFly = true;   // (the 3D mouse lifts the world's editor into the air, even in player mode)
      var myv = Math.abs(my) < 0.2 ? 0 : my;
      if (flying()) camera.position.y = Math.max(0.3, Math.min(80, camera.position.y + myv * sp));
    }
    if (centerHold) {                                // the object you hold stays in front of you
      camera.updateMatrixWorld();
      var target = camera.matrixWorld.clone().multiply(centerHold.offset), pp = new V3(), qq = new Q4(), ss = new V3();
      target.decompose(pp, qq, ss);
      var o = centerHold.obj; o.root.position.copy(pp); o.root.quaternion.copy(qq);
      centerHold.hist.push({ t: now, p: pp.clone(), q: qq.clone() }); if (centerHold.hist.length > 6) centerHold.hist.shift();
      var vel = velocityOf(centerHold.hist); setKinematic(o, vel.v, vel.w);
    }
    var showCross = false;   // (no ring in the middle of the screen: asked to remove it)
    if (cross.style.display !== (showCross ? '' : 'none')) cross.style.display = showCross ? '' : 'none';
  }
  // ---------------------------------------------------------------- VR session
  var headset = false;
  if (navigator.xr && navigator.xr.addEventListener) listen(navigator.xr, 'sessiongranted', function () { if (!xrOn()) enterVr(); });
  var vrBtn = icoBtn(ICON.vr, 'Enter VR: put on the headset (Oculus Rift / Quest Link / SteamVR, in Chrome or Edge)', 0, function () { enterVr(); });   // (an icon at the top)
  function enterVr() {
    if (xrOn()) { renderer.xr.getSession().end(); return; }
    if (P.auto_session !== false && P.auto_session !== 'false') startSession();   // (same click: the session starts with VR)
    if (!navigator.xr) { note('This browser has no WebXR: use Chrome or Edge on the computer the headset is plugged into'); return; }
    navigator.xr.requestSession('immersive-vr', { optionalFeatures: ['local-floor', 'bounded-floor', 'hand-tracking'] }).then(function (s) {
      xrActive = true; renderer.xr.setSession(s); inSession(s, false);
    }, function (e) {
      var m = e && e.message || String(e);
      note(/permission|policy|SecurityError|NotAllowed/i.test(m) ? 'The page did not let this view open VR (' + m + ')' : 'Could not enter VR: ' + m);
    });
  }
  function inSession(s, carried) {               // (carried: the session was opened by the former version)
      vrBtn.title = 'Exit VR'; vrBtn.classList.add('on'); dirBox.classList.add('big'); viewBtn.style.display = 'none'; resize(); menu.placeIn = 12;
      if (!world && menu.kind === 'lobby') showLobbyMenu(true);
      if (!carried) { note('In VR'); sendEvent({ type: 'vr', on: true }); }
      listen(s, 'end', function () {
        xrActive = false;
        vrBtn.title = headset ? 'Enter VR (headset found)' : 'Enter VR'; vrBtn.classList.remove('on'); dirBox.classList.remove('big'); viewBtn.style.display = '';
        camera.position.set(0, 1.65, 0); resize(); note('Left VR'); sendEvent({ type: 'vr', on: false }); if (menu.open) placeMenu();
        if (!world && menu.kind === 'lobby') showLobbyMenu(true);
      });
  }
  if (navigator.xr && navigator.xr.isSessionSupported) navigator.xr.isSessionSupported('immersive-vr').then(function (ok) {
    headset = !!ok;
    if (ok) { vrBtn.title = 'Enter VR (headset found)'; if (!world && menu.kind === 'lobby' && !xrOn()) showLobbyMenu(true); }
    if (!ok) { vrBtn.title = 'Enter VR (no headset found by this browser)'; } }, function () { });
  else { vrBtn.style.display = 'none'; }   // (no WebXR in this browser: no VR icon)
  var sessBtn = button('Start session', 'Start the World host on a worker: it receives where you are and point, and runs the behaviour scripts', function () { startSession(); });
  var sessionStarting = false;
  function startSession() {
    if (sessionActive() || sessionStarting) return;
    sessionStarting = true; lastStat = '';
    var done = function (msg) { sessionStarting = false; lastStat = ''; if (msg) note(msg); };
    try { ctx.run({}).then(function () { done('Session starting: a worker is being found'); }, function (e) { done('Session: ' + (e && e.message || e)); }); } catch (e) { done('Session: ' + e.message); }
  }
  var saveBtn = button('Save world', 'Save this world as it is now (objects, pins, director, where you stand)', function () { saveWorld(); });
  if (SHARE && GUEST.inPlace && typeof ctx.leaveVisit === 'function') button('\u2190 My Holodeck', 'Leave ' + (SHARE.name || 'this world') + ' and go back to your own worlds', function () { ctx.leaveVisit(); });   // (a world shared with you: back to your own)
  var worldsBtn = icoBtn(ICON.globe, 'Worlds: back to the lobby, to pick another world or make a new one', 1, function () { leaveWorld(); });
  var viewBtn = button('First person', 'Switch the page between the third-person camera and your own first-person view (V)', function () { toggleView(); });
  viewBtn.classList.add('on');
  function toggleView() {
    if (xrOn()) return;
    viewMode = viewMode === 'director' ? 'first' : 'director';
    viewBtn.textContent = viewMode === 'director' ? 'First person' : 'Third person'; viewBtn.classList.toggle('on', viewMode === 'director');
    resize(); note(viewMode === 'director' ? 'Third-person view' : 'First-person view');
  }
  var photoBtn = button('Cover photo', 'Take a picture of what you see: it becomes the cover of this world in the lobby', function () { takePhoto(); });
  // a photo of what you see, and a video of it with its sound, for you to keep (the page offers to download them or keep
  // them in a dataset): taken right after a frame is drawn (afterDraw)
  var shot = { want: false }, rec = null;
  var snapBtn = icoBtn(ICON.camera, 'Take a photo of what you see', 5, function () { if (xrOn()) { note('Photos of the screen view: take off the headset'); return; } shot.want = true; });
  var recBtn = icoBtn(ICON.video, 'Record a video of what you see, with its sound (press again to stop)', 6, function () { toggleRec(); });
  function stamp() { var d = new Date(), p = function (n) { return (n < 10 ? '0' : '') + n; }; return d.getFullYear() + '-' + p(d.getMonth() + 1) + '-' + p(d.getDate()) + ' ' + p(d.getHours()) + '.' + p(d.getMinutes()) + '.' + p(d.getSeconds()); }
  function keepFile(name, blob) {
    if (typeof ctx.save === 'function') { ctx.save(name, blob).then(function () { note(name + ': ready to download or keep'); }, function (e) { note('Could not hand over ' + name + ': ' + (e && e.message || e)); }); return; }
    try { var u = URL.createObjectURL(blob), a = document.createElement('a'); a.href = u; a.download = name; document.body.appendChild(a); a.click(); a.remove(); setTimeout(function () { URL.revokeObjectURL(u); }, 60000); } catch (e) { note('Could not save ' + name); }
  }
  function toggleRec() {
    if (rec) { try { rec.mr.stop(); } catch (e) { } return; }
    if (xrOn()) { note('Recordings are of the screen view: take off the headset'); return; }
    if (typeof MediaRecorder === 'undefined') { note('This browser cannot record video'); return; }
    var cv = renderer.domElement, W = Math.min(1920, cv.width), H = Math.round(W * cv.height / cv.width); W -= W % 2; H -= H % 2;
    var c = document.createElement('canvas'); c.width = W; c.height = H; var g = c.getContext('2d');
    g.fillStyle = '#000'; g.fillRect(0, 0, W, H);
    var tracks = c.captureStream(30).getVideoTracks(), cx = audioContext(), gate = null, dst = null;
    if (cx && cx.createMediaStreamDestination) { gate = audioOut(); dst = cx.createMediaStreamDestination(); try { gate.connect(dst); tracks = tracks.concat(dst.stream.getAudioTracks()); } catch (e) { } }   // (everything you hear)
    var types = ['video/mp4;codecs=avc1.640028,mp4a.40.2', 'video/mp4', 'video/webm;codecs=vp9,opus', 'video/webm;codecs=vp8,opus', 'video/webm'];
    var mime = types.filter(function (t) { try { return MediaRecorder.isTypeSupported(t); } catch (e) { return false; } })[0] || '';
    var mr; try { mr = new MediaRecorder(new MediaStream(tracks), mime ? { mimeType: mime, videoBitsPerSecond: 10e6, audioBitsPerSecond: 160e3 } : {}); } catch (e) { note('Recording: ' + (e && e.message || e)); if (gate && dst) try { gate.disconnect(dst); } catch (er) { } return; }
    var chunks = [], t0 = Date.now(), badge = document.createElement('span'); badge.className = 't'; recBtn.appendChild(badge);
    rec = { mr: mr, c: c, g: g, t0: t0, badge: badge };
    mr.ondataavailable = function (e) { if (e.data && e.data.size) chunks.push(e.data); };
    mr.onstop = function () {
      var was = rec; rec = null; clearInterval(was && was.tick);
      if (gate && dst) try { gate.disconnect(dst); } catch (e) { }
      tracks.forEach(function (t) { try { t.stop(); } catch (e) { } });
      recBtn.classList.remove('rec'); recBtn.innerHTML = svg(ICON.video); recBtn.title = 'Record a video of what you see, with its sound (press again to stop)';
      var type = (mr.mimeType || mime || 'video/webm').split(';')[0], blob = new Blob(chunks, { type: type });
      if (blob.size) keepFile('Holodeck video ' + stamp() + (/mp4/.test(type) ? '.mp4' : '.webm'), blob);
    };
    mr.start(1000);
    recBtn.classList.add('rec'); recBtn.innerHTML = svg(ICON.stop); recBtn.appendChild(badge); recBtn.title = 'Recording: press to stop and keep the video';
    var tick = function () { var s = Math.floor((Date.now() - t0) / 1000); badge.textContent = '\u25cf ' + Math.floor(s / 60) + ':' + (s % 60 < 10 ? '0' : '') + (s % 60); };
    tick(); rec.tick = setInterval(tick, 500);
    note('Recording what you see' + (dst ? ', with its sound' : '') + ': press the button again to stop');
  }
  function afterDraw() {                         // (right after the frame is drawn: the picture is still there to copy)
    if (!shot.want && !rec) return;
    var cv = renderer.domElement;
    if (shot.want) {
      shot.want = false;
      var c = document.createElement('canvas'); c.width = cv.width; c.height = cv.height; c.getContext('2d').drawImage(cv, 0, 0);
      flash.visible = true; flash.material.opacity = 0.6; flashT = performance.now();
      c.toBlob(function (b) { if (b) keepFile('Holodeck photo ' + stamp() + '.png', b); }, 'image/png');
    }
    if (rec && rec.g) rec.g.drawImage(cv, 0, 0, rec.c.width, rec.c.height);
  }
  var inviteBtn = button('Invite guest', 'A link for someone else to join you in this world from a browser, without an account (24 hours, while you are here)', function () { invite(); });
  // the world's own sounds (water…) on or off, and your microphone (for talking with your guests)
  var prefs = {}; try { prefs = JSON.parse(localStorage.getItem('holodeck.audio') || '{}') || {}; } catch (e) { }
  var soundsOn = hotState && hotState.soundsOn != null ? hotState.soundsOn : prefs.sounds !== false, micStream = (HOT && HOT.mic) || null, micOn = !!micStream;
  var micDevice = (hotState && hotState.micDevice) || prefs.mic || '';   // the microphone chosen in the settings ('' = the computer's default)
  function savePrefs() { try { localStorage.setItem('holodeck.audio', JSON.stringify({ sounds: soundsOn, mic: micDevice, music: musicOn })); } catch (e) { } }
  var musicOn = hotState && hotState.musicOn != null ? hotState.musicOn : prefs.music !== false;   // the world's music (its own switch: the other sounds and the voices stay)
  var micBtn = icoBtn(ICON.mic, '', 2, function () { toggleMic(); });
  var musicBtn = icoBtn(ICON.music, '', 3, function () { musicOn = !musicOn; savePrefs(); audioButtons(); note(musicOn ? 'Music on' : 'Music off'); });
  var soundBtn = icoBtn(ICON.sound, '', 4, function () { toggleSounds(); });
  // Claude's voice (the host's switch, for everyone here): on, Claude's messages are spoken too; off, they only go into the chat
  var claudeVoicePref = (function () { try { return localStorage.getItem('holodeck.claudeVoice') !== '0'; } catch (e) { return true; } })();
  if (!GUEST) {   // (the host's own gesture: Wave, a little apart from the rest, at the end of the bar)
    var waveBar = button('\ud83d\udc4b Wave', 'Wave your hand (2)', function () { doEmote('wave'); });
    var actGroup = document.createElement('div'); actGroup.style.cssText = 'display:inline-flex;gap:6px;margin-left:12px;padding-left:12px;border-left:1px solid rgba(255,255,255,.18)';
    [waveBar].forEach(function (b) { actGroup.appendChild(b); }); bar.appendChild(actGroup);
    setTimeout(function () { bar.appendChild(actGroup); }, 0);
  }
  function toggleClaudeVoice() {                 // (in the settings, Assistant: the host's switch)
    claudeVoicePref = !claudeVoicePref; try { localStorage.setItem('holodeck.claudeVoice', claudeVoicePref ? '1' : '0'); } catch (e) { }
    audioButtons(); note(claudeVoicePref ? presenterName() + ' speaks out loud' : presenterName() + ' only writes in the chat');
    if (!claudeVoicePref) try { window.speechSynthesis && window.speechSynthesis.cancel(); } catch (e) { }
  }
  function audioButtons() {                      // (white when on, red when off)
    function set(b, on, icon, offIcon, what) { b.innerHTML = svg(on ? icon : offIcon); b.classList.toggle('off', !on); b.style.opacity = ''; b.title = what + (on ? ' on: press to turn off' : ' off: press to turn on'); b.setAttribute('aria-label', b.title); }
    set(micBtn, micOn, ICON.mic, ICON.mic + ICON.slash, 'Microphone');
    if (GUEST && micsLocked()) { micBtn.style.opacity = '0.45'; micBtn.title = 'Microphones are off (the host turned them off): write in the chat'; micBtn.setAttribute('aria-label', micBtn.title); }
    set(musicBtn, musicOn, ICON.music, ICON.music + ICON.slash, 'Music');
    set(soundBtn, soundsOn, ICON.sound, ICON.soundOff, 'Sounds');
    notesDirty = true;
  }
  function toggleSounds() {
    soundsOn = !soundsOn; savePrefs(); audioButtons();
    if (sounds.master && audioCx) sounds.master.gain.setTargetAtTime(soundsOn ? 0.9 : 0, audioCx.currentTime, 0.15);
    if (tts.sw && audioCx) tts.sw.gain.setTargetAtTime(soundsOn ? 1 : 0, audioCx.currentTime, 0.05);   // (the assistant's voice: with the rest, for now)
    note(soundsOn ? 'Sounds on' : 'Sounds off');
  }
  // a guest's microphone: what came of turning it on, to the host (holodeck/guest-mic.json), to see what a browser said
  var micAsking = 0;
  // the host's switch for the guests' microphones (claude.json "mics": "host" during the talks, "open" in the break): while it is
  // "host", a guest's microphone goes off and stays off (questions go in the chat) and no page plays a guest's voice; the host is
  // always heard. The guests' pages follow the host's (the newest one), whose room state says it ("mx")
  var micsWant = 'open', micsWas = null;
  function micsLocked() {
    if (!GUEST) return micsWant === 'host';
    var lk = false, hb = -1; Object.keys((typeof room !== 'undefined' && room && room.peers) || {}).forEach(function (pid) { var a = room.peers[pid]; if (a.powner && (+a.hs || 0) > hb) { hb = +a.hs || 0; lk = !!a.mx; } });
    return lk;
  }
  function micReport(what, e) {
    if (!GUEST) return;
    try { roomEvent({ t: 'micdiag', what: what, name: (e && e.name) || '', msg: String((e && (e.message || e)) || '').slice(0, 300), ua: navigator.userAgent, dev: micDevice || '', via: typeof ctx.microphone === 'function' ? 'page' : 'frame' }); } catch (er) { }
  }
  function toggleMic() {
    if (!micOn && SHARE && !SHARE.perms.talk) { shareNo('talk'); return; }
    if (!micOn && GUEST && micsLocked()) { note('Microphones are off (the host turned them off): write in the chat'); return; }
    if (micAsking && !micOn) { note('Still waiting for the browser to allow the microphone: look for the microphone icon by the address bar'); return; }
    if (micOn) {
      micOn = false; voiceMic(); if (micStream) micStream.getTracks().forEach(function (t) { t.stop(); }); micStream = null; try { if (ctx.microphoneOff) ctx.microphoneOff(); } catch (e) { }
      audioButtons(); note('Microphone off: the others do not hear you'); return;
    }
    var MA = { echoCancellation: true, noiseSuppression: true, autoGainControl: true };
    if (micDevice) MA.deviceId = micDevice;
    var ask = typeof ctx.microphone === 'function' ? ctx.microphone(MA)        // (the page opens it where the frame may not: Safari)
      : (navigator.mediaDevices && navigator.mediaDevices.getUserMedia ? navigator.mediaDevices.getUserMedia({ audio: MA }) : Promise.reject(new Error('this page cannot use it')));
    // while the browser asks: said at once, and again if it takes long (a prompt may sit by the address bar, unseen)
    var tok = micAsking = Date.now(); micBtn.style.opacity = '0.55'; micBtn.title = 'Asking the browser for the microphone…'; note('Asking the browser for the microphone…');
    var slow = setTimeout(function () { if (micAsking === tok) { note('The browser has not answered yet: allow the microphone with the icon by the address bar (or in this site\'s settings), then press Mic again'); micReport('waiting'); } }, 6000);
    var give = setTimeout(function () { if (micAsking === tok) { micAsking = 0; audioButtons(); micReport('no answer'); } }, 25000);
    ask.then(function (st) {
      if (micAsking !== tok) { try { st.getTracks().forEach(function (t) { t.stop(); }); } catch (er) { } return; }   // (too late: pressed again since)
      clearTimeout(slow); clearTimeout(give); micAsking = 0;
      micStream = st; micOn = true; audioButtons(); voiceMic(); note('Microphone on: the others in the room hear you'); micReport('on');
    }, function (e) {
      if (micAsking !== tok) return;
      clearTimeout(slow); clearTimeout(give); micAsking = 0;
      micOn = false; audioButtons(); micReport('failed', e);
      note('Microphone: ' + (e && e.name === 'NotAllowedError' ? 'not allowed: allow it with the microphone icon by the address bar (or in this site\'s settings), then press Mic again'
        : e && e.name === 'NotFoundError' ? 'no microphone found on this computer' : e && e.name === 'NotReadableError' ? 'the microphone is in use by another program' : (e && e.message || e)));
    });
  }
  function hostPeer() { var best = null, hb = -1; Object.keys((typeof room !== 'undefined' && room && room.peers) || {}).forEach(function (pid) { var a = room.peers[pid]; if (a.powner && (+a.hs || 0) > hb) { hb = +a.hs || 0; best = a; } }); return best; }
  audioButtons();
  every(function () {                            // (the host's switch, as it changes: a guest's microphone off, and a word about it)
    var lk = micsLocked(); if (lk === micsWas) return; var first = micsWas === null; micsWas = lk;
    if (GUEST) {
      if (lk && (micOn || micAsking)) { micAsking = 0; if (micOn) toggleMic(); }
      if (!first || lk) note(lk ? 'Microphones are off (the host turned them off): write in the chat' : 'Microphones are open: press Mic to talk with the others');
    } else if (!first) note(lk ? 'Guests\' microphones: off (chat only)' : 'Guests\' microphones: open');
    audioButtons();
  }, 500);
  function sessionActive() { var r = ctx.run; return !!(r && r.active); }
  function updateSessionButton() { var on = sessionActive(); info.session = on; lastStat = ''; sessBtn.textContent = on ? 'Session live' : 'Start session'; sessBtn.classList.toggle('on', on); sessBtn.disabled = on; }
  on('run', function () { updateSessionButton(); if (sessionActive()) { scriptsKey = ''; later(function () { sendScripts(true); markersChanged(); sendWorld(true); }, 1500); } });
  updateSessionButton();

  // ---------------------------------------------------------------- talking to the World host
  function send(channel, data) { if (!sessionActive()) return; try { ctx.send(channel, data).catch(function () { }); } catch (e) { } }
  function sendEvent(ev) { ev.t = Date.now() / 1000; send('event', ev); }
  function r3(a) { return a.map(function (v) { return Math.round(v * 1000) / 1000; }); }
  function fmtV(v) { return [v.x, v.y, v.z].map(function (x) { return x.toFixed(2); }).join(', '); }
  function handInfo(h) {
    if (!h || !h.connected || !xrOn()) return null;
    var p = handPos(h), d = new V3(0, 0, -1).transformDirection(h.ctrl.matrixWorld);
    return { pos: r3(p.toArray()), points: r3(d.toArray()), grip: +value(h, 1).toFixed(2), trigger: +value(h, 0).toFixed(2), holding: h.held ? (h.held.kind === 'director' ? 'director-camera' : h.held.obj.id) : null, pointing_at: describeHit(h.hit) };
  }
  function presence() {
    var hp = headPose(), e = new THREE.Euler().setFromQuaternion(hp.quat, 'YXZ');
    var gaze = castRay(hp.pos, hp.fwd);
    var dp = director.prop.position;
    return {
      t: Date.now() / 1000, mode: xrOn() ? 'vr' : 'desktop',
      world: world ? { slug: world.slug, name: world.name, saved: !dirty } : 'lobby', menu: menu.open ? menu.title : null,
      head: { pos: r3(hp.pos.toArray()), looks: r3(hp.fwd.toArray()), yaw_deg: Math.round(e.y / C.DEG), pitch_deg: Math.round(e.x / C.DEG) },
      looking_at: describeHit(gaze),
      hands: { left: handInfo(hands.left), right: handInfo(hands.right) },
      mouse_on: xrOn() ? null : describeHit(mouseHit),
      standing: r3([rig.position.x, 0, rig.position.z]), sitting: sit ? sit.o.id : null,
      director: { mode: director.mode, pos: r3(dp.toArray()), looks: r3(new V3(0, 0, -1).applyQuaternion(director.prop.quaternion).toArray()), fov: director.cam.fov },
      claude: { pos: r3(claude.base.toArray()), gesture: (claude.def || {}).gesture || 'idle', saying: claude.bubble.visible ? (claude.def || {}).say : null },
      physics: info.physics + (physicsPaused ? ' (paused)' : ''), fps: info.fps
    };
  }
  var lastWorldKey = '', lastWorldT = 0;
  function sendWorld(force) {
    var list = objList.map(function (o) {
      return { id: o.id, model: o.modelName, base: r3(baseOf(o).toArray()), yaw_deg: Math.round(yawOf(o.root.quaternion) / C.DEG), q: r3(o.root.quaternion.toArray()), scale: +o.scale.toFixed(3), dynamic: o.dynamic, held: o.held.length > 0, moving: Math.hypot(o.v[0], o.v[1], o.v[2]) > 0.05, tags: o.tags, local: !!o.local };
    });
    var key = JSON.stringify(list.map(function (x) { return [x.id, x.base.map(function (v) { return Math.round(v * 50); }), x.yaw_deg, x.scale, x.dynamic, x.held]; }));
    var now = Date.now();
    if (!force && key === lastWorldKey && now - lastWorldT < 15000) return;
    lastWorldKey = key; lastWorldT = now;
    send('world', { world: world ? world.slug : null, name: world ? world.name : null, objects: list, pins: markerList.map(function (m) { return { label: m.label, pos: r3(m.pos), on: m.on }; }) });
  }
  var presT = 0, worldT = 0;
  function tickComms() {
    var now = performance.now();
    if (!sessionActive()) return;
    if (now - presT > 1000 / PRESENCE_HZ) { presT = now; send('presence', presence()); }
    if (now - worldT > 1000) { worldT = now; sendWorld(false); }
  }
  // the host's commands, on its live telemetry (channel "cmd")
  var lastCmd = 0;
  on('update', function () {
    var st = (ctx.input('live').stream || []).filter(function (x) { return x.channel === 'cmd' && x.data && x.data.seq > lastCmd; });
    st.sort(function (a, b) { return a.data.seq - b.data.seq; });
    st.forEach(function (x) { lastCmd = x.data.seq; (x.data.ops || []).forEach(applyOp); });
  });
  on('run', function () { lastCmd = 0; });
  function applyOp(op) {
    var o = op.id ? objects[op.id] : null;
    try {
      switch (op.op) {
        case 'say': note('🗨 ' + op.text); break;
        case 'impulse': if (o && o.dynamic && !o.held.length) setDynamic(o, [o.v[0] + (+op.v[0] || 0), o.v[1] + (+op.v[1] || 0), o.v[2] + (+op.v[2] || 0)], o.w); break;
        case 'velocity': if (o && o.dynamic && !o.held.length) setDynamic(o, op.v || o.v, op.w || o.w); break;
        case 'move': if (o && !o.held.length) { markDirty(); placeObject(o, new V3().fromArray(op.pos || baseOf(o).toArray()), op.yaw != null ? new Q4().setFromAxisAngle(UP, op.yaw * C.DEG) : o.root.quaternion.clone(), o.scale); if (o.dynamic) setDynamic(o); else setKinematic(o); } break;
        case 'color': if (o) setColor(o, op.color); break;
        case 'static': if (o && o.dynamic) toggleDynamic(o); break;
        case 'dynamic': if (o && !o.dynamic) toggleDynamic(o); break;
        case 'pin': if (op.label && op.pos) addMarker(new V3().fromArray(op.pos), null, null, op.label, true); break;
        case 'unpin': if (op.label && markerByLabel(op.label)) removeMarker(markerByLabel(op.label), true); break;
        case 'director': applyDirectorDef(op); break;
        case 'pause': physicsPaused = !!op.on; break;
      }
    } catch (e) { note('Command ' + op.op + ': ' + e.message); }
  }

  // ---------------------------------------------------------------- keeping what you did (on this computer)
  var saveTimer = null;
  function saveSoon() { clearTimeout(saveTimer); saveTimer = later(saveNow, 1500); }
  function saveNow() {
    if (world) {
      var poses = {}, lw = localWorld();
      objList.forEach(function (o) { if (!o.local) poses[o.id] = { base: r3(baseOf(o).toArray()), q: r3(o.root.quaternion.toArray()), s: o.scale, key: o.placeKey, dynamic: o.dynamic }; });
      lw.poses = poses; lw.markers = markerList.map(function (m) { return { label: m.label, pos: r3(m.pos) }; });
      lw.rig = { x: +rig.position.x.toFixed(3), y: +rig.position.y.toFixed(3), z: +rig.position.z.toFixed(3), yaw: +(rig.rotation.y + look.yaw).toFixed(4) }; lw.t = Date.now();
      // (only the worlds visited last are kept here: a view keeps 20 KB)
      Object.keys(saved.worlds).sort(function (a, b) { return (saved.worlds[b].t || 0) - (saved.worlds[a].t || 0); }).slice(6).forEach(function (k) { delete saved.worlds[k]; });
    }
    ctx.saveState({ worlds: saved.worlds, last: saved.last || null, here: saved.here || null, controlSeq: saved.controlSeq || 0, avatar: saved.avatar || null });
  }
  every(function () { if (objList.some(function (o) { return o.dynamic && Math.hypot(o.v[0], o.v[1], o.v[2]) > 0.01; })) saveSoon(); }, 5000);

  // ---------------------------------------------------------------- status panel and the wrist panel in VR
  var panelCanvas = document.createElement('canvas'); panelCanvas.width = 512; panelCanvas.height = 300;
  var panelTex = new THREE.CanvasTexture(panelCanvas); if (THREE.SRGBColorSpace) panelTex.colorSpace = THREE.SRGBColorSpace;
  var panel = new THREE.Mesh(new THREE.PlaneGeometry(0.2, 0.117), new THREE.MeshBasicMaterial({ map: panelTex, transparent: true, toneMapped: false }));
  panel.position.set(0, 0.13, 0); panel.userData.ui = 'wrist'; wrist.add(panel);
  var lastStat = '';
  function statusText() {
    var lines = [(world ? 'World: ' + world.name + (dirty ? ' · not saved' : ' · saved') : 'Lobby: pick a world') + ' · Physics: ' + info.physics + (physicsPaused ? ' · paused' : '') + ' · ' + info.bodies + ' objects · ' + info.particles + ' particles',
      'Session: ' + (info.session ? 'live (' + presenterName() + ' sees where you are)' : 'off — press Start session') + ' · ' + info.fps + ' fps',
      'Pins: ' + (markerList.map(function (m) { return m.label; }).join(' ') || 'none')];
    var now = Date.now();
    notes.filter(function (n) { return now - n.t < 20000; }).forEach(function (n) { lines.push(n.text); });
    return lines.join('\n');
  }
  function drawPanel(text) {
    var g = panelCanvas.getContext('2d'); g.clearRect(0, 0, 512, 300);
    g.fillStyle = 'rgba(12,14,22,.88)'; roundRect(g, 0, 0, 512, 300, 26); g.fill();
    g.fillStyle = '#e8ebf2'; g.font = '22px system-ui,sans-serif';
    text.split('\n').slice(0, 5).forEach(function (l, i) { g.fillStyle = i < 3 ? '#9fb0ff' : '#e8ebf2'; g.fillText(l.slice(0, 44), 18, 36 + i * 30); });
    // its buttons: pointed at with the other hand's ray and the trigger
    var sess = sessionActive() ? ['Session live', function () { note('The session is live: ' + presenterName() + ' sees where you are'); }] : [sessionStarting ? 'Starting…' : 'Start session', startSession];
    var snd = [soundsOn ? 'Sound on' : 'Sound off', toggleSounds], mic = [micOn ? 'Mic on' : 'Mic off', toggleMic];
    var rows = GUEST ? [[snd, mic].concat(SHARE && GUEST.inPlace && typeof ctx.leaveVisit === 'function' ? [['My Holodeck', function () { ctx.leaveVisit(); }]] : []).concat([['Exit VR', function () { enterVr(); }]])] : world
      ? [[['Save', saveWorld], ['New world', newWorldAsk], ['Worlds', leaveWorld], snd], [sess, ['Photo', function () { takePhoto(); }], ['Invite', function () { invite(); }], mic, ['Exit VR', function () { enterVr(); }]]]
      : [[['New world', newWorld], ['Your worlds', function () { showLobbyMenu(); }], snd], [sess, mic, ['Exit VR', function () { enterVr(); }]]];
    wristRects = [];
    rows.forEach(function (row, ri) {
      row.forEach(function (b, i) { var w = (512 - 24 - (row.length - 1) * 8) / row.length; wristRects.push({ x: 12 + i * (w + 8), y: 186 + ri * 58, w: w, h: 50, label: b[0], action: b[1] }); });
    });
    wristRects.forEach(function (r) {
      g.fillStyle = (r.label === 'Save' && dirty) || r.label === 'Session live' || r.label === 'Mic on' || r.label === 'Sound on' ? '#2f4ae0' : r.label === 'Start session' ? '#7a4a12' : '#2a3250'; roundRect(g, r.x, r.y, r.w, r.h, 14); g.fill();
      var fsz = 22; g.font = 'bold ' + fsz + 'px system-ui,sans-serif';
      while (fsz > 13 && g.measureText(r.label).width > r.w - 10) { fsz--; g.font = 'bold ' + fsz + 'px system-ui,sans-serif'; }   // (long labels on narrow buttons)
      g.fillStyle = '#fff'; g.textAlign = 'center'; g.fillText(r.label, r.x + r.w / 2, r.y + 32); g.textAlign = 'left';
    });
    panelTex.needsUpdate = true;
  }
  var wristRects = [];
  function togglePause() { physicsPaused = !physicsPaused; note(physicsPaused ? 'Physics paused' : 'Physics running'); lastStat = ''; }

  // ---------------------------------------------------------------- worlds: the lobby, opening, making and saving them
  function markDirty() { if (GUEST && !shareEdits()) return; if (world && !dirty) { dirty = true; lastStat = ''; updateWorldUi(); } }
  function setRig(x, z, yaw) { rig.position.set(x, 0, z); rig.rotation.y = yaw || 0; look.yaw = 0; }
  function slugOf(name) {
    var base = String(name || 'world').toLowerCase().normalize('NFKD').replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 40) || 'world', s = base, n = 2;
    while (ctx.assets.find('worlds/' + s + '/scene.json')) s = base + '-' + n++;
    return s;
  }
  function clearWorld() {
    objList.slice().forEach(removeObject);
    markerList.slice().forEach(function (m) { removeMarker(m, true); });
    sceneAssetId = null; sceneDef = { objects: [] }; lastDirectorKey = null; lastPinsKey = null;
    lightId = null; applyLighting(null);
    structural();
  }
  function updateWorldUi() {
    saveBtn.style.display = worldsBtn.style.display = world && !GUEST ? '' : 'none'; photoBtn.style.display = 'none';   // (the cover photo: Claude takes it, no button)
    inviteBtn.style.display = world && !GUEST && ctx.room ? '' : 'none'; sessBtn.style.display = GUEST ? 'none' : '';
    saveBtn.classList.toggle('on', !!(world && dirty));
    saveBtn.textContent = world && dirty ? 'Save world •' : 'Save world';
    lastStat = '';
  }
  var worldsCache = [], worldsKey = '';
  function worldAssets() { return ctx.assets.list().filter(function (a) { return /^worlds\/[^\/]+\/scene\.json$/i.test(a.name); }); }
  function refreshWorldList(force) {
    var list = worldAssets(), key = list.map(function (a) { return a.id; }).join(',');
    if (!force && key === worldsKey) return Promise.resolve(worldsCache);
    worldsKey = key;
    return Promise.all(list.map(function (a) {
      var slug = a.name.split('/')[1];
      return ctx.assets.json(a).then(function (d) {
        d = d || {};
        return { slug: slug, name: d.name || slug, updated: d.updated || d.created || '', thumb: d.thumb || null, count: (d.objects || []).length };
      }, function () { return { slug: slug, name: slug + ' (unreadable)', updated: '', thumb: null, count: 0 }; });
    })).then(function (ws) {
      ws.sort(function (a, b) { return String(a.slug).localeCompare(String(b.slug), undefined, { numeric: true }); });   // (in their order: world-1, world-2, world-3 ...)
      worldsCache = ws;
      if (!world && menu.kind === 'lobby') showLobbyMenu(true);
      return ws;
    });
  }
  function ago(iso) {
    var t = Date.parse(iso); if (!t) return '';
    var s = (Date.now() - t) / 1000;
    return s < 90 ? 'just now' : s < 5400 ? Math.round(s / 60) + ' min ago' : s < 129600 ? Math.round(s / 3600) + ' h ago' : Math.round(s / 86400) + ' days ago';
  }
  function showLobbyMenu(keepPage) {
    var items = worldsCache.map(function (w) {
      return { label: w.name, meta: w.count + ' object' + (w.count === 1 ? '' : 's') + (w.updated ? ' · saved ' + ago(w.updated) : '') + (w.slug === saved.last ? ' · last visited' : ''), thumb: w.thumb, action: function () { openWorld(w.slug, w.name); } };
    }).concat([{ kind: 'new', label: 'New world', meta: 'Start from an empty floor', action: newWorld }]);
    if (headset && !xrOn()) items.unshift({ kind: 'vr', label: 'Enter VR', meta: 'Headset found: pick or make a world in VR', action: enterVr });
    showMenu('Your worlds', items, 'grid', worldsCache.length ? 'Pick where to go, or start a new world' : 'No worlds yet: start a new one', 'lobby', keepPage);
  }
  function enterLobby() {
    hideMenu(); clearWorld();
    world = null; dirty = false; updateWorldUi();
    if (!GUEST) { saved.here = null; saveSoon(); }   // (you chose the lobby: a reload keeps you here)
    setRig(0, 0, 0);
    applyDirectorDef({ mode: 'follow', target: 'user', distance: 3.2, side: 1.4 });
    claude.def = null; claude.fileId = null; checkClaudeFile();
    lobbyUi.loading = true; if (!xrOn()) showLobbyMenu();   // (the worlds page at once, while the list comes: nothing of the 3D view shows before it)
    var listed = function () { lobbyUi.loading = false; if (!world) showLobbyMenu(true); };
    refreshWorldList(true).then(listed, listed);
    sendEvent({ type: 'lobby' });
  }
  function openWorld(slug, name) {
    if (SHARE && slug !== SHARE.world) { note('That world is not shared with you: only ' + (SHARE.name || SHARE.world) + ' is'); return; }
    hideMenu(); clearWorld();
    world = { slug: slug, name: name || slug, file: 'worlds/' + slug + '/scene.json', claudeFile: 'worlds/' + slug + '/claude.json', first: true };
    if (!GUEST) putQuiet('holodeck/host-world.json', JSON.stringify({ world: slug, name: name || slug, t: new Date().toISOString() }));   // (the guests come here, and follow)
    dirty = false;
    var lw = localWorld();
    world.localPins = !!(lw.markers && lw.markers.length);
    if (world.localPins) lw.markers.forEach(function (m) { addMarker(new V3().fromArray(m.pos), null, null, m.label, true); });
    if (lw.rig && !GUEST) { setRig(lw.rig.x, lw.rig.z, lw.rig.yaw); rig.position.y = +lw.rig.y || 0; } else setRig(0, 4, 0);   // (a guest always comes in at the world's spawn: in front of the portal)
    walk.vy = 0; walk.fall = 0;
    claude.def = null; claude.fileId = null; checkClaudeFile();
    saved.last = slug; if (!GUEST) saved.here = slug; saveSoon();
    updateWorldUi(); reconcile();
    if (!trip) { trip = { to: slug, name: world.name, arrive: null, yaw: 0, phase: 'load', t: performance.now(), frac: 0, direct: true }; veil(true); setWhite(1); }   // (arriving: behind a veil until it is all in and ready to draw)
    note('World: ' + world.name);
    sendEvent({ type: 'world-open', world: slug, name: world.name });
  }
  function canSave() {
    if (GUEST && !shareEdits()) { note(SHARE && SHARE.perms.edit ? 'The owner is here: their Holodeck saves the world' : 'Guests do not save worlds: the host does'); return false; }
    if (ctx.assets && typeof ctx.assets.put === 'function') return true;
    note('This EsaSim does not let views save files yet (ctx.assets.put): deploy the staging changes'); return false;
  }
  function newWorld(wanted) {
    if (!canSave()) return;
    hideMenu(); note('Making a new world…');
    refreshWorldList(true).then(function () { makeWorld(typeof wanted === 'string' ? wanted : null); });   // (the list as it is now)
  }
  function makeWorld(wanted) {
    var names = worldsCache.map(function (w) { return String(w.name).toLowerCase(); }), n = worldsCache.length + 1;
    while (names.indexOf('world ' + n) >= 0) n++;
    var name = wanted || 'World ' + n, slug = slugOf(name), now = new Date().toISOString();
    var doc = { kind: 'esasim.world/1', name: name, created: now, updated: now, objects: [], pins: [], director: { mode: 'follow', target: 'user', distance: 3.2, side: 1.4 }, spawn: { pos: [0, 0, 4], yaw: 0 } };
    ctx.assets.put('worlds/' + slug + '/scene.json', JSON.stringify(doc, null, 1)).then(function () {
      sendEvent({ type: 'world-created', world: slug, name: name });
      openWorld(slug, name);
    }, function (e) { note('Could not make the world: ' + (e && e.message || e)); showLobbyMenu(); });
  }
  function snapshot(cam, W, H, quality) {         // a picture of the world (the director's view by default), 16:9
    W = W || 320; H = H || 180;
    try {
      var oldPr = dirRenderer.getPixelRatio(), hide = [wrist, menuMesh, cross].concat(Object.keys(hands).map(function (k) { return hands[k].reticle; }), Object.keys(hands).map(function (k) { return hands[k].ray; })).filter(function (x) { return x && x.isObject3D && x.visible; });
      hide.forEach(function (x) { x.visible = false; });
      dirRenderer.setPixelRatio(1); dirRenderer.setSize(W, H, false);
      var c0 = cam || director.cam, a0 = c0.aspect; c0.aspect = W / H; c0.updateProjectionMatrix();
      dirRenderer.shadowMap.needsUpdate = true; dirRenderer.render(scene, c0);
      var c = document.createElement('canvas'); c.width = W; c.height = H;
      c.getContext('2d').drawImage(dirRenderer.domElement, 0, 0, W, H);
      c0.aspect = a0; c0.updateProjectionMatrix();
      hide.forEach(function (x) { x.visible = true; });
      dirRenderer.setPixelRatio(oldPr); resize();
      return c.toDataURL('image/jpeg', quality || 0.72);
    } catch (e) { note('Picture: ' + e.message); return null; }
  }
  // ---------------------------------------------------------------- photos: what you see becomes the world's cover
  var photoCam = new THREE.PerspectiveCamera(68, 16 / 9, 0.03, 800);
  photoCam.layers.mask = camera.layers.mask;           // what your eyes see (not your own body)
  var flash = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0, depthTest: false, depthWrite: false }));
  flash.position.z = -0.2; flash.renderOrder = 99; flash.visible = false; camera.add(flash);
  var flashT = 0;
  function takePhoto(by) {
    if (!world) { note('Photos are taken in a world'); return; }
    var hp = headPose();
    photoCam.position.copy(hp.pos); photoCam.quaternion.copy(hp.quat); photoCam.updateMatrixWorld();
    var img = snapshot(viewMode === 'director' && !xrOn() ? director.cam : photoCam, 960, 540, 0.8);
    if (!img) return;
    flash.visible = true; flash.material.opacity = 0.85; flashT = performance.now();
    Object.keys(hands).forEach(function (k) { buzz(hands[k], 0.5, 40); });
    patchWorld({ thumb: img, cover: 'photo' }, 'Photo taken: it is the cover of ' + world.name + ' now');
    sendEvent({ type: 'photo', world: world.slug, by: by || 'you' });
  }
  // what you see now, for Claude to look at (control "look"): a picture in holodeck/look.jpg, the world's cover unchanged
  // a short film for Claude (control "film"): "count" pictures "every" ms into holodeck/film-0.jpg ...; from "from"/"at",
  // or "offset" [x, y, z] from the assistant (following it, looking at it), else what you see
  function filmForClaude(c) {
    var n = Math.max(1, Math.min(24, +c.count || 8)), every = Math.max(120, +c.every || 500), w = Math.max(320, Math.min(1280, +c.width || 640)), frames = [];
    for (var i = 0; i < n; i++) (function (i) {
      later(function () {
        if (Array.isArray(c.offset) && claude && claude.base) { var b = claude.base; photoCam.position.set(b.x + +c.offset[0], b.y + +c.offset[1], b.z + +c.offset[2]); photoCam.lookAt(b.x, b.y + (c.look_y != null ? +c.look_y : 0.8), b.z); }
        else if (Array.isArray(c.from)) { photoCam.position.set(+c.from[0], +c.from[1], +c.from[2]); var at = Array.isArray(c.at) ? c.at : [0, 1.5, 0]; photoCam.lookAt(+at[0], +at[1], +at[2]); }
        else { var hp = headPose(); photoCam.position.copy(hp.pos); photoCam.quaternion.copy(hp.quat); }
        photoCam.updateMatrixWorld();
        var img = snapshot(photoCam, w, Math.round(w * 9 / 16), 0.8);
        if (img) { try { var pr = ctx.assets.put('holodeck/film-' + i + '.jpg', img); if (pr && pr.catch) pr.catch(function () { }); } catch (e) { } }
        frames.push({ i: i, t: new Date().toISOString() });
        if (i === n - 1) later(function () { try { ctx.assets.put('holodeck/film.json', JSON.stringify({ seq: c.seq, follow: c.follow || null, frames: frames }, null, 1)); } catch (e) { } }, 800);   // (the frames' times and what the one it follows was doing)
      }, i * every);
    })(i);
  }
  function lookForClaude(c) {
    var hp = headPose(), dir = viewMode === 'director' && !xrOn();
    photoCam.position.copy(hp.pos); photoCam.quaternion.copy(hp.quat);
    if (c && Array.isArray(c.from)) {                // Claude's own viewpoint: "from" [x, y, z], "at" [x, y, z]
      photoCam.position.set(+c.from[0], +c.from[1], +c.from[2]); var at = Array.isArray(c.at) ? c.at : [0, 1.5, 0];
      photoCam.lookAt(+at[0], +at[1], +at[2]); dir = false;
    }
    photoCam.updateMatrixWorld();
    var lt0 = performance.now(), w = Math.max(320, Math.min(1920, (c && +c.width) || 1280)), img = snapshot(dir ? director.cam : photoCam, w, Math.round(w * 9 / 16), 0.82);
    work("Claude's photo", performance.now() - lt0);
    if (!img) return;
    ctx.assets.put('holodeck/look.jpg', img).then(function () {
      note(presenterName() + ' is looking at what you see');
      ctx.assets.put('holodeck/look.json', JSON.stringify({ t: new Date().toISOString(), seq: c && c.seq, world: world ? world.slug : null, view: dir ? 'director' : xrOn() ? 'headset' : 'first-person', errors: frameErrs, pad: { msgs: GP.n || 0, age_ms: GP.rawAt ? Math.round(performance.now() - GP.rawAt) : null, menu: !!menu.open, last_press: GP.lastPress || null, pads: (GP.raw || []).map(function (p) { return { id: p.id, index: p.index, mapping: p.mapping, picked: p === GP.pad, buttons: (p.buttons || []).length, down: (p.buttons || []).map(function (b, i) { return b && (b.pressed || b.value > 0.5) ? i : -1; }).filter(function (i) { return i >= 0; }), axes: (p.axes || []).map(function (a) { return +(+a).toFixed(2); }) }; }) }, mic: !!micOn, sound: { context: audioCx ? audioCx.state : null, gate: gateOpen, on: soundsOn }, calls: Object.keys(voice.pcs).map(function (k) { var v = voice.pcs[k], tr = v.tr && v.tr.sender && v.tr.sender.track, M = voice.mix; return { who: voiceName(v), state: v.state, sending: tr ? { kind: tr.kind, state: tr.readyState, enabled: tr.enabled, isMix: !!(M && M.dst.stream.getAudioTracks()[0] === tr) } : null, dir: v.tr ? v.tr.currentDirection || v.tr.direction : null, stats: v.stat || null }; }),
        eye: r3(hp.pos.toArray()), forward: r3(hp.fwd.toArray()), you: r3(rig.position.toArray()), people: (function () { try { return peopleHere(); } catch (e) { return null; } })(), assistant: (function () { try { var c = claude, P = c.prep, f = c.def && c.def.avatar, T = f && rigTs[f]; return { pos: r3(c.base.toArray()), spot: c.spot ? r3(c.spot.toArray()) : null, rig: c.rig ? c.rig.file : null, next: !!c.rigNext, waiting: !!c.rigWaiting, swap: !!c.bodySwap, fade: c.fade, prep: P ? { file: P.file, i: P.i, n: P.keys ? P.keys.length : null, compiling: !!P.compiling, done: !!P.done } : null, tpl: T ? { loaded: !!T.gltf, loading: !!T.loading, failed: !!T.failed } : null, clips: Object.keys(anim.lib).length, face: c.rig ? { on: !!c.rig.face, keys: !!(c.rig.tpl && c.rig.tpl.faceKeys), s: c.face ? { jaw: +(c.face.jaw || 0).toFixed(3), smile: +(c.face.smile || 0).toFixed(3), lv: c.face.lv == null ? null : +c.face.lv.toFixed(3), talk: c.face.talk, log: c.face.log || null } : null, infl: c.rig.face && c.rig.face.F.morphTargetInfluences ? c.rig.face.F.morphTargetInfluences.map(function (x) { return +x.toFixed(3); }) : null } : null, body: c.rig && c.rig.dbg ? c.rig.dbg : null, trace: c.rig && c.rig.trace ? c.rig.trace.slice(-90) : null, path: (c.ptrace || []).slice(-90), voice: { asked: String((c.def && c.def.voice) || ''), neural: claudeTTSVoice(), hasVoiceApi: !!ctx.voice, guest: !!GUEST, st: tts.st, device: tts.device || null, err: tts.err || null, styles: Object.keys(tts.styles), made: tts.made || 0, played: tts.played || 0, plays: tts.plays || 0, fellBack: tts.fellBack || 0, last: tts.last || null, lastErr: tts.lastErr || null } }; } catch (e) { return String(e); } })(), walk: { mode: editMode ? 'editor' : 'player', flying: flying(), vy: +walk.vy.toFixed(2), fall: +walk.fall.toFixed(2), climbing: !!walk.climb, surfaces: (walk.meshes || []).length }, pointing: (function () { var h = hands.right || hands.left; return h && h.hit && h.hit.point ? r3(h.hit.point.toArray()) : (mouseHit && mouseHit.point ? r3(mouseHit.point.toArray()) : null); })() }, null, 1));
    }, function (e) { note('Could not save the picture for ' + presenterName() + ': ' + (e && e.message || e)); });
  }
  // a change to the world's file alone (its cover, its name): what you moved and did not save stays unsaved
  function patchWorld(fields, what) {
    if (!world || !canSave()) return Promise.resolve(false);
    var w = world, doc = Object.assign({}, sceneDef, fields, { updated: new Date().toISOString() });
    return ctx.assets.put(w.file, JSON.stringify(doc)).then(function () {
      if (w === world) sceneDef = doc;
      if (what) note(what);
      return true;
    }, function (e) { note('Not saved: ' + (e && e.message || e)); return false; });
  }
  function renameWorld(name) {
    if (!world || !name) return;
    world.name = String(name).slice(0, 60); updateWorldUi();
    patchWorld({ name: world.name }, 'This world is called ' + world.name + ' now');
    sendEvent({ type: 'world-renamed', world: world.slug, name: world.name });
  }
  function directorDoc() {
    var d = Object.assign({}, director.def || {}, { mode: director.mode, pos: r3(director.prop.position.toArray()), fov: director.cam.fov });
    if (director.mode === 'fixed') { delete d.target; d.quat = r3(director.prop.quaternion.toArray()); } else delete d.quat;
    return d;
  }
  var saving = false;
  function saveWorld() {
    if (!world || saving || !canSave()) return Promise.resolve(false);
    var w = world, now = new Date().toISOString(), runaway = [];
    var objs = objList.filter(function (o) { return !o.local; }).map(function (o) {
      var e = new THREE.Euler().setFromQuaternion(o.root.quaternion, 'XYZ');
      var out = Object.assign({}, o.entry);
      delete out.at; delete out.offset; delete out.yaw; delete out.static;
      out.id = o.id; out.model = o.entry.model || o.modelName;
      out.pos = r3(baseOf(o).toArray()); out.rot = [e.x, e.y, e.z].map(function (v) { return Math.round(v / C.DEG * 10) / 10; });
      out.scale = +o.scale.toFixed(4); out.dynamic = o.dynamic;
      // (fallen through everything or flown off: more than 25 m from where the file has it, or 10 m below it. That is not
      // a move anyone meant: the file keeps it where it was)
      var was = (sceneDef.objects || []).filter(function (x) { return x && x.id === o.id; })[0];
      if (was && Array.isArray(was.pos) && (Math.hypot(out.pos[0] - was.pos[0], out.pos[1] - was.pos[1], out.pos[2] - was.pos[2]) > 25 || out.pos[1] < was.pos[1] - 10)) {
        note(o.id + ' is far from its place (it fell or flew off): the world keeps it where it was'); runaway.push(o.id);
        return Object.assign({}, was);
      }
      return out;
    });
    var doc = Object.assign({}, sceneDef, {
      kind: 'esasim.world/1', name: w.name, updated: now, objects: objs,
      pins: markerList.map(function (m) { return { label: m.label, pos: r3(m.pos) }; }),
      director: directorDoc(),
      spawn: SHARE && sceneDef.spawn ? sceneDef.spawn : { pos: r3([rig.position.x, 0, rig.position.z]), yaw: Math.round((rig.rotation.y + look.yaw) / C.DEG) }   // (a visitor's save keeps where the owner starts)
    });
    if (!doc.created) doc.created = now;
    var thumb = sceneDef.cover === 'photo' && sceneDef.thumb ? sceneDef.thumb : snapshot(); if (thumb) doc.thumb = thumb;   // (a photo you took stays the cover)
    // what the world now is: the file read back must not move anything
    objList.forEach(function (o) { var ent = objs.filter(function (x) { return x.id === o.id; })[0]; if (ent) { o.entry = ent; o.placeKey = placementKey(ent); o.dynKey = JSON.stringify([ent.dynamic, ent.static]); } });
    lastPinsKey = JSON.stringify(doc.pins); lastDirectorKey = JSON.stringify(doc.director);
    saving = true; note('Saving ' + w.name + '…');
    // the file as it was, kept first: worlds/<world>/backups/scene-0..9.json, the oldest written over (a bad save can be undone)
    var lw = localWorld(), keep = Promise.resolve();
    if (sceneDef && (sceneDef.objects || []).length) {
      lw.bk = ((+lw.bk || 0) + 1) % 10;
      var old = Object.assign({}, sceneDef, { backup_of: sceneDef.updated || null, backup_at: now }); delete old.thumb;
      keep = ctx.assets.put(w.file.replace(/scene\.json$/, 'backups/scene-' + lw.bk + '.json'), JSON.stringify(old)).catch(function () { });
    }
    if (runaway.length) objList.forEach(function (o) { if (runaway.indexOf(o.id) >= 0) { var ent = objs.filter(function (x) { return x.id === o.id; })[0]; var pl = entryPlacement(ent); placeObject(o, pl.base, pl.q, pl.s); o.dynamic = !!ent.dynamic; if (!o.dynamic) setKinematic(o); } });   // (and back where it belongs, here too)
    return keep.then(function () { return ctx.assets.put(w.file, JSON.stringify(doc)); }).then(function () {
      saving = false;
      if (w === world) { sceneDef = doc; dirty = false; updateWorldUi(); }
      note(w.name + ' saved'); sendEvent({ type: 'world-saved', world: w.slug, name: w.name, objects: objs.length, pins: doc.pins.length });
      return true;
    }, function (e) { saving = false; note('Not saved: ' + (e && e.message || e)); return false; });
  }
  function newWorldAsk() {                      // New world while in one: save it first if it changed
    if (!world || !dirty) { newWorld(); return; }
    showMenu('Make a new world?', [
      { label: 'Save ' + world.name + ', then make it', meta: 'Keep this world as it is now', action: function () { saveWorld().then(function (ok) { if (ok) newWorld(); }); } },
      { label: 'Make it without saving', meta: 'The changes to ' + world.name + ' since the last save are dropped', action: function () { if (world) delete saved.worlds[world.slug]; newWorld(); } },
      { label: 'Stay here', meta: '', action: hideMenu }
    ], 'list', 'You have changes in ' + world.name + ' that are not saved', 'leave');
  }
  function leaveWorld() {
    if (GUEST) return;
    if (!world) { enterLobby(); return; }
    if (!dirty) { enterLobby(); return; }
    showMenu('Leave ' + world.name + '?', [
      { label: 'Save and leave', meta: 'Keep the world as it is now', action: function () { saveWorld().then(function (ok) { if (ok) enterLobby(); }); } },
      { label: 'Leave without saving', meta: 'The changes since the last save are dropped', action: function () { if (world) delete saved.worlds[world.slug]; enterLobby(); } },
      { label: 'Stay here', meta: '', action: hideMenu }
    ], 'list', 'You have changes that are not saved', 'leave');
  }

  // ---------------------------------------------------------------- Claude drives the view: holodeck/control.json
  // { "seq": 3, "t": "<ISO time>", "do": "open" | "lobby" | "new" | "save" | "rename", "world": "<slug or name>",
  //   "name": "<a new world's name, or the new name>", "discard": false }
  // Each new seq is done once (commands older than 10 minutes are skipped: they were meant for another time). A world
  // with unsaved changes is saved before another one opens, unless "discard": true.
  var CONTROL_FILE = 'holodeck/control.json', controlId = null;
  function checkControl() {
    if (GUEST || hostStandby()) return;
    var a = ctx.assets.find(CONTROL_FILE);
    if (!a || a.id === controlId) return;
    controlId = a.id;
    ctx.assets.json(a).then(function (d) {
      if (!d || !(+d.seq > (saved.controlSeq || 0))) return;
      saved.controlSeq = +d.seq; saveSoon();
      if (d.t && Date.now() - Date.parse(d.t) > 10 * 60 * 1000) { note('An old command from ' + presenterName() + ' was skipped'); return; }
      runControl(d);
    }, function (e) { note(presenterName() + '\'s command: ' + (e && e.message || e)); });
  }
  function findWorld(w) {
    var k = String(w || '').toLowerCase();
    return worldsCache.filter(function (x) { return x.slug === k; })[0] || worldsCache.filter(function (x) { return String(x.name).toLowerCase() === k; })[0] || null;
  }
  function thenLeave(d, go) {                    // unsaved changes here: saved first (or dropped when asked)
    if (world && dirty && !d.discard) { saveWorld().then(function (ok) { if (ok) go(); else note(presenterName() + '\'s command waits: this world could not be saved'); }); return; }
    if (world && dirty && d.discard) delete saved.worlds[world.slug];
    go();
  }
  function runControl(d) {
    var what = String(d.do || '').toLowerCase();
    sendEvent({ type: 'command', do: what, world: d.world || null, seq: d.seq });
    if (what === 'open') {
      refreshWorldList(true).then(function () {
        var w = findWorld(d.world);
        if (!w) { note(presenterName() + ' asked to open ' + d.world + ', which is not there'); return; }
        if (world && world.slug === w.slug) { hideMenu(); note('Already in ' + w.name); return; }
        note(presenterName() + ' is opening ' + w.name);
        thenLeave(d, function () { openWorld(w.slug, w.name); });
      });
    } else if (what === 'lobby') { note(presenterName() + ' is taking you to the lobby'); thenLeave(d, enterLobby); }
    else if (what === 'new') { note(presenterName() + ' is making ' + (d.name || 'a new world')); thenLeave(d, function () { newWorld(d.name || null); }); }
    else if (what === 'save') { if (world) saveWorld(); }
    else if (what === 'rename') {
      var wslug = d.world ? String(d.world).toLowerCase() : null;
      if (wslug && (!world || (world.slug !== wslug && String(world.name).toLowerCase() !== wslug))) {   // another world (or one not known yet): its file only, never this one
        refreshWorldList(true).then(function () {
          var w = findWorld(d.world); if (!w || !d.name) return;
          var a = ctx.assets.find('worlds/' + w.slug + '/scene.json'); if (!a) return;
          ctx.assets.json(a).then(function (doc) { doc.name = String(d.name).slice(0, 60); doc.updated = new Date().toISOString(); return ctx.assets.put(a.name, JSON.stringify(doc)); }).then(function () { note(w.name + ' is called ' + d.name + ' now'); refreshWorldList(true); });
        });
        return;
      }
      renameWorld(d.name);
    }
    else if (what === 'photo') { note(presenterName() + ' takes a photo of what you see'); takePhoto('claude'); }
    else if (what === 'look') lookForClaude(d);
    else if (what === 'film') filmForClaude(d);
    else if (what === 'clear-pins') { clearMarkers(); note('All pins removed'); }
    else if (what === 'invite') { note(presenterName() + ' is making a guest link'); invite('claude'); }
    else note('Unknown command from ' + presenterName() + ': ' + what);
  }
  on('assets', checkControl);

  // ---------------------------------------------------------------- the menu: a panel in front of you in VR, cards on the page
  var MENU_W = 1280, MENU_H = 800, PER_PAGE = 6;
  var menuCanvas = document.createElement('canvas'); menuCanvas.width = MENU_W; menuCanvas.height = MENU_H;
  var menuTex = new THREE.CanvasTexture(menuCanvas); if (THREE.SRGBColorSpace) menuTex.colorSpace = THREE.SRGBColorSpace;
  var menuMesh = new THREE.Mesh(new THREE.PlaneGeometry(1.6, 1.0), new THREE.MeshBasicMaterial({ map: menuTex, transparent: true, toneMapped: false, side: THREE.DoubleSide, depthTest: false }));
  menuMesh.userData.ui = 'menu'; menuMesh.visible = false; menuMesh.renderOrder = 30; menuMesh.layers.enableAll(); scene.add(menuMesh);
  var menuHtml = document.createElement('div'); menuHtml.className = 'vr-menu'; el.appendChild(menuHtml);
  var menu = { open: false, kind: null, title: '', sub: '', items: [], layout: 'grid', page: 0, hover: -1, rects: [], imgs: {}, placeIn: 0, shownHtml: null };
  function showMenu(title, items, layout, sub, kind, keepPage) {
    menu.open = true; menu.kind = kind || null; menu.title = title; menu.sub = sub || ''; menu.items = items; menu.layout = layout || 'grid';
    if (!keepPage) menu.page = 0;
    menu.page = Math.min(menu.page, Math.max(0, Math.ceil(items.length / PER_PAGE) - 1)); menu.hover = -1;
    if (!keepPage || !menuMesh.visible) placeMenu();
    drawMenu(); drawMenuHtml(); menu.shownHtml = null; refreshPickables();
  }
  function hideMenu() { menu.open = false; menu.kind = null; menuMesh.visible = false; menuHtml.style.display = 'none'; menu.shownHtml = null; el.classList.remove('hl-lobby-on'); }
  function placeMenu() {
    var h = headPose(), f = h.fwd.clone().setY(0); if (f.lengthSq() < 1e-6) f.set(0, 0, -1); f.normalize();
    menuMesh.position.copy(h.pos).addScaledVector(f, 1.6); menuMesh.position.y = Math.max(1.0, h.pos.y - 0.12);
    menuMesh.lookAt(h.pos.x, menuMesh.position.y, h.pos.z);
  }
  function updateMenu() {
    var inVr = xrOn();
    menuMesh.visible = menu.open && inVr;
    var html = menu.open && !inVr;
    if (html !== menu.shownHtml) { menuHtml.style.display = html ? 'flex' : 'none'; menu.shownHtml = html; }
    el.classList.toggle('hl-lobby-on', !!(html && menu.kind === 'lobby'));   // (the worlds page: nothing else of the view shows)
    if (menu.open && inVr && menu.placeIn > 0 && --menu.placeIn === 0) placeMenu();   // (once the headset's pose has come)
  }
  function menuImg(src) {
    if (!src) return null;
    var key = src.length + ':' + src.slice(-40), im = menu.imgs[key];
    if (!im) { im = menu.imgs[key] = new Image(); im.onload = function () { if (menu.open) drawMenu(); }; im.src = src; }
    return im.complete && im.naturalWidth ? im : null;
  }
  function drawMenu() {
    var g = menuCanvas.getContext('2d'); g.clearRect(0, 0, MENU_W, MENU_H);
    g.fillStyle = 'rgba(14,16,24,.94)'; roundRect(g, 0, 0, MENU_W, MENU_H, 40); g.fill();
    g.strokeStyle = '#39415c'; g.lineWidth = 3; g.stroke();
    g.fillStyle = '#e8ebf2'; g.font = 'bold 46px system-ui,sans-serif'; g.textAlign = 'left'; g.fillText(menu.title, 56, 84);
    g.fillStyle = '#9aa3b8'; g.font = '28px system-ui,sans-serif'; g.fillText(menu.sub, 56, 126);
    menu.rects = [];
    if (menu.layout === 'list') {
      menu.items.forEach(function (it, i) {
        var r = { x: 240, y: 190 + i * 150, w: 800, h: 120, i: i }; menu.rects.push(r);
        g.fillStyle = menu.hover === i ? '#2f4ae0' : '#20263a'; roundRect(g, r.x, r.y, r.w, r.h, 24); g.fill();
        g.fillStyle = '#fff'; g.font = 'bold 38px system-ui,sans-serif'; g.fillText(it.label, r.x + 36, r.y + (it.meta ? 54 : 72));
        if (it.meta) { g.fillStyle = menu.hover === i ? '#dfe5ff' : '#9aa3b8'; g.font = '26px system-ui,sans-serif'; g.fillText(it.meta, r.x + 36, r.y + 94); }
      });
    } else {
      var pages = Math.max(1, Math.ceil(menu.items.length / PER_PAGE)), start = menu.page * PER_PAGE;
      menu.items.slice(start, start + PER_PAGE).forEach(function (it, k) {
        var i = start + k, col = k % 3, row = Math.floor(k / 3), r = { x: 56 + col * 398, y: 160 + row * 290, w: 372, h: 270, i: i };
        menu.rects.push(r);
        var hov = menu.hover === i;
        g.fillStyle = hov ? '#26305a' : '#1b2133'; roundRect(g, r.x, r.y, r.w, r.h, 22); g.fill();
        g.strokeStyle = hov ? '#4f68ff' : '#39415c'; g.lineWidth = hov ? 5 : 2; g.stroke();
        g.save(); roundRect(g, r.x, r.y, r.w, 190, 22); g.clip();
        var im = menuImg(it.thumb);
        if (im) g.drawImage(im, r.x, r.y, r.w, 210);
        else { g.fillStyle = it.kind === 'new' ? '#24306a' : '#2a3146'; g.fillRect(r.x, r.y, r.w, 210); g.fillStyle = '#9fb0ff'; g.font = 'bold 96px system-ui,sans-serif'; g.textAlign = 'center'; g.fillText(it.kind === 'new' ? '+' : String(it.label || '?').charAt(0).toUpperCase(), r.x + r.w / 2, r.y + 130); g.textAlign = 'left'; }
        g.restore();
        g.fillStyle = '#fff'; g.font = 'bold 32px system-ui,sans-serif'; g.fillText(String(it.label).slice(0, 20), r.x + 20, r.y + 226);
        g.fillStyle = '#9aa3b8'; g.font = '22px system-ui,sans-serif'; g.fillText(String(it.meta || '').slice(0, 34), r.x + 20, r.y + 255);
      });
      if (pages > 1) {
        [['prev', '◀', 56], ['next', '▶', MENU_W - 56 - 140]].forEach(function (b) {
          var r = { x: b[2], y: 738, w: 140, h: 50, nav: b[0] }; menu.rects.push(r);
          g.fillStyle = '#2a3250'; roundRect(g, r.x, r.y, r.w, r.h, 16); g.fill();
          g.fillStyle = '#fff'; g.font = 'bold 30px system-ui,sans-serif'; g.textAlign = 'center'; g.fillText(b[1], r.x + r.w / 2, r.y + 36); g.textAlign = 'left';
        });
        g.fillStyle = '#9aa3b8'; g.font = '26px system-ui,sans-serif'; g.textAlign = 'center'; g.fillText((menu.page + 1) + ' / ' + pages, MENU_W / 2, 772); g.textAlign = 'left';
      }
    }
    menuTex.needsUpdate = true;
  }
  function drawMenuHtml() {
    if (menu.kind === 'lobby') { drawLobbyPage(); return; }   // (the lobby: a page of its own)
    menuHtml.classList.remove('vr-lobby'); if (lobbyUi) lobbyUi.root = null;
    menuHtml.innerHTML = '';
    var box = document.createElement('div'); box.className = 'vr-menu-box';
    var h = document.createElement('h2'); h.textContent = menu.title; box.appendChild(h);
    var p = document.createElement('p'); p.textContent = menu.sub; box.appendChild(p);
    var list = document.createElement('div'); list.className = menu.layout === 'grid' ? 'vr-cards' : 'vr-list';
    menu.items.forEach(function (it) {
      var b = document.createElement('button'); b.className = 'vr-card';
      if (menu.layout === 'grid') {
        var th = document.createElement('div'); th.className = 'th';
        if (it.thumb) th.style.backgroundImage = 'url("' + it.thumb + '")'; else th.textContent = it.kind === 'new' ? '+' : it.kind === 'vr' ? 'VR' : String(it.label || '?').charAt(0).toUpperCase();
        if (it.kind === 'vr') b.style.borderColor = '#4f68ff';
        b.appendChild(th);
      }
      var t = document.createElement('b'); t.textContent = it.label; b.appendChild(t);
      var m = document.createElement('small'); m.textContent = it.meta || ''; b.appendChild(m);
      b.onclick = function () { it.action(); };
      list.appendChild(b);
    });
    box.appendChild(list); menuHtml.appendChild(box);
  }
  // ---- the lobby as a page (not in VR): a search box, filters, a sort, and the cards of all your worlds
  var lobbyUi = { q: '', filter: 'all', sort: 'order', root: null, grid: null, count: null, chips: null, acts: null };
  // the Holodeck lettering (Orbitron, SIL Open Font License: fonts/Orbitron-OFL.txt), from the project's assets
  function holoFont() {
    if (holoFont.done) return; holoFont.done = true;
    if (typeof FontFace === 'undefined' || !document.fonts) return;
    [['fonts/orbitron-900.woff2', '900'], ['fonts/orbitron-600.woff2', '600']].forEach(function (f) {
      var a = ctx.assets.find(f[0]); if (!a) return;
      ctx.assets.buffer(a).then(function (buf) { var ff = new FontFace('Holo', buf, { weight: f[1] }); return ff.load().then(function () { document.fonts.add(ff); }); }).catch(function () { });
    });
  }
  function lobbyStyle() {
    holoFont();
    if (lobbyStyle.done) return; lobbyStyle.done = true;   // (once per engine version: a new version replaces the former one's style)
    var old0 = document.getElementById('holo-lobby-css'); if (old0 && old0.parentNode) old0.parentNode.removeChild(old0);
    var st = document.createElement('style'); st.id = 'holo-lobby-css';
    st.textContent = [
      '.vr-menu.vr-lobby{inset:0;z-index:50;align-items:flex-start;justify-content:center;background:radial-gradient(ellipse at 50% -10%,#1d2740,#0a0d16 70%)}',
      '.hl-lobby-on .vr-bar,.hl-lobby-on .vr-tr,.hl-lobby-on .vr-tab,.hl-lobby-on .vr-stat,.hl-lobby-on .hl-side{visibility:hidden !important}',
      '.hl-page{width:100%;max-width:1240px;box-sizing:border-box;margin:0 auto;padding:28px 32px 40px;color:#e8ebf2;font:14px Inter,system-ui,sans-serif}',
      '.hl-top{display:flex;align-items:flex-end;justify-content:space-between;gap:16px;margin-bottom:18px}.hl-acts{display:flex;gap:10px}',
      '.hl-top h1{margin:0;font-size:28px;font-weight:700;letter-spacing:-.01em}.hl-top .sub{color:#8f98ad;margin-top:4px}',
      '.hl-btn{border:0;border-radius:10px;padding:10px 16px;font:600 12.5px Holo,Orbitron,Inter,system-ui,sans-serif;letter-spacing:.06em;text-transform:uppercase;cursor:pointer;background:#2f4ae0;color:#fff}.hl-btn:hover{background:#3d58f0}',
      '.hl-btn.ghost{background:#1d2335;color:#dfe5ff;border:1px solid #39415c}.hl-btn.ghost:hover{border-color:#4f68ff}',
      '.hl-bar{display:flex;flex-wrap:wrap;align-items:center;gap:10px;margin-bottom:22px}.hl-chips{display:flex;flex-wrap:wrap;gap:8px}',
      '.hl-search{flex:1 1 280px;display:flex;align-items:center;gap:8px;background:#141927;border:1px solid #2c3450;border-radius:10px;padding:0 12px;color:#c9d1e3}.hl-search:focus-within{border-color:#4f68ff}',
      '.hl-search input{flex:1;min-width:0;background:transparent;border:0;outline:0;color:#e8ebf2;font:14px Inter,system-ui,sans-serif;padding:11px 0}.hl-search svg{flex:none;opacity:.6}',
      '.hl-chip{border:1px solid #2c3450;background:#141927;color:#c9d1e3;border-radius:999px;padding:7px 14px;font:13px Inter,system-ui,sans-serif;cursor:pointer}.hl-chip:hover{border-color:#4f68ff}',
      '.hl-chip.on{background:#2f4ae0;border-color:#2f4ae0;color:#fff}.hl-chip i{font-style:normal;opacity:.7;margin-left:6px}',
      '.hl-sort{background:#141927;border:1px solid #2c3450;color:#c9d1e3;border-radius:10px;padding:9px 10px;font:13px Inter,system-ui,sans-serif;cursor:pointer}',
      '.hl-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:18px}',
      '.hl-card{position:relative;background:#151a28;border:1px solid #262e45;border-radius:14px;overflow:hidden;cursor:pointer;text-align:left;color:inherit;font:inherit;padding:0;transition:transform .15s,border-color .15s,box-shadow .15s}',
      '.hl-card:hover,.hl-card:focus-visible{transform:translateY(-3px);border-color:rgba(140,220,255,.45);box-shadow:0 0 0 1px rgba(120,215,255,.18),0 0 18px rgba(80,195,255,.45),0 0 46px rgba(50,140,255,.28),0 14px 30px rgba(0,0,0,.45);outline:0}',
      '.hl-card .th{aspect-ratio:16/10;background:#222a40 center/cover no-repeat;display:flex;align-items:center;justify-content:center;font-size:48px;font-weight:700;color:#7f93e8}',
      '.hl-card .bd{padding:12px 14px 14px}.hl-card b{display:block;font:600 14px Holo,Orbitron,Inter,system-ui,sans-serif;letter-spacing:.04em;margin-bottom:6px}.hl-card small{color:#8f98ad;font-size:12.5px}',
      '.hl-card .tag{position:absolute;top:10px;left:10px;background:rgba(10,13,22,.82);color:#cfe0ff;border:1px solid #3b4b7a;border-radius:999px;padding:3px 9px;font-size:11.5px;font-weight:600}',
      '.hl-card.new .th{background:#11151f;color:#9fb0ff;font-weight:400}.hl-card.new{border-style:dashed}',
      '.hl-empty{color:#8f98ad;padding:40px 0;text-align:center;grid-column:1/-1}',
      '.hl-card .sh{position:absolute;top:10px;right:10px;background:rgba(10,13,22,.82);color:#dfe5ff;border:1px solid #3b4b7a;border-radius:999px;padding:4px 11px;font-size:12px;font-weight:600;opacity:.95;transition:opacity .15s,background .15s}',
      '.hl-card:hover .sh,.hl-card:focus-visible .sh{opacity:1}.hl-card .sh:hover{border-color:#4f68ff;background:#2f4ae0;color:#fff}',
      '.hl-card.off{cursor:default;opacity:.55}.hl-card.off:hover{transform:none;box-shadow:none;border-color:#262e45}',
      '.hl-sec{margin:38px 0 14px;font:600 16px Holo,Orbitron,Inter,system-ui,sans-serif;letter-spacing:.08em;text-transform:uppercase;color:#e3f4ff}.hl-sec small{font:400 13px Inter,system-ui,sans-serif;letter-spacing:0;text-transform:none;color:#8f98ad;margin-left:12px}',
      '.hl-dlg{position:fixed;inset:0;z-index:60;background:rgba(5,7,12,.72);display:flex;align-items:flex-start;justify-content:center;padding-top:9vh}',
      '.hl-dbox{width:min(580px,92vw);max-height:78vh;overflow:auto;box-sizing:border-box;background:#151a28;border:1px solid #2c3450;border-radius:14px;padding:20px 22px;color:#e8ebf2;font:14px Inter,system-ui,sans-serif;box-shadow:0 20px 60px rgba(0,0,0,.6)}',
      '.hl-dbox h3{margin:0 0 6px;font-size:18px}.hl-dbox p{margin:0 0 14px;color:#8f98ad;line-height:1.45}.hl-row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}',
      '.hl-dbox input[type=text]{flex:1 1 240px;min-width:0;background:#0f1320;border:1px solid #2c3450;border-radius:9px;color:#e8ebf2;padding:10px 11px;font:14px Inter,system-ui,sans-serif;outline:0}.hl-dbox input[type=text]:focus{border-color:#4f68ff}',
      '.hl-perm{display:inline-flex;gap:6px;align-items:center;color:#c9d1e3;font-size:13px;margin-right:14px;cursor:pointer}',
      '.hl-sl{margin-top:14px;border-top:1px solid #262e45}.hl-si{padding:12px 0;border-bottom:1px solid #262e45}.hl-si b{display:block}.hl-si small{color:#8f98ad}',
      '.hl-mini{border:1px solid #39415c;background:#1d2335;color:#dfe5ff;border-radius:8px;padding:5px 10px;font:12.5px Inter,system-ui,sans-serif;cursor:pointer}.hl-mini:hover{border-color:#4f68ff}.hl-mini.red{border-color:#7a3340;color:#ffc9d0}',
      '.hl-err{color:#ff9aa8;min-height:18px;margin-top:8px;font-size:13px}',
      '.hl-hero{text-align:center;margin:22px 0 34px}.hl-hero h1{margin:0 0 6px;font:900 58px/1.1 Holo,Orbitron,Inter,system-ui,sans-serif;letter-spacing:.07em;text-transform:uppercase;background:linear-gradient(180deg,#ffffff 0%,#e4f8ff 36%,#8adcff 56%,#3a9be0 78%,#9fe3ff 100%);-webkit-background-clip:text;background-clip:text;color:transparent;filter:drop-shadow(0 0 8px rgba(90,205,255,.6)) drop-shadow(0 0 26px rgba(40,140,255,.35))}',
      '.hl-tag{font:600 12.5px Holo,Orbitron,Inter,system-ui,sans-serif;letter-spacing:.2em;text-transform:uppercase;color:#c7ecff;text-shadow:0 0 8px rgba(90,205,255,.55);margin:0 0 22px}',
      '.hl-hero .hl-search{max-width:640px;margin:0 auto;padding:2px 14px;border-radius:12px}.hl-hero .hl-search input{font-size:15px;padding:12px 0}.hl-hero .sub{color:#8f98ad;margin-top:12px;font-size:13.5px}',
      '.hl-sech{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:12px;margin-bottom:16px}.hl-sech .hl-sec{margin:0}.hl-tools{display:flex;flex-wrap:wrap;align-items:center;gap:10px}',
      '.hl-acc{display:flex;align-items:center;gap:6px;margin-top:8px;font-size:12px;color:#9fb6ff}.hl-acc svg{flex:none}.hl-acc.paused{color:#8f98ad}',
      '.hl-rights{display:flex;gap:6px;margin-top:9px}.hl-right{display:inline-flex;align-items:center;justify-content:center;width:26px;height:26px;border-radius:8px;background:#1f2a48;color:#cfe0ff;border:1px solid #33447a}',
      '.hl-right.no{background:transparent;color:#4b5470;border-color:#262e45}',
      '.hl-page{position:relative}.hl-snd{position:absolute;top:24px;right:32px;width:40px;height:40px;border-radius:12px;border:1px solid #2c3450;background:#141927;color:#dfe9ff;display:flex;align-items:center;justify-content:center;cursor:pointer;padding:0;transition:box-shadow .15s,border-color .15s}',
      '.hl-snd:hover{box-shadow:0 0 14px rgba(80,195,255,.45);border-color:rgba(140,220,255,.45)}.hl-snd.off{color:#ff6b6b;border-color:#6a2a30}',
      '.hl-btn{font:600 14px Inter,system-ui,sans-serif;letter-spacing:0;text-transform:none}.hl-card b{font:600 16px Inter,system-ui,sans-serif;letter-spacing:0}',
      '.hl-sec{font:700 19px Inter,system-ui,sans-serif;letter-spacing:0;text-transform:none;color:#e8ebf2}.hl-tag{font:600 12.5px Inter,system-ui,sans-serif}',
      '.hl-btn,.hl-sort,.hl-mini,.hl-search,.hl-hero .hl-search,.hl-snd,.hl-dbox input[type=text]{border-radius:999px}.hl-search,.hl-hero .hl-search{padding-left:18px;padding-right:18px}.hl-sort{padding-left:14px;padding-right:10px}'
    ].join('');
    document.head.appendChild(st);
  }
  function drawLobbyPage() {
    lobbyStyle(); menuHtml.classList.add('vr-lobby');
    if (!xrOn()) { menuHtml.style.display = 'flex'; menu.shownHtml = true; el.classList.add('hl-lobby-on'); }   // (at once: not a frame of the 3D view before it, nor its bars and tabs)
    try { chatBox.classList.add('hl-side'); ppl.classList.add('hl-side'); } catch (e) { }
    var L = lobbyUi;
    if (!L.root || L.root.parentNode !== menuHtml) {
      menuHtml.innerHTML = '';
      var pg = document.createElement('div'); pg.className = 'hl-page';
      // Holodeck, the search under it (both centred); then your worlds (filters, sort, New world) and the worlds shared with you
      pg.innerHTML = '<button class="hl-snd" type="button" aria-label="Sounds"></button><div class="hl-hero"><h1>Holodeck</h1><div class="hl-tag">Collaborative VR environment with AI</div><label class="hl-search"><svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/></svg>' +
        '<input type="search" placeholder="Search worlds" aria-label="Search worlds"></label><div class="sub hl-ro" style="display:none"></div></div>' +
        '<div class="hl-mine"><div class="hl-sech"><div class="hl-sec"><span class="hl-mt">Your worlds</span><small class="hl-cnt"></small></div><div class="hl-tools"><div class="hl-chips"></div>' +
        '<select class="hl-sort" aria-label="Sort the worlds"><option value="order">World order</option><option value="visited">Last visited first</option><option value="saved">Recently saved</option><option value="name">Name A\u2013Z</option><option value="objects">Most objects</option></select><div class="hl-acts"></div></div></div>' +
        '<div class="hl-grid"></div></div><div class="hl-own" style="display:none"></div><div class="hl-shared"></div>';
      menuHtml.appendChild(pg);
      ['pointerdown', 'wheel', 'keydown', 'keyup'].forEach(function (t) { pg.addEventListener(t, function (e) { e.stopPropagation(); }); });
      L.root = pg; L.grid = pg.querySelector('.hl-grid'); L.count = pg.querySelector('.hl-cnt'); L.mine = pg.querySelector('.hl-mine'); L.ro = pg.querySelector('.hl-ro'); L.snd = pg.querySelector('.hl-snd'); L.own = pg.querySelector('.hl-own');
      L.snd.onclick = function () { toggleSounds(); sndBtnDraw(); uiSound('click'); }; L.chips = pg.querySelector('.hl-chips'); L.acts = pg.querySelector('.hl-acts'); L.shared = pg.querySelector('.hl-shared');
      var inp = pg.querySelector('input'); inp.value = L.q;
      inp.oninput = function () { L.q = inp.value; lobbyGrid(); };
      inp.onkeydown = function (e) { if (e.key === 'Enter') { var f = L.root.querySelector('.hl-card:not(.new):not(.off)'); if (f) f.click(); } else if (e.key === 'Escape') { inp.value = ''; L.q = ''; lobbyGrid(); } };
      var so = pg.querySelector('select'); so.value = L.sort; so.onchange = function () { L.sort = so.value; lobbyGrid(); };
    }
    // a read-only visitor (a demo of someone else's Holodeck): not their worlds to open, make or share; only the ones shared with them
    var ro = readOnly();
    L.ro.style.display = ro ? '' : 'none'; L.root.querySelector('.hl-mt').textContent = ro ? 'Demo worlds' : 'Your worlds';   // (read-only: its worlds, to explore; no new world, no sharing)
    L.ro.textContent = ro ? 'A read-only Holodeck: explore its worlds. Press \u201cClone into my workspace\u201d at the top of the page to get your own, and build worlds with your AI Assistant.' : '';
    L.acts.innerHTML = '';
    if (headset && !xrOn()) { var vb = document.createElement('button'); vb.className = 'hl-btn ghost'; vb.textContent = 'Enter VR'; vb.title = 'Headset found: pick or make a world in VR'; vb.onclick = function () { enterVr(); }; L.acts.appendChild(vb); }
    var nb = document.createElement('button'); nb.className = 'hl-btn'; nb.textContent = '+ New world'; nb.title = 'Start from an empty floor'; nb.onclick = function () { newWorld(); }; if (!ro) L.acts.appendChild(nb);
    sndBtnDraw(); lobbyGrid(); sharedLoad(); mySharesLoad();
  }
  // the worlds page's own sounds: a soft tick as the pointer comes over a world, a chime as you open one (made here,
  // no files; off with the sound switch at the top right of the page, the same as the view's)
  function uiSound(kind) {
    if (!soundsOn) return;
    var cx = audioContext(); if (!cx) return;
    if (cx.state === 'suspended') { if (kind === 'hover') return; cx.resume(); }   // (the browser lets sound play after a click)
    try {
      var t0 = cx.currentTime + 0.005, o = cx.createOscillator(), g = cx.createGain(); o.connect(g); g.connect(cx.destination);
      if (kind === 'hover') {
        o.type = 'sine'; o.frequency.setValueAtTime(1500, t0); o.frequency.exponentialRampToValueAtTime(1900, t0 + 0.05);
        g.gain.setValueAtTime(0.0001, t0); g.gain.exponentialRampToValueAtTime(0.035, t0 + 0.008); g.gain.exponentialRampToValueAtTime(0.0001, t0 + 0.07);
        o.start(t0); o.stop(t0 + 0.08); return;
      }
      o.type = 'triangle'; o.frequency.setValueAtTime(520, t0); o.frequency.exponentialRampToValueAtTime(1040, t0 + 0.12);
      g.gain.setValueAtTime(0.0001, t0); g.gain.exponentialRampToValueAtTime(0.09, t0 + 0.015); g.gain.exponentialRampToValueAtTime(0.0001, t0 + 0.28);
      o.start(t0); o.stop(t0 + 0.3);
      var o2 = cx.createOscillator(), g2 = cx.createGain(); o2.connect(g2); g2.connect(cx.destination); o2.type = 'sine'; o2.frequency.setValueAtTime(1560, t0 + 0.06);
      g2.gain.setValueAtTime(0.0001, t0 + 0.06); g2.gain.exponentialRampToValueAtTime(0.04, t0 + 0.08); g2.gain.exponentialRampToValueAtTime(0.0001, t0 + 0.35);
      o2.start(t0 + 0.06); o2.stop(t0 + 0.36);
    } catch (e) { }
  }
  function uiSounds(b) { b.addEventListener('mouseenter', function () { uiSound('hover'); }); b.addEventListener('click', function () { uiSound('click'); }, true); }
  function sndBtnDraw() {
    var b = lobbyUi.snd; if (!b) return;
    b.innerHTML = '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M11 5L6 9H2v6h4l5 4V5z"/>' + (soundsOn ? '<path d="M15.5 8.5a5 5 0 0 1 0 7M19 5a10 10 0 0 1 0 14"/>' : '<path d="M23 9l-6 6M17 9l6 6"/>') + '</svg>';
    b.title = soundsOn ? 'Sounds on: click to turn them off' : 'Sounds off: click to turn them on'; b.classList.toggle('off', !soundsOn);
  }
  function readOnly() { return !GUEST && ctx.editable === false; }
  // someone else's Holodeck opened read-only (a demo): your own worlds are in your own Holodecks; here, their cards
  var ownUi = { list: null, t: 0, busy: false };
  function ownLoad(force) {
    if (typeof ctx.shared !== 'function' || ownUi.busy || (!force && ownUi.list && Date.now() - ownUi.t < 30000)) { ownDraw(); return; }
    ownUi.busy = true;
    ctx.shared({ op: 'mine' }).then(function (r) { ownUi.busy = false; ownUi.t = Date.now(); ownUi.list = r.shares || []; ownDraw(); },
      function () { ownUi.busy = false; ownUi.t = Date.now(); ownUi.list = ownUi.list || []; ownDraw(); });
  }
  function ownDraw() {
    var L = lobbyUi; if (!L.own || !readOnly()) return;
    var list = ownUi.list, q = L.q.trim().toLowerCase();
    L.own.innerHTML = '<div class="hl-sec">Your worlds<small>' + (list ? (list.length ? list.length + (list.length === 1 ? ' world' : ' worlds') + ' in your own Holodeck: open one to go there' : 'in your own Holodeck') : 'Loading\u2026') + '</small></div>';
    if (!list) return;
    var g = document.createElement('div'); g.className = 'hl-grid'; L.own.appendChild(g);
    list.filter(function (w) { return !q || (String(w.world_name) + ' ' + String(w.project)).toLowerCase().indexOf(q) >= 0; }).forEach(function (w) {
      var b = document.createElement('button'); b.className = 'hl-card'; b.title = 'Open ' + w.world_name + ' in your Holodeck (' + w.project + ')';
      var th = document.createElement('div'); th.className = 'th';
      if (w.thumb) th.style.backgroundImage = 'url("' + w.thumb + '")'; else th.textContent = String(w.world_name || '?').charAt(0).toUpperCase();
      b.appendChild(th);
      var tg = document.createElement('span'); tg.className = 'tag'; tg.textContent = w.project; b.appendChild(tg);
      var bd = document.createElement('div'); bd.className = 'bd';
      var t = document.createElement('b'); t.textContent = w.world_name; bd.appendChild(t);
      var m = document.createElement('small'); m.textContent = w.objects + ' object' + (w.objects === 1 ? '' : 's') + (w.updated ? ' \u00b7 saved ' + ago(w.updated) : ''); bd.appendChild(m);
      b.appendChild(bd);
      b.onclick = function () { if (typeof ctx.openUrl === 'function') ctx.openUrl(w.url); note('Opening your Holodeck\u2026'); };
      uiSounds(b); g.appendChild(b);
    });
    if (!list.length) {   // (no Holodeck of their own yet: how to get one)
      var nc = document.createElement('div'); nc.className = 'hl-card new'; nc.style.cursor = 'default';
      nc.innerHTML = '<div class="th">+</div><div class="bd"><b>Your own Holodeck</b><small>Press \u201cClone into my workspace\u201d at the top of this page: you get a Holodeck of your own, where you build worlds with your AI Assistant. They show up here too.</small></div>';
      g.appendChild(nc);
    }
  }
  function lobbyGrid() {
    var L = lobbyUi; if (!L.grid) return;
    var all = worldsCache || [], q = L.q.trim().toLowerCase(), nBuilt = all.filter(function (w) { return w.count > 0; }).length;
    L.count.textContent = all.length + (all.length === 1 ? ' world' : ' worlds');
    L.chips.innerHTML = '';
    [['all', 'All', all.length], ['built', 'With objects', nBuilt], ['empty', 'Empty', all.length - nBuilt]].forEach(function (c) {
      var b = document.createElement('button'); b.className = 'hl-chip' + (L.filter === c[0] ? ' on' : ''); b.innerHTML = esc(c[1]) + '<i>' + c[2] + '</i>';
      b.onclick = function () { L.filter = c[0]; lobbyGrid(); }; L.chips.appendChild(b);
    });
    var ws = all.filter(function (w) {
      if (L.filter === 'built' && !(w.count > 0)) return false;
      if (L.filter === 'empty' && w.count > 0) return false;
      return !q || String(w.name).toLowerCase().indexOf(q) >= 0 || String(w.slug).toLowerCase().indexOf(q) >= 0;
    });
    var order = function (a, b) { return String(a.slug).localeCompare(String(b.slug), undefined, { numeric: true }); };
    var by = {
      order: order,
      visited: function (a, b) { return (b.slug === saved.last) - (a.slug === saved.last) || order(a, b); },
      saved: function (a, b) { return String(b.updated).localeCompare(String(a.updated)); },
      name: function (a, b) { return String(a.name).localeCompare(String(b.name)); },
      objects: function (a, b) { return (b.count || 0) - (a.count || 0) || order(a, b); }
    };
    ws = ws.slice().sort(by[L.sort] || order);
    L.grid.innerHTML = '';
    ws.forEach(function (w) {
      var b = document.createElement('button'); b.className = 'hl-card'; b.title = 'Open ' + w.name;
      var th = document.createElement('div'); th.className = 'th';
      if (w.thumb) th.style.backgroundImage = 'url("' + w.thumb + '")'; else th.textContent = String(w.name || '?').charAt(0).toUpperCase();
      b.appendChild(th);
      if (w.slug === saved.last) { var tg = document.createElement('span'); tg.className = 'tag'; tg.textContent = 'Last visited'; b.appendChild(tg); }
      if (canShare()) { var sh = document.createElement('span'); sh.className = 'sh'; sh.textContent = 'Share'; sh.title = 'Share ' + w.name + ' with other EsaSim users'; sh.onclick = function (ev) { ev.stopPropagation(); shareDialog(w); }; b.appendChild(sh); }
      var bd = document.createElement('div'); bd.className = 'bd';
      var t = document.createElement('b'); t.textContent = w.name; bd.appendChild(t);
      var m = document.createElement('small'); m.textContent = w.count + ' object' + (w.count === 1 ? '' : 's') + (w.updated ? ' \u00b7 saved ' + ago(w.updated) : ''); bd.appendChild(m);
      accessLine(bd, myShares.byWorld[w.slug]);
      b.appendChild(bd); b.onclick = function () { openWorld(w.slug, w.name); }; uiSounds(b); L.grid.appendChild(b);
    });
    if (!ws.length) { var e0 = document.createElement('div'); e0.className = 'hl-empty'; e0.textContent = all.length ? 'No worlds match ' + (q ? '\u201c' + L.q.trim() + '\u201d' : 'this filter') + '.' : (L.loading ? 'Loading your worlds\u2026' : 'No worlds yet: start a new one.'); L.grid.appendChild(e0); }
    if (!q && L.filter === 'all' && !readOnly()) {
      var nc = document.createElement('button'); nc.className = 'hl-card new'; nc.title = 'Start from an empty floor';
      nc.innerHTML = '<div class="th">+</div><div class="bd"><b>New world</b><small>Start from an empty floor</small></div>';
      nc.onclick = function () { newWorld(); }; uiSounds(nc); L.grid.appendChild(nc);
    }
    sharedDraw(); ownDraw();
  }
  // ---- shared worlds: one of your worlds shared with other EsaSim users (they keep it in their Holodeck and visit it at
  // any time, also when you are not here; you choose what they may do, pause or stop it), and the worlds shared with you
  function canShare() { return !GUEST && ctx.editable !== false && typeof ctx.shares === 'function'; }
  var SVG_ICON = {
    people: '<path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M23 21v-2a4 4 0 0 0-3-3.87M16 3.13a4 4 0 0 1 0 7.75"/>',
    talk: '<path d="M12 3a3 3 0 0 0-3 3v6a3 3 0 0 0 6 0V6a3 3 0 0 0-3-3z"/><path d="M19 11a7 7 0 0 1-14 0M12 18v3"/>',
    chat: '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>',
    move: '<path d="M5 9l-3 3 3 3M9 5l3-3 3 3M15 19l-3 3-3-3M19 9l3 3-3 3M2 12h20M12 2v20"/>',
    edit: '<path d="M12 20h9"/><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4z"/>',
    assistant: '<rect x="4" y="8" width="16" height="12" rx="3"/><path d="M12 4v4M9 13v1M15 13v1M9.5 17h5"/>'
  };
  function svgIcon(k) { return '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">' + (SVG_ICON[k] || '') + '</svg>'; }
  // your worlds: who has access already (a line on each card)
  var myShares = { byWorld: {}, t: 0, busy: false };
  function mySharesLoad(force) {
    if (!canShare() || myShares.busy || (!force && Date.now() - myShares.t < 20000)) return;
    myShares.busy = true;
    ctx.shares({ op: 'list' }).then(function (r) {
      myShares.busy = false; myShares.t = Date.now(); var by = {};
      (r.shares || []).forEach(function (s) { (by[s.world] = by[s.world] || []).push(s); });
      myShares.byWorld = by; lobbyGrid();
    }, function () { myShares.busy = false; myShares.t = Date.now(); });
  }
  function accessLine(bd, list) {
    list = (list || []).filter(function (s) { return s.status !== 'closed'; }); if (!list.length) return;
    var on = list.filter(function (s) { return s.status === 'active'; }), nm = function (s) { return s.user || s.email || 'someone'; };
    var d = document.createElement('div'); d.className = 'hl-acc' + (on.length ? '' : ' paused');
    var who = on.length ? on : list, names = who.slice(0, 2).map(nm).join(', ') + (who.length > 2 ? ' +' + (who.length - 2) : '');
    d.innerHTML = svgIcon('people') + '<span></span>';
    d.lastChild.textContent = on.length ? 'Shared with ' + names : 'Sharing paused \u00b7 ' + names;
    d.title = list.map(function (s) { return nm(s) + (s.status === 'paused' ? ' (paused)' : ''); }).join(', ');
    bd.appendChild(d);
  }
  function utcAgo(s) { return s ? ago(String(s).replace(' UTC', 'Z').replace(' ', 'T')) : ''; }
  var sharedUi = { list: null, t: 0, busy: false };
  function sharedLoad(force) {
    if (GUEST || typeof ctx.shared !== 'function' || sharedUi.busy) return;
    if (!force && sharedUi.list && Date.now() - sharedUi.t < 20000) { sharedDraw(); return; }
    sharedUi.busy = true;
    ctx.shared({ op: 'list' }).then(function (r) { sharedUi.busy = false; sharedUi.t = Date.now(); sharedUi.list = r.shares || []; sharedDraw(); },
      function () { sharedUi.busy = false; sharedUi.t = Date.now(); sharedUi.list = sharedUi.list || []; sharedDraw(); });
  }
  function sharedDraw() {
    var L = lobbyUi; if (!L.shared) return;
    var list = sharedUi.list || [], q = L.q.trim().toLowerCase();
    L.shared.innerHTML = '';
    if (typeof ctx.shared !== 'function') return;
    if (!list.length) {   // (always there, so people know where shared worlds arrive)
      L.shared.innerHTML = '<div class="hl-sec">Shared with me<small>' + (sharedUi.list ? 'Nothing yet: when another EsaSim user shares a world with you, it appears here' : 'Loading\u2026') + '</small></div>';
      return;
    }
    var ws = list.filter(function (s) { return !q || (String(s.world_name || s.world) + ' ' + String(s.owner || '')).toLowerCase().indexOf(q) >= 0; });
    var h = document.createElement('div'); h.className = 'hl-sec';
    h.innerHTML = 'Shared with me<small>' + list.length + (list.length === 1 ? ' world' : ' worlds') + ' other EsaSim users shared with you: visit them at any time</small>';
    L.shared.appendChild(h);
    var g = document.createElement('div'); g.className = 'hl-grid'; L.shared.appendChild(g);
    ws.forEach(function (s) {
      var off = s.status !== 'active', nm = s.world_name || s.world;
      var b = document.createElement('button'); b.className = 'hl-card' + (off ? ' off' : '');
      b.title = off ? 'Its owner has paused the access to this world for now' : 'Visit ' + nm;
      var th = document.createElement('div'); th.className = 'th';
      if (s.thumb) th.style.backgroundImage = 'url("' + s.thumb + '")'; else th.textContent = String(nm || '?').charAt(0).toUpperCase();
      b.appendChild(th);
      var tg = document.createElement('span'); tg.className = 'tag'; tg.textContent = off ? 'Paused by its owner' : 'Shared by ' + (s.owner || 'someone'); b.appendChild(tg);
      var hd = document.createElement('span'); hd.className = 'sh'; hd.textContent = 'Hide'; hd.title = 'Take it off this list';
      hd.onclick = function (ev) { ev.stopPropagation(); ctx.shared({ op: 'hide', id: s.id }).then(function (r) { sharedUi.list = r.shares || []; sharedDraw(); }, function (e) { note('Not hidden: ' + (e && e.message || e)); }); };
      b.appendChild(hd);
      var bd = document.createElement('div'); bd.className = 'bd';
      var t = document.createElement('b'); t.textContent = nm; bd.appendChild(t);
      var m = document.createElement('small');
      m.textContent = [s.owner ? 'by ' + s.owner : '', s.objects != null ? s.objects + ' object' + (s.objects === 1 ? '' : 's') : '', s.updated ? 'saved ' + ago(s.updated) : ''].filter(Boolean).join(' \u00b7 ');
      bd.appendChild(m);
      var rg = document.createElement('div'); rg.className = 'hl-rights'; var pr = s.perms || {};
      [['talk', 'Talk (microphone)'], ['chat', 'Chat'], ['move', 'Move things'], ['edit', 'Change and save the world'], ['assistant', 'Bring your AI Assistant']].forEach(function (k) {
        var ok = k[0] === 'assistant' ? pr.assistant !== false : !!pr[k[0]] || (k[0] === 'move' && !!pr.edit), sp = document.createElement('span'); sp.className = 'hl-right' + (ok ? '' : ' no');
        sp.innerHTML = svgIcon(k[0]); sp.title = k[1] + (ok ? ': allowed' : ': not allowed'); rg.appendChild(sp);
      });
      bd.appendChild(rg); b.appendChild(bd);
      b.onclick = function () {
        if (off) { note('Its owner has paused the access to this world for now'); return; }
        if (typeof ctx.visit === 'function') {   // (there in place: this Holodeck goes into it, in EsaSim)
          note('Going to ' + nm + '\u2026'); ctx.visit(s.id, { avatar: myAvatarFile() }).catch(function (e) { note(String(e && e.message || e)); }); return;
        }
        if (typeof ctx.openUrl === 'function') ctx.openUrl(s.url);
        note('Opening ' + nm + ' in a new tab\u2026');
      };
      uiSounds(b); g.appendChild(b);
    });
    if (!ws.length) { var e0 = document.createElement('div'); e0.className = 'hl-empty'; e0.textContent = 'No shared worlds match \u201c' + L.q.trim() + '\u201d.'; g.appendChild(e0); }
  }
  function permBoxes(p) {
    return [['talk', 'Talk (microphone)'], ['chat', 'Chat'], ['move', 'Move things'], ['edit', 'Change and save the world'], ['assistant', 'Bring their AI Assistant']].map(function (k) {
      return '<label class="hl-perm"><input type="checkbox" data-p="' + k[0] + '"' + (p[k[0]] ? ' checked' : '') + '>' + k[1] + '</label>';
    }).join('');
  }
  var shareBox = null;
  function shareDialog(w) {
    if (!canShare()) return;
    lobbyStyle();
    if (!shareBox) {
      shareBox = document.createElement('div'); shareBox.className = 'hl-dlg';
      ['pointerdown', 'wheel', 'keydown', 'keyup'].forEach(function (t) { shareBox.addEventListener(t, function (e) { e.stopPropagation(); }); });
      shareBox.addEventListener('pointerdown', function (e) { if (e.target === shareBox) shareBox.style.display = 'none'; });
      el.appendChild(shareBox);
    }
    var box = shareBox; box.style.display = 'flex';
    box.innerHTML = '<div class="hl-dbox"><h3>Share \u201c' + esc(w.name) + '\u201d</h3>'
      + '<p>The people you share it with find it under \u201cShared with me\u201d in their Holodeck and can visit it at any time, also when you are not here. They see only this world. You choose what they may do (with \u201cChange and save the world\u201d, what they move is kept when you are not there), and can pause or stop it whenever you like.</p>'
      + '<div class="hl-row"><input type="text" placeholder="Their EsaSim email or name" aria-label="EsaSim user"><button class="hl-btn" data-a="add">Share</button></div>'
      + '<div class="hl-row hl-np" style="margin-top:10px">' + permBoxes({ talk: true, chat: true, move: false, assistant: true }) + '</div>'
      + '<div class="hl-err"></div><div class="hl-sl"><div class="hl-si"><small>Loading\u2026</small></div></div>'
      + '<div class="hl-row" style="justify-content:flex-end;margin-top:14px"><button class="hl-btn ghost" data-a="done">Done</button></div></div>';
    var inp = box.querySelector('input[type=text]'), err = box.querySelector('.hl-err'), sl = box.querySelector('.hl-sl');
    function permsOf(root) { var p = {}; ['talk', 'chat', 'move', 'edit', 'assistant'].forEach(function (k) { var c = root.querySelector('[data-p=' + k + ']'); p[k] = !!(c && c.checked); }); return p; }
    function call(o, ok) {
      err.textContent = '';
      return ctx.shares(Object.assign({ world: w.slug, world_name: w.name }, o)).then(function (r) { draw(r.shares || []); myShares.byWorld[w.slug] = r.shares || []; lobbyGrid(); if (ok) ok(); }, function (e) { err.textContent = String(e && e.message || e); });
    }
    function draw(list) {
      sl.innerHTML = list.length ? '' : '<div class="hl-si"><small>Not shared with anyone yet.</small></div>';
      list.forEach(function (s) {
        var it = document.createElement('div'); it.className = 'hl-si';
        var paused = s.status === 'paused';
        it.innerHTML = '<div class="hl-row" style="justify-content:space-between"><div><b>' + esc(s.user || s.email) + '</b><small>' + esc(s.email || '') + (paused ? ' \u00b7 paused' : '') + (s.visited ? ' \u00b7 last visit ' + esc(utcAgo(s.visited)) : ' \u00b7 not visited yet') + '</small></div>'
          + '<div class="hl-row"><button class="hl-mini" data-a="pause">' + (paused ? 'Resume' : 'Pause') + '</button><button class="hl-mini red" data-a="stop">Stop sharing</button></div></div>'
          + '<div class="hl-row" style="margin-top:8px">' + permBoxes(s.perms || {}) + '</div>';
        it.querySelector('[data-a=pause]').onclick = function () { call({ op: 'set', id: s.id, status: paused ? 'active' : 'paused' }); };
        it.querySelector('[data-a=stop]').onclick = function () { call({ op: 'set', id: s.id, status: 'closed' }, function () { note('Stopped sharing ' + w.name + ' with ' + (s.user || s.email)); }); };
        Array.prototype.forEach.call(it.querySelectorAll('input[type=checkbox]'), function (c) { c.onchange = function () { call({ op: 'set', id: s.id, perms: permsOf(it) }); }; });
        sl.appendChild(it);
      });
    }
    var add = box.querySelector('[data-a=add]');
    add.onclick = function () {
      var u = inp.value.trim(); if (!u) { inp.focus(); return; }
      call({ op: 'add', user: u, perms: permsOf(box.querySelector('.hl-np')) }, function () { inp.value = ''; note('Shared ' + w.name + ' with ' + u); });
    };
    inp.onkeydown = function (e) { if (e.key === 'Enter') add.click(); else if (e.key === 'Escape') box.style.display = 'none'; };
    box.querySelector('[data-a=done]').onclick = function () { box.style.display = 'none'; };
    call({ op: 'list' });
    setTimeout(function () { try { inp.focus(); } catch (e) { } }, 30);
  }
  function rectAt(rects, x, y) { for (var i = 0; i < rects.length; i++) { var r = rects[i]; if (x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h) return r; } return null; }
  function menuHover(hit) {
    if (!hit.uv) return;
    var r = rectAt(menu.rects, hit.uv.x * MENU_W, (1 - hit.uv.y) * MENU_H), i = r && r.i != null ? r.i : -1;
    if (i !== menu.hover) { menu.hover = i; drawMenu(); }
  }
  function uiClick(hit) {
    if (!hit.uv) return;
    if (hit.ui === 'menu') {
      var r = rectAt(menu.rects, hit.uv.x * MENU_W, (1 - hit.uv.y) * MENU_H); if (!r) return;
      if (r.nav) { var pages = Math.ceil(menu.items.length / PER_PAGE); menu.page = (menu.page + (r.nav === 'next' ? 1 : -1) + pages) % pages; drawMenu(); return; }
      var it = menu.items[r.i]; if (it) it.action();
    } else if (hit.ui === 'wrist') {
      var w = rectAt(wristRects, hit.uv.x * 512, (1 - hit.uv.y) * 300); if (w) w.action();
    }
  }

  // ---------------------------------------------------------------- sounds in the world
  // A model part with "sound" plays a loop from where it is: louder as you come near ("ref": the distance in metres at
  // full volume, "rolloff": how fast it fades, "volume"). The sounds are made here (kind "water": running and splashing
  // water; "fountain": a gentle trickle and splash), so they need no files. The browser lets them play after your first click or key.
  var sounds = { emitters: {}, buffers: {}, t: 0, master: null };
  function audioContext() {
    try { audioCx = audioCx || new (window.AudioContext || window.webkitAudioContext)(); } catch (e) { return null; }
    return audioCx;
  }
  function audioUnlock() { var cx = audioContext(); if (cx && cx.state === 'suspended') cx.resume(); }
  // the browser may hold the page's sound back until you click it: then a button says so (never silent without telling you)
  var soundAsk = null;
  function soundPrompt() {
    var cx = audioCx, want = !!(cx && cx.state !== 'running' && cx.state !== 'closed' && gateOpen === true && !splash);
    if (want && !soundAsk) {
      var b = soundAsk = document.createElement('button'); b.textContent = '\ud83d\udd0a  Click to turn the sound on';
      b.style.cssText = 'position:absolute;left:50%;top:18px;transform:translateX(-50%);z-index:40;padding:10px 18px;border-radius:22px;border:0;background:#e0900a;color:#111;font:600 15px system-ui,sans-serif;cursor:pointer;box-shadow:0 4px 18px rgba(0,0,0,.45)';
      b.onclick = function (e) { e.stopPropagation(); try { audioCx.resume(); } catch (er) { } };
      el.appendChild(b); cleanups.push(function () { if (b.parentNode) b.parentNode.removeChild(b); });
    }
    if (soundAsk) soundAsk.style.display = want ? '' : 'none';
  }
  // every sound goes out through one gate: shut while a world loads (nothing heard till you see it), opened as the veil clears
  var gateOpen = null, speakLater = null;
  function audioOut() {
    var cx = audioContext(); if (!cx) return null;
    var g = cx._holoGate; if (!g) { g = cx._holoGate = cx.createGain(); g.gain.value = gateOpen === true ? 1 : 0; g.connect(cx.destination); }   // (shut until the gate has been opened: nothing heard while a page or a world loads)
    return g;
  }
  function soundMaster(cx) {
    if (!sounds.master) { sounds.master = cx.createGain(); sounds.master.gain.value = soundsOn ? 0.9 : 0; sounds.master.connect(audioOut()); }
    return sounds.master;
  }
  function audioGate() {
    var W = whiteOut, veiled = !!(W && W.sph && W.sph.visible && W.sph.material.opacity > 0.03);
    var want = REC ? true : (!trip || trip.phase === 'in') && !splash && !veiled;   // (not while you choose your body at the start, nor while the loading veil is still there, even fading)
    if (want === gateOpen) return; gateOpen = want;
    var cx = audioCx;
    if (cx) { try { var g = audioOut(); g.gain.cancelScheduledValues(cx.currentTime); g.gain.setTargetAtTime(want ? 1 : 0, cx.currentTime, want ? 0.3 : 0.015); } catch (e) { } }
    if (!want) { try { if (window.speechSynthesis) window.speechSynthesis.cancel(); } catch (e) { } }
    else if (speakLater) { var sl = speakLater; speakLater = null; if (performance.now() - sl.t < 60000) claudeSpeak(sl.text); }
  }
  ['pointerdown', 'keydown', 'touchstart'].forEach(function (ev) { listen(window, ev, audioUnlock, true); });
  function soundBuffer(kind) {
    if (sounds.buffers[kind]) return sounds.buffers[kind];
    var cx = audioCx, sr = cx.sampleRate, len = Math.floor(sr * 8), fade = Math.floor(sr * 0.5), n = len + fade;
    var L = new Float32Array(n), R = new Float32Array(n), seed = 12345;
    function rnd() { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; }
    function onePole(hz) { return 1 - Math.exp(-2 * Math.PI * hz / sr); }
    function chirps(out, perSec, f0a, f0b, durA, durB, ampA, ampB, rise) {   // drops and bubbles: short rising tones
      var count = Math.floor(n / sr * perSec);
      for (var d = 0; d < count; d++) {
        var at = Math.floor(rnd() * n), f0 = f0a + rnd() * (f0b - f0a), dur = durA + rnd() * (durB - durA), amp = ampA + rnd() * rnd() * (ampB - ampA);
        var m = Math.floor(dur * sr), ph = 0;
        for (var k = 0; k < m && at + k < n; k++) {
          var tt = k / sr, f = f0 * (1 + tt / dur * rise); ph += 2 * Math.PI * f / sr;
          out[at + k] += Math.sin(ph) * amp * Math.exp(-tt / (dur * 0.35)) * Math.min(1, k / 24);
        }
      }
    }
    if (kind === 'portal') {                         // a portal: an electric hum, like a big transformer under load, that throbs
      [L, R].forEach(function (out, ch) {
        var aHp = onePole(900), hp = 0, crack = 0, k;
        for (k = 0; k < n; k++) {
          var tt = k / sr, ph = 2 * Math.PI * 27 * tt;                  // (far below mains: a deep, heavy hum)
          var pulse = 0.5 + 0.5 * Math.sin(2 * Math.PI * 0.75 * tt - Math.PI / 2), throb = 0.5 + 0.5 * Math.pow(pulse, 2);
          // the mains hum: 120 Hz and its harmonics (the iron sings at twice the mains), a little 60 Hz under it
          var h = Math.sin(2 * ph) + 0.5 * Math.sin(4 * ph + 0.3) + 0.3 * Math.sin(6 * ph + 1.1) + 0.14 * Math.sin(8 * ph + 0.5) + 0.07 * Math.sin(10 * ph + 2.0) + 0.6 * Math.sin(ph);
          h = Math.tanh(h * (1.2 + 1.3 * throb)) * 0.6;               // driven harder on each throb: buzzier
          var buzz = Math.sin(2 * ph * 1.0025 + ch * 0.6) * 0.25;      // a second winding, a hair off: a slow beating
          var w = rnd() * 2 - 1; hp += aHp * (w - hp);
          if (rnd() < 0.00025 * throb) crack = 1;                       // now and then a dry crackle of arcing
          var cr = crack * (w - hp) * 0.5; crack *= 0.993;
          out[k] = (h + buzz) * (0.35 + 0.65 * throb) + cr;
        }
      });
    } else
    if (kind === 'fountain') {                       // a gentle fountain: trickling and splashing, no roar
      [L, R].forEach(function (out) {
        var aLo = onePole(3800), aHi = onePole(900), lo = 0, lo2 = 0, hi = 0, env = 0.6, envT = 0.6, k;
        for (k = 0; k < n; k++) {                    // a soft splash-hiss that breathes
          var w = rnd() * 2 - 1;
          lo += aLo * (w - lo); lo2 += aLo * (lo - lo2); hi += aHi * (lo2 - hi);
          if (k % 2400 === 0) envT = 0.35 + 0.65 * rnd();
          env += (envT - env) * 0.0004;
          out[k] = (lo2 - hi) * 0.22 * env;
        }
        chirps(out, 120, 1300, 3200, 0.003, 0.009, 0.01, 0.045, 0.4);    // the patter of fine drops
        chirps(out, 18, 350, 1200, 0.025, 0.07, 0.04, 0.18, 1.1);        // bubbles and plinks where streams land
      });
    } else [L, R].forEach(function (out, ch) {
      var aLo = onePole(2600), aHi = onePole(260), aRum = onePole(380), lo = 0, hi = 0, rum = 0, env = 0.7, envT = 0.7, k;
      for (k = 0; k < n; k++) {                      // rushing water: band-limited noise that swells and falls
        var w = rnd() * 2 - 1;
        lo += aLo * (w - lo); hi += aHi * (lo - hi); rum += aRum * (w - rum);
        if (k % 600 === 0) envT = 0.45 + 0.55 * rnd();
        env += (envT - env) * 0.0009;
        out[k] = (lo - hi) * 0.55 * env + rum * 0.9;
      }
      var drops = Math.floor(n / sr * (kind === 'water' ? 55 : 20));
      for (var d = 0; d < drops; d++) {             // splashes and bubbles: little rising chirps
        var at = Math.floor(rnd() * n), f0 = 500 + rnd() * 2200, dur = 0.012 + rnd() * 0.035, amp = 0.04 + rnd() * rnd() * 0.22;
        var m = Math.floor(dur * sr), ph = 0;
        for (k = 0; k < m && at + k < n; k++) {
          var tt = k / sr, f = f0 * (1 + tt / dur * 0.9); ph += 2 * Math.PI * f / sr;
          out[at + k] += Math.sin(ph) * amp * Math.exp(-tt / (dur * 0.35)) * Math.min(1, k / 24);
        }
      }
    });
    var buf = cx.createBuffer(2, len, sr), peak = 0, c, k2;
    [L, R].forEach(function (out) { for (k2 = 0; k2 < len; k2++) peak = Math.max(peak, Math.abs(k2 < fade ? out[k2] * (k2 / fade) + out[len + k2] * (1 - k2 / fade) : out[k2])); });
    [L, R].forEach(function (out, ch) {             // the loop's end fades into its start: no click
      var dst = buf.getChannelData(ch);
      for (k2 = 0; k2 < len; k2++) dst[k2] = (k2 < fade ? out[k2] * (k2 / fade) + out[len + k2] * (1 - k2 / fade) : out[k2]) * 0.85 / (peak || 1);
    });
    return (sounds.buffers[kind] = buf);
  }
  // the world's background music (lighting.json "music": {file: an asset (mp3…), volume (0..1, low), duck: how much it
  // dips while someone speaks (0..1)}): it loops, quietly, through the world's sounds (the Sound button mutes it), and
  // eases down whenever a voice is heard so talking stays easy
  function updateMusic(cx) {
    var c = music.conf, a = c && world ? ctx.assets.find(c.file) : null;
    if (!a || !world || (music.assetId && music.assetId !== a.id)) {                  // no music here (or it changed): fade out what plays
      if (music.src) { var old = music.src, og = music.gain; try { og.gain.setTargetAtTime(0, cx.currentTime, 0.6); old.stop(cx.currentTime + 3); } catch (e) { } music.src = null; music.gain = null; }
      if (!a) { music.assetId = null; return; }
    }
    if (!music.src) {
      if (music.loading) return;
      if (music.buf && music.assetId === a.id) {
        var src = cx.createBufferSource(), g = cx.createGain(); src.buffer = music.buf; src.loop = true; g.gain.value = 0;
        src.connect(g); g.connect(sounds.master); src.start(); music.src = src; music.gain = g;
      } else {
        if (music.failed === a.id) return;
        music.loading = true; var id = a.id;
        ctx.assets.buffer(a).then(function (b) { return cx.decodeAudioData(b.slice ? b.slice(0) : b); }).then(function (ab) { music.buf = ab; music.assetId = id; music.loading = false; },
          function (e) { music.loading = false; music.failed = id; note('Music: ' + (e && e.message || e)); });
        return;
      }
    }
    var talking = 0; Object.keys(room.peers).forEach(function (k) { talking = Math.max(talking, room.peers[k].talk || 0); });
    if (micOn) talking = Math.max(talking, micLevel(cx));
    var vol = musicOn ? (c.volume != null ? +c.volume : 0.15) : 0, duck = c.duck != null ? +c.duck : 0.5, target = vol * (talking > 0.06 ? 1 - duck : 1);
    music.gain.gain.setTargetAtTime(target, cx.currentTime, talking > 0.06 ? 0.15 : 1.2);   // (quick to dip, slow to come back)
  }
  var micAn = null;
  function micLevel(cx) {                          // how loud you are speaking now (0..1): the music dips for you too
    if (!micStream) return 0;
    if (!micAn || micAn.stream !== micStream) { try { var src = cx.createMediaStreamSource(micStream), an = cx.createAnalyser(); an.fftSize = 512; src.connect(an); micAn = { stream: micStream, an: an, buf: new Uint8Array(512) }; } catch (e) { return 0; } }
    micAn.an.getByteTimeDomainData(micAn.buf); var q = 0; for (var i = 0; i < micAn.buf.length; i++) { var x = (micAn.buf[i] - 128) / 128; q += x * x; }
    return Math.min(1, Math.sqrt(q / micAn.buf.length) * 6);
  }
  function updateSounds(dt) {
    var cx = audioCx; if (!cx || cx.state !== 'running') return;
    soundMaster(cx);
    try { updateMusic(cx); } catch (e) { }
    var now = performance.now(), seen = {};
    if (now - sounds.t > 500) {                    // find the sound sources (objects come and go)
      sounds.t = now;
      scene.traverse(function (o) {
        if (!o.userData || !o.userData.sound || !o.visible) return;
        seen[o.uuid] = true;
        if (sounds.emitters[o.uuid]) return;
        var spec = o.userData.sound, src = cx.createBufferSource(), gain = cx.createGain(), pan = cx.createPanner();
        src.buffer = soundBuffer(spec.kind || 'water'); src.loop = true;
        pan.panningModel = 'HRTF'; pan.distanceModel = /^(inverse|exponential|linear)$/.test(spec.model || '') ? spec.model : spec.kind === 'portal' ? 'exponential' : 'inverse';   // (a portal's hum: gone a few metres away)
        pan.refDistance = spec.ref != null ? +spec.ref : 2.5; pan.rolloffFactor = spec.rolloff != null ? +spec.rolloff : 1.4; pan.maxDistance = 200;
        gain.gain.value = 0; gain.gain.linearRampToValueAtTime(spec.volume != null ? +spec.volume : 1, cx.currentTime + 1.5);
        src.connect(gain); gain.connect(pan); pan.connect(sounds.master);
        src.start(0, spec.kind === 'portal' ? (performance.now() / 1000 + (cx.outputLatency || cx.baseLatency || 0)) % src.buffer.duration : Math.random() * src.buffer.duration);   // (a portal's hum keeps step with its light: same clock)
        sounds.emitters[o.uuid] = { obj: o, src: src, gain: gain, pan: pan };
      });
      Object.keys(sounds.emitters).forEach(function (id) {
        if (seen[id]) return;
        var e = sounds.emitters[id]; try { e.gain.gain.setTargetAtTime(0, cx.currentTime, 0.2); e.src.stop(cx.currentTime + 1); } catch (x) { }
        delete sounds.emitters[id];
      });
    }
    var hp = headPose(), up = new V3(0, 1, 0).applyQuaternion(hp.quat), Lr = cx.listener, t = cx.currentTime, wp = new V3();
    if (Lr.positionX) {
      Lr.positionX.setTargetAtTime(hp.pos.x, t, 0.03); Lr.positionY.setTargetAtTime(hp.pos.y, t, 0.03); Lr.positionZ.setTargetAtTime(hp.pos.z, t, 0.03);
      Lr.forwardX.setTargetAtTime(hp.fwd.x, t, 0.03); Lr.forwardY.setTargetAtTime(hp.fwd.y, t, 0.03); Lr.forwardZ.setTargetAtTime(hp.fwd.z, t, 0.03);
      Lr.upX.setTargetAtTime(up.x, t, 0.03); Lr.upY.setTargetAtTime(up.y, t, 0.03); Lr.upZ.setTargetAtTime(up.z, t, 0.03);
    } else { Lr.setPosition(hp.pos.x, hp.pos.y, hp.pos.z); Lr.setOrientation(hp.fwd.x, hp.fwd.y, hp.fwd.z, up.x, up.y, up.z); }
    Object.keys(sounds.emitters).forEach(function (id) {
      var e = sounds.emitters[id]; e.obj.getWorldPosition(wp);
      if (e.pan.positionX) { e.pan.positionX.setTargetAtTime(wp.x, t, 0.05); e.pan.positionY.setTargetAtTime(wp.y, t, 0.05); e.pan.positionZ.setTargetAtTime(wp.z, t, 0.05); }
      else e.pan.setPosition(wp.x, wp.y, wp.z);
    });
  }

  // ---------------------------------------------------------------- the room: you and your guests in the same world
  // While you are in a world its room is open (ctx.room.sync, five times a second): your guests (a guest link,
  // ctx.room.invite) see you and each other as avatars and see what you see move. The host's browser keeps the
  // physics and is the one that says where every object is; a guest who grabs something moves it in their hands and
  // the host's world follows (when they let go, the host throws it with their hands' speed). Guests save nothing.
  var room = { on: !!(ctx.room && ctx.room.sync) && !MM_TEST, busy: false, t: 0, fails: 0, until: 0, peers: {}, out: [], hostSeen: 0, closedSaid: false };
  var ROOM_COLORS = [0x2fae8f, 0xe0a030, 0x9b5de5, 0xef476f, 0x118ab2, 0x8ac926, 0xff7f50, 0x4361ee];
  var audioCx = (HOT && HOT.audio) || null;
  function chime(up) {                             // someone came in (up) or left
    try {
      audioCx = audioCx || new (window.AudioContext || window.webkitAudioContext)();
      if (audioCx.state === 'suspended') audioCx.resume();
      var t = audioCx.currentTime, notes_ = up ? [523.25, 659.25, 783.99] : [783.99, 659.25, 523.25];
      notes_.forEach(function (f, i) {
        var o = audioCx.createOscillator(), g = audioCx.createGain(), d = t + i * 0.13;
        o.type = 'sine'; o.frequency.value = f;
        g.gain.setValueAtTime(0.0001, d); g.gain.linearRampToValueAtTime(0.22, d + 0.02); g.gain.exponentialRampToValueAtTime(0.0001, d + 0.6);
        o.connect(g); g.connect(audioOut()); o.start(d); o.stop(d + 0.65);
      });
    } catch (e) { }
  }
  function nameSprite(text, color) {
    var c = document.createElement('canvas'); c.width = 512; c.height = 96; var g = c.getContext('2d');
    g.font = 'bold 46px system-ui,sans-serif'; var w = Math.min(500, g.measureText(text).width + 56);
    g.fillStyle = '#' + new THREE.Color(color).getHexString(); roundRect(g, (512 - w) / 2, 10, w, 76, 24); g.fill();
    g.fillStyle = '#fff'; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(text, 256, 50);
    var t = new THREE.CanvasTexture(c); if (THREE.SRGBColorSpace) t.colorSpace = THREE.SRGBColorSpace;
    var s = new THREE.Sprite(new THREE.SpriteMaterial({ map: t, depthTest: false, transparent: true }));
    s.scale.set(0.6, 0.11, 1); s.renderOrder = 10; s.layers.enableAll(); return s;
  }
  function makePeerAvatar(peer, idx) {           // someone else in the room: the same body as yours, and their name
    var color = peer.owner ? AVATAR_BLUE : ROOM_COLORS[idx % ROOM_COLORS.length];
    var b = buildBody(color, null); b.group.name = 'peer:' + peer.id;
    var label = nameSprite(peer.name || 'Guest', color); b.group.add(label);
    return { g: b.group, body: b, label: label, name: peer.name, owner: peer.owner,
      p: null, q: new Q4(), tp: null, tq: new Q4(), hp: [null, null], thp: [null, null], seen: 0 };
  }
  function removePeerAvatar(a) { disposeRig(a.rig); a.rig = null; if (a.label && a.label.parent === scene) scene.remove(a.label); scene.remove(a.g); a.g.traverse(function (m) { if (m.geometry) m.geometry.dispose(); if (m.material) { if (m.material.map) m.material.map.dispose(); m.material.dispose(); } }); }
  function arr7(p, q) { return r3(p.toArray()).concat(r3(q.toArray())); }
  function myRoomState() {
    var hp = headPose(), st = { n: GUEST ? GUEST.name : '', vr: xrOn(), h: arr7(hp.pos, bodyHeadQuat(hp.quat)), l: null, r: null, held: {}, vid: voice.vid, mic: !!micOn, fade: !myAvatar && (picker.el || performance.now() < 20000) ? 0 : +myFade.toFixed(2), av: myAvatarFile(), air: myAir() ? 1 : 0, fly: myFly() ? 1 : 0, cl: walk.climb ? [+walk.climb.h.toFixed(2), +walk.climb.dur.toFixed(2), +((performance.now() - walk.climb.t0) / 1000).toFixed(2)] : null, sit: sit ? [sit.o.id, sit.i, sit.ph, +sit.t.toFixed(2)] : null, em: myEmote && performance.now() - myEmote.t0 < 8000 ? [myEmote.k, myEmote.id] : null, cr: crouchOn ? 1 : 0, ct: !GUEST && claude && claude.ttsSrc ? 1 : 0, as: !GUEST && !hostStandby() && claude && claude.base && claude.group && claude.group.visible ? r3(claude.base.toArray()) : null, hs: GUEST ? 0 : HOST_SINCE, mx: !GUEST && micsWant === 'host' ? 1 : 0 };   // (as: where the host's assistant stands, for the guests: one place for everyone)
    ['left', 'right'].forEach(function (k) {
      var h = hands[k]; if (!h || !h.connected || !xrOn()) return;
      var p = new V3(), q = new Q4(); h.grip.getWorldPosition(p); h.grip.getWorldQuaternion(q); st[k === 'left' ? 'l' : 'r'] = arr7(p, q);
    });
    objList.forEach(function (o) { if (o.held.length && !o.local) st.held[o.id] = arr7(o.root.position, o.root.quaternion).concat([+o.scale.toFixed(4)]); });
    if (!GUEST && Object.keys(stageShare).length) st.sg = stageShare;   /* (the world script's shared state) */
    if (camMode) st.fade = 0;   // (Camera mode: nobody sees you)
    if (REC) { st.fade = 0; st.mic = false; st.n = 'Recorder'; }
    if (vaVisible()) st.va = vaState();   // (their own assistant, for the others: where it is, its name and body)
    if (!GUEST) {                                  // the host: where every object is (the guests' world follows it)
      st.objs = {};
      if (chat) {                                  // the chat (in full now and then, and for a few seconds after it changes) and Claude's voice switch
        st.chatN = chat.n; st.cvo = claudeVoicePref ? 1 : 0;
        if (performance.now() - chat.changed < 8000 || (chat.sendN++ % 10) === 0) st.chat = chat.log.slice(-30);
      }
      objList.forEach(function (o) { if (!o.local) st.objs[o.id] = arr7(o.root.position, o.root.quaternion).concat([+o.scale.toFixed(4)]); });
    }
    return st;
  }
  function roomEvent(ev) { if (room.on && world) { room.out.push(ev); if (room.out.length > 30) room.out.shift(); } }
  // the same light test on the host and on a guest (to compare their pictures): from fixed places and with each light
  // turned off in turn, the mean brightness (0..255, before the tone curve); and a lone test panel facing the sun,
  // plain, then with the hall's own wall material, then that material without its bump map
  function lightTests(wallMat) {
    var out = {}, rt = new THREE.WebGLRenderTarget(64, 36), px = new Uint8Array(64 * 36 * 4), xr = renderer.xr.enabled, old = renderer.getRenderTarget(), sau = renderer.shadowMap.autoUpdate;
    function mean(cam) { renderer.setRenderTarget(rt); renderer.render(scene, cam); renderer.readRenderTargetPixels(rt, 0, 0, 64, 36, px); var s = 0; for (var i = 0; i < px.length; i += 4) s += 0.2126 * px[i] + 0.7152 * px[i + 1] + 0.0722 * px[i + 2]; return Math.round(s / (64 * 36) * 10) / 10; }
    var pts = []; scene.traverse(function (o) { if (o.isPointLight && o.visible) pts.push(o); });
    function cam(p, t) { var c = new THREE.PerspectiveCamera(70, 16 / 9, 0.05, 300); c.layers.set(0); c.layers.enable(AVATAR_LAYER); c.position.set(p[0], p[1], p[2]); c.lookAt(t[0], t[1], t[2]); c.updateMatrixWorld(); return c; }
    var si = sun.intensity, hi = hemi.intensity, ei = scene.environmentIntensity;
    renderer.xr.enabled = false; renderer.shadowMap.autoUpdate = false;   // (the sun's shadows as drawn this frame: not redrawn for each test)
    try {
      var cams = { you: viewCam(), hall: cam([0, 1.7, 3], [-10, 1.7, 3]), out: cam([0, 1.7, 22], [0, 3, 7]) };
      Object.keys(cams).forEach(function (k) {
        var c = cams[k], r = {};
        r.all = mean(c);
        sun.intensity = 0; r.noSun = mean(c); sun.intensity = si;
        pts.forEach(function (l) { l.visible = false; }); r.noLamps = mean(c); pts.forEach(function (l) { l.visible = true; });
        hemi.intensity = 0; scene.environmentIntensity = 0; r.noFill = mean(c); hemi.intensity = hi; scene.environmentIntensity = ei;
        out[k] = r;
      });
      // the test panel: high in the sky, away from everything, square to the sun, a camera between it and the sun
      var L = sun.position.clone().sub(sun.target.position).normalize(), P = new V3(0, 400, 0), pc = new THREE.PerspectiveCamera(40, 16 / 9, 0.05, 50);
      var plain = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.8, metalness: 0 });
      var panel = new THREE.Mesh(new THREE.PlaneGeometry(6, 6), plain); panel.position.copy(P); panel.lookAt(P.clone().add(L)); panel.layers.set(0); scene.add(panel); panel.updateMatrixWorld();
      pc.position.copy(P).addScaledVector(L, 4); pc.lookAt(P); pc.layers.set(0); pc.updateMatrixWorld();
      var pan = { plain: mean(pc) };
      sun.intensity = 0; pan.plainNoSun = mean(pc); sun.intensity = si;
      if (wallMat && wallMat.isMeshStandardMaterial) {
        panel.material = wallMat; pan.wall = mean(pc);
        var wm = wallMat.clone(); wm.normalMap = null; wm.clearcoatNormalMap = null; panel.material = wm; pan.wallNoBump = mean(pc);
        wm.map = null; wm.roughnessMap = null; pan.wallNoMaps = mean(pc); wm.dispose();
        pan.wallMat = { normalMap: !!wallMat.normalMap, clearcoat: wallMat.clearcoat, rough: wallMat.roughness, metal: wallMat.metalness, side: wallMat.side, env: !!wallMat.envMap };
      }
      scene.remove(panel); panel.geometry.dispose(); plain.dispose();
      out.panel = pan;
      out.sun = { i: si, dir: r3(L.toArray()), color: sun.color.getHexString(), pos: r3(sun.position.toArray()), target: r3(sun.target.position.toArray()) };
      out.lamps = pts.length;
    } catch (e) { out.err = String(e && e.message || e); }
    finally { sun.intensity = si; hemi.intensity = hi; scene.environmentIntensity = ei; renderer.setRenderTarget(old); renderer.xr.enabled = xr; renderer.shadowMap.autoUpdate = sau; rt.dispose(); }
    return out;
  }
  function wallMaterial() {                          // the hall's marble (the material on most of its walls)
    var best = null, n = {}; scene.traverse(function (o) { if (!o.isMesh || !o.visible) return; var m = Array.isArray(o.material) ? o.material[0] : o.material; if (!m || !m.isMeshStandardMaterial || !m.map || !m.normalMap) return; n[m.uuid] = (n[m.uuid] || 0) + 1; if (!best || n[m.uuid] > n[best.uuid]) best = m; });
    return best;
  }
  // a guest tells the host how its picture looks (what it drew, its GPU, shader errors): the host keeps it in holodeck/guest-diag.json
  var diagN = 0, diagT = performance.now(), diagWorld = null;
  function guestDiag() {
    if (GUEST && world && world.file !== diagWorld) { diagWorld = world.file; diagN = 0; diagT = performance.now() - 4000; }   // (each world its own reports, the first some 8 s in)
    if (!GUEST || !room.on || !world || diagN >= 4 || performance.now() - diagT < 12000) return;
    diagN++; diagT = performance.now();
    var d = { t: 'diag', n: diagN, ua: navigator.userAgent, errs: shaderErrs.slice(), world: world.file };
    try { d.light = { applied: lightId, exposure: renderer.toneMappingExposure, sky: !!skyState.mesh, bg: scene.background && scene.background.isColor ? '#' + scene.background.getHexString() : null,
      probe: !!probe.conf, probeRt: !!probe.rt, probeAge: probe.last ? Math.round((performance.now() - probe.last) / 1000) : null, probeMs: info.probeMs || null, probeMats: probe.mats.length }; } catch (e) { }
    try {
      var gl = renderer.getContext(), cap = renderer.capabilities, dbg = gl.getExtension('WEBGL_debug_renderer_info');
      d.gpu = dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : '?'; d.webgl2 = cap.isWebGL2; d.maxTex = cap.maxTextures; d.maxFragUniforms = cap.maxFragmentUniforms; d.precision = cap.precision;
      d.floatLinear = !!gl.getExtension('OES_texture_float_linear'); d.halfLinear = !!gl.getExtension('OES_texture_half_float_linear'); d.colorFloat = !!gl.getExtension('EXT_color_buffer_float');
      d.info = { calls: renderer.info.render.calls, tris: renderer.info.render.triangles, programs: (renderer.info.programs || []).length, tex: renderer.info.memory.textures };
      d.bad = (renderer.info.programs || []).filter(function (p) { return p.diagnostics && p.diagnostics.runnable === false; }).map(function (p) { return p.name + ': ' + String(p.diagnostics.programLog || '').slice(0, 300) + ' ' + String(p.diagnostics.fragmentShader && p.diagnostics.fragmentShader.log || '').slice(0, 400); }).slice(0, 5);
      d.exposure = renderer.toneMappingExposure; d.hemi = hemi.intensity; d.sun = sun.intensity; d.env = !!scene.environment; d.envI = scene.environmentIntensity;
      var nl = 0, nm = 0; scene.traverse(function (o) { if (o.isLight && o.visible) nl++; if (o.isMesh) nm++; }); d.lights = nl; d.meshes = nm;
      var cam = viewCam(); d.cam = r3(cam.getWorldPosition(new V3()).toArray()); d.view = viewMode;
      // what the camera sees, as one small picture: its average colour
      var rt = new THREE.WebGLRenderTarget(48, 27), xr = renderer.xr.enabled; renderer.xr.enabled = false;
      var old = renderer.getRenderTarget(); renderer.setRenderTarget(rt); renderer.render(scene, cam); renderer.setRenderTarget(old); renderer.xr.enabled = xr;
      var px = new Uint8Array(48 * 27 * 4); renderer.readRenderTargetPixels(rt, 0, 0, 48, 27, px); rt.dispose();
      var sum = [0, 0, 0]; for (var i = 0; i < px.length; i += 4) { sum[0] += px[i]; sum[1] += px[i + 1]; sum[2] += px[i + 2]; }
      d.avg = sum.map(function (v) { return Math.round(v / (48 * 27)); });
      // what makes the picture dark: drawn again without the sun's shadows, and without the reflection snapshot (a test
      // only, put back at once); and the shadow map's state
      var avgOf = function () {
        var r2 = new THREE.WebGLRenderTarget(48, 27), x2 = renderer.xr.enabled; renderer.xr.enabled = false;
        var o2 = renderer.getRenderTarget(); renderer.setRenderTarget(r2); renderer.render(scene, cam); renderer.setRenderTarget(o2); renderer.xr.enabled = x2;
        var p2 = new Uint8Array(48 * 27 * 4); renderer.readRenderTargetPixels(r2, 0, 0, 48, 27, p2); r2.dispose();
        var s2 = [0, 0, 0]; for (var j = 0; j < p2.length; j += 4) { s2[0] += p2[j]; s2[1] += p2[j + 1]; s2[2] += p2[j + 2]; }
        return s2.map(function (v) { return Math.round(v / (48 * 27)); });
      };
      d.shadow = { on: renderer.shadowMap.enabled, type: renderer.shadowMap.type, map: !!sun.shadow.map, size: sun.shadow.mapSize.x, castsun: sun.castShadow, canDim: 'intensity' in sun.shadow };
      if ('intensity' in sun.shadow) { var si = sun.shadow.intensity; sun.shadow.intensity = 0; try { d.avgNoShadow = avgOf(); } finally { sun.shadow.intensity = si; } }
      var pe = probe.mats.map(function (m) { var v = m.envMapIntensity; m.envMapIntensity = 0; return v; });
      try { d.avgNoProbe = avgOf(); } finally { probe.mats.forEach(function (m, k) { m.envMapIntensity = pe[k]; }); }
      var rc = new THREE.Raycaster(); rc.setFromCamera(new THREE.Vector2(0, 0), cam); var hit = rc.intersectObjects(scene.children, true).filter(function (h) { return h.object.visible && h.object.isMesh; })[0];
      if (hit) { var m = Array.isArray(hit.object.material) ? hit.object.material[0] : hit.object.material; d.hit = { name: hit.object.name, dist: +hit.distance.toFixed(2), mat: m && m.type, color: m && m.color && m.color.getHexString(), map: !!(m && m.map && m.map.image), env: !!(m && (m.envMap || scene.environment)) }; }
    } catch (e) { d.err = String(e && e.message || e); }
    try { d.tests = lightTests(wallMaterial()); } catch (e) { d.tests = { err: String(e && e.message || e) }; }
    roomEvent(d);
  }
  // the others' movements, smooth: each update they send is kept with when it came, and they are drawn a little in the
  // past (about one and a half of their intervals), moving steadily from one update to the next, as video is played from
  // a buffer; a jump (a portal, a new spawn) is taken at once
  function netSample(a, t) {
    a.buf = a.buf || [];
    var last = a.buf[a.buf.length - 1];
    if (last && last.p.distanceTo(a.tp) > 4) { a.buf = []; last = null; a.p = null; }
    if (last && t - last.t < 30) { last.p.copy(a.tp); last.q.copy(a.tq); return; }
    a.buf.push({ t: t, p: a.tp.clone(), q: a.tq.clone() }); if (a.buf.length > 10) a.buf.shift();
    if (last) { var iv = Math.min(3000, t - last.t); a.iv = a.iv ? a.iv * 0.8 + iv * 0.2 : iv; }
  }
  function netPose(a, now) {
    var b = a.buf; if (!b || b.length < 2) return null;
    var rt = now - Math.max(120, Math.min(1500, (a.iv || 500) * 1.4));
    if (rt <= b[0].t) return b[0];
    for (var i = b.length - 1; i > 0; i--) {
      if (rt >= b[i - 1].t) {
        if (rt > b[i].t) return b[i];   // (past the newest: where it last was)
        var s0 = b[i - 1], s1 = b[i], f = (rt - s0.t) / Math.max(1, s1.t - s0.t);
        return { p: s0.p.clone().lerp(s1.p, f), q: s0.q.clone().slerp(s1.q, f) };
      }
    }
    return b[b.length - 1];
  }
  function updateRoom(dt) {
    var now = performance.now();
    // the others move smoothly between their updates
    var k = 1 - Math.exp(-dt * 12);
    Object.keys(room.peers).forEach(function (id) {
      var a = room.peers[id]; if (!a.tp) return;
      var ip = netPose(a, now), k2 = 1 - Math.exp(-dt * 25);
      if (!a.p) { a.p = (ip ? ip.p : a.tp).clone(); a.q.copy(ip ? ip.q : a.tq); }
      else if (ip) { a.p.lerp(ip.p, k2); a.q.slerp(ip.q, k2); }   // (steady, between their updates)
      else { a.p.lerp(a.tp, k); a.q.slerp(a.tq, k); }
      a.label.position.set(a.p.x, a.p.y + 0.3, a.p.z); voiceFrame(a);
      var hd = [null, null];
      [0, 1].forEach(function (i) {
        if (!a.thp[i]) { a.hp[i] = null; return; }
        if (!a.hp[i]) a.hp[i] = a.thp[i].clone(); else a.hp[i].lerp(a.thp[i], k);
        hd[i] = a.hp[i];
      });
      var aTo = a.leaving ? 0 : (a.tfade != null ? a.tfade : 1);   // (going: all of them dissolve, now, not as their updates trickle in)
      a.fade = a.fade == null ? aTo : (a.leaving ? Math.max(0, a.fade - dt * 1.8) : a.fade + (aTo - a.fade) * Math.min(1, dt * 5));
      var aFile = avatarFor(a.av), aT = rigTemplate(aFile);
      if (aT && (!a.rig || a.rig.tpl !== aT || a.rig.gen !== aT.gen)) { var nr2 = makeRig(null, aFile); if (nr2) { disposeRig(a.rig); a.rig = nr2; a.rigFade = {}; } }
      if (a.rig) {                               // their rigged body: where their head is, their feet on the ground under them
        if (!a.gT || now - a.gT > (a.rig.mixer ? 120 : 400)) { a.gT = now; var gy3 = rigGround(a.p.x, a.p.z, a.p.y - 1.4); a.gY = gy3 == null ? a.p.y - 1.65 : gy3; }
        var aCl = a.climb && (now - a.climb.t0) / 1000 < a.climb.dur ? { k: (now - a.climb.t0) / 1000 / a.climb.dur, h: a.climb.h, dur: a.climb.dur } : null;
        var aSeat = null; if (a.sit && objects[a.sit.id]) { var aSs = seatsOf(objects[a.sit.id]); aSeat = aSs && aSs[a.sit.i] || null; }   // (in a seat: posed in it)
        a.rig.sitPose = aSeat && a.rig.mixer ? sitPoseFor(aSeat, a.sit.ph, a.sit.t + (now - a.sit.at) / 1000, a.rig) : null;
        a.rig.crouch = !!a.cr;
        try { poseRig(a.rig, a.p, a.q, hd, null, aSeat ? aSeat.floor : a.air || aCl || a.fly ? null : a.gY, dt, a.air, aCl, a.fly); } catch (e) { disposeRig(a.rig); a.rig = null; }
        a.g.visible = false; if (a.label.parent !== scene) scene.add(a.label); a.label.visible = a.fade > 0.05; if (a.label.material) a.label.material.opacity = a.fade;
        if (a.rig) fadeGroup(a.rig.outer, Math.round(a.fade * 100) / 100, a.rigFade);
        if (a.joinPending && a.rig && a.rig.outer.visible && a.fade > 0.15 && !a.leaving) { chime(true); note(a.joinPending); a.joinPending = null; }   // (heard as they appear)
      } else {                                   // (their body still loading: only their name, no stand-in figure)
        a.g.visible = false; if (a.label.parent !== scene) scene.add(a.label); a.label.visible = a.fade > 0.05; if (a.label.material) a.label.material.opacity = a.fade;
      }
    });
    // the guests' hands move what they hold (here, at the host)
    if (!GUEST) objList.forEach(function (o) {
      var rh = o.remoteHold; if (!rh) return;
      if (now - rh.t > 1500 || o.held.length) { o.remoteHold = null; if (!o.held.length) { if (o.dynamic) setDynamic(o, [0, 0, 0], [0, 0, 0]); else setKinematic(o); } return; }
      o.root.position.lerp(rh.p, k * 1.5 > 1 ? 1 : k * 1.5); o.root.quaternion.slerp(rh.q, k); if (Math.abs(rh.s - o.scale) > 1e-4) { o.scale = rh.s; o.root.scale.setScalar(rh.s); }
      setKinematic(o, rh.v || [0, 0, 0], [0, 0, 0]);
    });
    // a guest's world follows the host's
    if (GUEST) objList.forEach(function (o) {
      var nt = o.netTarget; if (!nt || o.held.length) return;
      o.root.position.lerp(nt.p, k); o.root.quaternion.slerp(nt.q, k); if (Math.abs(nt.s - o.scale) > 1e-4) { o.scale = nt.s; o.root.scale.setScalar(nt.s); }
    });
    roomNet();
  }
  // the room's messages: from the frame loop, and from a worker's clock when the page is hidden (a browser stops
  // drawing a page that is covered or minimised, and slows its timers: the host must stay in the room meanwhile)
  var roomTicker = null;
  try {
    roomTicker = new Worker(URL.createObjectURL(new Blob(['setInterval(function () { postMessage(0); }, 250);'], { type: 'text/javascript' })));
    roomTicker.onmessage = function () { if (document.hidden || performance.now() - room.t > 1500) roomNet(); };
  } catch (e) { roomTicker = null; }
  var waitBox = null;
  // a guest never sees the empty space where no world is: a dark cover with what is happening, until a world is open
  var guestCover = null;
  if (GUEST) every(function () {
    var on = !world && !splash && !trip;
    if (on && !guestCover) {
      guestCover = document.createElement('div');
      guestCover.style.cssText = 'position:absolute;inset:0;z-index:40;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:14px;background:#000;color:#f1e8d8;font:16px system-ui,sans-serif';
      var gr = document.createElement('div'); gr.style.cssText = 'width:56px;height:56px;border-radius:50%;border:5px solid rgba(224,144,10,.2);border-top-color:#e0900a;animation:holoSpin .9s linear infinite';
      guestCover.txt = document.createElement('div'); guestCover.appendChild(gr); guestCover.appendChild(guestCover.txt); el.appendChild(guestCover);
    }
    if (guestCover) {
      guestCover.style.display = on ? 'flex' : 'none';
      if (on) guestCover.txt.textContent = guestCover.msg || ('Joining ' + (GUEST.label || 'the world') + '\u2026');
    }
  }, 250);
  function guestWaiting(on) {                       // a guest: the host is not in the world (yet)
    if (!GUEST) return;
    if (on && !waitBox) {
      waitBox = document.createElement('div');
      waitBox.style.cssText = 'position:absolute;left:50%;top:14px;transform:translateX(-50%);z-index:7;background:rgba(18,21,30,.9);border:1px solid #39415c;border-radius:10px;padding:8px 14px;color:#e8ebf2;font:14px system-ui,sans-serif';
      waitBox.textContent = 'Waiting for the host to be in this world…';
      el.appendChild(waitBox);
    }
    if (waitBox) waitBox.style.display = on ? '' : 'none';
  }
  function roomNet() {
    var now = performance.now();
    // every sync is a request to the server: twice a second with others here, every 2 s alone, once a second hidden
    var others = Object.keys(room.peers || {}).length, gap = document.hidden ? 1000 : others ? 500 : 2000;
    if (!room.on || room.busy || !world || now < room.until || now - room.t < gap) return;
    room.t = now; room.busy = true;
    var events = room.out.splice(0);
    ctx.room.sync({ room: world.slug, state: myRoomState(), events: events, open: !GUEST }).then(function (r) {
      room.busy = false; room.okT = now; room.fails = 0; room.closedSaid = false; guestWaiting(false);   // (okT: when the update the room has just confirmed was made; the host found: the 'waiting' box goes)
      if (!GUEST && !room.hostSeen) room.hostSeen = now;
      applyRoom(r);
    }, function (e) {
      room.busy = false; room.fails++;
      var msg = String(e && e.message || e);
      if (GUEST && /not in this world|closed/i.test(msg)) { guestWaiting(true); if (!room.closedSaid) { room.closedSaid = true; note('The host is not in this world right now: waiting for them…'); } clearPeers(); room.until = now + 3000; return; }
      if (/not available|no function|not a function/i.test(msg)) { room.on = false; note('Live rooms are not on this EsaSim yet (deploy the staging changes)'); return; }
      if (room.fails === 3) note('The room: ' + msg);
      room.until = now + Math.min(10000, 500 * room.fails);
      if (room.fails > 3) events.forEach(function () { });   // (events dropped after repeated failures)
      else room.out = events.concat(room.out);
    });
  }
  function clearPeers() { Object.keys(room.peers).forEach(function (id) { removePeerAvatar(room.peers[id]); delete room.peers[id]; }); Object.keys(voice.pcs).forEach(voiceClose); }
  function v3(a, i) { return new V3(+a[i] || 0, +a[i + 1] || 0, +a[i + 2] || 0); }
  function q4(a, i) { return new Q4(+a[i] || 0, +a[i + 1] || 0, +a[i + 2] || 0, a[i + 3] == null ? 1 : +a[i + 3]).normalize(); }
  // ---------------------------------------------------------------- voice: talking with the others in the room
  // Each pair of people in the room has a direct audio connection (WebRTC), set up through the room's events (of the
  // two, the one whose voice id is smaller offers). While Mic is on your voice goes to everyone; each voice comes from
  // that person's avatar, louder as you come near (the Sound button does not silence voices).
  var voice = { vid: Math.random().toString(36).slice(2, 12), pcs: {}, ice: [{ urls: 'stun:stun.l.google.com:19302' }, { urls: 'stun:stun1.l.google.com:19302' }] };
  // the host sends one sound to its guests: its microphone (when on) and its assistant's neural voice, mixed
  function voiceMix(cx) {
    if (GUEST) return null; cx = cx || audioContext(); if (!cx || !cx.createMediaStreamDestination) return null;
    if (!voice.mix || voice.mix.cx !== cx) { var dst = cx.createMediaStreamDestination(), cl = cx.createGain(); cl.gain.value = 1; cl.connect(dst); var mg = cx.createGain(); mg.gain.value = 1; mg.connect(dst); voice.mix = { cx: cx, dst: dst, cl: cl, mg: mg, mic: null, micStream: null }; }
    var M = voice.mix, want = micOn && micStream ? micStream : null;
    if (M.micStream !== want) { try { if (M.mic) M.mic.disconnect(); } catch (e) { } M.mic = null; M.micStream = want; if (want) { try { M.mic = cx.createMediaStreamSource(want); M.mic.connect(M.mg); } catch (e) { M.mic = null; } } }
    return M;
  }
  function voiceTrack() {
    if (!GUEST) { var M = voiceMix(); if (M) return M.dst.stream.getAudioTracks()[0] || null; }   // (the host: always a line, so its assistant is heard, microphone on or off)
    return micOn && micStream ? micStream.getAudioTracks()[0] || null : null;
  }
  every(function () {   // (each call's numbers, for look.json: what goes out, what comes in)
    Object.keys(voice.pcs).forEach(function (k) {
      var v = voice.pcs[k]; if (!v.pc || !v.pc.getStats) return;
      v.pc.getStats().then(function (rep) { var s = {}; rep.forEach(function (r) {
        if (r.type === 'outbound-rtp' && r.kind === 'audio') { s.sentBytes = r.bytesSent; s.sentPackets = r.packetsSent; }
        if (r.type === 'inbound-rtp' && r.kind === 'audio') { s.gotBytes = r.bytesReceived; s.gotLevel = r.audioLevel != null ? +r.audioLevel.toFixed(3) : null; }
        if (r.type === 'media-source' && r.kind === 'audio') { s.sendLevel = r.audioLevel != null ? +r.audioLevel.toFixed(3) : null; }
      }); v.stat = s; }).catch(function () { });
    });
  }, 1000);
  function voiceMic() { var tr = voiceTrack(); Object.keys(voice.pcs).forEach(function (k) { var v = voice.pcs[k]; try { if (v.tr) v.tr.sender.replaceTrack(tr); } catch (e) { } }); }
  function voiceName(v) { var a = room.peers[v.peer]; return a && a.name || 'a guest'; }
  function voicePeer(vid, peerId, answering) {
    var v = voice.pcs[vid]; if (v) return v;
    var pc;
    try { pc = new RTCPeerConnection({ iceServers: voice.ice }); }
    catch (e) { if (!voice.noRtc) { voice.noRtc = true; note('Voice chat cannot start here: ' + (e && e.message || e)); } return null; }
    v = voice.pcs[vid] = { pc: pc, vid: vid, peer: peerId, t: performance.now(), state: 'new' };
    // (a test line beside the voice: pings both ways tell whether the link itself carries anything; see voiceDiag)
    v.pings = { sent: 0, got: 0, back: 0, rtt: null };
    try {
      v.dc = pc.createDataChannel('ping', { negotiated: true, id: 7 });
      v.dc.onmessage = function (e) {
        var m; try { m = JSON.parse(e.data); } catch (x) { return; }
        if (m.hello) { note('Voice test: a message from ' + m.hello + ' came through the direct link'); try { v.dc.send(JSON.stringify({ hi: GUEST ? (GUEST.name || 'a guest') : 'the host' })); } catch (x) { } return; }
        if (m.hi) { note('Voice test: ' + m.hi + ' got your message over the direct link and answered'); return; }
        if (m.p) { v.pings.got++; try { v.dc.send(JSON.stringify({ q: m.p })); } catch (x) { } }
        else if (m.q) { v.pings.back++; v.pings.rtt = Math.round(performance.now() - m.q); }
      };
    } catch (e) { v.dcErr = String(e && e.message || e); }
    if (!answering) {                            // (the one who answers takes the line the offer brings: see voiceSignal)
      v.tr = pc.addTransceiver('audio', { direction: 'sendrecv' });
      var tr = voiceTrack(); if (tr) v.tr.sender.replaceTrack(tr);
    }
    pc.ontrack = function (e) { if (voice.pcs[vid] === v) voiceHear(v, e.streams && e.streams[0] || new MediaStream([e.track])); };
    pc.onconnectionstatechange = function () {
      v.state = pc.connectionState;
      if (pc.connectionState === 'connected' && !v.said) { v.said = true; note('Voice: you can talk with ' + voiceName(v)); }
    };
    return v;
  }
  function gathered(pc) {                        // (all the ways to reach this browser in one message: fewer messages in the room)
    return new Promise(function (res) {
      if (pc.iceGatheringState === 'complete') { res(); return; }
      var done = false, fin = function () { if (!done) { done = true; res(); } };
      pc.addEventListener('icegatheringstatechange', function () { if (pc.iceGatheringState === 'complete') fin(); });
      setTimeout(fin, 2500);
    });
  }
  function voiceOffer(v) {
    var pc = v.pc;
    pc.createOffer().then(function (o) { return pc.setLocalDescription(o); }).then(function () { return gathered(pc); }).then(function () {
      if (alive && voice.pcs[v.vid] === v) roomEvent({ t: 'rtc', k: 'offer', to: v.vid, from: voice.vid, sdp: pc.localDescription.sdp });
    }).catch(function (e) { note('Voice: ' + (e && e.message || e)); });
  }
  function voicePeerId(vid) { var id = null; Object.keys(room.peers).forEach(function (k) { if (room.peers[k].vid === vid) id = k; }); return id; }
  function voiceSignal(d) {
    if (d.to !== voice.vid || !d.from || typeof d.sdp !== 'string') return;
    if (d.k === 'offer') {
      voiceClose(d.from);
      var v = voicePeer(d.from, voicePeerId(d.from), true); if (!v) return;
      var pc = v.pc;
      pc.setRemoteDescription({ type: 'offer', sdp: d.sdp }).then(function () {
        v.tr = pc.getTransceivers().filter(function (t) { return t.receiver && t.receiver.track && t.receiver.track.kind === 'audio'; })[0];
        if (v.tr) { v.tr.direction = 'sendrecv'; var tr = voiceTrack(); if (tr) return v.tr.sender.replaceTrack(tr); }
      }).then(function () { return pc.createAnswer(); }).then(function (a) { return pc.setLocalDescription(a); })
        .then(function () { return gathered(pc); }).then(function () {
          if (alive && voice.pcs[v.vid] === v) roomEvent({ t: 'rtc', k: 'answer', to: d.from, from: voice.vid, sdp: pc.localDescription.sdp });
        }).catch(function (e) { note('Voice: ' + (e && e.message || e)); });
    } else if (d.k === 'answer') {
      var w = voice.pcs[d.from]; if (!w || w.pc.signalingState !== 'have-local-offer') return;
      w.pc.setRemoteDescription({ type: 'answer', sdp: d.sdp }).catch(function (e) { note('Voice: ' + (e && e.message || e)); });
    }
  }
  function voiceClose(vid) {
    var v = voice.pcs[vid]; if (!v) return;
    delete voice.pcs[vid];
    try { v.pc.close(); } catch (e) { }
    try { if (v.el) v.el.srcObject = null; if (v.src) v.src.disconnect(); if (v.gain) v.gain.disconnect(); if (v.pan) v.pan.disconnect(); } catch (e) { }
  }
  // who is in the room now: connections to those who came, none to those who left
  function voiceSync(peers) {
    if (typeof RTCPeerConnection === 'undefined') return;
    var want = {}, now = performance.now();
    (peers || []).forEach(function (p) {
      var vid = p.state && p.state.vid; if (!vid || vid === voice.vid) return;
      want[vid] = p.id; var a = room.peers[p.id]; if (a) { a.vid = vid; a.mic = !!(p.state && p.state.mic); }
    });
    Object.keys(voice.pcs).forEach(function (vid) { if (!want[vid]) voiceClose(vid); });
    Object.keys(want).forEach(function (vid) {
      var v = voice.pcs[vid];
      if (v) {
        v.peer = want[vid];
        var stuck = v.state === 'failed' || v.state === 'closed' || (v.state !== 'connected' && now - v.t > 20000);
        if (!(stuck && voice.vid < vid)) return;
        voiceClose(vid);                           // (it did not connect: the one who offers starts again)
      }
      if (voice.vid < vid) { v = voicePeer(vid, want[vid]); if (v) voiceOffer(v); }
    });
  }
  // what the voice links are doing (every few seconds): each one's state, the kind of path it found (direct on the
  // network, through the routers, or relayed), the audio sent and received, how loud what comes in is, and the pings.
  // Yours: holodeck/voice.json; a guest's: to you, kept in holodeck/guest-voice.json
  var vdiag = { t: 0, saved: 0 };
  function voiceDiag(now) {
    if (now - vdiag.t < 3000) return; vdiag.t = now;
    var ks = Object.keys(voice.pcs), tr = voiceTrack();
    var rep = { at: new Date().toISOString(), me: GUEST ? (GUEST.name || 'guest') : 'host', ua: navigator.userAgent, vid: voice.vid, mic: !!micOn, track: tr ? tr.readyState + (tr.muted ? ' (muted)' : '') + (tr.enabled ? '' : ' (disabled)') : null, audio: audioCx ? audioCx.state : null, links: [] };
    var waits = ks.map(function (k) {
      var v = voice.pcs[k], pc = v.pc, L = { with: voiceName(v), vid: v.vid, state: pc.connectionState, ice: pc.iceConnectionState, signaling: pc.signalingState, age: Math.round((now - v.t) / 1000), dc: v.dc ? v.dc.readyState : (v.dcErr || 'none'), pings: v.pings, sender: v.tr && v.tr.sender && v.tr.sender.track ? v.tr.sender.track.readyState : null, heard: !!v.src };
      if (v.dc && v.dc.readyState === 'open') { try { v.dc.send(JSON.stringify({ p: performance.now() })); v.pings.sent++; } catch (e) { } }
      if (v.an) { v.an.getByteTimeDomainData(v.buf); var s = 0; for (var i = 0; i < v.buf.length; i++) { var x = (v.buf[i] - 128) / 128; s += x * x; } L.level = +Math.sqrt(s / v.buf.length).toFixed(3); }
      rep.links.push(L);
      return pc.getStats().then(function (st) {
        var pair = null, cands = {};
        st.forEach(function (r) {
          if (r.type === 'candidate-pair' && (r.nominated || r.selected) && r.state === 'succeeded') pair = r;
          if (r.type === 'local-candidate' || r.type === 'remote-candidate') cands[r.id] = r;
          if (r.type === 'outbound-rtp' && (r.kind === 'audio' || r.mediaType === 'audio')) { L.sentBytes = r.bytesSent; L.sentPackets = r.packetsSent; }
          if (r.type === 'inbound-rtp' && (r.kind === 'audio' || r.mediaType === 'audio')) { L.gotBytes = r.bytesReceived; L.gotPackets = r.packetsReceived; L.lost = r.packetsLost; if (r.audioLevel != null) L.gotLevel = +(+r.audioLevel).toFixed(3); }
          if (r.type === 'transport' && r.selectedCandidatePairId) L.pairId = r.selectedCandidatePairId;
        });
        if (!pair && L.pairId) st.forEach(function (r) { if (r.id === L.pairId) pair = r; });
        if (pair) { var lc = cands[pair.localCandidateId], rc = cands[pair.remoteCandidateId]; L.path = (lc ? lc.candidateType + '/' + (lc.protocol || '') : '?') + ' -> ' + (rc ? rc.candidateType : '?'); L.rttMs = pair.currentRoundTripTime != null ? Math.round(pair.currentRoundTripTime * 1000) : null; }
        var lt = {}; Object.keys(cands).forEach(function (id) { var c = cands[id]; var k2 = (c.type === 'local-candidate' ? 'mine ' : 'theirs ') + c.candidateType; lt[k2] = (lt[k2] || 0) + 1; }); L.candidates = lt;
        delete L.pairId;
      }).catch(function (e) { L.statsErr = String(e && e.message || e); });
    });
    Promise.all(waits).then(function () {
      if (GUEST) { if (now - vdiag.saved > 6000) { vdiag.saved = now; roomEvent({ t: 'voicediag', r: rep }); } return; }
      if (now - vdiag.saved > 5000) { vdiag.saved = now; try { ctx.assets.put('holodeck/voice.json', JSON.stringify(rep, null, 1)); } catch (e) { } }
    });
  }
  // the voice link, tried by hand (Settings: Test voice link): a message over the test line (the other side says it
  // came, and answers), and a short two-note tone over the voice line in place of the microphone (heard: the sound
  // gets through; then the microphone is put back)
  function voiceTest() {
    var ks = Object.keys(voice.pcs); if (!ks.length) { note('Voice test: no one is connected to talk to yet'); return; }
    var me = GUEST ? (GUEST.name || 'a guest') : 'the host', msgs = 0, tone = 0;
    ks.forEach(function (k) { var v = voice.pcs[k]; if (v.dc && v.dc.readyState === 'open') { try { v.dc.send(JSON.stringify({ hello: me })); msgs++; } catch (e) { } } });
    var cx = audioContext();
    if (cx) {
      try {
        if (cx.state !== 'running') cx.resume();
        var dst = cx.createMediaStreamDestination(), o = cx.createOscillator(), g = cx.createGain(); o.type = 'sine'; o.frequency.value = 660; g.gain.value = 0.3;
        o.connect(g); g.connect(dst); o.start(); var t = dst.stream.getAudioTracks()[0];
        ks.forEach(function (k) { var v = voice.pcs[k]; try { if (v.tr && v.tr.sender) { v.tr.sender.replaceTrack(t); tone++; } } catch (e) { } });
        setTimeout(function () { o.frequency.value = 880; }, 450);
        setTimeout(function () { try { o.stop(); } catch (e) { } voiceMic(); }, 1100);
      } catch (e) { }
    }
    note('Voice test sent to ' + ks.length + (ks.length === 1 ? ' person' : ' people') + ': ' + (msgs ? 'a message over the test line' : 'the test line is not open') + (tone ? ', and a two-note tone over the voice line' : ', no tone (no voice line yet)'));
  }
  function voiceHear(v, stream) {
    var cx = audioContext(); if (!cx) return;
    if (!v.el) { v.el = document.createElement('audio'); v.el.muted = true; v.el.autoplay = true; }   // (the browser lets a call's sound into the mixer only while an element plays it)
    v.el.srcObject = stream; try { var pr = v.el.play(); if (pr && pr.catch) pr.catch(function () { }); } catch (e) { }
    try { if (v.src) v.src.disconnect(); } catch (e) { }
    v.src = cx.createMediaStreamSource(stream);
    if (!v.pan) {
      v.gain = cx.createGain(); v.gain.gain.value = 2.0;   // (voices: full up to 4 m, then fading gently: about half at 10 m, a quarter at 30 m)
      v.pan = cx.createPanner(); v.pan.panningModel = 'HRTF'; v.pan.distanceModel = 'inverse'; v.pan.refDistance = 4; v.pan.rolloffFactor = 0.5; v.pan.maxDistance = 100;
      v.an = cx.createAnalyser(); v.an.fftSize = 512; v.buf = new Uint8Array(v.an.fftSize);
      v.gain.connect(v.pan); v.pan.connect(audioOut());
      v.wet = cx.createGain(); v.wet.gain.value = 0; v.gain.connect(v.wet); v.wet.connect(voiceBus(cx));   // (the room's echo, when there is one)
    }
    v.src.connect(v.gain); v.src.connect(v.an);
  }
  // the room's effect on voices (the world's lighting.json "voice": {echo: {amount, decay (s), delay (s), feedback},
  // zones: [{min: [x, y, z], max: [x, y, z]}]}): a voice that comes from inside a zone (a marble hall) rings in it: a
  // reverb tail and a soft echo; step outside and it is dry again
  function voiceBus(cx) {
    var c = (voiceFx.conf && voiceFx.conf.echo) || {}, decay = Math.max(0.3, Math.min(6, +c.decay || 2.4)), dl = Math.max(0.05, Math.min(1.2, +c.delay || 0.26)), fbv = Math.max(0, Math.min(0.7, c.feedback != null ? +c.feedback : 0.3));
    var key = [decay, dl, fbv].join('|');
    if (!voiceFx.bus) {
      var inp = cx.createGain(), conv = cx.createConvolver(), dly = cx.createDelay(1.5), fb = cx.createGain(), dOut = cx.createGain(), out = cx.createGain();
      inp.connect(conv); conv.connect(out); inp.connect(dly); dly.connect(fb); fb.connect(dly); dly.connect(dOut); dOut.connect(out); out.connect(audioOut());
      dOut.gain.value = 0.45; out.gain.value = 0.9;
      voiceFx.bus = { inp: inp, conv: conv, dly: dly, fb: fb };
    }
    if (voiceFx.key !== key) {                      // (the impulse of the room: decaying noise, a little darker as it fades)
      voiceFx.key = key; var B = voiceFx.bus, sr = cx.sampleRate, len = Math.floor(sr * decay), ir = cx.createBuffer(2, len, sr);
      for (var ch = 0; ch < 2; ch++) { var d = ir.getChannelData(ch), lp = 0; for (var i = 0; i < len; i++) { var tt = i / len, w = Math.random() * 2 - 1, a2 = 0.25 + 0.7 * (1 - tt); lp += a2 * (w - lp); d[i] = lp * Math.pow(1 - tt, 2.2) * (i < sr * 0.012 ? i / (sr * 0.012) : 1) * 0.6; } }
      B.conv.buffer = ir; B.dly.delayTime.value = dl; B.fb.gain.value = fbv;
    }
    return voiceFx.bus.inp;
  }
  function voiceEcho(p) {
    var c = voiceFx.conf; if (!c || !p || !Array.isArray(c.zones)) return 0;
    if (audioCx && voiceFx.bus) voiceBus(audioCx);   // (settings changed: the room follows)
    var amt = c.echo && c.echo.amount != null ? +c.echo.amount : 0.6;
    for (var i = 0; i < c.zones.length; i++) { var z = c.zones[i]; if (!z || !Array.isArray(z.min) || !Array.isArray(z.max)) continue;
      if (p.x >= z.min[0] && p.x <= z.max[0] && p.y >= z.min[1] && p.y <= z.max[1] && p.z >= z.min[2] && p.z <= z.max[2]) return z.amount != null ? +z.amount : amt; }
    return 0;
  }
  function voiceLevel(v) {                       // how loud they are now (0..1)
    if (!v || !v.an) return 0;
    v.an.getByteTimeDomainData(v.buf); var s = 0;
    for (var i = 0; i < v.buf.length; i++) { var x = (v.buf[i] - 128) / 128; s += x * x; }
    return Math.min(1, Math.sqrt(s / v.buf.length) * 6);
  }
  // ---- zones (scene.json "zones": [{id, poly: [[x, z], ...] in the world, host_only, speaker}]): host_only, a guest can't
  // step in (stopped at its edge, sliding along it); speaker, the host's voice reaches everyone at full volume while the
  // host stands in it, wherever they are (a stage)
  var zoneCache = { t: 0, def: null, list: [] };
  function zonesNow() {
    var zs = sceneDef && Array.isArray(sceneDef.zones) ? sceneDef.zones : [];
    if (zoneCache.def === zs) return zoneCache.list;
    zoneCache.def = zs;
    zoneCache.list = zs.filter(function (z) { return z && Array.isArray(z.poly) && z.poly.length >= 3; }).map(function (z) {
      return { id: z.id, pts: z.poly.map(function (p) { return [+p[0] || 0, +p[1] || 0]; }), hostOnly: !!z.host_only, speaker: !!z.speaker };
    });
    return zoneCache.list;
  }
  function inPoly(pts, x, z) {
    var c = false;
    for (var i = 0, j = pts.length - 1; i < pts.length; j = i++) { var a = pts[i], b = pts[j]; if ((a[1] > z) !== (b[1] > z) && x < (b[0] - a[0]) * (z - a[1]) / (b[1] - a[1]) + a[0]) c = !c; }
    return c;
  }
  function zoneAt(x, z, key) { var zs = world ? zonesNow() : []; for (var i = 0; i < zs.length; i++) if (zs[i][key] && inPoly(zs[i].pts, x, z)) return zs[i]; return null; }
  // bodies don't go into each other: each keeps themselves BODY_GAP from the others here (centre to centre). Walking
  // into someone stops you at their shoulder, sliding round them; someone walking into you while you stand eases you aside
  var BODY_GAP = 0.6;
  function bodiesFrame(prev, dt) {
    if (!world || trip || sit || flying() || !room || !room.peers) return;
    var hp = headPose().pos, mvx = rig.position.x - prev.x, mvz = rig.position.z - prev.z, px = 0, pz = 0;
    Object.keys(room.peers).forEach(function (id) {
      var a = room.peers[id], p = a.p || a.tp; if (!p || a.fly) return;
      if (Math.abs((p.y - 1.65) - rig.position.y) > 1.2) return;     // (one above the other: on a balcony, the stage)
      var dx = hp.x - p.x, dz = hp.z - p.z, d = Math.hypot(dx, dz); if (d >= BODY_GAP) return;
      if (d < 1e-3) { dx = -mvx; dz = -mvz; d = Math.hypot(dx, dz); if (d < 1e-6) { dx = 1; dz = 0; d = 1; } var k0 = 1e-3 / d; dx *= k0; dz *= k0; d = 1e-3; }
      var wasIn = Math.hypot(hp.x - mvx - p.x, hp.z - mvz - p.z) < BODY_GAP;
      var push = BODY_GAP - d; if (wasIn) push = Math.min(push, 1.5 * dt);   // (they came into you: eased aside, not thrown)
      px += dx / d * push; pz += dz / d * push;
    });
    if (px || pz) { rig.position.x += px; rig.position.z += pz; }
  }
  // a guest's line at the top: whose guest they are, and in which world
  var guestLine = null;
  if (GUEST) {
    guestLine = document.createElement('div');
    guestLine.style.cssText = 'position:absolute;left:50%;top:12px;transform:translateX(-50%);z-index:8;pointer-events:none;white-space:nowrap;font:13.5px system-ui,sans-serif;color:#d7deef;text-shadow:0 1px 3px rgba(0,0,0,.9),0 0 12px rgba(0,0,0,.6);display:none';
    el.appendChild(guestLine);
    every(function () {
      var hostName = ''; Object.keys(room.peers || {}).some(function (id) { var a = room.peers[id]; if (a.powner && a.pname) { hostName = a.pname; return true; } return false; });
      var t = world ? 'You are a guest' + (hostName ? ' of ' + hostName : '') + ' in the world “' + world.name + '”' : '';
      if (guestLine.textContent !== t) guestLine.textContent = t;
      guestLine.style.display = t ? '' : 'none';
    }, 1000);
  }
  function zonesFrame(prev) {                    // (each frame, after you moved: a guest kept out of the host's zones)
    if (!GUEST || !world || trip) return;
    var hp = headPose().pos, dx = rig.position.x - prev.x, dz = rig.position.z - prev.z, zn = zoneAt(hp.x, hp.z, 'hostOnly');
    if (!zn) return;
    if (!zoneAt(hp.x, hp.z - dz, 'hostOnly')) { rig.position.z = prev.z; rig.position.y = prev.y; }          // (sliding along its edge)
    else if (!zoneAt(hp.x - dx, hp.z, 'hostOnly')) { rig.position.x = prev.x; rig.position.y = prev.y; }
    else if (!zoneAt(hp.x - dx, hp.z - dz, 'hostOnly')) rig.position.copy(prev);
    else {                                       // (already in it: out to its nearest edge)
      var best = null, P = zn.pts;
      for (var i = 0, j = P.length - 1; i < P.length; j = i++) {
        var ax = P[j][0], az = P[j][1], bx = P[i][0], bz = P[i][1], ex = bx - ax, ez = bz - az, l2 = ex * ex + ez * ez || 1;
        var t = Math.max(0, Math.min(1, ((hp.x - ax) * ex + (hp.z - az) * ez) / l2)), qx = ax + ex * t, qz = az + ez * t, d = Math.hypot(qx - hp.x, qz - hp.z);
        if (!best || d < best.d) best = { d: d, x: qx, z: qz };
      }
      if (best) { var ux = best.x - hp.x, uz = best.z - hp.z, ul = Math.hypot(ux, uz) || 1; rig.position.x += ux + ux / ul * 0.4; rig.position.z += uz + uz / ul * 0.4; rig.position.y = 0; walk.vy = 0; walk.fall = 0; }
    }
    var nowZ = performance.now(); if (nowZ - (zonesFrame.said || 0) > 6000) { zonesFrame.said = nowZ; note(zn.id === 'stage' ? 'The stage is for the host only' : 'Only the host can go there'); }
  }
  function voiceFrame(a) {                       // (every frame, for each avatar: its voice comes from its head; its name glows while it speaks)
    var v = a.vid && voice.pcs[a.vid]; if (!v || !a.p) return;
    if (v.pan) {
      var t = v.pan.context.currentTime, vp = a.p;
      if (a.powner && a.ct && a.as) vp = a.as.clone().add(new V3(0, 1.5, 0));   // (the host's assistant speaking: its voice from where it stands)
      if (a.powner && (zoneAt(vp.x, vp.z, 'speaker') || zoneAt(a.p.x, a.p.z, 'speaker'))) { var lh = headPose(); vp = lh.pos.clone().addScaledVector(lh.fwd, 0.6); }   // (the host on the stage: through the speakers, as loud for everyone, wherever they are)
      if (v.pan.positionX) { v.pan.positionX.setTargetAtTime(vp.x, t, 0.05); v.pan.positionY.setTargetAtTime(vp.y, t, 0.05); v.pan.positionZ.setTargetAtTime(vp.z, t, 0.05); }
      else v.pan.setPosition(vp.x, vp.y, vp.z);
    }
    var asT = a.powner && a.ct && a.as, asStage = asT && zoneAt(a.as.x, a.as.z, 'speaker');   // (the host's assistant speaking: plain, as on the host's page; the room's echo only on the stage)
    if (v.gain) v.gain.gain.setTargetAtTime(asT ? (soundsOn ? 1 : 0) : (!a.powner && micsLocked() ? 0 : 2), v.gain.context.currentTime, 0.05);   // (a guest's voice: silent while the host has the microphones off)   // (for now: a guest's Sound button silences the host's assistant too)
    if (v.wet) { var wa = asT ? (asStage ? voiceEcho(a.as.clone().add(new V3(0, 1.5, 0))) : 0) : voiceEcho(a.p); v.wet.gain.setTargetAtTime(wa, v.wet.context.currentTime, asT ? 0.05 : 0.3); }
    var lv = voiceLevel(v); a.talk = (a.talk || 0) * 0.85 + lv * 0.15;
    var k = 1 + Math.min(0.35, a.talk * 0.8); a.label.scale.set(0.6 * k, 0.11 * k, 1);
  }
  function voiceListener() {                     // your ears: where your head is (the world's sounds set it too, when they play)
    var cx = audioCx; if (!cx || cx.state !== 'running' || !Object.keys(voice.pcs).length) return;
    var hp = headPose(), up = new V3(0, 1, 0).applyQuaternion(hp.quat), L = cx.listener, t = cx.currentTime;
    if (L.positionX) {
      L.positionX.setTargetAtTime(hp.pos.x, t, 0.03); L.positionY.setTargetAtTime(hp.pos.y, t, 0.03); L.positionZ.setTargetAtTime(hp.pos.z, t, 0.03);
      L.forwardX.setTargetAtTime(hp.fwd.x, t, 0.03); L.forwardY.setTargetAtTime(hp.fwd.y, t, 0.03); L.forwardZ.setTargetAtTime(hp.fwd.z, t, 0.03);
      L.upX.setTargetAtTime(up.x, t, 0.03); L.upY.setTargetAtTime(up.y, t, 0.03); L.upZ.setTargetAtTime(up.z, t, 0.03);
    } else { L.setPosition(hp.pos.x, hp.pos.y, hp.pos.z); L.setOrientation(hp.fwd.x, hp.fwd.y, hp.fwd.z, up.x, up.y, up.z); }
  }
  // the others here: who, where (their eyes, and their feet about 1.65 m below), how far from you, flying, their body
  // a head turned toward someone (yaw from the body's, at most about 65 degrees), eased
  function headToward(o, yaw, from, to, dt) {
    var want = 0; if (to) { var py = Math.atan2(from.x - to.x, from.z - to.z); want = Math.max(-1.15, Math.min(1.15, Math.atan2(Math.sin(py - yaw), Math.cos(py - yaw)))); }
    o.headOff = (o.headOff || 0) + (want - (o.headOff || 0)) * Math.min(1, dt * 4); return yaw + o.headOff;
  }
  function claudeGaze(lookAt, dt) {
    var c = claude, now = performance.now(), G = c.gaze || (c.gaze = { t: 0, to: null, p: null });
    if (now > G.t) {
      G.t = now + 1800 + Math.random() * 2600;
      var cand = [], base = c.base, front = lookAt.clone().sub(base).setY(0).normalize();
      var add = function (p) { if (!p) return; var d = p.clone().sub(base); d.y = 0; var L = d.length(); if (L > 2 && L < 60 && d.normalize().dot(front) > 0.35) cand.push(p.clone()); };
      if (!GUEST) add(headPose().pos);
      Object.keys((room && room.peers) || {}).forEach(function (id) { add(room.peers[id].tp); });
      var pick = cand.length && Math.random() < 0.8 ? cand[Math.floor(Math.random() * cand.length)] : null;
      if (!pick) { var side = new V3(-front.z, 0, front.x); pick = lookAt.clone().addScaledVector(side, (Math.random() * 2 - 1) * 7).add(new V3(0, (Math.random() - 0.5) * 0.6, 0)); }   // (no one there: across the room)
      G.to = pick;
    }
    if (!G.p) G.p = lookAt.clone();
    G.p.lerp(G.to || lookAt, Math.min(1, dt * 3.5));
    return G.p;
  }
  function peopleHere() {
    var me = headPose().pos;
    return Object.keys(room.peers).map(function (id) {
      var a = room.peers[id], p = a.tp;
      return { name: a.pname || 'a guest', host: !!a.powner, eyes: p ? r3(p.toArray()) : null, feet: p ? r3([p.x, p.y - 1.65, p.z]) : null,
        distance: p ? +p.distanceTo(me).toFixed(1) : null, flying: !!a.fly, body: a.av ? avatarLabel(a.av) : null, mic: !!a.mic };
    });
  }
  // a visitor's own AI assistant (the owner lets them bring it, rights.assistant): the assistant connected to EsaSim as the
  // visitor answers in worlds/<world>/visitors/<their id>/claude.json (its shared_worlds tool: what it says, where it
  // stands, its name and body); this page draws it beside them for everyone, as "<their name>'s AI Assistant"; their chat
  // with it is worlds/<world>/visitors/<their id>/chat.json, the "My AI Assistant" tab
  function vaOn() { return !!(SHARE && SHARE.perms.assistant && SHARE.uid); }
  function vaPath(f) { return 'worlds/' + SHARE.world + '/visitors/' + SHARE.uid + '/' + f; }
  function firstName(n) { return String(n || '').trim().split(/\s+/)[0] || 'Someone'; }
  var va = { def: null, fileId: null, asking: false, pos: null, yaw: 0, spot: null, sayKey: null, loaded: false, t: 0 };
  function vaName() { var d = va.def || {}; return firstName(GUEST && GUEST.name) + '\u2019s ' + (d.name ? String(d.name).slice(0, 30) : 'AI Assistant'); }
  function vaBody() {
    var l = avatarFiles(), d = va.def || {};
    if (d.avatar && l.indexOf(d.avatar) >= 0) return d.avatar;
    var mine = myAvatarFile(), others = l.filter(function (f) { return f !== mine; }); if (!others.length) others = l;
    return others.length ? others[(SHARE.uid || 0) % others.length] : null;
  }
  function vaVisible() { return vaOn() && !!va.def && !va.def.hidden && !!world && !!va.pos; }
  function vaState() { return { n: vaName(), h: arr7(new V3(va.pos.x, va.pos.y + 1.62, va.pos.z), new Q4().setFromEuler(new THREE.Euler(0, va.yaw, 0))), av: vaBody() }; }
  function vaApply(d) {
    var first = !va.def; va.def = d;
    var key = d.say ? String(d.say) + '|' + String(d.t || '') : null;
    if (key && key !== va.sayKey) {
      va.sayKey = key;
      if (!first || (d.t && Math.abs(Date.now() - Date.parse(d.t)) < 120000)) {   // (an old one, found on opening: not again)
        chat.clog.push({ who: 'claude', from: vaName(), text: String(d.say).slice(0, 600), at: new Date().toISOString() }); chat.clog = chat.clog.slice(-200); chatSaveClaude();
        if (chat.tab === 'claude') chatDraw(); chatPing();
      }
    }
    if (first && !d.hidden) note(vaName() + ' is here with you');
  }
  every(function () {
    if (!vaOn() || !world) return;
    var a = ctx.assets.find(vaPath('claude.json'));   // (its file: read again when it changes)
    if (a && a.id !== va.fileId && !va.asking) {
      va.asking = true; var fid = a.id;
      ctx.assets.json(a).then(function (d) { va.asking = false; va.fileId = fid; vaApply(d && typeof d === 'object' ? d : {}); }, function () { va.asking = false; va.fileId = fid; });
    }
    if (!va.loaded) { va.loaded = true; var c = ctx.assets.find(vaPath('chat.json')); if (c) ctx.assets.json(c).then(function (d) { if (d && Array.isArray(d.log)) { chat.clog = d.log.slice(-200).concat(chat.clog).slice(-200); chatDraw(); } }, function () { }); }
    if (!va.def) return;
    // where it stands: beside you (keeping its place until you are far off or too close), or where its file says
    var now = performance.now(), dt = Math.min(0.5, (now - (va.t || now)) / 1000); va.t = now;
    var hp = headPose(), f = hp.fwd.clone().setY(0); if (f.lengthSq() < 1e-6) f.set(0, 0, -1); f.normalize();
    var feet = rig.position.y, me = new V3(hp.pos.x, feet, hp.pos.z), at = va.def.at;
    if (Array.isArray(at) && at.length >= 2) va.spot = at.length >= 3 ? new V3(+at[0], +at[1], +at[2]) : new V3(+at[0], feet, +at[1]);
    else {
      var dU = va.spot ? Math.hypot(va.spot.x - me.x, va.spot.z - me.z) : 99;
      if (!va.spot || dU > 3.2 || dU < 0.8 || Math.abs(va.spot.y - feet) > 1.2) va.spot = me.clone().add(new V3(-f.z, 0, f.x).multiplyScalar(1.2)).addScaledVector(f, 0.3);
    }
    if (!va.pos || va.pos.distanceTo(va.spot) > 20) va.pos = va.spot.clone();
    var to = va.spot.clone().sub(va.pos), dist = to.length(), step = Math.min(dist, Math.max(1.2, dist * 1.5) * dt);
    if (dist > 1e-3) va.pos.addScaledVector(to, step / dist);
    var lk = Array.isArray(va.def.look) && va.def.look.length >= 3 ? new V3(+va.def.look[0], 0, +va.def.look[2]) : (dist > 0.15 ? va.spot : me);
    var dx = lk.x - va.pos.x, dz = lk.z - va.pos.z;
    if (dx * dx + dz * dz > 0.01) { var wy = Math.atan2(-dx, -dz), dd = Math.atan2(Math.sin(wy - va.yaw), Math.cos(wy - va.yaw)); va.yaw += dd * Math.min(1, dt * 5); }
  }, 50);
  function vaPeers(list) {   // (the visitors' own assistants: each a body of its own beside its person, this page's too)
    var out = list.slice();
    list.forEach(function (p) { var v = p.state && p.state.va; if (v && Array.isArray(v.h) && v.h.length >= 7) out.push({ id: p.id + '~a', name: String(v.n || 'AI Assistant').slice(0, 60), owner: false, asst: true, state: { h: v.h, av: v.av, fade: 1 } }); });
    if (vaVisible()) { var s = vaState(); out.push({ id: 'me~a', name: s.n, owner: false, asst: true, state: { h: s.h, av: s.av, fade: 1 } }); }
    return out;
  }
  function applyRoom(r) {
    var now = performance.now(), seen = {};
    vaPeers(r.peers || []).forEach(function (p, idx) {
      var st = p.state || {}; seen[p.id] = true;
      var a = room.peers[p.id];
      if (!a) {
        a = room.peers[p.id] = makePeerAvatar(p, Object.keys(room.peers).length);
        if (!p.asst) { a.joinPending = (p.name || 'A guest') + (p.owner ? ' (the host) is here' : ' joined'); sendEvent({ type: 'guest-joined', name: p.name, host: !!p.owner }); }   // (the chime and the note: once their body is drawn, see updateRoom; not for a visitor's assistant)
      }
      a.seen = now; a.pname = p.name || 'a guest'; a.powner = !!p.owner;
      if (Array.isArray(st.h) && st.h.length >= 7) { a.tp = v3(st.h, 0); a.tq.copy(q4(st.h, 3)); netSample(a, now); }
      var tfN = st.fade != null ? Math.max(0, Math.min(1, +st.fade)) : 1;
      if (a.tfade != null && tfN < a.tfade - 0.01 && tfN < 0.97) a.leaving = true;          // (going: into a portal, out of the world)
      else if (tfN >= 0.99 || (a.tfade != null && tfN > a.tfade + 0.01)) a.leaving = false;   // (coming)
      a.tfade = tfN;
      a.av = typeof st.av === 'string' ? st.av : null; a.air = !!st.air; a.fly = !!st.fly;
      if (Array.isArray(st.em) && st.em[1] !== a.emId) { var emNew = a.emId !== undefined; a.emId = st.em[1]; if (emNew && a.rig) a.rig.emote = { k: String(st.em[0]), t0: performance.now() }; }   // (a clap or a wave: once, as it comes)
      else if (!Array.isArray(st.em) && a.emId === undefined) a.emId = null;
      a.cr = !!st.cr; a.hs = +st.hs || 0; a.mx = !!st.mx;
      a.as = Array.isArray(st.as) && st.as.length >= 3 ? v3(st.as, 0) : null; a.ct = !!st.ct; a.sg = st.sg && typeof st.sg === 'object' ? st.sg : null;
      a.sit = Array.isArray(st.sit) && st.sit.length >= 4 ? { id: String(st.sit[0]), i: +st.sit[1] || 0, ph: String(st.sit[2]), t: +st.sit[3] || 0, at: now } : null;
      if (Array.isArray(st.cl) && st.cl.length >= 3) a.climb = { h: +st.cl[0], dur: +st.cl[1] || 1, t0: performance.now() - (+st.cl[2] || 0) * 1000 }; else if (!st.cl) a.climb = null;
      var hand = function (h) { return Array.isArray(h) ? v3(h, 0).add(new V3(0, 0.07, 0.01).applyQuaternion(new Q4(h[3], h[4], h[5], h[6]))) : null; };   // the palm, as for your own body
      a.thp = [hand(st.l), hand(st.r)];
      // what they hold
      Object.keys(st.held || {}).forEach(function (id) {
        var o = objects[id], h = st.held[id]; if (!o || o.held.length || !Array.isArray(h)) return;
        var np = v3(h, 0), prev = o.remoteHold;
        var v = prev ? np.clone().sub(prev.p).divideScalar(Math.max(0.05, (now - prev.t) / 1000)).toArray() : [0, 0, 0];
        if (!GUEST) { if (!prev) { markDirty(); } o.remoteHold = { p: np, q: q4(h, 3), s: +h[7] || o.scale, t: now, v: v, by: p.id }; }
      });
      // the host's chat, and its switch for Claude's voice
      if (GUEST && p.owner && chat) {
        if (st.cvo != null) chat.hostVoice = !!st.cvo;
        if (Array.isArray(st.chat) && st.chatN !== chat.n) { var addN = chat.n && st.chat.length ? Math.max(0, +st.chatN - chat.n) : 0; chat.log = st.chat; chat.n = st.chatN; chatSeen(addN); var lm = st.chat[st.chat.length - 1]; if (addN > 0 && !(lm && lm.who === 'guest' && lm.from === (GUEST.name || 'You'))) chatPing(); }
      }
      // the host says where everything is
      if (GUEST && p.owner && st.objs) Object.keys(st.objs).forEach(function (id) {
        var o = objects[id], x = st.objs[id]; if (!o || !Array.isArray(x)) return;
        o.netTarget = { p: v3(x, 0), q: q4(x, 3), s: +x[7] || o.scale };
      });
    });
    Object.keys(room.peers).forEach(function (id) {
      if (seen[id]) return;
      var a = room.peers[id]; removePeerAvatar(a); delete room.peers[id];
      chime(false); note((a.name || 'A guest') + (a.owner ? ' (the host) left' : ' left'));
      sendEvent({ type: 'guest-left', name: a.name });
    });
    voiceSync(r.peers);
    (r.events || []).forEach(function (e) {
      var d = e.data || {};
      if (d.t === 'rtc') { voiceSignal(d); return; }
      if (!GUEST && d.t === 'stage') { stageHear(d.d, { name: d.n || '', from: e.from || '' }); return; }   /* (a guest's message to the world script) */
      if (!GUEST && d.t === 'voicediag' && d.r) { d.r.from = (e.from || ''); try { ctx.assets.put('holodeck/guest-voice.json', JSON.stringify(d.r, null, 1)); } catch (er) { } return; }
      if (!GUEST && d.t === 'micdiag') { d.from = (e.from || ''); d.at = new Date().toISOString(); try { ctx.assets.put('holodeck/guest-mic.json', JSON.stringify(d, null, 1)); } catch (er) { } return; }
      if (!GUEST && d.t === 'diag') { d.from = (e.from || ''); d.at = new Date().toISOString(); try { ctx.assets.put('holodeck/guest-diag.json', JSON.stringify(d, null, 1)); } catch (er) { }
        try { var hd = { at: d.at, ua: navigator.userAgent, gpu: (function () { var gl = renderer.getContext(), x = gl.getExtension('WEBGL_debug_renderer_info'); return x ? gl.getParameter(x.UNMASKED_RENDERER_WEBGL) : '?'; })(), maxTex: renderer.capabilities.maxTextures, exposure: renderer.toneMappingExposure, tests: lightTests(wallMaterial()) }; ctx.assets.put('holodeck/host-diag.json', JSON.stringify(hd, null, 1)); } catch (er) { }
        return; }
      if (SHARE && d.t === 'chat' && d.text) {        // (visitors of a shared world, without its owner here: they chat among themselves; with the owner, the owner's copy wins)
        if (!hostPeer()) { var cpv = room.peers[e.from]; chat.log = chat.log.concat([{ who: 'guest', from: (cpv && cpv.pname) || 'A visitor', text: String(d.text).slice(0, 400) }]).slice(-200); chatDraw(); }
        return;
      }
      if (!GUEST && d.t === 'chat' && d.text) { var cpa = room.peers[e.from]; var cm = { who: 'guest', from: (cpa && cpa.pname) || 'A guest', text: String(d.text).slice(0, 400) }; chatAdd(cm); chatTabsDraw(); return; }
      if (!GUEST && d.t === 'release') {           // a guest let go: thrown with their hand's speed
        var o = objects[d.id]; if (!o || o.held.length) return;
        o.remoteHold = null;
        if (Array.isArray(d.x)) { o.root.position.copy(v3(d.x, 0)); o.root.quaternion.copy(q4(d.x, 3)); }
        if (o.dynamic) setDynamic(o, d.v || [0, 0, 0], d.w || [0, 0, 0]); else setKinematic(o);
        markDirty(); saveSoon();
      }
    });
  }
  // a guest's hand let go of something: the host throws it
  function guestReleased(o, vel) {
    if (!GUEST) return;
    roomEvent({ t: 'release', id: o.id, x: arr7(o.root.position, o.root.quaternion), v: r3(vel.v), w: r3(vel.w) });
    if (shareEdits()) { markDirty(); shareSaveSoon(); }   // (the owner is not here: this visitor's page keeps the change)
  }
  // a guest link to this world (24 hours; it works while you are in the world)
  var INVITE_FILE = 'holodeck/invite.json';
  function invite(by) {
    if (GUEST) { note('Guests cannot invite'); return; }
    if (!world) { note('Open a world first: guests join you in a world'); return; }
    if (!(ctx.room && ctx.room.invite)) { note('Guest links are not on this EsaSim yet (deploy the staging changes)'); return; }
    note('Making a guest link…');
    ctx.room.invite({ room: world.slug, label: world.name }).then(function (r) {
      var info_ = { url: r.url, expires: r.expires, world: world.slug, name: world.name, t: new Date().toISOString(), by: by || 'you' };
      try { navigator.clipboard.writeText(r.url).catch(function () { }); } catch (e) { }
      showInvite(info_);
      if (ctx.assets.put) ctx.assets.put(INVITE_FILE, JSON.stringify(info_, null, 1)).catch(function () { });
      note('Guest link ready (copied): it works for 24 hours, while you are in ' + world.name);
      sendEvent({ type: 'invite', world: world.slug, expires: r.expires });
    }, function (e) { note('No guest link: ' + (e && e.message || e)); });
  }
  var inviteBox = null;
  function showInvite(i) {
    if (!inviteBox) {
      inviteBox = document.createElement('div');
      inviteBox.style.cssText = 'position:absolute;left:50%;top:18%;transform:translateX(-50%);z-index:8;width:min(560px,92%);background:rgba(18,21,30,.96);border:1px solid #39415c;border-radius:14px;padding:18px 20px;color:#e8ebf2;font:14px system-ui,sans-serif;box-shadow:0 18px 50px rgba(0,0,0,.5)';
      el.appendChild(inviteBox);
    }
    inviteBox.innerHTML = '<b style="font-size:16px">Guest link for ' + esc(i.name) + '</b><div style="margin:8px 0 10px;color:#9aa3b8">Anyone with this link can join you in this world from a browser, without an account, for 24 hours, while you are in it.</div>'
      + '<input readonly style="width:100%;box-sizing:border-box;padding:9px 10px;border-radius:8px;border:1px solid #39415c;background:#0f1218;color:#fff;font-size:13px" value="' + esc(i.url) + '">'
      + '<div style="display:flex;gap:8px;margin-top:12px;justify-content:flex-end"><button class="vr-btn" data-a="copy">Copy</button><button class="vr-btn" data-a="close">Close</button></div>';
    inviteBox.style.display = '';
    listen(inviteBox.querySelector('input'), 'focus', function (e) { e.target.select(); });
    inviteBox.querySelector('[data-a=copy]').onclick = function () { try { navigator.clipboard.writeText(i.url); note('Copied'); } catch (e) { } };
    inviteBox.querySelector('[data-a=close]').onclick = function () { inviteBox.style.display = 'none'; };
  }
  function esc(s) { return String(s == null ? '' : s).replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; }); }
  // a guest comes straight into the host's world
  function startGuest() {
    stat.style.display = 'none';                 // a guest sees the world only: no status panel
    note('Welcome, ' + GUEST.name + ': joining ' + (GUEST.label || GUEST.room) + '…');
    applyDirectorDef({ mode: 'follow', target: 'user', distance: 3.2, side: 1.4 });
    var tries = 0;
    function go(slug, name) {
      if (ctx.assets.find('worlds/' + slug + '/scene.json')) { openWorld(slug, name); return; }
      if (++tries < 20) later(function () { go(slug, name); }, 500); else note('This world is not there any more');
    }
    // where the host is now (holodeck/host-world.json, if the host opened a world in the last 12 hours), else the link's world
    // the world the link was made for (the host's world now only when that one is not there any more); after that the
    // guest follows the host when the host goes to another world
    hostWorld(function (h) {
      guestFollow.id = h ? h.id : null;
      if (GUEST.room && ctx.assets.find('worlds/' + GUEST.room + '/scene.json')) go(GUEST.room, GUEST.label || GUEST.room);
      else if (h && h.world) go(h.world, h.name);
      else go(GUEST.room, GUEST.label || GUEST.room);
    });
  }
  var guestFollow = { id: undefined, busy: false };
  function hostWorld(cb) {
    var a = ctx.assets.find('holodeck/host-world.json'); if (!a) { cb(null); return; }
    ctx.assets.json(a).then(function (d) {
      if (!d || !d.world || (d.t && Date.now() - Date.parse(d.t) > 12 * 3600 * 1000)) { cb({ id: a.id }); return; }
      cb({ id: a.id, world: String(d.world), name: d.name || d.world });
    }, function () { cb(null); });
  }
  function guestFollowHost() {                   // (the host went to another world: the guest no longer goes too; they stay, and go through portals themselves)
    return;
    if (!GUEST || guestFollow.id === undefined || guestFollow.busy) return;
    var a = ctx.assets.find('holodeck/host-world.json'); if (!a || a.id === guestFollow.id) return;
    guestFollow.busy = true;
    hostWorld(function (h) {
      guestFollow.busy = false; if (!h) return; guestFollow.id = h.id;
      if (!h.world || (world && world.slug === h.world) || !ctx.assets.find('worlds/' + h.world + '/scene.json')) return;
      note('The host went to ' + h.name + ': following…'); openWorld(h.world, h.name);
    });
  }
  on('assets', guestFollowHost);

  // ---------------------------------------------------------------- the frame loop
  var FLARE_LAYER = 7;
  var clock = new THREE.Clock(), frames = 0, fpsT = performance.now(), dirT = 0, wristT = 0, statT = 0, frameNo = 0, dirShadowT = 0;
  renderer.shadowMap.autoUpdate = false; dirRenderer.shadowMap.autoUpdate = false;   // shadows redrawn every 3rd frame (the hall stands still), not every frame
  // ---------------------------------------------------------------- lens flare: the sun's glare, ghosts across the view, a veil when you look straight at it
  var flare = (function () {
    function tex(draw) { var c = document.createElement('canvas'); c.width = c.height = 128; var g = c.getContext('2d'); draw(g); var t = new THREE.CanvasTexture(c); if (THREE.SRGBColorSpace) t.colorSpace = THREE.SRGBColorSpace; return t; }
    function radial(stops) { return tex(function (g) { var gr = g.createRadialGradient(64, 64, 0, 64, 64, 64); stops.forEach(function (s) { gr.addColorStop(s[0], s[1]); }); g.fillStyle = gr; g.fillRect(0, 0, 128, 128); }); }
    var glowT = radial([[0, 'rgba(255,250,235,1)'], [0.08, 'rgba(255,235,190,0.9)'], [0.3, 'rgba(255,190,120,0.25)'], [1, 'rgba(255,160,90,0)']]);
    var ghostT = radial([[0, 'rgba(255,255,255,0.0)'], [0.55, 'rgba(255,255,255,0.08)'], [0.8, 'rgba(255,255,255,0.35)'], [0.9, 'rgba(255,255,255,0.12)'], [1, 'rgba(255,255,255,0)']]);
    var discT = radial([[0, 'rgba(255,255,255,0.5)'], [0.7, 'rgba(255,255,255,0.25)'], [1, 'rgba(255,255,255,0)']]);
    var streakT = tex(function (g) { var gr = g.createLinearGradient(0, 0, 128, 0); gr.addColorStop(0, 'rgba(255,220,170,0)'); gr.addColorStop(0.5, 'rgba(255,240,215,1)'); gr.addColorStop(1, 'rgba(255,220,170,0)'); g.fillStyle = gr; g.fillRect(0, 60, 128, 8); var v = g.createRadialGradient(64, 64, 0, 64, 64, 64); v.addColorStop(0, 'rgba(255,255,255,0.0)'); g.globalCompositeOperation = 'destination-in'; var m = g.createLinearGradient(0, 0, 0, 128); m.addColorStop(0, 'rgba(0,0,0,0)'); m.addColorStop(0.5, 'rgba(0,0,0,1)'); m.addColorStop(1, 'rgba(0,0,0,0)'); g.fillStyle = m; g.fillRect(0, 0, 128, 128); });
    function mat(t, c) { return new THREE.SpriteMaterial({ map: t, color: new THREE.Color(c), transparent: true, blending: THREE.AdditiveBlending, depthTest: false, depthWrite: false, fog: false, toneMapped: false }); }
    var grp = new THREE.Group(); grp.name = 'lens flare'; grp.renderOrder = 999;
    var glow = new THREE.Sprite(mat(glowT, '#ffffff')), streak = new THREE.Sprite(mat(streakT, '#ffe2b8'));
    var ghosts = [[0.25, 0.10, ghostT, '#ffd28a'], [0.45, 0.05, discT, '#7fd0ff'], [0.62, 0.16, ghostT, '#ff9a6a'], [0.78, 0.07, discT, '#b8ff9a'], [1.05, 0.22, ghostT, '#c99aff'], [1.25, 0.09, discT, '#ffcf7a']].map(function (g) { var sp = new THREE.Sprite(mat(g[2], g[3])); sp.userData.k = g[0]; sp.userData.s = g[1]; grp.add(sp); return sp; });
    var veil = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.MeshBasicMaterial({ color: 0xfff0d8, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthTest: false, depthWrite: false, toneMapped: false }));
    veil.position.set(0, 0, -0.25); veil.renderOrder = 1000; veil.frustumCulled = false;
    grp.add(glow); grp.add(streak); [glow, streak, veil].forEach(function (o) { o.renderOrder = 999; o.frustumCulled = false; }); ghosts.forEach(function (o) { o.renderOrder = 999; o.frustumCulled = false; });
    scene.add(grp); camera.add(veil);
    [glow, streak, veil].concat(ghosts).forEach(function (o) { o.layers.set(FLARE_LAYER); }); camera.layers.enable(FLARE_LAYER);   // (not in the director's picture)
    var ray = new THREE.Raycaster(), vis = 0, seen = 0, rayT = 0, S = new V3(), F = new V3(), C = new V3(), D = new V3(), Q = new Q4();
    var hallBox = new THREE.Box3(new V3(-10.75, -1, -7.75), new V3(10.75, 9.2, 7.75)), BOX = new V3();
    function occluded(from) {            // cheap: the hall blocks the sun (no ray against the scene's triangles: that cost hundreds of ms a frame)
      if (hallBox.containsPoint(from)) return true;
      ray.set(from, S); return !!ray.ray.intersectBox(hallBox, BOX);
    }
    return function update(now, dt) {
      var cam = viewCam(); if (!skyState.mesh) { grp.visible = veil.visible = false; return; }
      S.copy(sunOff).normalize(); cam.getWorldPosition(C); cam.getWorldQuaternion(Q); F.set(0, 0, -1).applyQuaternion(Q);
      var facing = S.dot(F);
      if (now - rayT > 140) { rayT = now; seen = facing > 0.55 && S.y > -0.02 && !occluded(C) ? 1 : 0; }
      vis += (seen - vis) * Math.min(1, dt * 10);
      var k = vis * Math.max(0, (facing - 0.55) / 0.45);   // 0 at the edge of the view, 1 looking right at the sun
      grp.visible = veil.visible = k > 0.003;
      if (!grp.visible) return;
      var dist = 6;
      glow.position.copy(C).addScaledVector(S, dist); glow.scale.setScalar(dist * (0.35 + 0.9 * k * k)); glow.material.opacity = Math.min(1, 0.4 + k);
      streak.position.copy(glow.position); streak.scale.set(dist * 2.2 * k, dist * 0.5 * k, 1); streak.material.opacity = k * 0.8;
      ghosts.forEach(function (g) {          // along the line from the sun through the middle of the view, and beyond
        D.copy(S).addScaledVector(F.clone().sub(S), 2 * g.userData.k).normalize();
        g.position.copy(C).addScaledVector(D, dist); g.scale.setScalar(dist * g.userData.s); g.material.opacity = k * k * 0.9;
      });
      veil.material.opacity = Math.pow(k, 3) * 0.42;    // hard to look into
    };
  })();
  // ---------------------------------------------------------------- bloom: bright things glow (the sun, the sky in the
  // windows, the chandelier, the lanterns). On the screen (you without a headset, your guests, the director's view) it
  // is a real glow pass: the hall drawn into a bright-range picture, its brightest parts blurred over five smaller
  // pictures and added back, then the tone curve. In the headset a pass per eye costs too much: soft halos instead.
  var bloom = (function () {
    var full = null, mips = [], w = 0, h = 0;
    var quadCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1), quadScene = new THREE.Scene();
    var quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), null); quad.frustumCulled = false; quadScene.add(quad);
    var VS = 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }';
    function mat(fs, uni, tm) { return new THREE.ShaderMaterial({ uniforms: uni, vertexShader: VS, fragmentShader: fs, depthTest: false, depthWrite: false, toneMapped: !!tm }); }
    // the bright parts, at half size (a soft knee above the threshold)
    var bright = mat('uniform sampler2D tSrc; uniform vec2 texel; uniform float thr; varying vec2 vUv;' +
      'vec3 tap(vec2 o){ vec3 c = texture2D(tSrc, vUv + o*texel).rgb; float l = max(c.r, max(c.g, c.b)); float k = clamp((l - thr)/(1.0 - thr + 1e-4), 0.0, 1.0); return c * k*k; }' +
      'void main(){ vec3 c = tap(vec2(-1.0,-1.0)) + tap(vec2(1.0,-1.0)) + tap(vec2(-1.0,1.0)) + tap(vec2(1.0,1.0)); gl_FragColor = vec4(c*0.25, 1.0); }',
      { tSrc: { value: null }, texel: { value: new THREE.Vector2() }, thr: { value: 1 } });
    var down = mat('uniform sampler2D tSrc; uniform vec2 texel; varying vec2 vUv;' +
      'void main(){ vec3 c = texture2D(tSrc, vUv).rgb*4.0 + texture2D(tSrc, vUv + vec2(-1.0,-1.0)*texel).rgb + texture2D(tSrc, vUv + vec2(1.0,-1.0)*texel).rgb + texture2D(tSrc, vUv + vec2(-1.0,1.0)*texel).rgb + texture2D(tSrc, vUv + vec2(1.0,1.0)*texel).rgb; gl_FragColor = vec4(c/8.0, 1.0); }',
      { tSrc: { value: null }, texel: { value: new THREE.Vector2() } });
    var up = mat('uniform sampler2D tSrc; uniform vec2 texel; uniform float rad; varying vec2 vUv;' +
      'void main(){ vec2 t = texel*rad; vec3 c = texture2D(tSrc, vUv + vec2(-2.0,0.0)*t).rgb + texture2D(tSrc, vUv + vec2(2.0,0.0)*t).rgb + texture2D(tSrc, vUv + vec2(0.0,-2.0)*t).rgb + texture2D(tSrc, vUv + vec2(0.0,2.0)*t).rgb' +
      ' + 2.0*(texture2D(tSrc, vUv + vec2(-1.0,-1.0)*t).rgb + texture2D(tSrc, vUv + vec2(1.0,-1.0)*t).rgb + texture2D(tSrc, vUv + vec2(-1.0,1.0)*t).rgb + texture2D(tSrc, vUv + vec2(1.0,1.0)*t).rgb); gl_FragColor = vec4(c/12.0, 1.0); }',
      { tSrc: { value: null }, texel: { value: new THREE.Vector2() }, rad: { value: 1 } });
    up.blending = THREE.AdditiveBlending; up.transparent = true;
    // the last pass: the glow added, and the edges smoothed (FXAA: along a hard step in the finished picture, the colours
    // either side blended, on top of the 4 samples a pixel: thin bright lines, the steps' edges, hair)
    var comp = mat('uniform sampler2D tSrc; uniform sampler2D tBloom; uniform float strength; uniform vec2 texel; varying vec2 vUv;' +
      'float lu(vec3 c){ return dot(c, vec3(0.299, 0.587, 0.114)); }' +
      'vec3 fxaa(vec2 uv){ vec3 nw = texture2D(tSrc, uv + vec2(-1.0,-1.0)*texel).rgb, ne = texture2D(tSrc, uv + vec2(1.0,-1.0)*texel).rgb, sw = texture2D(tSrc, uv + vec2(-1.0,1.0)*texel).rgb, se = texture2D(tSrc, uv + vec2(1.0,1.0)*texel).rgb, m = texture2D(tSrc, uv).rgb;' +
      ' float a = lu(nw), b = lu(ne), c = lu(sw), d = lu(se), e = lu(m), lo = min(e, min(min(a, b), min(c, d))), hi = max(e, max(max(a, b), max(c, d)));' +
      ' if (hi - lo < max(0.0312, hi * 0.125)) return m;' +
      ' vec2 dir = vec2(-((a + b) - (c + d)), (a + c) - (b + d)); float red = max((a + b + c + d) * 0.03125, 0.0078125), rcp = 1.0 / (min(abs(dir.x), abs(dir.y)) + red);' +
      ' dir = clamp(dir * rcp, vec2(-8.0), vec2(8.0)) * texel;' +
      ' vec3 A = 0.5 * (texture2D(tSrc, uv + dir * (1.0/3.0 - 0.5)).rgb + texture2D(tSrc, uv + dir * (2.0/3.0 - 0.5)).rgb);' +
      ' vec3 B = A * 0.5 + 0.25 * (texture2D(tSrc, uv - dir * 0.5).rgb + texture2D(tSrc, uv + dir * 0.5).rgb);' +
      ' float lb = lu(B); return (lb < lo || lb > hi) ? A : B; }' +
      'void main(){ vec3 b = texture2D(tBloom, vUv).rgb * strength; vec3 c = fxaa(vUv); gl_FragColor = vec4(c + b * (1.0 - c * 0.5), 1.0); }',
      { tSrc: { value: null }, tBloom: { value: null }, strength: { value: 0.35 }, texel: { value: new THREE.Vector2() } }, false);
    function rt(a, b, ms) { return new THREE.WebGLRenderTarget(a, b, { type: THREE.HalfFloatType, depthBuffer: !!ms, samples: ms || 0, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter }); }
    function size(a, b) {
      if (a === w && b === h && full) return;
      w = a; h = b; if (full) full.dispose(); mips.forEach(function (m) { m.dispose(); }); mips = [];
      // the hall is drawn as on the screen (tone curve and colours already applied): marked as the headset's kind of
      // picture, every material keeps the very shader it uses on the screen (no switching between two versions a frame)
      full = new THREE.WebGLRenderTarget(w, h, { samples: 4, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter }); full.texture.colorSpace = THREE.SRGBColorSpace; full.texture.internalFormat = 'RGBA8'; full.isXRRenderTarget = true;
      var mw = w, mh = h; for (var i = 0; i < 5; i++) { mw = Math.max(1, mw >> 1); mh = Math.max(1, mh >> 1); mips.push(rt(mw, mh, 0)); }
    }
    function pass(m, src, dst) { quad.material = m; if (m.uniforms.tSrc) m.uniforms.tSrc.value = src.texture; renderer.setRenderTarget(dst); renderer.render(quadScene, quadCam); }
    function render(sc, cam) {
      var c = bloomConf, v = renderer.getDrawingBufferSize(new THREE.Vector2());
      size(v.x | 0, v.y | 0);
      var ac = renderer.autoClear;
      renderer.setRenderTarget(full); renderer.render(sc, cam); prof.sceneCalls = renderer.info.render.calls; prof.sceneTris = renderer.info.render.triangles;
      renderer.autoClear = true;
      bright.uniforms.texel.value.set(1 / w, 1 / h); bright.uniforms.thr.value = Math.min(0.98, c.threshold); pass(bright, full, mips[0]);
      for (var i = 1; i < mips.length; i++) { down.uniforms.texel.value.set(1 / mips[i - 1].width, 1 / mips[i - 1].height); pass(down, mips[i - 1], mips[i]); }
      renderer.autoClear = false;                  // up the chain: each smaller picture added onto the bigger one
      for (i = mips.length - 1; i > 0; i--) { up.uniforms.texel.value.set(1 / mips[i].width, 1 / mips[i].height); up.uniforms.rad.value = c.radius; pass(up, mips[i], mips[i - 1]); }
      renderer.autoClear = true;
      comp.uniforms.tBloom.value = mips[0].texture; comp.uniforms.strength.value = c.strength; comp.uniforms.texel.value.set(1 / w, 1 / h); pass(comp, full, null);
      renderer.autoClear = ac;
    }
    function dispose() { if (full) full.dispose(); mips.forEach(function (m) { m.dispose(); }); full = null; mips = []; [bright, down, up, comp].forEach(function (m) { m.dispose(); }); quad.geometry.dispose(); }
    return { render: render, dispose: dispose };
  })();
  // halos in the headset: a soft additive glow around each bright light source (things that shine: emissive parts)
  var halos = (function () {
    var cv = document.createElement('canvas'); cv.width = cv.height = 64; var g = cv.getContext('2d'), gr = g.createRadialGradient(32, 32, 0, 32, 32, 32);
    gr.addColorStop(0, 'rgba(255,255,255,0.55)'); gr.addColorStop(0.25, 'rgba(255,255,255,0.18)'); gr.addColorStop(0.6, 'rgba(255,255,255,0.04)'); gr.addColorStop(1, 'rgba(255,255,255,0)');
    g.fillStyle = gr; g.fillRect(0, 0, 64, 64); var tex = new THREE.CanvasTexture(cv); tex.colorSpace = THREE.SRGBColorSpace;
    var list = [], scanT = 0, shown = false, box = new THREE.Box3(), sph = new THREE.Sphere();
    function inScene(o) { while (o) { if (o === scene) return true; o = o.parent; } return false; }
    function scan() {
      list = list.filter(function (h) { if (inScene(h.src) && h.src.visible) return true; if (h.sp.parent) h.sp.parent.remove(h.sp); h.sp.material.dispose(); return false; });
      var have = new Set(list.map(function (h) { return h.src; }));
      scene.traverse(function (o) {
        if (!o.isMesh || have.has(o) || !o.visible || o.userData.halo === false) return;
        var m = o.material; if (!m || Array.isArray(m) || !m.emissive || !(m.emissiveIntensity * Math.max(m.emissive.r, m.emissive.g, m.emissive.b) >= 1.2)) return;
        if (!o.geometry.boundingSphere) o.geometry.computeBoundingSphere();
        var r = o.geometry.boundingSphere.radius; if (!(r > 0.005)) return;
        var sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, color: m.emissive.clone().multiplyScalar(Math.min(2, m.emissiveIntensity * 0.5)), blending: THREE.AdditiveBlending, depthWrite: false, transparent: true, toneMapped: false }));
        sp.userData.halo = false; sp.renderOrder = 5; sp.raycast = function () { }; sp.visible = shown;
        sp.position.copy(o.geometry.boundingSphere.center); o.add(sp);
        list.push({ src: o, sp: sp, r: r });
      });
      list.forEach(function (h) { var s = new V3(); h.src.getWorldScale(s); var k = h.r * 3.2; h.sp.scale.set(k, k, k); h.sp.userData.k = k; });
    }
    function tick(now) {
      var on = false;
      if (on && now - scanT > 3000) { scanT = now; scan(); }
      if (on !== shown) { shown = on; list.forEach(function (h) { h.sp.visible = on; }); }
    }
    function dispose() { list.forEach(function (h) { if (h.sp.parent) h.sp.parent.remove(h.sp); h.sp.material.dispose(); }); list = []; tex.dispose(); }
    return { tick: tick, dispose: dispose };
  })();
  // ---------------------------------------------------------------- the settings (the gear, top right): the scene's
  // light, glow and beams, changed live with sliders and kept in the world's lighting.json
  var gear = document.createElement('button'); gear.className = 'vr-ico'; gear.title = 'Settings'; gear.innerHTML = svg(ICON.gear); gear.style.order = 8;
  var helpBtn = document.createElement('button'); helpBtn.className = 'vr-ico'; helpBtn.title = 'Controls'; helpBtn.textContent = '?'; helpBtn.style.order = 7;   // (the controls: next to the gear)
  helpBtn.onclick = function () { var on = help.style.display !== 'block'; help.style.display = on ? 'block' : 'none'; helpBtn.classList.toggle('on', on); };
  topRow.appendChild(helpBtn);
  var setPanel = document.createElement('div');
  setPanel.style.cssText = 'position:absolute;top:52px;right:10px;z-index:7;display:none;width:300px;max-height:calc(100% - 120px);overflow:auto;padding:12px 14px;border-radius:12px;background:rgba(16,19,27,.95);border:1px solid #333a4d;box-shadow:0 10px 30px rgba(0,0,0,.5);font:13px system-ui,sans-serif;color:#e8ebf2';

  topRow.appendChild(gear); el.appendChild(setPanel);
  // ---------------------------------------------------------------- the chat: one for everyone in the room, in every world (the
  // host keeps it, holodeck/chat.json, and sends it to the guests), and the host's own line to Claude (holodeck/claude-chat.json,
  // which Claude reads). Claude answers in holodeck/claude-says.json { "seq": 1, "t": "<ISO time>", "text": "..." }: into the
  // chat, over its head and out loud for everyone (while the host's "Claude voice" is on)
  var chat = { log: [], n: 0, changed: 0, clog: [], tab: 'all', open: false, unread: 0, saysId: null, saysSeq: null, hostVoice: true, loaded: false, sendN: 0 };
  function claudeVoiceOn() { if (!chat) return true; return GUEST ? chat.hostVoice !== false : claudeVoicePref !== false; }
  function putQuiet(path, text) { try { var pr = ctx.assets.put(path, text); if (pr && pr.catch) pr.catch(function () { }); } catch (e) { } }
  var chatBtn = document.createElement('button'); chatBtn.className = 'vr-tab r'; chatBtn.title = 'The chat';   // (a tab on the right edge)
  var chatBox = document.createElement('div');                                                                // (the chat: slides in from the right)
  chatBox.style.cssText = 'position:absolute;right:0;top:0;bottom:0;z-index:12;visibility:hidden;display:flex;flex-direction:column;width:340px;max-width:92%;transform:translateX(102%);transition:transform .3s ease;background:rgba(11,14,22,.6);-webkit-backdrop-filter:blur(6px);backdrop-filter:blur(6px);border-left:1px solid rgba(120,140,200,.18);box-shadow:-8px 0 30px rgba(0,0,0,.3);font:13px system-ui,sans-serif;color:#e8ebf2;overflow:hidden';
  // (its width: drag its left edge; kept for next time where the page may keep it)
  (function () {
    var CW_KEY = 'holodeck.chatW', w0 = 0; try { w0 = +localStorage.getItem(CW_KEY) || 0; } catch (e) { }
    if (w0 >= 260) chatBox.style.width = w0 + 'px';
    var grip = document.createElement('div'); grip.title = 'Drag to make the chat wider or narrower';
    grip.style.cssText = 'position:absolute;left:0;top:0;bottom:0;width:7px;cursor:ew-resize;z-index:2;background:transparent';
    grip.onmouseenter = function () { grip.style.background = 'rgba(120,140,200,.25)'; }; grip.onmouseleave = function () { if (!grip.drag) grip.style.background = 'transparent'; };
    grip.addEventListener('pointerdown', function (e) {
      e.preventDefault(); e.stopPropagation(); grip.drag = { x: e.clientX, w: chatBox.getBoundingClientRect().width }; try { grip.setPointerCapture(e.pointerId); } catch (er) { }
      chatBox.style.transition = 'none';
    });
    grip.addEventListener('pointermove', function (e) {
      if (!grip.drag) return; var max = Math.max(280, (chatBox.parentNode ? chatBox.parentNode.clientWidth : window.innerWidth) * 0.9);
      var nw = Math.max(260, Math.min(max, grip.drag.w + (grip.drag.x - e.clientX))); chatBox.style.width = Math.round(nw) + 'px';
    });
    var end = function () { if (!grip.drag) return; grip.drag = null; grip.style.background = 'transparent'; chatBox.style.transition = 'transform .3s ease'; try { localStorage.setItem(CW_KEY, String(parseInt(chatBox.style.width, 10) || 340)); } catch (er) { } };
    grip.addEventListener('pointerup', end); grip.addEventListener('pointercancel', end);
    chatBox.appendChild(grip);
  })();
  var chatHead = document.createElement('div'); chatHead.style.cssText = 'display:flex;align-items:center;justify-content:space-between;padding:16px 16px 6px';
  var chatTitle = document.createElement('div'); chatTitle.textContent = 'Chat'; chatTitle.style.cssText = 'font-weight:600;font-size:16px';
  var chatX = document.createElement('button'); chatX.textContent = '\u2715'; chatX.title = 'Close'; chatX.style.cssText = 'border:0;background:transparent;color:#aab3c9;font-size:16px;cursor:pointer;padding:4px 6px';
  chatHead.appendChild(chatTitle); chatHead.appendChild(chatX); chatBox.appendChild(chatHead);
  var chatTabs = document.createElement('div'); chatTabs.style.cssText = 'display:flex;gap:4px;padding:8px 8px 0';
  var chatList = document.createElement('div'); chatList.style.cssText = 'flex:1;min-height:0;overflow:auto;padding:10px 10px 4px;display:flex;flex-direction:column;gap:8px';
  var chatForm = document.createElement('div'); chatForm.style.cssText = 'display:flex;gap:6px;padding:8px;border-top:1px solid #2a3046';
  var chatIn = document.createElement('input'); chatIn.type = 'text'; chatIn.maxLength = 400;
  chatIn.style.cssText = 'flex:1;min-width:0;background:#0d1018;color:#e8ebf2;border:1px solid #39415c;border-radius:8px;padding:6px 8px;font:inherit';
  var chatSend = document.createElement('button'); chatSend.className = 'vr-btn'; chatSend.textContent = 'Send';
  // emojis: a button by the box opens a row of them; one clicked goes in where the cursor is
  var chatEmoBtn = document.createElement('button'); chatEmoBtn.type = 'button'; chatEmoBtn.textContent = '\ud83d\ude42'; chatEmoBtn.title = 'Emojis';
  chatEmoBtn.style.cssText = 'border:1px solid #39415c;background:#0d1018;border-radius:8px;padding:2px 7px;font-size:17px;line-height:1;cursor:pointer';
  // all the emojis, in groups (tabs): made from Unicode's own ranges, keeping what shows as an emoji; flags from the country codes
  var chatEmo = document.createElement('div'); chatEmo.style.cssText = 'display:none;flex-direction:column;border-top:1px solid #2a3046';
  var emoTabs = document.createElement('div'); emoTabs.style.cssText = 'display:flex;gap:2px;padding:4px 6px 0;flex-wrap:wrap';
  var emoGrid = document.createElement('div'); emoGrid.style.cssText = 'display:flex;flex-wrap:wrap;gap:1px;padding:4px 6px 6px;height:190px;overflow:auto;align-content:flex-start';
  chatEmo.appendChild(emoTabs); chatEmo.appendChild(emoGrid);
  var EMO_RE = (function () { try { return new RegExp('^\\p{Emoji_Presentation}$', 'u'); } catch (e) { return null; } })();
  function emoRange(list) {
    var out = [];
    list.forEach(function (r) { for (var c = r[0]; c <= r[1]; c++) { var ch = String.fromCodePoint(c); if (!EMO_RE || EMO_RE.test(ch)) out.push(ch); } });
    return out;
  }
  var EMO_FLAGS = 'IT US GB FR DE ES PT NL BE CH AT IE SE NO DK FI PL CZ GR RO HU UA RU TR IL EG MA ZA NG KE IN PK CN JP KR TW HK SG TH VN ID PH MY AU NZ CA MX BR AR CL CO PE VE CU EU UN'.split(' ');
  var EMO_GROUPS = [
    ['\ud83d\ude00', 'Smileys', function () { return emoRange([[0x1F600, 0x1F64F], [0x1F910, 0x1F92F], [0x1F970, 0x1F97A], [0x1FAE0, 0x1FAE8]]); }],
    ['\ud83d\udc4b', 'People', function () { return emoRange([[0x1F440, 0x1F4AA], [0x1F574, 0x1F57A], [0x1F590, 0x1F596], [0x1F930, 0x1F93E], [0x1F9B0, 0x1F9DF], [0x1FAC0, 0x1FAC5], [0x1FAF0, 0x1FAF8], [0x270A, 0x270B]]); }],
    ['\ud83d\udc36', 'Animals and nature', function () { return emoRange([[0x1F300, 0x1F320], [0x1F330, 0x1F343], [0x1F400, 0x1F43F], [0x1F980, 0x1F9AE], [0x1FAB0, 0x1FABD], [0x1F490, 0x1F4AE]]); }],
    ['\ud83c\udf55', 'Food and drink', function () { return emoRange([[0x1F344, 0x1F37F], [0x1F950, 0x1F96F], [0x1F9C0, 0x1F9CF], [0x1FAD0, 0x1FADB], [0x2615, 0x2615]]); }],
    ['\ud83d\ude80', 'Travel and places', function () { return emoRange([[0x1F680, 0x1F6FF], [0x1F3D4, 0x1F3F0], [0x1F5FA, 0x1F5FF], [0x26EA, 0x26FD], [0x2708, 0x2708]]); }],
    ['\u26bd', 'Activities', function () { return emoRange([[0x1F380, 0x1F3D3], [0x1F93A, 0x1F94F], [0x1F9E0, 0x1F9FF], [0x1FA70, 0x1FA7C], [0x1FA80, 0x1FAAF], [0x26BD, 0x26BE]]); }],
    ['\ud83d\udca1', 'Objects', function () { return emoRange([[0x1F4AB, 0x1F53D], [0x1F549, 0x1F573], [0x1F57B, 0x1F5F9], [0x231A, 0x23FF]]); }],
    ['\u2764\ufe0f', 'Symbols', function () { return ['\u2764\ufe0f', '\ud83e\udde1', '\ud83d\udc9b', '\ud83d\udc9a', '\ud83d\udc99', '\ud83d\udc9c', '\ud83d\udda4', '\ud83e\udd0d', '\ud83e\udd0e', '\u2728', '\u2b50', '\u26a1', '\u2705', '\u274c', '\u2753', '\u2757', '\u2795', '\u2796', '\u27a1\ufe0f', '\u2b05\ufe0f', '\u2b06\ufe0f', '\u2b07\ufe0f', '\u267b\ufe0f', '\u262e\ufe0f', '\u2622\ufe0f', '\u26a0\ufe0f', '\u2714\ufe0f', '\u2716\ufe0f', '\u00a9\ufe0f', '\u00ae\ufe0f', '\u2122\ufe0f'].concat(emoRange([[0x1F51E, 0x1F53D], [0x1F7E0, 0x1F7EB], [0x2648, 0x2653], [0x26AA, 0x26AB], [0x2B1B, 0x2B1C]])); }],
    ['\ud83c\udfc1', 'Flags', function () { return ['\ud83c\udfc1', '\ud83d\udea9', '\ud83c\udff3\ufe0f', '\ud83c\udff4', '\ud83c\udff3\ufe0f\u200d\ud83c\udf08'].concat(EMO_FLAGS.map(function (cc) { return String.fromCodePoint(0x1F1E6 + cc.charCodeAt(0) - 65, 0x1F1E6 + cc.charCodeAt(1) - 65); })); }]
  ];
  var emoCache = {}, emoTab = 0;
  function emoInsert(em) {
    if (chatIn.disabled) return;
    var st = chatIn.selectionStart != null ? chatIn.selectionStart : chatIn.value.length, en = chatIn.selectionEnd != null ? chatIn.selectionEnd : st;
    var v = chatIn.value.slice(0, st) + em + chatIn.value.slice(en); if (v.length > chatIn.maxLength) return;
    chatIn.value = v; chatIn.focus(); try { chatIn.setSelectionRange(st + em.length, st + em.length); } catch (e) { }
  }
  function emoShow(i) {
    emoTab = i; Array.prototype.forEach.call(emoTabs.children, function (t, k) { t.style.background = k === i ? '#2f4ae0' : 'transparent'; });
    var list = emoCache[i] || (emoCache[i] = EMO_GROUPS[i][2]()); emoGrid.innerHTML = '';
    list.forEach(function (em) {
      var b = document.createElement('button'); b.type = 'button'; b.textContent = em;
      b.style.cssText = 'border:0;background:transparent;font-size:20px;line-height:1;padding:3px;cursor:pointer;border-radius:6px;width:32px;height:32px';
      b.onmouseenter = function () { b.style.background = '#232a3d'; }; b.onmouseleave = function () { b.style.background = 'transparent'; };
      b.onclick = function () { emoInsert(em); };
      emoGrid.appendChild(b);
    });
    emoGrid.scrollTop = 0;
  }
  EMO_GROUPS.forEach(function (g, i) {
    var t = document.createElement('button'); t.type = 'button'; t.textContent = g[0]; t.title = g[1];
    t.style.cssText = 'border:0;background:transparent;font-size:17px;line-height:1;padding:4px 5px;cursor:pointer;border-radius:6px';
    t.onclick = function () { emoShow(i); }; emoTabs.appendChild(t);
  });
  chatEmoBtn.onclick = function () { var open = chatEmo.style.display === 'none'; chatEmo.style.display = open ? 'flex' : 'none'; if (open && !emoGrid.children.length) emoShow(emoTab); };
  chatForm.appendChild(chatEmoBtn); chatForm.appendChild(chatIn); chatForm.appendChild(chatSend);
  chatBox.appendChild(chatTabs); chatBox.appendChild(chatList); chatBox.appendChild(chatEmo); chatBox.appendChild(chatForm);
  el.appendChild(chatBtn); el.appendChild(chatBox); ownClicks(chatBtn);
  ['pointerdown', 'wheel', 'keydown', 'keyup'].forEach(function (t) { chatBox.addEventListener(t, function (e) { e.stopPropagation(); }); });
  function chatTabsDraw() {
    chatTabs.innerHTML = '';
    chatTabs.style.display = GUEST && !vaOn() ? 'none' : 'flex';
    var tabs = [['all', 'Everyone']];
    if (!GUEST || vaOn()) tabs.push(['claude', GUEST ? 'My AI Assistant' : 'AI Assistant']);
    tabs.forEach(function (t) {
      var b = document.createElement('button'); b.className = 'vr-btn' + (chat.tab === t[0] ? ' on' : ''); b.textContent = t[1]; b.style.padding = '4px 10px'; b.style.fontSize = '12px';
      b.onclick = function () { chat.tab = t[0]; chatTabsDraw(); chatDraw(); chatIn.focus(); }; chatTabs.appendChild(b);
    });
    if (!GUEST && chat.tab === 'all') {                    // the host empties the Everyone chat, for everyone (a second click within 3 s confirms)
      var cb = document.createElement('button'); cb.className = 'vr-btn'; cb.textContent = 'Clear'; cb.title = 'Empty the Everyone chat for all';
      cb.style.cssText = 'padding:4px 10px;font-size:12px;margin-left:auto';
      cb.onclick = function () {
        if (!chat.log.length) return;
        if (!cb.armed) { cb.armed = true; cb.textContent = 'Clear for everyone?'; cb.style.background = '#8a1f2b'; setTimeout(function () { cb.armed = false; cb.textContent = 'Clear'; cb.style.background = ''; }, 3000); return; }
        chat.log = []; chat.n++; chat.changed = performance.now(); chatSave(); chatDraw(); chatTabsDraw();
      };
      chatTabs.appendChild(cb);
    }
  }
  function chatDraw() {
    var toClaude = chat.tab === 'claude' && (!GUEST || vaOn());
    var list = toClaude ? chat.clog : chat.log;
    chatList.innerHTML = '';
    if (!list.length) { var e0 = document.createElement('div'); e0.style.cssText = 'color:#7d869c;font-size:12px;line-height:1.4'; e0.textContent = toClaude && GUEST ? 'Write to your own AI assistant here (only you and it see this). In your chat with it, ask it to join you in this world: it finds it with its shared_worlds tool, comes to stand beside you, and answers here.' : toClaude ? 'Write to the AI Assistant here (only you see this). It reads it when you tell it to in your chat with it, and answers here, in the chat and out loud.' : 'No messages yet.'; chatList.appendChild(e0); }
    var prevFrom = null;
    list.slice(-100).forEach(function (m) {                // a bubble each: yours on the right, the others on the left with their name
      var mine = GUEST && !toClaude ? (m.who === 'guest' && m.from === (GUEST.name || 'You')) : (m.who === 'host' || m.who === 'you');
      var isC = m.who === 'claude';
      var row = document.createElement('div'); row.style.cssText = 'display:flex;flex-direction:column;align-items:' + (mine ? 'flex-end' : 'flex-start');
      if (!mine && m.from !== prevFrom) { var nm = document.createElement('div'); nm.textContent = m.from || '?'; nm.style.cssText = 'font-size:11px;font-weight:600;margin:0 0 2px 8px;color:' + (isC ? '#e0896a' : '#9fd8a8'); row.appendChild(nm); }
      var bub = document.createElement('div');
      bub.style.cssText = 'max-width:82%;padding:7px 10px 5px;line-height:1.38;overflow-wrap:anywhere;white-space:pre-wrap;box-shadow:0 1px 2px rgba(0,0,0,.35);' +
        (mine ? 'background:#2f4ae0;color:#fff;border-radius:14px 14px 4px 14px' : isC ? 'background:#3a2a24;color:#f6e6de;border:1px solid #6a3d2c;border-radius:14px 14px 14px 4px' : 'background:#262c3d;color:#e8ebf2;border-radius:14px 14px 14px 4px');
      bub.appendChild(document.createTextNode(m.text || ''));
      if (m.at) { var tm = document.createElement('div'); var dt0 = new Date(m.at); tm.textContent = isNaN(dt0) ? '' : dt0.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }); tm.style.cssText = 'font-size:10px;opacity:.6;text-align:right;margin-top:2px'; bub.appendChild(tm); }
      row.appendChild(bub); chatList.appendChild(row); prevFrom = mine ? null : m.from;
    });
    chatList.scrollTop = chatList.scrollHeight;
    chatIn.placeholder = toClaude ? 'A message to the AI Assistant…' : 'A message to everyone…';
  }
  function chatBtnDraw() {                       // the unread count: a red round badge at the button's corner
    chatBtn.innerHTML = svg(ICON.chat) + '<span>Chat</span>'; chatBtn.classList.toggle('on', chat.open);
    if (chat.unread && !chat.open) {
      var bd = document.createElement('span'); bd.className = 'n'; bd.textContent = chat.unread > 99 ? '99+' : String(chat.unread);
      chatBtn.appendChild(bd);
    }
  }
  chatBtn.onclick = function () {
    chat.open = !chat.open; chatBox.style.transform = chat.open ? 'translateX(0)' : 'translateX(102%)';
    if (chat.open) chatBox.style.visibility = 'visible'; else setTimeout(function () { if (!chat.open) chatBox.style.visibility = 'hidden'; }, 320);   // (closed: not there at all)
    if (chat.open) { chat.unread = 0; chatTabsDraw(); chatDraw(); setTimeout(function () { chatIn.focus(); }, 0); }
    chatBtnDraw();
  };
  chatX.onclick = function () { if (chat.open) chatBtn.onclick(); };
  function chatSeen(k) { if (chat.open) chatDraw(); else if (k > 0) { chat.unread += k; chatBtnDraw(); } }
  function chatAdd(m) {
    m.at = m.at || new Date().toISOString(); chat.log.push(m); if (chat.log.length > 200) chat.log = chat.log.slice(-200);
    chat.n++; chat.changed = performance.now(); chatSave(); chatSeen(1);
    if (m.who !== 'host') chatPing();
  }
  var chatPingT = 0;
  function chatPing() {                          // a new message from someone else: a soft two-note chime
    if (!soundsOn) return; var nowP = performance.now(); if (nowP - chatPingT < 400) return; chatPingT = nowP;
    try {
      var cx = audioContext(); if (!cx || cx.state !== 'running') return; var t = cx.currentTime;
      [[880, 0], [1318.5, 0.09]].forEach(function (f) {
        var o = cx.createOscillator(), g = cx.createGain(); o.type = 'sine'; o.frequency.value = f[0];
        g.gain.setValueAtTime(0.0001, t + f[1]); g.gain.exponentialRampToValueAtTime(0.16, t + f[1] + 0.012); g.gain.exponentialRampToValueAtTime(0.0001, t + f[1] + 0.3);
        o.connect(g); g.connect(audioOut()); o.start(t + f[1]); o.stop(t + f[1] + 0.32);
      });
    } catch (e) { }
  }
  var chatSaveT = null;
  function chatSave() { if (GUEST) return; clearTimeout(chatSaveT); chatSaveT = setTimeout(function () { putQuiet('holodeck/chat.json', JSON.stringify({ n: chat.n, log: chat.log }, null, 1)); }, 1500); }
  function chatSaveClaude() { putQuiet(vaOn() ? vaPath('chat.json') : 'holodeck/claude-chat.json', JSON.stringify({ log: chat.clog }, null, 1)); }
  function chatSendNow() {
    var t = chatIn.value.trim(); if (!t) return;
    chatEmo.style.display = 'none';
    if ((!GUEST || vaOn()) && chat.tab === 'claude') {
      chatIn.value = ''; chat.clog.push({ who: 'you', from: 'You', text: t.slice(0, 400), at: new Date().toISOString() }); chat.clog = chat.clog.slice(-200);
      chatSaveClaude(); chatDraw(); return;
    }
    if (GUEST) {
      if (!room.on || !world) { note('Join a world first: the chat is with the people in it'); return; }
      if (SHARE && !SHARE.perms.chat) { shareNo('chat'); return; }
      chatIn.value = ''; roomEvent({ t: 'chat', text: t.slice(0, 400) });
      chat.log = chat.log.concat([{ who: 'guest', from: (GUEST.name || 'You'), text: t.slice(0, 400) }]); chatDraw(); return;   // (shown now; the host's copy replaces it)
    }
    chatIn.value = ''; chatAdd({ who: 'host', from: 'Host', text: t.slice(0, 400) });
  }
  chatSend.onclick = chatSendNow;
  chatIn.addEventListener('keydown', function (e) { if (e.key === 'Enter') { e.preventDefault(); chatSendNow(); } else if (e.key === 'Escape') chatIn.blur(); });
  function chatLoad() {                          // the host: the chat as it was (the files)
    if (GUEST || chat.loaded || !ctx.assets.list().length) return;
    chat.loaded = true;
    var a = ctx.assets.find('holodeck/chat.json'), b = ctx.assets.find('holodeck/claude-chat.json');
    if (a) ctx.assets.json(a).then(function (d) { if (d && Array.isArray(d.log)) { chat.log = d.log.slice(-200).concat(chat.log).slice(-200); chat.n = Math.max(chat.n, +d.n || 0) + 1; chat.changed = performance.now(); chatDraw(); } }, function () { });
    if (b) ctx.assets.json(b).then(function (d) { if (d && Array.isArray(d.log)) { chat.clog = d.log.slice(-200).concat(chat.clog).slice(-200); chatDraw(); } }, function () { });
  }
  function checkClaudeSays() {                   // Claude's answer: everyone (host and guests) shows it and speaks it, once, if it is new
    var a = ctx.assets.find('holodeck/claude-says.json'); if (!a || a.id === chat.saysId) return; chat.saysId = a.id;
    ctx.assets.json(a).then(function (d) {
      if (!d || !d.text) return;
      var seq = +d.seq || 0, lastSeq = GUEST ? (chat.saysSeq || 0) : (saved.claudeSaysSeq || 0);
      if (seq && seq <= lastSeq) return;
      if (GUEST) chat.saysSeq = seq; else { saved.claudeSaysSeq = seq; saveSoon(); }
      if (!d.t || Math.abs(Date.now() - Date.parse(d.t)) > 120000) return;   // (an old one, found on opening: not again)
      if (GUEST && !claudeToAll(d)) return;   // (to the host only: a guest neither sees nor hears it)
      claudeSays(String(d.text).slice(0, 600), claudeToAll(d));
    }, function () { });
  }
  // the assistant is the host's: what it says goes to the host only (their own tab with it), unless it is said to
  // everyone ("to": "all" in claude.json or claude-says.json): then it is in everyone's chat too
  function claudeToAll(d) { return !!d && /^(all|everyone|everybody|room)$/i.test(String(d.to || '')); }
  // who is speaking: claude.json "name" ("Claude", or any other assistant's name); without one, "AI Assistant" in the robot body,
  // else the body's own name (avatars.json, without what is in brackets)
  function presenterName() {
    var d = claude.def || {};
    if (d.name) return String(d.name).slice(0, 40);
    if (d.robot || !d.avatar) return 'AI Assistant';
    var am = avatarMeta[d.avatar];
    var n = am && am.name ? String(am.name).replace(/\s*\(.*\)\s*$/, '').trim() : '';
    return n || 'AI Assistant';
  }
  // the name tag over the presenter's head: the character's name ("Claude" only for the robot), redrawn when it changes
  every(function () {
    var t = claude && claude.tag; if (!t) return;
    var n = presenterName();
    if (SHARE && SHARE.owner) n = String(SHARE.owner).split(/\s+/)[0] + '\u2019s ' + n;   // (in a world shared with you: whose assistant it is)
    if (n === claude.tagName) return; claude.tagName = n;
    var c = document.createElement('canvas'), g = c.getContext('2d'); g.font = 'bold 54px system-ui,sans-serif';
    var w = Math.max(256, Math.ceil(g.measureText(n).width) + 64); c.width = w; c.height = 96; g = c.getContext('2d');
    g.fillStyle = '#c4623f'; roundRect(g, 4, 8, w - 8, 80, 22); g.fill();
    g.fillStyle = '#fff'; g.font = 'bold 54px system-ui,sans-serif'; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(n, w / 2, 50);
    var tx = new THREE.CanvasTexture(c); if (THREE.SRGBColorSpace) tx.colorSpace = THREE.SRGBColorSpace;
    var old = t.material.map; t.material.map = tx; t.material.needsUpdate = true; if (old) old.dispose();
    t.scale.x = t.scale.y * w / 96;
  }, 1000);
  function claudeChat(text, all) {
    var nm = presenterName();
    if (all) chatAdd({ who: 'claude', from: nm, text: text });
    chat.clog.push({ who: 'claude', from: nm, text: text, at: new Date().toISOString() }); chat.clog = chat.clog.slice(-200); chatSaveClaude();
    if (chat.tab === 'claude') chatDraw();
  }
  function claudeSays(text, all) {
    drawBubble(text); claude.bubble.visible = true;
    claude.sayUntil = Date.now() + 1000 * Math.min(30, 6 + text.length / 12);
    claude.talkUntil = claudeNeural() ? 0 : Date.now() + 1000 * Math.min(25, 1 + text.length / 13);
    claudeSpeak(text);
    if (!GUEST) {
      claudeChat(text, all);
    }
  }
  on('assets', function () { chatLoad(); checkClaudeSays(); });
  later(function () { chatLoad(); checkClaudeSays(); }, 1500);
  chatTabsDraw(); chatBtnDraw();
  var SETTINGS = [
    ['Light'],
    ['Brightness', 'exposure', 0.2, 2, 0.01, 1],
    ['Sunlight', 'sun', 0, 10, 0.1, 2.2],
    ['Sky fill (shadows)', 'hemi', 0, 1.2, 0.01, 1.25],
    ['Reflections', 'env', 0, 1.5, 0.01, 1],
    ['Glow'],
    ['Strength', 'bloom.strength', 0, 1.5, 0.01, 0.35],
    ['Starts at (brightness)', 'bloom.threshold', 0.3, 0.98, 0.01, 0.8],
    ['Spread', 'bloom.radius', 0.3, 1.6, 0.01, 0.85],
    ['Light beams'],
    ['Strength', 'shafts.intensity', 0, 0.2, 0.002, 0.05],
    ['Dust', 'shafts.dust', 0, 1, 0.01, 0.5]
  ];
  function getK(o, k) { var ps = k.split('.'); for (var i = 0; i < ps.length; i++) { if (!o || typeof o !== 'object') return undefined; o = o[ps[i]]; } return o; }
  function setK(o, k, v) { var ps = k.split('.'); for (var i = 0; i < ps.length - 1; i++) { if (!o[ps[i]] || typeof o[ps[i]] !== 'object') o[ps[i]] = {}; o = o[ps[i]]; } o[ps[ps.length - 1]] = v; }
  function quickLight(k) {                          // only what that slider changes (no new sky, no new reflections)
    var L = curLight || {};
    if (k === 'exposure') { renderer.toneMappingExposure = +L.exposure; if (dirRenderer) dirRenderer.toneMappingExposure = +L.exposure; }
    else if (k === 'sun') sun.intensity = +L.sun;
    else if (k === 'hemi') hemi.intensity = +L.hemi;
    else if (k === 'env') scene.environmentIntensity = +L.env;
    else if (k.indexOf('bloom.') === 0) bloomConf = Object.assign({ strength: 0.35, threshold: 0.8, radius: 0.85 }, typeof L.bloom === 'object' ? L.bloom : {});
    else if (k.indexOf('shafts.') === 0 && shaftMat && L.shafts) { shaftMat.uniforms.uI.value = +L.shafts.intensity || 0; shaftMat.uniforms.uDust.value = L.shafts.dust != null ? +L.shafts.dust : 0.5; }
  }
  var setSaveT = null;
  function saveLightSoon() {
    clearTimeout(setSaveT);
    setSaveT = setTimeout(function () {
      if (!world || !ctx.assets || typeof ctx.assets.put !== 'function') return;
      var f = world.file.replace(/scene\.json$/, 'lighting.json');
      ctx.assets.put(f, JSON.stringify(curLight)).then(function () { note('Scene settings saved'); }, function (e) { note('Settings not saved: ' + (e && e.message || e)); });
    }, 1200);
  }
  // the settings, in tabs: General (your body, the microphone, the 3D mouse: everyone), Assistant (its voice: the host),
  // Scene (the light, the glow, the pins: the host, in a world)
  var setTab = 'general';
  function drawSettings() {
    setPanel.innerHTML = '';
    var h = document.createElement('div'); h.textContent = 'Settings'; h.style.cssText = 'font-weight:600;font-size:14px;margin-bottom:8px'; setPanel.appendChild(h);
    var tabs = GUEST ? [['general', 'General']] : [['general', 'General'], ['assistant', 'Assistant'], ['scene', 'Scene']];
    if (!tabs.some(function (t) { return t[0] === setTab; })) setTab = 'general';
    if (tabs.length > 1) {
      var tr = document.createElement('div'); tr.style.cssText = 'display:flex;flex-wrap:wrap;gap:4px;margin-bottom:6px;border-bottom:1px solid #2a3046;padding-bottom:8px';
      tabs.forEach(function (t) {
        var b = document.createElement('button'); b.className = 'vr-btn' + (setTab === t[0] ? ' on' : ''); b.textContent = t[1]; b.style.cssText = 'padding:4px 10px;font-size:12px';
        b.onpointerdown = function (ev) { ev.stopPropagation(); }; b.onclick = function (ev) { ev.stopPropagation(); setTab = t[0]; drawSettings(); };
        tr.appendChild(b);
      });
      setPanel.appendChild(tr);
    }
    function sect(t) { var d = document.createElement('div'); d.textContent = t; d.style.cssText = 'margin:10px 0 4px;color:#9fb0ff;font-size:12px;text-transform:uppercase;letter-spacing:.06em'; setPanel.appendChild(d); return d; }
    if (setTab === 'general') {
    // your body: which character you are (everyone sees it)
    var bt = document.createElement('div'); bt.textContent = 'Your body'; bt.style.cssText = 'margin:8px 0 4px;color:#9fb0ff;font-size:12px;text-transform:uppercase;letter-spacing:.06em'; setPanel.appendChild(bt);
    var bcur = myAvatarFile(), bbtn = document.createElement('button');   // (the window with the bodies, to change it)
    bbtn.textContent = (bcur ? avatarLabel(bcur) : 'No body yet') + ' · Change…';
    bbtn.style.cssText = 'width:100%;padding:8px 10px;border-radius:8px;background:#1c2440;color:#e8ebf2;border:1px solid #4b5c8f;font:inherit;cursor:pointer;text-align:left';
    bbtn.disabled = !avatarFiles().length;
    bbtn.onpointerdown = function (ev) { ev.stopPropagation(); };
    bbtn.onclick = function (ev) { ev.stopPropagation(); setPanel.style.display = 'none'; gear.classList.remove('on'); if (!picker.el) showPicker(avatarFiles()); };
    setPanel.appendChild(bbtn);
    var bcr = avatarMeta[bcur] && avatarMeta[bcur].credit; if (bcr) { var bc = document.createElement('div'); bc.style.cssText = 'color:#9aa3b8;font-size:11.5px;margin-top:4px'; bc.textContent = bcr; setPanel.appendChild(bc); }
    // the microphone: which one (for talking with the others in the room)
    var mt = document.createElement('div'); mt.textContent = 'Microphone'; mt.style.cssText = 'margin:8px 0 4px;color:#9fb0ff;font-size:12px;text-transform:uppercase;letter-spacing:.06em'; setPanel.appendChild(mt);
    var sel = document.createElement('select'); sel.style.cssText = 'width:100%;padding:6px;border-radius:7px;background:#0f1218;color:#e8ebf2;border:1px solid #39415c;font:inherit';
    var o0 = document.createElement('option'); o0.value = ''; o0.textContent = 'Default microphone'; sel.appendChild(o0); setPanel.appendChild(sel);
    var mhint = document.createElement('div'); mhint.style.cssText = 'color:#9aa3b8;font-size:11.5px;margin-top:4px'; setPanel.appendChild(mhint);
    var devs = typeof ctx.microphoneDevices === 'function' ? ctx.microphoneDevices() : (navigator.mediaDevices && navigator.mediaDevices.enumerateDevices ? navigator.mediaDevices.enumerateDevices().then(function (ds) { return ds.filter(function (d) { return d.kind === 'audioinput'; }).map(function (d) { return { id: d.deviceId, label: d.label }; }); }) : Promise.resolve([]));
    devs.then(function (list) {
      (list || []).forEach(function (d, i) { if (!d.id || d.id === 'default') return; var o = document.createElement('option'); o.value = d.id; o.textContent = d.label || ('Microphone ' + (i + 1)); sel.appendChild(o); });
      sel.value = micDevice; if (sel.value !== micDevice) sel.value = '';
      mhint.textContent = (list || []).some(function (d) { return d.label; }) ? '' : 'Their names show once the microphone was allowed (turn Mic on once).';
    }, function () { mhint.textContent = 'The microphones could not be listed here.'; });
    sel.onchange = function () { micDevice = sel.value; savePrefs(); note('Microphone: ' + (sel.options[sel.selectedIndex].textContent)); if (micOn) { toggleMic(); toggleMic(); } };
    sel.onpointerdown = function (ev) { ev.stopPropagation(); };
    var vt = document.createElement('button'); vt.textContent = 'Test voice link (message + tone)';
    vt.title = 'Sends a message over the direct link and a short tone over the voice line to everyone connected: they see the message and hear the tone';
    vt.style.cssText = 'margin-top:8px;width:100%;padding:8px 10px;border-radius:8px;background:#1c2440;color:#e8ebf2;border:1px solid #4b5c8f;font:inherit;cursor:pointer;text-align:left';
    vt.onpointerdown = function (ev) { ev.stopPropagation(); }; vt.onclick = function (ev) { ev.stopPropagation(); voiceTest(); };
    setPanel.appendChild(vt);
    sect('Walking');
    (function () { var l = document.createElement('label'); l.style.cssText = 'display:flex;gap:8px;align-items:center;margin:8px 0;color:#c9cfdc'; var c1 = document.createElement('input'); c1.type = 'checkbox'; c1.checked = MM.on; c1.onpointerdown = function (ev) { ev.stopPropagation(); }; c1.onchange = function () { mmSetOn(c1.checked); if (c1.checked) mmLoad(); note(c1.checked ? 'Speakers walk from motion capture' : 'Speakers walk with the clips'); }; l.appendChild(c1); l.appendChild(document.createTextNode('Speakers walk from motion capture')); setPanel.appendChild(l);
      var h = document.createElement('div'); h.style.cssText = 'color:#9aa3b8;font-size:11.5px;margin-top:2px'; h.textContent = MM.db ? 'Real motion capture (100STYLE, CC BY 4.0), feet held on the ground, stairs tread by tread. This browser only.' : MM.failed ? 'The motion files could not be read: the clips are used.' : 'Needs holodeck/motion/db.json and db.bin (the Motion database flow).'; setPanel.appendChild(h); })();
    // the 3D mouse (3Dconnexion SpaceMouse): connected once, then it walks and looks
    sect('3D mouse');
    smBtn.style.cssText = 'width:100%;text-align:left;padding:8px 10px'; smBtn.onpointerdown = function (ev) { ev.stopPropagation(); }; setPanel.appendChild(smBtn);
    var smh = document.createElement('div'); smh.style.cssText = 'color:#9aa3b8;font-size:11.5px;margin-top:4px'; smh.textContent = 'Push and lift the cap to walk, twist and tilt it to look; left button: pin, right button: grab.'; setPanel.appendChild(smh);
    return;
    }
    if (setTab === 'assistant') {
      sect('Voice');
      var vl = document.createElement('label'); vl.style.cssText = 'display:flex;gap:8px;align-items:center;color:#c9cfdc;cursor:pointer';
      var vc = document.createElement('input'); vc.type = 'checkbox'; vc.checked = !!claudeVoicePref;
      vc.onpointerdown = function (ev) { ev.stopPropagation(); }; vc.onchange = function () { if (vc.checked !== !!claudeVoicePref) toggleClaudeVoice(); };
      vl.appendChild(vc); vl.appendChild(document.createTextNode('Assistant voice on')); setPanel.appendChild(vl);
      var vh = document.createElement('div'); vh.style.cssText = 'color:#9aa3b8;font-size:11.5px;margin-top:4px'; vh.textContent = 'On: the assistant speaks its messages out loud, for everyone here. Off: they only go into the chat.'; setPanel.appendChild(vh);
      return;
    }
    if (!world) { var p0 = document.createElement('div'); p0.textContent = 'Open a world first.'; p0.style.color = '#9aa3b8'; setPanel.appendChild(p0); return; }
    SETTINGS.forEach(function (it) {
      if (it.length === 1) { var t = document.createElement('div'); t.textContent = it[0]; t.style.cssText = 'margin:12px 0 4px;color:#9fb0ff;font-size:12px;text-transform:uppercase;letter-spacing:.06em'; setPanel.appendChild(t); return; }
      if (it[1].indexOf('shafts.') === 0 && !(curLight && curLight.shafts)) return;
      var row = document.createElement('label'); row.style.cssText = 'display:block;margin:6px 0';
      var top = document.createElement('div'); top.style.cssText = 'display:flex;justify-content:space-between;color:#c9cfdc';
      var nm = document.createElement('span'); nm.textContent = it[0]; var val = document.createElement('span'); val.style.color = '#9aa3b8';
      top.appendChild(nm); top.appendChild(val); row.appendChild(top);
      var r = document.createElement('input'); r.type = 'range'; r.min = it[2]; r.max = it[3]; r.step = it[4]; r.style.cssText = 'width:100%;accent-color:#4f68ff';
      var cur = getK(curLight, it[1]); r.value = cur != null ? cur : it[5]; val.textContent = (+r.value).toFixed(it[4] < 0.01 ? 3 : 2);
      r.oninput = function () { curLight = curLight || {}; setK(curLight, it[1], +r.value); val.textContent = (+r.value).toFixed(it[4] < 0.01 ? 3 : 2); quickLight(it[1]); saveLightSoon(); };
      r.onpointerdown = function (ev) { ev.stopPropagation(); };
      row.appendChild(r); setPanel.appendChild(row);
    });
    var gl = document.createElement('label'); gl.style.cssText = 'display:flex;gap:8px;align-items:center;margin-top:10px;color:#c9cfdc';
    var cb = document.createElement('input'); cb.type = 'checkbox'; cb.checked = !(curLight && curLight.bloom === false);
    cb.onchange = function () { curLight = curLight || {}; if (cb.checked) { if (curLight.bloom === false) curLight.bloom = {}; } else curLight.bloom = false; bloomConf = curLight.bloom === false ? null : Object.assign({ strength: 0.35, threshold: 0.8, radius: 0.85 }, curLight.bloom || {}); saveLightSoon(); drawSettings(); };
    gl.appendChild(cb); gl.appendChild(document.createTextNode('Glow on (screen views)')); setPanel.appendChild(gl);
    var pins = document.createElement('button'); pins.className = 'vr-btn'; pins.textContent = 'Remove all pins' + (markerList.length ? ' (' + markerList.length + ')' : ''); pins.style.marginTop = '12px'; pins.disabled = !markerList.length;
    pins.onclick = function () { clearMarkers(); note('All pins removed'); drawSettings(); }; setPanel.appendChild(pins);
  }
  // ---- the People panel: slides in from the left; who is here, how far; a click on a name walks you over to them
  var ppl = document.createElement('div');
  ppl.style.cssText = 'position:absolute;left:0;top:0;bottom:0;width:270px;z-index:12;padding-top:64px;box-sizing:border-box;transform:translateX(-102%);transition:transform .3s ease;background:rgba(11,14,22,.9);border-right:1px solid rgba(120,140,200,.18);box-shadow:8px 0 30px rgba(0,0,0,.4);color:#e8ebf2;font:14px system-ui,sans-serif;display:flex;flex-direction:column';
  var pplHead = document.createElement('div'); pplHead.style.cssText = 'display:flex;align-items:center;justify-content:space-between;padding:16px 16px 10px';
  var pplTitle = document.createElement('div'); pplTitle.textContent = 'People here'; pplTitle.style.cssText = 'font-weight:600;font-size:16px';
  var pplX = document.createElement('button'); pplX.textContent = '✕'; pplX.title = 'Close'; pplX.style.cssText = 'border:0;background:transparent;color:#aab3c9;font-size:16px;cursor:pointer;padding:4px 6px';
  pplHead.appendChild(pplTitle); pplHead.appendChild(pplX); ppl.appendChild(pplHead);
  var pplHint = document.createElement('div'); pplHint.textContent = 'Click a name to walk over to them'; pplHint.style.cssText = 'padding:0 16px 10px;color:#8f98ad;font-size:12px'; ppl.appendChild(pplHint);
  var pplActs = document.createElement('div'); pplActs.className = 'vr-side-acts'; ppl.appendChild(pplActs);   // (invite; wave, clap, crouch)
  var pplList = document.createElement('div'); pplList.style.cssText = 'flex:1;overflow:auto;padding:0 8px 12px'; ppl.appendChild(pplList);
  el.appendChild(ppl);
  pplActs.appendChild(inviteBtn);
  ['pointerdown', 'pointerup', 'click', 'wheel', 'keydown', 'contextmenu'].forEach(function (t) { ppl.addEventListener(t, function (e) { e.stopPropagation(); }); });
  // clap, wave (not in a headset: your hands are your own there) and crouch, for everyone to see
  var myEmote = null, emoteN = 0, crouchOn = false;
  function doEmote(k, quiet) {   /* (quiet: from a world script, which says what it needs itself) */
    if (xrOn()) return false;
    var r = avatar.rig; if (!r || !r.acts || !r.acts[k]) { if (!quiet) note(k === 'clap' ? 'Clapping needs its clip: animations/Clapping.fbx' : 'Waving needs its clip: animations/Waving.fbx'); return false; }
    if (sit) return false;
    myEmote = { k: k, id: ++emoteN, t0: performance.now() }; r.emote = { k: k, t0: performance.now() };
    return true;
  }
  function toggleCrouch() {
    var r = avatar.rig; if (!crouchOn && (!r || !r.acts || !r.acts.crouch)) { note('Crouching needs its clip: animations/Crouch Idle.fbx'); return; }
    crouchOn = !crouchOn; crouchBtn.classList.toggle('on', crouchOn); note(crouchOn ? 'Crouching' : 'Standing up');
  }
  var clapBtn = button('\ud83d\udc4f Clap', 'Clap your hands (1)', function () { doEmote('clap'); });
  var waveBtn = button('\ud83d\udc4b Wave', 'Wave your hand (2)', function () { doEmote('wave'); });
  var crouchBtn = button('Crouch', 'Crouch down low, or stand up again (3)', function () { toggleCrouch(); });
  [waveBtn, clapBtn, crouchBtn].forEach(function (b) { pplActs.appendChild(b); });
  var pplOpen = false, pplBtn = document.createElement('button'); pplBtn.className = 'vr-tab l'; pplBtn.title = 'People: who is here, invite, wave';   // (a tab on the left edge)
  pplBtn.innerHTML = svg(ICON.people) + '<span>People</span>'; pplBtn.onclick = function () { setPpl(!pplOpen); }; el.appendChild(pplBtn); ownClicks(pplBtn);
  pplX.onclick = function () { setPpl(false); };
  function setPpl(on) { pplOpen = !!on; ppl.style.transform = pplOpen ? 'translateX(0)' : 'translateX(-102%)'; pplBtn.classList.toggle('on', pplOpen); if (pplOpen) drawPpl(); }
  function drawPpl() {
    var me = headPose().pos, rows = [];
    Object.keys(room.peers || {}).forEach(function (id) {
      var a = room.peers[id], p = a.p || a.tp;
      rows.push({ id: id, name: a.pname || 'A guest', host: !!a.powner, d: p ? Math.hypot(p.x - me.x, p.z - me.z) : null });
    });
    rows.sort(function (x, y) { return (y.host - x.host) || ((x.d == null ? 1e9 : x.d) - (y.d == null ? 1e9 : y.d)); });
    var key = JSON.stringify(rows.map(function (r) { return [r.id, r.name, r.host, r.d == null ? null : Math.round(r.d), goTo && goTo.id === r.id ? (goTo.lost ? 'l' : goTo.path ? 'w' : 's') : 0]; }));
    if (key === drawPpl.key) return; drawPpl.key = key;
    pplList.innerHTML = '';
    if (!rows.length) { var e0 = document.createElement('div'); e0.textContent = world ? 'No one else is here yet.' : 'Join a world first.'; e0.style.cssText = 'padding:10px 8px;color:#8f98ad'; pplList.appendChild(e0); return; }
    rows.forEach(function (r) {
      var b = document.createElement('button'), going = goTo && goTo.id === r.id;
      b.style.cssText = 'display:flex;width:100%;align-items:center;gap:10px;text-align:left;padding:10px 10px;margin:2px 0;border-radius:10px;border:1px solid ' + (going ? 'rgba(224,144,10,.6)' : 'transparent') + ';background:' + (going ? 'rgba(224,144,10,.12)' : 'transparent') + ';color:#e8ebf2;font:inherit;cursor:pointer';
      b.onmouseenter = function () { if (!going) b.style.background = 'rgba(255,255,255,.06)'; }; b.onmouseleave = function () { if (!going) b.style.background = 'transparent'; };
      var dot = document.createElement('span'); dot.textContent = (r.name || '?').trim().charAt(0).toUpperCase(); dot.style.cssText = 'flex:none;width:30px;height:30px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-weight:700;font-size:13px;background:' + (r.host ? '#e0900a' : '#2b3550') + ';color:' + (r.host ? '#1a1205' : '#dfe5f5');
      var tx = document.createElement('span'); tx.style.cssText = 'flex:1;min-width:0';
      var nm = document.createElement('div'); nm.textContent = r.name + (r.host ? ' · host' : ''); nm.style.cssText = 'font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis';
      var sb = document.createElement('div'); sb.textContent = going ? (goTo.lost ? 'Follow the column of light' : goTo.path ? 'Walking over…' : 'Finding the way…') : (r.d == null ? 'Arriving…' : (r.d < 1.6 ? 'Next to you' : Math.round(r.d) + ' m away')); sb.style.cssText = 'font-size:12px;color:#8f98ad';
      tx.appendChild(nm); tx.appendChild(sb); b.appendChild(dot); b.appendChild(tx);
      b.onclick = function () { if (goTo && goTo.id === r.id) { goTo = null; note('Stopped'); } else walkTo(r.id); drawPpl.key = null; drawPpl(); };
      pplList.appendChild(b);
    });
  }
  every(function () { if (pplOpen) { try { drawPpl(); } catch (e) { } } }, 500);
  // walking over to someone: the way there is found first (a search over the floor in half-metre steps, round walls,
  // furniture and the stage; up and down stairs and steps), then your avatar walks it, at a brisk pace when far. A
  // column of light stands over the person meanwhile, seen through walls. No way found: you are turned towards them
  // and the light stays, to follow. Any movement key gives you back control
  var goTo = null, beacon = null, NAV = 0.5;
  function beaconAt(p) {
    if (!p) { if (beacon) beacon.visible = false; return; }
    if (!beacon) {
      var bc = document.createElement('canvas'); bc.width = 4; bc.height = 128; var bg = bc.getContext('2d'), gr = bg.createLinearGradient(0, 0, 0, 128);
      gr.addColorStop(0, 'rgba(224,144,10,0)'); gr.addColorStop(0.55, 'rgba(240,165,40,.45)'); gr.addColorStop(1, 'rgba(255,195,90,.85)'); bg.fillStyle = gr; bg.fillRect(0, 0, 4, 128);
      var bt = new THREE.CanvasTexture(bc); bt.colorSpace = THREE.SRGBColorSpace;
      beacon = new THREE.Mesh(new THREE.CylinderGeometry(0.1, 0.1, 7, 16, 1, true), new THREE.MeshBasicMaterial({ map: bt, transparent: true, depthWrite: false, depthTest: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide, toneMapped: false }));
      beacon.renderOrder = 900; beacon.frustumCulled = false; beacon.raycast = function () { }; beacon.userData.solid = false; scene.add(beacon);
    }
    beacon.visible = true; beacon.position.set(p.x, p.y - 1.65 + 3.5, p.z);
  }
  function walkTo(id) {
    var a = room.peers[id]; if (!a) return;
    if (xrOn()) { note('In the headset, walk with the stick'); return; }
    if (sit) sitEnd();
    goTo = { id: id, name: a.pname || 'them', path: null, search: null, retries: 0, lost: false };
    note('Finding the way to ' + goTo.name + '…');
  }
  function goStop(msg) { if (msg) note(msg); goTo = null; beaconAt(null); drawPpl.key = null; }
  function navFloor(x, z, y, ms) {                // the floor under (x, z) within a step of height y: its height, or null
    var h = walkHit(new V3(x, y + 0.6, z), new V3(0, -1, 0), 1.8, ms);
    return h ? h.point.y : null;
  }
  function navOpen(a, b, ms) {                    // nothing in the way from feet a to feet b (knees and chest)
    var dx = b.x - a.x, dz = b.z - a.z, d = Math.hypot(dx, dz); if (d < 1e-6) return true;
    var dir = new V3(dx / d, 0, dz / d);
    if (walkHit(new V3(a.x, Math.max(a.y, b.y) + 0.5, a.z), dir, d + 0.3, ms)) return false;
    if (walkHit(new V3(a.x, a.y + 1.3, a.z), dir, d + 0.3, ms)) return false;
    return true;
  }
  function heapPush(h, n) { h.push(n); var i = h.length - 1; while (i > 0) { var p = (i - 1) >> 1; if (h[p].f <= n.f) break; h[i] = h[p]; i = p; } h[i] = n; }
  function heapPop(h) {
    var top = h[0], last = h.pop(); if (!h.length) return top;
    var i = 0, n = h.length; h[0] = last;
    while (true) { var l = 2 * i + 1, r = l + 1, m = i; if (l < n && h[l].f < h[m].f) m = l; if (r < n && h[r].f < h[m].f) m = r; if (m === i) break; var t = h[i]; h[i] = h[m]; h[m] = t; i = m; }
    return top;
  }
  function navBegin(T) {                          // a search from where you stand to T (their feet)
    var c = walkConf(); if (!c) return null;      // (no walls in this world: straight there)
    var ms = walkMeshList(c, performance.now()), sx = rig.position.x, sz = rig.position.z;
    var s = { ms: ms, sx: sx, sz: sz, T: T, nodes: {}, open: [], n: 0 };
    var n0 = { ix: 0, iz: 0, x: sx, z: sz, y: rig.position.y, g: 0, f: 0, parent: null, closed: false };
    n0.f = Math.hypot(T.x - sx, T.z - sz); s.nodes['0,0'] = n0; heapPush(s.open, n0);
    return s;
  }
  var NAV_DIRS = [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [1, -1], [-1, 1], [-1, -1]];
  function navStep(s, budgetMs) {                 // some of the search: 'found' (s.path), 'none', or null (not yet)
    var t0 = performance.now(), T = s.T;
    while (s.open.length) {
      if (performance.now() - t0 > budgetMs) return null;
      var cur = heapPop(s.open); if (cur.closed) continue; cur.closed = true; s.n++;
      if (Math.hypot(cur.x - T.x, cur.z - T.z) < 1.0 && Math.abs(cur.y - T.y) < 0.8) {
        var pts = []; for (var q = cur; q; q = q.parent) pts.push({ x: q.x, y: q.y, z: q.z }); pts.reverse();
        var out = [pts[0]];                         // (straightened: a point kept only where the straight line from the last one is blocked)
        for (var i = 1; i < pts.length; i++) { if (i === pts.length - 1 || !navOpen(out[out.length - 1], pts[i + 1], s.ms) || Math.abs(pts[i + 1].y - out[out.length - 1].y) > 0.3) out.push(pts[i]); }
        s.path = out.slice(1); return 'found';
      }
      if (s.n > 9000) return 'none';
      for (var k = 0; k < 8; k++) {
        var dx = NAV_DIRS[k][0], dz = NAV_DIRS[k][1], ix = cur.ix + dx, iz = cur.iz + dz;
        if (Math.abs(ix) > 200 || Math.abs(iz) > 200) continue;
        var key = ix + ',' + iz, nb = s.nodes[key]; if (nb && nb.closed) continue;
        var x = s.sx + ix * NAV, z = s.sz + iz * NAV;
        if (GUEST && zoneAt(x, z, 'hostOnly')) continue;
        var fy = navFloor(x, z, cur.y, s.ms); if (fy === null || fy - cur.y > 0.45 || cur.y - fy > 1.0) continue;   // (a step up, or down a little)
        var p2 = { x: x, y: fy, z: z }; if (!navOpen(cur, p2, s.ms)) continue;
        var g = cur.g + (dx && dz ? 1.414 : 1) * NAV + Math.max(0, fy - cur.y) * 0.5;
        if (nb && g >= nb.g) continue;
        if (!nb) { nb = s.nodes[key] = { ix: ix, iz: iz, x: x, z: z, y: fy, g: 0, f: 0, parent: null, closed: false }; }
        nb.y = fy; nb.g = g; nb.parent = cur; nb.f = g + Math.hypot(T.x - x, T.z - z) * 1.02; heapPush(s.open, nb);
      }
    }
    return 'none';
  }
  function goToFrame(dt) {                       // (in updateDesktop: true while it is walking you)
    if (!goTo) { if (beacon && beacon.visible) beaconAt(null); return false; }
    if (xrOn() || trip || editMode) { goStop(); return false; }
    var a = room.peers[goTo.id], p = a && (a.p || a.tp);
    if (!p) { goStop(goTo.name + ' left'); return false; }
    beaconAt(p);
    var moving = keys.KeyW || keys.KeyA || keys.KeyS || keys.KeyD || keys.ArrowUp || keys.ArrowDown || keys.ArrowLeft || keys.ArrowRight;
    if (moving && !goTo.lost) { goStop(); return false; }   // (you took over)
    if (moving) goTo.keyAt = performance.now();             // (finding your own way, after the light: it stays a while)
    var hp = headPose().pos, T = { x: p.x, y: p.y - 1.65, z: p.z }, dT = Math.hypot(T.x - hp.x, T.z - hp.z), now = performance.now();
    if (goTo.lost) { if (dT < 1.6) goStop('You are next to ' + goTo.name); else if (now - (goTo.keyAt || goTo.lostAt) > 20000) goStop(); return false; }
    var face = function (x, z) { var wy = Math.atan2(-(x - hp.x), -(z - hp.z)) - rig.rotation.y, dyw = Math.atan2(Math.sin(wy - look.yaw), Math.cos(wy - look.yaw)); look.yaw += dyw * Math.min(1, dt * 8); };
    if (dT < 1.3) { goStop('You are next to ' + goTo.name); return false; }
    // the way: found once, again when they have gone far from where it ends
    if (goTo.path && goTo.goal && Math.hypot(T.x - goTo.goal.x, T.z - goTo.goal.z) > 2.5) { goTo.path = null; goTo.search = null; }
    if (!goTo.path) {
      if (!goTo.search) { goTo.search = navBegin(T); goTo.goal = { x: T.x, z: T.z }; if (!goTo.search) { goTo.path = [T]; goTo.straight = true; } }
      if (goTo.search) {
        face(T.x, T.z);
        var r = navStep(goTo.search, 6);
        if (r === 'found') { goTo.path = goTo.search.path; goTo.search = null; goTo.best = Infinity; goTo.bestT = now; note('Walking over to ' + goTo.name + '…'); }
        else if (r === 'none') { goTo.search = null; goTo.lost = true; goTo.lostAt = now; face(T.x, T.z); note('No walking way to ' + goTo.name + ' found: follow the column of light'); drawPpl.key = null; }
        return !!goTo && !goTo.lost;
      }
    }
    if (goTo.straight) goTo.path[goTo.path.length - 1] = T;
    var wp = goTo.path[0]; while (wp && goTo.path.length > 1 && Math.hypot(wp.x - hp.x, wp.z - hp.z) < 0.4) { goTo.path.shift(); wp = goTo.path[0]; }
    if (!wp) { goTo.path = null; return true; }
    var last = goTo.path.length === 1, tx = last ? T.x : wp.x, tz = last ? T.z : wp.z, dx = tx - hp.x, dz = tz - hp.z, d = Math.hypot(dx, dz);
    // stuck (someone in the way, a door the search did not see): the way again, twice; then the light to follow
    var left = d; for (var li = 1; li < goTo.path.length; li++) left += Math.hypot(goTo.path[li].x - goTo.path[li - 1].x, goTo.path[li].z - goTo.path[li - 1].z);   // (the way still to go)
    if (left < (goTo.best || Infinity) - 0.25) { goTo.best = left; goTo.bestT = now; }
    else if (now - (goTo.bestT || now) > 2500) {
      if (++goTo.retries <= 2 && !goTo.straight) { goTo.path = null; goTo.search = null; goTo.bestT = now; goTo.best = Infinity; return true; }
      goTo.lost = true; goTo.lostAt = now; note('Could not get through to ' + goTo.name + ': follow the column of light'); drawPpl.key = null; return false;
    }
    if (d < 1e-3) return true;
    var sp = (dT > 10 ? 2.2 : 1.3) * MOVE_SPEED * dt, mv = new V3(dx / d, 0, dz / d);
    rig.position.addScaledVector(mv, Math.min(sp, last ? Math.max(0, d - 1.2) : d));
    face(tx, tz);
    return true;
  }
  gear.onclick = function () { var open = setPanel.style.display === 'none'; setPanel.style.display = open ? 'block' : 'none'; gear.classList.toggle('on', open); if (open) drawSettings(); };
  ['pointerdown', 'wheel', 'keydown'].forEach(function (t) { setPanel.addEventListener(t, function (e) { e.stopPropagation(); }); });
  function resize() {
    var w = el.clientWidth || 640, h = el.clientHeight || 400;
    if (!xrOn()) { renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix(); }
    if (xrOn()) { var dw = dirBox.clientWidth || 320, dh = dirBox.clientHeight || 180; dirRenderer.setSize(dw, dh, false); director.cam.aspect = dw / dh; }
    else director.cam.aspect = w / h;
    director.cam.updateProjectionMatrix();
  }
  on('resize', resize);
  (function () {   // (the profile: every picture the page draws, by camera: the view, the director's, the others (the stage's cameras, mirrors, probes))
    var rr = renderer.render.bind(renderer);
    renderer.render = function (sc, cam) { var t = performance.now(); rr(sc, cam); var k = cam === viewCam() ? 'view' : director && cam === director.cam ? 'director' : 'other:' + (cam && (cam.name || cam.type) || '?') + (renderer.getRenderTarget() ? '' : '(screen)');
      var c = prof.rend = prof.rend || {}; var e = c[k] = c[k] || { n: 0, ms: 0, calls: 0 }; e.n++; e.ms += performance.now() - t; e.calls += renderer.info.render.calls; if (k !== 'view' && (!e.from || e.n % 200 === 0)) { try { var st = String(new Error().stack || '').split('\n').slice(2, 7).map(function (l) { return l.trim().replace(/\(.*\//, '(').slice(0, 90); }); e.from = e.from || {}; e.from[st.join(' < ')] = (e.from[st.join(' < ')] || 0) + 1; } catch (x) { } } };
  })();
  function loop() {
    var rawDt = clock.getDelta(), dt = Math.min(rawDt, 0.05), now = performance.now(); frameMs = rawDt * 1000; holoTime.value = now / 1000; perfFrame(rawDt * 1000);
    var pt0 = performance.now(), pT = pt0; prof.parts = prof.parts || {};
    var pm = function (k) { var t = performance.now(); prof.parts[k] = (prof.parts[k] || 0) + t - pT; pT = t; };   // (the profile: how long each part of a frame takes)
    var walkPrev = rig.position.clone(), walkHead0 = headPose().pos;
    updateDesktop(dt);
    updateNav(dt);
    try { sitFrame(dt, walkPrev); } catch (e) { sit = null; }
    try { bodiesFrame(walkPrev, dt); } catch (e) { }
    try { updateWalk(dt, walkPrev, walkHead0); } catch (e) { }
    try { zonesFrame(walkPrev); } catch (e) { }
    pm('you_walk_sit');
    var fstep = function (k, fn) { try { fn(); } catch (e) { var E = frameErrs[k] = frameErrs[k] || { n: 0 }; E.n++; E.msg = String((e && e.message) || e); E.at = String((e && e.stack) || '').split('\n').slice(0, 3).join(' | '); E.t = new Date().toISOString(); } pm(k); };   // (one failing step never stops the others; each failure kept for look.json)
    fstep('script', function () { worldScriptFrame(dt); }); fstep('feet', function () { footFrame(dt); });
    fstep('hands', function () { updateHands(dt); });
    fstep('director', function () { updateDirector(dt); });
    if (avatar.rig) avatar.rig.crouch = crouchOn;
    fstep('avatar', function () { updateAvatar(dt); });
    fstep('assistant', function () { updateClaude(dt); });
    fstep('room', function () { updateRoom(dt); });
    fstep('steps', function () { stepsFrame(dt); });
    pm('before_sounds'); updateSounds(dt); voiceListener(); pm('sounds');
    // the sun follows you, so shadows are sharp where you are
    if (skyState.mesh) skyState.mesh.position.set(rig.position.x, 0, rig.position.z);
    var shc = shadowFixed || rig.position;
    sun.position.set(shc.x + sunOff.x, (shadowFixed ? shc.y : 0) + sunOff.y, shc.z + sunOff.z); sun.target.position.set(shc.x, shadowFixed ? shc.y : 0, shc.z);
    pm('sun'); if (engine && !physicsPaused && bodyCount) engine.step(dt, onPoses); pm('physics');
    if (probe.conf && probe.due && now > probe.due) { probe.due = 0; captureProbe(); }
    else if (probe.conf && probe.early && probe.early.length && now > probe.early[0]) { probe.early.shift(); captureProbe(); }
    try { loadingUi(now); } catch (e) { }
    try { voiceDiag(now); } catch (e) { }
    pm('probe_loading_diag'); try { updateMirrorBodies(now); } catch (e) { if (!mirrorBodies.err) { mirrorBodies.err = String(e && e.message || e); note('Body reflections: ' + mirrorBodies.err); } }
    var xbl = xrOn() && renderer.xr.getBaseLayer ? renderer.xr.getBaseLayer() : null;
    sparkHalfH.value = (xbl && xbl.framebufferHeight ? xbl.framebufferHeight : renderer.domElement.height) / 2;
    pm('mirror_bodies'); tickComms();
    try { guestDiag(); } catch (e) { }
    updateMenu(); pm('comms_menu');
    if (flash.visible) { var fa = 1 - (performance.now() - flashT) / 300; if (fa <= 0) flash.visible = false; else flash.material.opacity = 0.85 * fa; }
    // the director's picture: on the page, and on your wrist in VR
    if (now - dirT > 100) {
      dirT = now;
      if (xrOn()) { if (now - dirShadowT > 500) { dirShadowT = now; dirRenderer.shadowMap.needsUpdate = true; } dirRenderer.render(scene, director.cam); }
      if (xrOn() && wrist.visible && now - wristT > 66) {
        wristT = now;
        var xr = renderer.xr.enabled, rt = renderer.getRenderTarget();
        renderer.xr.enabled = false; screen.visible = panel.visible = false;
        renderer.setRenderTarget(dirRT); renderer.render(scene, director.cam);
        renderer.setRenderTarget(rt); renderer.xr.enabled = xr; screen.visible = panel.visible = true;
      }
    }
    if (now - statT > 250) {
      statT = now; var t = statusText();
      var key = t + '|' + sessionActive() + sessionStarting + dirty + physicsPaused + !!world;
      if (key !== lastStat) { lastStat = key; stat.textContent = t; if (xrOn() && wrist.visible) drawPanel(t); }
    }
    frameNo++; if (frameNo % 3 === 0) renderer.shadowMap.needsUpdate = true;
    try { updatePortals(now, dt); } catch (e) { }
    try { syncVeil(); } catch (e) { }
    try { audioGate(); } catch (e) { }
    try { soundPrompt(); } catch (e) { }
    pm('director_portals_misc'); var pt1 = performance.now();
    try { flare(now, dt); } catch (e) { }
    try { halos.tick(now); } catch (e) { }
    var pt2 = performance.now(), gq = null; try { gq = profGpuBegin(); } catch (e) { }
    if (menu.open && menu.kind === 'lobby' && !xrOn()) { }   // (the worlds page covers it all: nothing drawn behind it)
    else if (bloomConf && !xrOn() && !(whiteOut && whiteOut.sph.visible && whiteOut.sph.material.opacity > 0.3)) { try { bloom.render(scene, viewCam()); } catch (e) { bloomConf = null; note('Bloom: ' + (e.message || e)); renderer.setRenderTarget(null); renderer.render(scene, viewCam()); } }
    else renderer.render(scene, viewCam());
    try { afterDraw(); } catch (e) { }
    try { profGpuEnd(gq); } catch (e) { }
    var pt3 = performance.now(); prof.n++; prof.upd += pt1 - pt0; prof.flare += pt2 - pt1; prof.cpu += pt3 - pt2; prof.calls += prof.sceneCalls != null ? prof.sceneCalls : renderer.info.render.calls; prof.tris += prof.sceneTris != null ? prof.sceneTris : renderer.info.render.triangles; prof.sceneCalls = prof.sceneTris = null;
    frames++; if (now - fpsT > 1000) { info.fps = Math.round(frames * 1000 / (now - fpsT)); frames = 0; fpsT = now; }
    try { aaTune(now); } catch (e) { }
  }
  // ---------------------------------------------------------------- stopping this version (for the next one)
  function dispose() {
    var keep = { saved: saved, soundsOn: soundsOn, musicOn: musicOn, micDevice: micDevice, myAvatar: myAvatar, pre: !!splash || !!(picker && picker.el) };
    try { saveNow(); } catch (e) { }
    if (world && !GUEST) keep.world = { slug: world.slug, name: world.name, dirty: dirty, rig: [rig.position.x, rig.position.z, rig.rotation.y], look: [look.yaw, look.pitch], view: viewMode };
    alive = false;
    try { if (rec) rec.mr.stop(); } catch (e) { }   // (a recording under way: kept)
    try { bloom.dispose(); halos.dispose(); } catch (e) { }
    try { worldScriptStop(); } catch (e) { }
    try { if (shaftGroup) { scene.remove(shaftGroup); shaftGroup.traverse(function (o) { if (o.geometry) o.geometry.dispose(); }); } if (shaftMat) shaftMat.dispose(); } catch (e) { }
    renderer.setAnimationLoop(null);
    cleanups.forEach(function (f) { try { f(); } catch (e) { } }); cleanups = [];
    try { if (roomTicker) roomTicker.terminate(); } catch (e) { }
    try { Object.keys(voice.pcs).forEach(voiceClose); } catch (e) { }
    try { if (engine && engine.dev) { engine.onLost = null; engine.dev.destroy(); } } catch (e) { }
    engine = null;
    try {
      Object.keys(sounds.emitters).forEach(function (id) { var e = sounds.emitters[id]; try { e.src.stop(); e.src.disconnect(); e.gain.disconnect(); e.pan.disconnect(); } catch (x) { } });
      if (sounds.master) sounds.master.disconnect();
    } catch (e) { }
    // the controllers stay (three.js keeps them): what this version hung on them goes
    for (var i = 0; i < 2; i++) [renderer.xr.getController(i), renderer.xr.getControllerGrip(i), renderer.xr.getHand ? renderer.xr.getHand(i) : null].forEach(function (c) { if (c && c.parent) c.parent.remove(c); });
    Object.keys(hands).forEach(function (k) { var h = hands[k]; [h.model && h.model.group, h.ray].forEach(function (o) { if (o && o.parent) o.parent.remove(o); }); });
    if (wrist && wrist.parent) wrist.parent.remove(wrist);
    // what this version made for the graphics card
    var seen = new Set();
    function freeTex(t) { if (t && t.isTexture && !seen.has(t)) { seen.add(t); t.dispose(); } }
    scene.traverse(function (o) {
      if (o.geometry && !seen.has(o.geometry)) { seen.add(o.geometry); o.geometry.dispose(); }
      (Array.isArray(o.material) ? o.material : o.material ? [o.material] : []).forEach(function (m) {
        if (seen.has(m)) return; seen.add(m);
        Object.keys(m).forEach(function (k) { freeTex(m[k]); }); m.dispose();
      });
    });
    freeTex(scene.environment); freeTex(scene.background);
    [dirRT, probe.crt, probe.rt, probe.pmrem, mirrorBodies.crt, mirrorBodies.rt, mirrorBodies.pmrem].forEach(function (rt) { try { if (rt && rt.dispose) rt.dispose(); } catch (e) { } });
    try { renderer.renderLists.dispose(); } catch (e) { }
    return keep;
  }
  var codeAsking = false;
  function hotSwap(code) {
    var make;
    try { make = new Function('ctx', '"use strict";\n' + code + '\n;return typeof render === "function" ? render : null;'); }
    catch (e) { note('The new Holodeck version has a mistake (' + e.message + '): keeping this one'); return; }
    var base = (HOT && HOT.base) || ctx;
    var next = { base: base, renderer: renderer, dirRenderer: dirRenderer, audio: audioCx, mic: micStream, xrSources: xrSources, state: dispose(), version: ((HOT && HOT.version) || 1) + 1 };
    var c2 = Object.create(base); c2.hot = next;
    try {
      var r = make(c2); if (!r) throw new Error('the new code has no render(ctx)');
      r(c2);
    } catch (e) {                                  // the new version did not start: this one comes back
      try { console.error(e); } catch (x) { }
      var c3 = Object.create(base); next.state.error = String(e && e.message || e); c3.hot = next; render(c3);
    }
  }
  every(function () {                            // a new version of the block: it takes this one's place
    if (codeAsking || typeof ctx.latestCode !== 'function' || (document.hidden && !xrOn())) return;
    codeAsking = true;
    ctx.latestCode().then(function (code) { codeAsking = false; if (code && alive) { note('A new Holodeck version: changing over…'); later(function () { hotSwap(code); }, 50); } },
      function () { codeAsking = false; });
  }, 3000);

  resize();
  refreshPickables();
  startPhysics();
  if (GUEST) { updateWorldUi(); startGuest(); }
  else if (hotState && hotState.world) {          // carried on from the former version: the same world, as it was
    var hw = hotState.world;
    openWorld(hw.slug, hw.name); checkControl();
    rig.position.set(hw.rig[0], 0, hw.rig[1]); rig.rotation.y = hw.rig[2]; look.yaw = hw.look[0]; look.pitch = hw.look[1];
    if (hw.dirty) { dirty = true; updateWorldUi(); }
    if (hw.view && hw.view !== viewMode && !xrOn()) toggleView();
  } else { enterLobby(); checkControl(); }        // (the host starts at the cards of the worlds)
  // where you stand is kept every few seconds (and as the page goes), so a reload puts you back there
  var lastRigKey = '';
  every(function () { if (!world || GUEST) return; var k = [rig.position.x.toFixed(1), rig.position.z.toFixed(1), (rig.rotation.y + look.yaw).toFixed(2)].join(','); if (k !== lastRigKey) { lastRigKey = k; saveSoon(); } }, 3000);
  listen(window, 'pagehide', function () { try { saveNow(); } catch (e) { } });
  if (renderer.xr.isPresenting && renderer.xr.getSession()) {   // still in VR: the same session, the same controllers
    xrActive = true; inSession(renderer.xr.getSession(), true);
    for (var xi = 0; xi < 2; xi++) if (xrSources[xi]) renderer.xr.getController(xi).dispatchEvent({ type: 'connected', data: xrSources[xi] });
  }
  if (micStream) audioButtons();
  if (hotState) note(hotState.error ? 'The new version did not start (' + hotState.error + '): this one is back' : 'Holodeck updated: version ' + ((HOT && HOT.version) || 2));
  renderer.setAnimationLoop(loop);
  ctx._debug = { rigTools: function () { return { make: makeRig, pose: poseRig, T: rigTs, anim: anim, files: avatarFiles, mine: myAvatarFile, set: setMyAvatar }; }, voice: function () { return voice; }, room: function () { return room; }, claude: claude, objects: objects, hands: hands, director: director, avatar: avatar, rig: rig, sounds: sounds, audio: function () { return audioCx; }, hotSwap: hotSwap, scene: scene, renderer: renderer, probe: probe, mirror: mirrorBodies, info: info };
  later(resize, 300);
  note('Ready · press ? for the controls');   // (v188)
}

