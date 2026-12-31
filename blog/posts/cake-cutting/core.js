/* The mathematics behind the post: no drawing, no DOM.
   Lengths are in cm along a 12 cm cake. Widths are [x1, x2, x3], summing to 12. */
(function (root) {
  "use strict";
  const LENGTH = 12, CHOCOLATE = 3, EPS = 1e-9;
  const PEOPLE = ["Alice", "Betty", "Charlie"];
  const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));

  // ---- One proposal, three descriptions: knives, widths, a point in a triangle ----
  const widths = (p, q) => [p, q - p, LENGTH - q];
  const knives = (w) => [w[0], w[0] + w[1]];
  const toPoint = (w, V) => [0, 1].map((k) => (w[0] * V[0][k] + w[1] * V[1][k] + w[2] * V[2][k]) / LENGTH);

  // Barycentric coordinates of any point in the plane, scaled to sum to 12.
  function rawWidths(pt, V) {
    const [a, b, c] = V;
    const det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
    const x2 = ((pt[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (pt[1] - a[1])) / det;
    const x3 = ((b[0] - a[0]) * (pt[1] - a[1]) - (pt[0] - a[0]) * (b[1] - a[1])) / det;
    return [(1 - x2 - x3) * LENGTH, x2 * LENGTH, x3 * LENGTH];
  }
  // Points outside the triangle go to the nearest point on it.
  function fromPoint(pt, V) {
    const w = rawWidths(pt, V);
    if (w.every((x) => x >= 0)) return w;
    let best = null;
    for (const [i, j] of [[0, 1], [1, 2], [2, 0]]) {
      const dx = V[j][0] - V[i][0], dy = V[j][1] - V[i][1];
      const t = clamp(((pt[0] - V[i][0]) * dx + (pt[1] - V[i][1]) * dy) / (dx * dx + dy * dy), 0, 1);
      const d = Math.hypot(V[i][0] + t * dx - pt[0], V[i][1] + t * dy - pt[1]);
      if (!best || d < best.d) {
        const out = [0, 0, 0];
        out[i] = LENGTH * (1 - t); out[j] = LENGTH * t;
        best = {d, out};
      }
    }
    return best.out;
  }

  // ---- The teaching example: chocolate is worth 2 points per cm, vanilla 1 ----
  const value = (t) => t + Math.min(t, CHOCOLATE);
  function scores(w) {
    const [p, q] = knives(w);
    return [value(p), value(q) - value(p), value(LENGTH) - value(q)];
  }
  function favourites(w) {
    const s = scores(w), top = Math.max(...s);
    return [1, 2, 3].filter((k) => s[k - 1] >= top - EPS);
  }
  const answer = (w) => favourites(w)[0];

  // ---- Triangulations ----
  const vkey = (b, c) => b + "," + c;
  const ekey = (u, v) => (u < v ? u + "|" + v : v + "|" + u);

  // labelOf(vertex) gives 1, 2 or 3. Everything else is computed from those labels.
  function grid(n, labelOf) {
    const vertices = [], byKey = new Map(), faces = [], edges = new Map();
    for (let c = 0; c <= n; c++) for (let b = 0; b + c <= n; b++) {
      const v = {key: vkey(b, c), b, c, owner: (b + 2 * c) % 3,
        w: [LENGTH * (n - b - c) / n, LENGTH * b / n, LENGTH * c / n]};
      v.label = labelOf(v);
      vertices.push(v); byKey.set(v.key, v);
    }
    const addFace = (cells) => {
      const f = {id: faces.length, v: cells.map(([b, c]) => vkey(b, c)), edges: []};
      for (const [i, j] of [[0, 1], [1, 2], [2, 0]]) {
        const key = ekey(f.v[i], f.v[j]);
        if (!edges.has(key)) edges.set(key, {key, ends: [f.v[i], f.v[j]], faces: []});
        edges.get(key).faces.push(f.id);
        f.edges.push(key);
      }
      faces.push(f);
    };
    for (let c = 0; c < n; c++) for (let b = 0; b + c < n; b++) {
      addFace([[b, c], [b + 1, c], [b, c + 1]]);
      if (b + c < n - 1) addFace([[b + 1, c], [b + 1, c + 1], [b, c + 1]]);
    }
    for (const e of edges.values()) {
      e.door = e.ends.map((k) => byKey.get(k).label).sort().join("") === "12";
      e.outside = e.faces.length === 1;
    }
    for (const f of faces) {
      f.labels = f.v.map((k) => byKey.get(k).label);
      f.doors = f.edges.filter((k) => edges.get(k).door);
      f.full = new Set(f.labels).size === 3;
    }
    const left = (e) => Math.min(...e.ends.map((k) => byKey.get(k).b));
    return {n, vertices, byKey, faces, edges,
      full: faces.filter((f) => f.full),
      entrances: [...edges.values()].filter((e) => e.door && e.outside).sort((a, b) => left(a) - left(b))};
  }
  const cakeGrid = (step) => grid(Math.round(LENGTH / step), (v) => answer(v.w));
  // Rows of labels run left to right, from the base up to the apex.
  const gridFromRows = (rows) => grid(rows.length - 1, (v) => rows[v.c][v.b]);

  // Walk in through an outside door, never using the same door twice.
  function walk(g, entrance) {
    const doors = [entrance.key], rooms = [];
    let room = entrance.faces[0], via = entrance.key;
    for (;;) {
      rooms.push(room);
      const next = g.faces[room].doors.filter((k) => k !== via);
      if (next.length > 1) throw new Error("A room can have at most two doors");
      if (!next.length) return {doors, rooms, end: "room"};
      via = next[0]; doors.push(via);
      const beyond = g.edges.get(via).faces.filter((f) => f !== room);
      if (!beyond.length) return {doors, rooms, end: "outside"};
      room = beyond[0];
    }
  }
  function nearestVertex(g, w) {
    let best = g.vertices[0], d = Infinity;
    for (const v of g.vertices) {
      const e = v.w.reduce((s, x, k) => s + (x - w[k]) ** 2, 0);
      if (e < d - EPS) { d = e; best = v; }
    }
    return best;
  }

  root.CakeCore = {LENGTH, CHOCOLATE, PEOPLE, EPS, clamp, widths, knives, toPoint, fromPoint, value, scores,
    favourites, answer, ekey, grid, cakeGrid, gridFromRows, walk, nearestVertex};
})(typeof window === "undefined" ? globalThis : window);
