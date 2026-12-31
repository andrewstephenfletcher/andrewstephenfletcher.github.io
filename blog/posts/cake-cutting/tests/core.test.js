// Run from the repo root with Quarto's bundled Deno:
//   quarto run blog/posts/cake-cutting/tests/core.test.js
const src = await Deno.readTextFile(new URL("../core.js", import.meta.url));
new Function(src)();
const C = globalThis.CakeCore;
let passed = 0;
const ok = (cond, msg) => { if (!cond) throw new Error("FAILED: " + msg); passed++; };
const same = (a, b, msg) => ok(JSON.stringify(a) === JSON.stringify(b), `${msg}: got ${JSON.stringify(a)}, wanted ${JSON.stringify(b)}`);
const close = (a, b, msg) => ok(a.every((x, k) => Math.abs(x - b[k]) < 1e-9), `${msg}: ${a} vs ${b}`);

// Knives <-> widths <-> triangle, including corners, edges and coincident knives.
const V = [[30, 330], [370, 330], [200, 330 - 170 * Math.sqrt(3)]];
for (const [p, q] of [[4, 8], [0, 0], [0, 12], [12, 12], [6, 6], [6, 12], [0, 5], [2.5, 7], [1 / 3, 11.123456789]]) {
  const w = C.widths(p, q);
  close([w[0] + w[1] + w[2]], [12], "widths sum to 12");
  close(C.fromPoint(C.toPoint(w, V), V), w, `round trip ${p},${q}`);
  close(C.knives(C.fromPoint(C.toPoint(w, V), V)), [p, q], `knives round trip ${p},${q}`);
}
close(C.fromPoint([200, 900], V), [6, 6, 0], "below the base projects straight up");
close(C.fromPoint([-500, 600], V), [12, 0, 0], "beyond V1 projects to V1");
close(C.fromPoint([200, -900], V), [0, 0, 12], "beyond V3 projects to V3");
{ // The projection really is the nearest point.
  const pts = []; for (let i = 0; i <= 200; i++) for (let j = 0; i + j <= 200; j++) pts.push(C.toPoint([(200 - i - j) * .06, i * .06, j * .06], V));
  for (const o of [[400, 100], [10, 100], [500, 340], [100, 400]]) {
    const near = C.toPoint(C.fromPoint(o, V), V), d = Math.hypot(near[0] - o[0], near[1] - o[1]);
    ok(pts.every((t) => Math.hypot(t[0] - o[0], t[1] - o[1]) >= d - 1e-9), "nearest point " + o);
  }
}
// Worked examples from the post.
for (const [w, s, a] of [[[4, 4, 4], [7, 4, 4], 1], [[2, 6, 4], [4, 7, 4], 2], [[2, 4, 6], [4, 5, 6], 3]]) {
  same(C.scores(w), s, "scores " + w); same(C.answer(w), a, "answer " + w);
}
same(C.scores([2.5, 4.5, 5]), [5, 5, 5], "exact answer"); same(C.favourites([2.5, 4.5, 5]), [1, 2, 3], "three-way tie");

// Every cake grid.
for (const step of [2, 1, .5, .25]) {
  const g = C.cakeGrid(step), n = 12 / step;
  same([g.vertices.length, g.faces.length], [(n + 1) * (n + 2) / 2, n * n], `sizes at ${step}`);
  ok(g.faces.every((f) => new Set(f.v.map((k) => g.byKey.get(k).owner)).size === 3), "one of each owner in every triangle");
  ok(g.vertices.every((v) => v.w[v.label - 1] > 0), "nobody chooses an empty piece");
  check(g, `step ${step}`);
}
function check(g, name) {
  ok(g.entrances.length % 2 === 1, name + ": odd number of outside doors");
  ok(g.entrances.every((e) => e.ends.every((k) => g.byKey.get(k).c === 0)), name + ": outside doors are all on the base");
  ok(g.full.length % 2 === 1, name + ": odd number of 1-2-3 triangles");
  ok(g.faces.every((f) => f.doors.length <= 2 && (f.doors.length === 1) === f.full), name + ": door counts");
  ok([...g.edges.values()].every((e) => e.faces.length === (e.outside ? 1 : 2)), name + ": walls shared by at most two rooms");
  // Both sides of a wall agree about its door, whichever way its ends are listed.
  for (const e of g.edges.values()) for (const f of e.faces) ok(g.faces[f].edges.includes(e.key) && g.faces[f].doors.includes(e.key) === e.door, "shared wall");
  for (const e of g.entrances) {
    const w = C.walk(g, e);
    ok(new Set(w.rooms).size === w.rooms.length, name + ": no room visited twice");
    ok(w.end === "room" ? g.faces[w.rooms.at(-1)].full : g.edges.get(w.doors.at(-1)).outside, name + ": walk endpoint");
  }
}
const g = C.cakeGrid(2);
same(g.full.map((f) => [...f.v].sort()), [["2,2", "2,3", "3,2"]], "the one fully labelled face");
same(g.entrances.map((e) => [...e.ends].sort()), [["3,0", "4,0"]], "the one entrance");
same(C.walk(g, g.entrances[0]).rooms.length, 5, "five rooms");
const h = C.gridFromRows([[1, 2, 1, 2], [1, 1, 2], [3, 3], [3]]);
check(h, "second example");
const ws = h.entrances.map((e) => C.walk(h, e));
same(ws.map((w) => w.end), ["outside", "outside", "room"], "second example endings");
same([ws[0].doors.at(-1), ws[1].doors.at(-1)], [h.entrances[1].key, h.entrances[0].key], "first two doors pair up");
// Random labellings obeying the boundary rule.
for (let t = 0; t < 300; t++) {
  const n = 2 + t % 7;
  check(C.grid(n, (v) => { const a = [1, 2, 3].filter((k) => v.w[k - 1] > 0); return a[Math.floor(Math.random() * a.length)]; }), "random " + t);
}
console.log(`core: ${passed} checks passed`);
for (const step of [2, 1, .5, .25]) { const k = C.cakeGrid(step); console.log(step, "full:", k.full.length, "entrances:", k.entrances.length, "found:", k.faces[C.walk(k, k.entrances[0]).rooms.at(-1)].v.map((v) => k.byKey.get(v).w.join("/")).join("  ")); }
