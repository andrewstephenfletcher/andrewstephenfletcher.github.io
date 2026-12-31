/* Draws the pictures in images/, which readers see without JavaScript, from the same code as the
   interactive figures. To refresh them after changing a drawing, open the post in a browser,
   paste this file into the console, run `cakeStaticImages.download()`, and move the files to images/. */
window.cakeStaticImages = (() => {
  const C = CakeCore, A = CakeArt, P = CakeFigures.parts;
  const cake = (p, q) => { const s = A.cakeScene("Cake"); s.update(p, q); return s.svg; };
  const grid = C.cakeGrid(2);
  const withDot = (p, q) => { const t = P.triangle("Triangle"); P.freeDot(t, {p, q}, () => {}).draw(); return t.svg; };
  const layer = (mode, only = () => true) => { const t = P.triangle(mode); P.gridLines(t.under, grid, t.at, 1.2); grid.vertices.filter(only).forEach((v) => P.mark(t.over, t.at(v.w), v, mode)); return t.svg; };
  const plan = (g, door) => { const f = P.floorPlan(g, "Plan"), w = C.walk(g, g.entrances[door]); f.show(w, w.rooms.length + (w.end === "outside" ? 1 : 0)); return f.svg; };
  const small = C.gridFromRows(P.SECOND);
  // Each entry is a list of rows, and each row a list of [drawing, width].
  const pages = {
    puzzle: () => [[[cake(3, 7.5), 640]]],
    knives: () => [[[cake(4, 8), 640], [withDot(4, 8), 400]]],
    layers: () => [["grid", "owners", "answers"].map((m) => [layer(m), 340])],
    three: () => [[[P.threeTriangle(grid).tri.svg, 460]], [[A.cakeStack(P.rowsFor(grid, grid.full[0].id), "Cakes"), 640]]],
    boundary: () => [[[layer("answers", (v) => v.w.some((x) => x === 0)), 440]]],
    room: () => [[1, 2, 3].map((k) => [P.roomDrawing(k, true, "Room"), 340])],
    walk: () => [[[plan(grid, 0), 600]]],
    pairs: () => [[[plan(small, 0), 480], [plan(small, 2), 480]]],
    resolution: () => [[2, 1], [.5, .25]].map((r) => r.map((s) => [P.fineTriangle(s).tri.svg, 460])),
    serve: () => [[[cake(2.5, 7), 640]]],
  };
  function draw(name) {
    const gap = 20, rows = pages[name](), W = Math.max(...rows.map((r) => r.reduce((s, [, w]) => s + w, gap * (r.length - 1))));
    const out = A.svgRoot(W, 10, name); let y = 0;
    for (const r of rows) {
      let x = (W - r.reduce((s, [, w]) => s + w, gap * (r.length - 1))) / 2;
      const tall = Math.max(...r.map(([s, w]) => w * s.viewBox.baseVal.height / s.viewBox.baseVal.width));
      for (const [s, w] of r) {
        const h = w * s.viewBox.baseVal.height / s.viewBox.baseVal.width;
        for (const [k, v] of Object.entries({x, y: y + (tall - h) / 2, width: w, height: h})) s.setAttribute(k, Math.round(v * 100) / 100);
        out.append(s); x += w + gap;
      }
      y += tall + gap;
    }
    const H = Math.round(y - gap);
    out.setAttribute("viewBox", `0 0 ${W} ${H}`); out.setAttribute("height", H);
    out.querySelectorAll("*").forEach((e) => ["class", "tabindex", "role", "aria-label", "aria-roledescription"].forEach((a) => e.removeAttribute(a)));
    return new XMLSerializer().serializeToString(out).replace(/(\d+\.\d{2})\d+/g, "$1") + "\n";
  }
  const all = () => Object.fromEntries(Object.keys(pages).map((n) => [n, draw(n)]));
  const download = () => Object.entries(all()).forEach(([n, svg]) => {
    const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([svg], {type: "image/svg+xml"})); a.download = n + ".svg"; a.click();
  });
  return {all, draw, download};
})();
