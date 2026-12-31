/* The interactive figures. Each one owns its state and replaces the static picture in the page. */
(function (root) {
  "use strict";
  const C = root.CakeCore, A = root.CakeArt, {el, label, cm, PIECE, INK} = A;
  const FIG = {};
  const still = () => root.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // ---- Small helpers ----
  function h(tag, props, ...kids) {
    const e = document.createElement(tag);
    for (const k in props) {
      if (k === "html") e.innerHTML = props[k];
      else if (k.startsWith("on")) e.addEventListener(k.slice(2), props[k]);
      else if (props[k] !== null && props[k] !== undefined && props[k] !== false) e.setAttribute(k, props[k]);
    }
    e.append(...kids.filter((x) => x !== null && x !== undefined));
    return e;
  }
  const button = (text, onclick, extra) => h("button", Object.assign({type: "button", class: "cc-btn", onclick}, extra), text);
  const group = (name, ...kids) => h("div", {class: "cc-row", role: "group", "aria-label": name}, h("span", {class: "cc-name"}, name), ...kids);
  const live = () => h("div", {class: "cc-say", "aria-live": "polite"});
  const frame = (...svgs) => svgs.map((s) => h("div", {class: "cc-frame"}, s));
  // A set of buttons with one pressed at a time.
  function choice(name, options, onpick) {
    const bs = options.map(([value, text]) => button(text, () => { api.set(value); onpick(value); }, {"aria-pressed": "false", "data-value": value}));
    const api = {node: group(name, ...bs), set(v) { bs.forEach((b, k) => b.setAttribute("aria-pressed", String(options[k][0] === v))); }};
    return api;
  }
  function tween(ms, step, done) {
    let raf = 0, over = false;
    const finish = () => { if (!over) { over = true; step(1); if (done) done(); } };
    if (still() || document.hidden) { finish(); return {stop() {}}; }
    const t0 = performance.now();
    const tick = (now) => {
      if (over) return;
      const t = Math.min(1, Math.max(0, now - t0) / ms);
      if (t >= 1) return finish();
      step(t * t * (3 - 2 * t));
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return {stop() { over = true; cancelAnimationFrame(raf); }};
  }
  // Pointer position in the drawing's own coordinates, whatever size it is on screen.
  function local(svg, ev) {
    const m = svg.getScreenCTM().inverse();
    return [m.a * ev.clientX + m.c * ev.clientY + m.e, m.b * ev.clientX + m.d * ev.clientY + m.f];
  }
  function draggable(target, svg, begin, move) {
    let id = null;
    // Without this, phones treat a drag as a scroll and cancel it partway.
    target.addEventListener("touchstart", (ev) => ev.preventDefault(), {passive: false});
    target.addEventListener("pointerdown", (ev) => {
      if (id !== null || ev.button > 0) return;
      ev.preventDefault();
      id = ev.pointerId; target.setPointerCapture(id);
      if (target.focus) target.focus({preventScroll: true});
      begin(local(svg, ev));
    });
    target.addEventListener("pointermove", (ev) => { if (ev.pointerId === id) move(local(svg, ev)); });
    const end = (ev) => { if (ev.pointerId === id) id = null; };
    target.addEventListener("pointerup", end);
    target.addEventListener("pointercancel", end);
  }
  const triple = (w) => `(${w.map(cm).join(", ")})`;
  const list = (xs) => xs.length < 2 ? String(xs[0]) : xs.slice(0, -1).join(", ") + " and " + xs[xs.length - 1];
  const chip = (k) => `<b class="cc-chip cc-p${k}">${k}</b>`;

  // ---- The cake, with knives you can move ----
  function cakeWithKnives(state, onmove, title) {
    const scene = A.cakeScene(title), svg = scene.svg;
    const put = (k, x) => {
      if (k === 0) state.p = C.clamp(x, 0, state.q); else state.q = C.clamp(x, state.p, C.LENGTH);
      onmove();
    };
    scene.blades.forEach((g, k) => {
      g.setAttribute("class", "cc-handle");
      const set = (o) => { for (const a in o) g.setAttribute(a, o[a]); };
      set({tabindex: 0, role: "slider", "aria-label": k ? "Second knife, q" : "First knife, p", "aria-orientation": "horizontal"});
      let grab = 0;
      const at = () => (k ? state.q : state.p);
      draggable(g, svg, (pt) => { state.touch && state.touch(); grab = pt[0] - scene.x(at()); }, (pt) => put(k, (pt[0] - grab - scene.x0) / scene.s));
      g.addEventListener("keydown", (ev) => {
        const d = ev.shiftKey ? 1 : .1;
        const to = {ArrowLeft: at() - d, ArrowDown: at() - d, ArrowRight: at() + d, ArrowUp: at() + d, Home: k ? state.p : 0, End: k ? C.LENGTH : state.q}[ev.key];
        if (to === undefined) return;
        ev.preventDefault(); state.touch && state.touch();
        put(k, Math.round(to * 1e6) / 1e6);
      });
    });
    return {svg, scene, draw() {
      scene.update(state.p, state.q);
      scene.blades.forEach((g, k) => {
        const v = k ? state.q : state.p;
        g.setAttribute("aria-valuemin", k ? cm(state.p) : 0); g.setAttribute("aria-valuemax", k ? 12 : cm(state.q));
        g.setAttribute("aria-valuenow", cm(v)); g.setAttribute("aria-valuetext", `${cm(v)} cm from the left`);
      });
    }};
  }
  function knifeInputs(state, onmove) {
    const make = (name, k) => {
      const i = h("input", {type: "number", min: 0, max: 12, step: .1, class: "cc-num", inputmode: "decimal"});
      i.addEventListener("change", () => {
        const v = parseFloat(i.value);
        if (Number.isFinite(v)) { state.touch && state.touch(); if (k) state.q = C.clamp(v, state.p, 12); else state.p = C.clamp(v, 0, state.q); }
        onmove(); i.value = cm(k ? state.q : state.p);
      });
      return [h("label", {class: "cc-label"}, name, i, " cm"), i];
    };
    const [a, i] = make("Knife p ", 0), [b, j] = make("Knife q ", 1);
    return {node: h("div", {class: "cc-row"}, a, b), draw() {
      if (document.activeElement !== i) i.value = cm(state.p);
      if (document.activeElement !== j) j.value = cm(state.q);
    }};
  }

  // ---- The triangle of proposals ----
  const TRI = {W: 400, H: 378, V: [[36, 330], [364, 330], [200, 330 - 164 * Math.sqrt(3)]]};
  function triangle(title) {
    const {W, H, V} = TRI, svg = A.svgRoot(W, H, title);
    const area = el("polygon", {points: V.join(" "), fill: "#fdf8ec", stroke: INK, "stroke-width": 2, "stroke-linejoin": "round"}, svg);
    const under = el("g", {}, svg), over = el("g", {}, svg);
    [["V₁", V[0][0] - 6, V[0][1] + 27], ["V₂", V[1][0] + 6, V[1][1] + 27], ["V₃", V[2][0], V[2][1] - 27]].forEach(([t, x, y]) => label(svg, x, y, t, {"font-size": 19, "font-style": "italic"}));
    return {svg, area, under, over, V, at: (w) => C.toPoint(w, V)};
  }
  function freeDot(tri, state, onmove) {
    const g = el("g", {class: "cc-handle cc-dot", tabindex: 0, role: "application", "aria-roledescription": "movable point"}, tri.svg);
    el("circle", {r: 24, fill: "transparent"}, g);
    el("circle", {r: 10, fill: "#f2b632", stroke: INK, "stroke-width": 2.2, class: "cc-ring"}, g);
    el("circle", {r: 2.4, fill: INK}, g);
    const go = (pt) => { [state.p, state.q] = C.knives(C.fromPoint(pt, tri.V)).map((x) => C.clamp(x, 0, 12)); if (state.q < state.p) state.q = state.p; onmove(); };
    let off = [0, 0];
    draggable(g, tri.svg, (pt) => { state.touch && state.touch(); const c = tri.at(C.widths(state.p, state.q)); off = [pt[0] - c[0], pt[1] - c[1]]; }, (pt) => go([pt[0] - off[0], pt[1] - off[1]]));
    tri.area.addEventListener("click", (ev) => { state.touch && state.touch(); go(local(tri.svg, ev)); });
    g.addEventListener("keydown", (ev) => {
      const d = (ev.shiftKey ? 1 : .1) * (tri.V[1][0] - tri.V[0][0]) / 12, m = {ArrowLeft: [-d, 0], ArrowRight: [d, 0], ArrowUp: [0, -d], ArrowDown: [0, d]}[ev.key];
      if (!m) return;
      ev.preventDefault(); state.touch && state.touch();
      const c = tri.at(C.widths(state.p, state.q)); go([c[0] + m[0], c[1] + m[1]]);
    });
    return {node: g, draw() {
      const w = C.widths(state.p, state.q), c = tri.at(w);
      g.setAttribute("transform", `translate(${c[0]} ${c[1]})`);
      g.setAttribute("aria-label", `Proposal with widths ${w.map(cm).join(", ")} cm. Use the arrow keys to move it.`);
    }};
  }

  // Marks for one sampled proposal. Owners have shapes as well as letters; answers have numbers as well as colours.
  function mark(g, [x, y], v, mode, r = 13) {
    const m = el("g", {transform: `translate(${x} ${y})`}, g), ink = {fill: "#fff", stroke: INK, "stroke-width": 1.5}, f = r * 1.2;
    if (mode === "grid") el("circle", {r: r * .42, fill: INK}, m);
    else if (mode === "ask") { el("circle", Object.assign({r}, ink), m); label(m, 0, .5, "?", {"font-size": f}); }
    else if (mode === "owners") {
      if (v.owner === 0) el("circle", Object.assign({r}, ink), m);
      else if (v.owner === 1) el("rect", Object.assign({x: -r * .92, y: -r * .92, width: r * 1.84, height: r * 1.84, rx: 1.5}, ink), m);
      else el("path", Object.assign({d: `M0 ${-r * 1.3} L${r * 1.3} 0 L0 ${r * 1.3} L${-r * 1.3} 0Z`}, ink), m);
      label(m, 0, .5, "ABC"[v.owner], {"font-size": f});
    } else if (mode === "answers") {
      el("circle", {r, fill: PIECE[v.label], stroke: "#fff", "stroke-width": r > 6 ? 1.5 : .4}, m);
      if (r > 7) label(m, 0, .5, String(v.label), {"font-size": f, fill: "#fff", "font-weight": 700});
    } else if (mode === "plan") {
      el("circle", {r, fill: "#fff", stroke: "#3a3733", "stroke-width": 1.6}, m);
      label(m, 0, .5, String(v.label), {"font-size": f, "font-weight": 700});
    } else {
      el("rect", {x: -r * 1.45, y: -r * .85, width: r * 2.9, height: r * 1.7, rx: r * .85, fill: PIECE[v.label], stroke: "#fff", "stroke-width": 1.5}, m);
      label(m, 0, .5, `${"ABC"[v.owner]}·${v.label}`, {"font-size": f, fill: "#fff", "font-weight": 700});
    }
    return m;
  }
  function gridLines(g, grid, at, width) {
    let d = "";
    for (const e of grid.edges.values()) d += `M${A.P(at(grid.byKey.get(e.ends[0]).w))}L${A.P(at(grid.byKey.get(e.ends[1]).w))}`;
    return el("path", {d, stroke: "#7d7467", "stroke-width": width, fill: "none"}, g);
  }
  const outline = (grid, face, at) => grid.faces[face].v.map((k) => at(grid.byKey.get(k).w).map((x) => x.toFixed(2)).join(",")).join(" ");

  function scoreTable(w, note) {
    const s = C.scores(w), best = C.favourites(w);
    const t = h("table", {class: "cc-table"});
    t.innerHTML = `<thead><tr><th scope="col">Piece</th><th scope="col">Width</th><th scope="col">Points</th></tr></thead><tbody>${[1, 2, 3].map((k) =>
      `<tr class="${best.includes(k) ? "cc-best" : ""}"><th scope="row">${chip(k)}</th><td>${cm(w[k - 1])} cm</td><td>${cm(s[k - 1])}${best.includes(k) ? " ✓" : ""}</td></tr>`).join("")}</tbody>`;
    return h("div", {}, t, note ? h("p", {class: "cc-note"}, note) : null);
  }

  // ==== 1. The puzzle: just the cake ====
  FIG.puzzle = (host) => {
    const state = {p: 3, q: 7.5}, say = live();
    const draw = () => { cake.draw(); nums.draw(); };
    const move = () => { draw(); pick.set(null); say.textContent = ""; };
    const cake = cakeWithKnives(state, move, "A 12 cm cake with chocolate icing on the first 3 cm and vanilla on the rest, with two movable knives");
    const nums = knifeInputs(state, move);
    const pick = choice("Which piece would you grab?", [[1, "1"], [2, "2"], [3, "3"]], (k) => {
      say.innerHTML = C.widths(state.p, state.q)[k - 1] < 1e-9 ? `Piece ${k} has no cake in it! Try another, or move the knives.`
        : `You’d take ${chip(k)}. If your two friends would grab it too, somebody ends up envious. Can you move the knives until you’d struggle to choose?`;
    });
    host.append(h("div", {class: "cc-solo"}, ...frame(cake.svg)), nums.node, pick.node, say);
    draw();
    return {state, move};
  };

  // ==== 2. Two knives, one point ====
  FIG.knives = (host) => {
    const state = {p: 4, q: 8}; let run = null;
    state.touch = () => { if (run) run.stop(); run = null; };
    const tri = triangle("The triangle of proposals, with a movable dot"), say = live(), read = h("p", {class: "cc-read"});
    const trail = el("line", {stroke: "#f2b632", "stroke-width": 5, "stroke-linecap": "round", opacity: 0}, tri.over);
    const move = () => {
      cake.draw(); dot.draw(); nums.draw();
      const w = C.widths(state.p, state.q);
      read.innerHTML = `Widths: ${[1, 2, 3].map((k) => `${chip(k)} ${cm(w[k - 1])} cm`).join(" &nbsp; ")}`;
    };
    const hand = () => { trail.setAttribute("opacity", 0); move(); };
    const cake = cakeWithKnives(state, hand, "The cake with two movable knives"), dot = freeDot(tri, state, hand), nums = knifeInputs(state, hand);
    const go = (p, q, ms = 700, done) => {
      state.touch(); trail.setAttribute("opacity", 0);
      const a = state.p, b = state.q;
      run = tween(ms, (t) => { state.p = t === 1 ? p : a + (p - a) * t; state.q = t === 1 ? q : b + (q - b) * t; move(); }, done);
    };
    const tries = group("Try widths", ...[[6, 6, 0], [4, 4, 4], [2, 2, 8]].map((w) => button(triple(w), () => { say.textContent = w[2] === 0 ? "Piece 3 has width 0, so the dot sits on the bottom edge and knife q is at the very end of the cake." : ""; go(...C.knives(w)); })));
    const guess = choice("If the dot slides straight to the right:", [["p", "only knife p moves"], ["q", "only knife q moves"], ["both", "both knives move"]], (v) => {
      say.textContent = "Watch…";
      go(4, 8, 350, () => {
        const a = tri.at(C.widths(4, 8)), b = tri.at(C.widths(1, 8));
        for (const [k, x] of Object.entries({x1: a[0], y1: a[1], x2: b[0], y2: b[1]})) trail.setAttribute(k, x);
        go(1, 8, 1900, () => {
          trail.setAttribute("opacity", .55);
          say.innerHTML = `${v === "p" ? "Yes." : "Not quite."} Only knife <i>p</i> moves. Height in the triangle is the width of piece 3, so sliding sideways leaves piece 3 alone. Piece 1 shrinks by exactly as much as piece 2 grows.`;
        });
      });
    });
    host.append(h("div", {class: "cc-pair"}, ...frame(cake.svg, tri.svg)), read, nums.node, tries, guess.node, say);
    move();
    return {state, move, tri};
  };

  // ==== 3. Grid, owners, answers ====
  FIG.layers = (host) => {
    const g = C.cakeGrid(2), state = {p: 4.7, q: 8.3, mode: "free", v: null}, tri = triangle("The triangle of proposals with sampled points");
    const scene = A.cakeScene("The cuts for the selected proposal"), say = live(), table = h("div");
    const lines = gridLines(tri.under, g, tri.at, 1.2), marks = el("g", {}, tri.over), snap = el("line", {stroke: "#b3470b", "stroke-width": 2, "stroke-dasharray": "4 3"}, tri.over);
    const halo = el("circle", {r: 21, fill: "none", stroke: "#111", "stroke-width": 3, "stroke-dasharray": "7 4", class: "cc-ring"}, tri.over);
    const cursor = el("g", {class: "cc-handle", tabindex: 0, role: "application", "aria-roledescription": "grid point selector"}, tri.svg);
    cursor.append(halo);
    const dot = freeDot(tri, state, () => { if (state.mode !== "free") return; draw(); });
    const sample = (v, from) => {
      state.v = v; [state.p, state.q] = C.knives(v.w);
      const a = from && tri.at(from), b = tri.at(v.w), far = a && Math.hypot(a[0] - b[0], a[1] - b[1]) > 14;
      snap.setAttribute("opacity", far ? 1 : 0);
      if (far) [["x1", a[0]], ["y1", a[1]], ["x2", b[0]], ["y2", b[1]]].forEach(([k, x]) => snap.setAttribute(k, x));
      draw(far ? `Snapped from ${triple(from)} to the nearest sample. ` : "");
    };
    tri.svg.addEventListener("click", (ev) => { if (state.mode !== "free") { const w = C.fromPoint(local(tri.svg, ev), tri.V); sample(C.nearestVertex(g, w), w); cursor.focus({preventScroll: true}); } });
    cursor.addEventListener("keydown", (ev) => {
      const m = {ArrowLeft: [[-1, 0]], ArrowRight: [[1, 0]], ArrowUp: [[0, 1], [-1, 1]], ArrowDown: [[0, -1], [1, -1]]}[ev.key];
      if (!m) return;
      ev.preventDefault();
      const n = m.map(([b, c]) => g.byKey.get(`${state.v.b + b},${state.v.c + c}`)).find(Boolean);
      if (n) sample(n);
    });
    function draw(prefix = "") {
      const free = state.mode === "free", v = state.v, w = C.widths(state.p, state.q);
      scene.update(state.p, state.q); dot.draw();
      dot.node.style.display = free ? "" : "none"; cursor.style.display = free ? "none" : ""; lines.style.display = free ? "none" : "";
      if (free) snap.setAttribute("opacity", 0);
      marks.replaceChildren(); table.replaceChildren();
      if (free) { say.textContent = `The gold dot can go anywhere. Right now it proposes widths ${triple(w)}.`; return; }
      g.vertices.forEach((x) => mark(marks, tri.at(x.w), x, state.mode));
      const c = tri.at(v.w), who = C.PEOPLE[v.owner], fav = C.favourites(v.w);
      halo.setAttribute("cx", c[0]); halo.setAttribute("cy", c[1]);
      cursor.setAttribute("aria-label", `Sample with widths ${v.w.map(cm).join(", ")} cm. Arrow keys move between samples.`);
      let t = `${prefix}This sample proposes widths ${triple(v.w)}, with knives at ${cm(state.p)} and ${cm(state.q)} cm.`;
      if (state.mode !== "grid") t += ` It belongs to ${who}.`;
      if (state.mode === "answers" || state.mode === "both") {
        t += ` We ask ${who}: which piece would you like? The answer is piece ${v.label}.`;
        table.append(scoreTable(v.w, fav.length > 1 ? `Pieces ${list(fav)} tie. We write down the lowest number, but ${who} would be happy with any of them.` : null));
      }
      say.textContent = t;
    }
    const mode = choice("Show", [["free", "Free dot"], ["grid", "2 cm grid"], ["owners", "Owners"], ["answers", "Answers"], ["both", "Both"]], (m) => {
      state.mode = m;
      if (m !== "free" && !state.v) { const w = C.widths(state.p, state.q); return sample(C.nearestVertex(g, w), w); }
      if (m === "free") state.v = null;
      draw();
    });
    mode.set("free");
    host.append(mode.node, h("div", {class: "cc-pair cc-even"}, ...frame(scene.svg, tri.svg)), say, table);
    draw();
    return {state, grid: g, tri, setMode(m) { mode.set(m); host.querySelector(`[data-value=${m}]`).click(); }};
  };

  // ==== 4. Three neighbouring proposals ====
  const rowsFor = (g, f) => g.faces[f].v.map((k) => g.byKey.get(k)).sort((a, b) => a.owner - b.owner).map((v) => ({who: C.PEOPLE[v.owner], w: v.w, answer: v.label}));
  function threeTriangle(g) {
    const tri = triangle("The 2 cm grid with owners and answers, and one small triangle highlighted"), f = g.full[0].id;
    gridLines(tri.under, g, tri.at, 1.2);
    const hot = el("polygon", {points: outline(g, f, tri.at), fill: "#f2b632", "fill-opacity": .55, stroke: "#111", "stroke-width": 4, "stroke-linejoin": "round"}, tri.under);
    g.vertices.forEach((v) => mark(tri.over, tri.at(v.w), v, "both"));
    return {tri, hot};
  }
  FIG.three = (host) => {
    const g = C.cakeGrid(2), {tri, hot} = threeTriangle(g), say = live(), rest = h("div", {hidden: ""});
    const open = () => { rest.hidden = false; btn.setAttribute("aria-expanded", "true"); };
    const btn = button("Compare its three cuts", open, {"aria-expanded": "false"});
    tri.svg.addEventListener("click", open); hot.style.cursor = "pointer";
    const ask = choice("Could we serve Alice’s proposed cut right now?", [["yes", "Yes"], ["no", "No"]], (v) => {
      say.innerHTML = `${v === "no" ? "Right." : "Sadly not."} At (4, 4, 4) piece 1 is worth 7 points and the others 4 each. Alice wants piece 1, and so would Betty and Charlie if we asked them about <em>this</em> cut. Their different answers were about different cuts.`;
    });
    rest.append(...frame(A.cakeStack(rowsFor(g, g.full[0].id), "Three cakes above one ruler, showing the three neighbouring cuts")), ask.node, say);
    host.append(h("div", {class: "cc-solo cc-narrow"}, ...frame(tri.svg)), h("div", {class: "cc-row"}, btn), rest);
    return {open};
  };

  // ==== 5. The boundary ====
  const SIDES = {base: {empty: 3, w: [6, 6, 0], name: "bottom side"}, right: {empty: 1, w: [0, 6, 6], name: "right side"}, left: {empty: 2, w: [6, 0, 6], name: "left side"}};
  FIG.boundary = (host) => {
    const g = C.cakeGrid(2), tri = triangle("The sides of the triangle of proposals"), scene = A.cakeScene("A cut from the chosen side"), say = live(), state = {side: "base", known: {}};
    gridLines(tri.under, g, tri.at, 1); const marks = el("g", {}, tri.over);
    function draw() {
      const s = SIDES[state.side], e = s.empty - 1;
      scene.update(...C.knives(s.w)); marks.replaceChildren();
      const [a, b] = [0, 1, 2].filter((k) => k !== e).map((k) => tri.V[k]);
      el("line", {x1: a[0], y1: a[1], x2: b[0], y2: b[1], stroke: "#f2b632", "stroke-width": 12, "stroke-linecap": "round"}, marks);
      g.vertices.filter((v) => v.w.some((x) => x === 0)).forEach((v) => {
        const shown = Object.keys(SIDES).some((k) => state.known[k] && v.w[SIDES[k].empty - 1] === 0);
        if (v.w[e] === 0 || shown) mark(marks, tri.at(v.w), v, shown ? "answers" : "ask");
      });
    }
    const side = choice("Look at the", Object.entries(SIDES).map(([k, s]) => [k, s.name]), (k) => { state.side = k; guess.set(null); say.textContent = ""; draw(); });
    const guess = choice("Which answer can never appear there?", [[1, "1"], [2, "2"], [3, "3"]], (k) => {
      const s = SIDES[state.side], ok = k === s.empty;
      if (ok) state.known[state.side] = true;
      say.innerHTML = ok ? `Right. All along the ${s.name}, piece ${s.empty} is empty, and nobody hungry picks an empty piece. Only ${list([1, 2, 3].filter((x) => x !== s.empty))} can appear.${Object.keys(state.known).length === 3 ? " At each corner two pieces are empty, so there is only one possible answer." : ""}`
        : `Look at the cake: which piece has no width? It isn’t piece ${k}.`;
      draw();
    });
    side.set("base");
    host.append(side.node, h("div", {class: "cc-pair cc-even"}, ...frame(scene.svg, tri.svg)), guess.node, say);
    draw();
    return {state};
  };

  // ==== 6. One room ====
  const ROOM = {W: 440, H: 424, V: [[70, 322], [370, 322], [220, 322 - 150 * Math.sqrt(3)]]};
  function arrow(g, a, b, colour, width = 5) {
    const t = Math.atan2(b[1] - a[1], b[0] - a[0]) * 180 / Math.PI, m = A.mix(a, b, 1 - 9 / Math.hypot(b[0] - a[0], b[1] - a[1]));
    el("line", {x1: a[0], y1: a[1], x2: m[0], y2: m[1], stroke: colour, "stroke-width": width}, g);
    el("path", {d: "M0 0 L-15 -9 L-15 9Z", fill: colour, transform: `translate(${b[0]} ${b[1]}) rotate(${t})`}, g);
  }
  function roomDrawing(third, revealed, title) {
    const {W, H, V} = ROOM, svg = A.svgRoot(W, H, title), mid = [220, 250], size = {thick: 9, gap: 82};
    el("rect", {width: W, height: H, rx: 6, fill: "#e9edf0"}, svg);
    el("polygon", {points: V.join(" "), fill: revealed && third === 3 ? "#fbe6a9" : "#f8f3e6"}, svg);
    A.doorway(svg, V[0], V[1], mid, size);
    const labels = [1, 2, third], exits = [];
    for (const [i, j, out] of [[1, 2, [400, 150]], [0, 2, [40, 150]]]) {
      const door = [labels[i], labels[j]].sort().join("") === "12";
      if (!revealed) el("line", {x1: V[i][0], y1: V[i][1], x2: V[j][0], y2: V[j][1], stroke: "#8b857b", "stroke-width": 7, "stroke-dasharray": "3 9"}, svg);
      else if (door) { A.doorway(svg, V[i], V[j], out, size); exits.push([A.mix(V[i], V[j], .5), out]); }
      else A.wall(svg, V[i], V[j], 9);
    }
    arrow(svg, [220, 402], [220, 282], "#0b64a0");
    label(svg, 212, 388, "in from outside", {"text-anchor": "end", "font-size": 17, fill: "#0b64a0"});
    exits.forEach(([m, out]) => {
      const s = out[0] > 220 ? 1 : -1, n = [s * Math.sqrt(3) / 2, -.5];
      arrow(svg, [m[0] - n[0] * 40, m[1] - n[1] * 40], [m[0] + n[0] * 46, m[1] + n[1] * 46], "#b3470b");
      label(svg, 220 + s * 160, 122, "way on", {"font-size": 17, fill: "#b3470b"});
    });
    if (revealed && third === 3) label(svg, 220, 210, "1, 2 and 3: stop!", {"font-size": 18, "font-weight": 700});
    V.forEach((p, k) => labels[k] ? mark(svg, p, {label: labels[k]}, "plan", 21) : mark(svg, p, {}, "ask", 21));
    return svg;
  }
  FIG.room = (host) => {
    const state = {third: null, open: false}, box = h("div", {class: "cc-solo cc-narrow"}), say = live();
    const draw = () => box.replaceChildren(...frame(roomDrawing(state.third, state.open, `A triangular room with a doorway in its bottom wall between corners 1 and 2. Third corner: ${state.third || "not chosen"}.`)));
    const corner = choice("Third corner", [[1, "1"], [2, "2"], [3, "3"]], (k) => { state.third = k; state.open = false; guess.set(null); guess.node.hidden = false; say.textContent = `The third corner says ${k}. Before you look: a door goes in every wall whose ends say 1 and 2.`; draw(); });
    const guess = choice("How many other doors?", [[0, "None"], [1, "One"], [2, "Two"]], (n) => {
      state.open = true; draw();
      const right = n === (state.third === 3 ? 0 : 1) ? "Yes. " : "Not this time. ";
      say.textContent = right + {1: "The side joining 2 and the new 1 has a door, so there is exactly one way on. Two doors in total.", 2: "The side joining 1 and the new 2 has a door, so there is exactly one way on. Two doors in total.", 3: "Neither sloping wall joins a 1 to a 2, so the way in is the only door. We’ve arrived in a room with all three numbers."}[state.third];
    });
    guess.node.hidden = true;
    host.append(box, corner.node, guess.node, say); draw();
    return {state};
  };

  // ==== 7 and 8. Walking through a floor plan ====
  const PLAN = {W: 600, H: 556, V: [[45, 492], [555, 492], [300, 492 - 255 * Math.sqrt(3)]]};
  function floorPlan(g, title) {
    const {W, H, V} = PLAN, svg = A.svgRoot(W, H, title), at = (w) => C.toPoint(w, V), pos = (k) => at(g.byKey.get(k).w), side = 510 / g.n;
    const centre = (f) => { const p = g.faces[f].v.map(pos); return [0, 1].map((k) => (p[0][k] + p[1][k] + p[2][k]) / 3); };
    const middle = (k) => A.mix(...g.edges.get(k).ends.map(pos), .5);
    const outside = (k) => { const m = middle(k), c = centre(g.edges.get(k).faces[0]), d = Math.hypot(m[0] - c[0], m[1] - c[1]); return [0, 1].map((i) => m[i] + (m[i] - c[i]) / d * 40); };
    el("rect", {width: W, height: H, rx: 6, fill: "#e9edf0"}, svg);
    const floors = g.faces.map((f) => el("polygon", {points: outline(g, f.id, at), fill: "#f8f3e6"}, svg));
    const trail = el("path", {fill: "none", stroke: "#0b64a0", "stroke-width": 5, "stroke-linejoin": "round", "stroke-linecap": "round", opacity: .75}, svg);
    const thick = Math.min(7, side * .065), doors = new Map(), hits = new Map();
    // Doors open in the walking direction, so that no room has two of them swinging into it.
    const opens = new Map();
    for (const w of g.entrances.map((e) => C.walk(g, e))) w.doors.forEach((k, i) => { if (!opens.has(k)) opens.set(k, i < w.rooms.length ? centre(w.rooms[i]) : outside(k)); });
    for (const e of g.edges.values()) {
      const [a, b] = e.ends.map(pos), t = e.outside ? thick * 1.35 : thick;
      const wall = A.wall(svg, a, b, t);
      if (e.door) doors.set(e.key, {outside: e.outside, wall, open: A.doorway(svg, a, b, opens.get(e.key) || centre(e.faces[0]), {thick: t, gap: Math.min(42, side * .42)})});
    }
    // An inside door looks like plain wall until the walker has entered a room beside it.
    const reveal = (found) => doors.forEach((d, k) => {
      const seen = d.outside || found.includes(k);
      d.open.style.display = seen ? "" : "none"; d.wall.style.display = seen ? "none" : "";
      d.open.setAttribute("class", seen ? "cc-found" : "cc-hidden");
    });
    const signs = el("g", {}, svg);
    g.vertices.forEach((v) => mark(svg, at(v.w), v, "plan", Math.min(17, side * .19)));
    const walker = el("g", {}, svg);
    // Somebody seen from above, facing along +x: arms, jumper, head, hair.
    el("path", {d: "M2 -11 L11 -9 M2 11 L11 9", stroke: "#c98f68", "stroke-width": 5, "stroke-linecap": "round"}, walker);
    el("rect", {x: -7, y: -14, width: 13, height: 28, rx: 6.5, fill: "#0b64a0", stroke: "#06385a", "stroke-width": 1}, walker);
    el("circle", {cx: 1, r: 7.5, fill: "#dba57c", stroke: "#4a2c18", "stroke-width": 1}, walker);
    el("path", {d: "M3.5 -7 A7.5 7.5 0 1 0 3.5 7 Q-1 0 3.5 -7Z", fill: "#4a2c18"}, walker);
    // Every point the walker passes: outside, door, room, door, room, ...
    const route = (w) => {
      const pts = [outside(w.doors[0])];
      w.rooms.forEach((r, k) => pts.push(middle(w.doors[k]), centre(r)));
      if (w.end === "outside") { const k = w.doors[w.doors.length - 1]; pts.push(middle(k), outside(k)); }
      return pts;
    };
    function show(w, step, part = 1) {
      const all = route(w), pts = all.slice(0, 2 * step + 1), last = w.rooms.length;
      if (part < 1 && step > 0) { // Partway through a door.
        const t = part * 2; pts.length -= t < 1 ? 2 : 1;
        pts.push(A.mix(all[2 * step - (t < 1 ? 2 : 1)], all[2 * step - (t < 1 ? 1 : 0)], t < 1 ? t : t - 1));
      }
      // Step n brings us into room n, which shows us door n (counting from 0 at the way in).
      reveal(w.doors.slice(0, part === 1 ? step + 1 : step));
      trail.setAttribute("d", pts.length > 1 ? "M" + pts.map(A.P).join("L") : "");
      const p = pts[pts.length - 1], q = pts[pts.length - 2] || [p[0], p[1] + 1];
      walker.setAttribute("transform", `translate(${p[0]} ${p[1]}) rotate(${Math.atan2(p[1] - q[1], p[0] - q[0]) * 180 / Math.PI})`);
      const here = part === 1 && step >= 1 && step <= last ? w.rooms[step - 1] : null;
      floors.forEach((f, k) => f.setAttribute("fill", k === here ? (g.faces[k].full ? "#f5c84a" : "#fdeeb8") : w.rooms.slice(0, part === 1 ? step : step - 1).includes(k) ? "#e3edf4" : "#f8f3e6"));
      signs.replaceChildren();
      if (here !== null) for (const [k, colour, filled] of [[2 * step - 1, "#0b64a0", true], [2 * step + 1, "#b3470b", false]]) {
        if (!all[k]) continue;
        const a = all[k - 1], b = all[k], c = all[k + 1], t = Math.atan2(c[1] - a[1], c[0] - a[0]) * 180 / Math.PI;
        el("path", {d: "M9 0 L-6 -8 L-6 8Z", fill: filled ? colour : "#fff", stroke: colour, "stroke-width": 2.5, "stroke-linejoin": "round", transform: `translate(${b[0]} ${b[1]}) rotate(${t})`}, signs);
      }
    }
    g.entrances.forEach((e, k) => {
      const m = middle(e.key), r = el("rect", {x: m[0] - side * .3, y: m[1] - 14, width: side * .6, height: 62, fill: "transparent", class: "cc-door"}, svg);
      label(svg, m[0] + 28, m[1] + 40, g.entrances.length > 1 ? `Door ${k + 1}` : "Way in", {"font-size": 17, "text-anchor": "start"});
      hits.set(k, r);
    });
    return {svg, show, route, hits, middle, centre};
  }
  function walkFigure(host, g, name) {
    const plan = floorPlan(g, name), walks = g.entrances.map((e) => C.walk(g, e)), state = {door: 0, step: 0}, say = live(), log = h("ul", {class: "cc-log"}), done = new Map();
    let run = null;
    const steps = (w) => w.rooms.length + (w.end === "outside" ? 1 : 0);
    const roomLabels = (f) => list([...g.faces[f].labels].sort());
    function tell() {
      const w = walks[state.door], s = state.step, n = w.rooms.length;
      back.disabled = again.disabled = s === 0; on.disabled = s === steps(w);
      if (s === 0) say.textContent = `You’re outside${walks.length > 1 ? `, at door ${state.door + 1}` : ""}. The doorway ahead has 1 on one side and 2 on the other.`;
      else if (s > n) {
        const other = g.entrances.findIndex((e) => e.key === w.doors[w.doors.length - 1]);
        say.innerHTML = `<b>Outside again.</b> You came out through door ${other + 1}. These two doors are a pair: starting from either one brings you out at the other.`;
        done.set(state.door, `Door ${state.door + 1} leads back outside through door ${other + 1}.`); done.set(other, `Door ${other + 1} leads back outside through door ${state.door + 1}.`);
      } else if (s === n && w.end === "room") {
        say.innerHTML = `<b>Room ${s}: 1, 2 and 3!</b> Its corners have all three numbers, and there is no other door. You’ve arrived.`;
        done.set(state.door, `Door ${state.door + 1} leads to a room with 1, 2 and 3.`);
      } else say.textContent = `Room ${s}: the corners say ${roomLabels(w.rooms[s - 1])}. You came in at the solid arrow. There’s exactly one other door, at the hollow arrow.`;
      if (walks.length > 1) log.replaceChildren(...[...done].sort((a, b) => a[0] - b[0]).map(([, t]) => h("li", {}, t)));
    }
    function to(step, animate) {
      if (run) run.stop();
      state.step = step;
      const w = walks[state.door];
      if (!animate) { plan.show(w, step); tell(); return; }
      say.textContent = "";
      run = tween(650, (t) => plan.show(w, step, t), tell);
    }
    const on = button("Step forward", () => { if (state.step < steps(walks[state.door])) to(state.step + 1, true); }, {class: "cc-btn cc-main"});
    const back = button("Step back", () => { if (state.step) to(state.step - 1); }), again = button("Restart", () => to(0));
    const start = (k) => { state.door = k; pick && pick.set(k); to(0); };
    const pick = walks.length > 1 ? choice("Start at", walks.map((_, k) => [k, `Door ${k + 1}`]), start) : null;
    plan.hits.forEach((r, k) => { r.style.cursor = "pointer"; r.addEventListener("click", () => { if (k === state.door && state.step === 0) to(1, true); else start(k); }); });
    if (pick) pick.set(0);
    host.append(h("div", {class: "cc-solo"}, ...frame(plan.svg)), ...(pick ? [pick.node] : []), h("div", {class: "cc-row"}, on, back, again), say, log);
    to(0);
    return {state, walks, grid: g, plan};
  }
  const SECOND = [[1, 2, 1, 2], [1, 1, 2], [3, 3], [3]];
  FIG.walk = (host) => walkFigure(host, C.cakeGrid(2), "Floor plan of the 2 cm grid. Every wall between a 1 and a 2 has a door.");
  FIG.pairs = (host) => walkFigure(host, C.gridFromRows(SECOND), "A separate, smaller floor plan with three outside doors.");

  // ==== 9. Finer grids ====
  function magnified(g, f) {
    const side = 118, svg = A.svgRoot(400, 330, "Close-up of the triangle we found, with owners and answers"), mid = g.faces[f].v.map((k) => g.byKey.get(k));
    const b0 = mid.reduce((s, v) => s + v.b, 0) / 3, c0 = mid.reduce((s, v) => s + v.c, 0) / 3;
    const at = (v) => [200 + ((v.b - b0) + (v.c - c0) / 2) * side, 165 - (v.c - c0) * side * Math.sqrt(3) / 2];
    const clip = el("clipPath", {id: svg.uid + "clip"}, svg); el("rect", {width: 400, height: 330, rx: 8}, clip);
    el("rect", {width: 400, height: 330, rx: 8, fill: "#fdf8ec", stroke: INK, "stroke-width": 1.5}, svg);
    const view = el("g", {"clip-path": `url(#${svg.uid}clip)`}, svg), near = (v) => { const [x, y] = at(v); return x > -130 && x < 530 && y > -130 && y < 460; };
    el("polygon", {points: mid.map((v) => at(v).join(",")).join(" "), fill: "#f2b632", "fill-opacity": .6}, view);
    for (const e of g.edges.values()) { const [a, b] = e.ends.map((k) => g.byKey.get(k)); if (near(a) && near(b)) { const p = at(a), q = at(b); el("line", {x1: p[0], y1: p[1], x2: q[0], y2: q[1], stroke: "#7d7467", "stroke-width": e.outside ? 4 : 1.5}, view); } }
    g.vertices.filter(near).forEach((v) => mark(view, at(v), v, "both", 17));
    return svg;
  }
  function fineTriangle(step) {
    const g = C.cakeGrid(step), w = C.walk(g, g.entrances[0]), f = w.rooms[w.rooms.length - 1], tri = triangle(`All the answers on a ${step} cm grid`);
    gridLines(tri.under, g, tri.at, [1.2, .9, .5, .25][[2, 1, .5, .25].indexOf(step)]);
    const marks = el("g", {}, tri.over), r = {2: 13, 1: 9.5, .5: 4.6, .25: 2.5}[step];
    g.vertices.forEach((v) => mark(marks, tri.at(v.w), v, "answers", r));
    if (step < 1) for (const [k, w3] of [[1, [7, 2.5, 2.5]], [2, [1.6, 7.6, 2.8]], [3, [1.4, 3, 7.6]]]) {
      const p = tri.at(w3); el("circle", {cx: p[0], cy: p[1], r: 17, fill: "#fff", stroke: PIECE[k], "stroke-width": 3}, tri.over); label(tri.over, p[0], p[1] + .5, String(k), {"font-size": 21, "font-weight": 700, fill: PIECE[k]});
    }
    el("polygon", {points: outline(g, f, tri.at), fill: "#f2b632", stroke: "#111", "stroke-width": step < 1 ? 2 : 3.5, "stroke-linejoin": "round", "fill-opacity": step < 1 ? 1 : .25}, tri.over);
    if (step < 1) { const c = g.faces[f].v.map((k) => tri.at(g.byKey.get(k).w)); el("circle", {cx: (c[0][0] + c[1][0] + c[2][0]) / 3, cy: (c[0][1] + c[1][1] + c[2][1]) / 3, r: 17, fill: "none", stroke: "#111", "stroke-width": 3}, tri.over); }
    return {g, f, tri};
  }
  FIG.resolution = (host) => {
    const state = {step: 2, v: null}, box = h("div", {class: "cc-pair cc-even"}), info = h("div"), cakes = h("div", {class: "cc-solo"}), say = live(), picked = live();
    let cur = null;
    function draw() {
      state.v = null; picked.textContent = "";
      cur = fineTriangle(state.step);
      const {g, f, tri} = cur, vs = g.faces[f].v.map((k) => g.byKey.get(k)), kn = vs.map((v) => C.knives(v.w));
      const halo = el("circle", {r: 15, fill: "none", stroke: "#111", "stroke-width": 2.5, "stroke-dasharray": "5 3", opacity: 0, class: "cc-selected"}, tri.over);
      tri.svg.style.cursor = "pointer";
      tri.svg.addEventListener("click", (ev) => {
        const v = state.v = C.nearestVertex(g, C.fromPoint(local(tri.svg, ev), tri.V)), c = tri.at(v.w);
        halo.setAttribute("cx", c[0]); halo.setAttribute("cy", c[1]); halo.setAttribute("opacity", 1);
        picked.textContent = `You picked ${C.PEOPLE[v.owner]}’s sample ${triple(v.w)}. Answer: piece ${v.label}.`;
      });
      box.replaceChildren(...frame(tri.svg, magnified(g, f)));
      cakes.replaceChildren(...frame(A.cakeStack(rowsFor(g, f), "The three cuts at the corners of the triangle we found")));
      const span = (k) => { const x = kn.map((a) => a[k]), lo = Math.min(...x), hi = Math.max(...x); return `<td>${cm(lo)} to ${cm(hi)} cm</td><td>${cm(hi - lo)} cm</td>`; };
      info.innerHTML = `<table class="cc-table"><thead><tr><th scope="col">Across its three corners</th><th scope="col">Range</th><th scope="col">Gap</th></tr></thead><tbody><tr><th scope="row">Knife <i>p</i></th>${span(0)}</tr><tr><th scope="row">Knife <i>q</i></th>${span(1)}</tr></tbody></table>`;
      say.textContent = `With ${cm(state.step)} cm steps there are ${g.vertices.length} samples and ${g.faces.length} little triangles. ${g.full.length === 1 ? "One of them has" : g.full.length + " of them have"} all three answers.`;
    }
    const pick = choice("Grid step", [[2, "2 cm"], [1, "1 cm"], [.5, "0.5 cm"], [.25, "0.25 cm"]], (s) => { state.step = s; draw(); });
    pick.set(2);
    host.append(pick.node, say, box, picked, info, cakes); draw();
    return {state, get current() { return cur; }};
  };

  // ==== 10. Serving the cake ====
  FIG.serve = (host) => {
    const state = {p: 4, q: 8, gets: [1, 2, 3]}, say = live(), body = h("tbody"); let run = null;
    state.touch = () => { if (run) run.stop(); run = null; };
    const move = () => { cake.draw(); nums.draw(); draw(); };
    const cake = cakeWithKnives(state, move, "The cake with two movable knives, ready to serve"), nums = knifeInputs(state, move);
    const selects = C.PEOPLE.map((who, i) => {
      const s = h("select", {"aria-label": `Piece for ${who}`, class: "cc-num"}, ...[1, 2, 3].map((k) => h("option", {value: k}, `Piece ${k}`)));
      s.addEventListener("change", () => { // Swap, so that everybody always has exactly one piece.
        const k = +s.value, j = state.gets.indexOf(k); state.gets[j] = state.gets[i]; state.gets[i] = k; draw();
      });
      return s;
    });
    const cells = C.PEOPLE.map((who, i) => { const a = h("td"), b = h("td"); body.append(h("tr", {}, h("th", {scope: "row"}, who), h("td", {}, selects[i]), a, b)); return [a, b]; });
    function draw() {
      const w = C.widths(state.p, state.q), s = C.scores(w), best = C.favourites(w); let happy = 0;
      state.gets.forEach((k, i) => {
        selects[i].value = k; const ok = best.includes(k); happy += ok;
        cells[i][0].textContent = cm(s[k - 1]); cells[i][1].textContent = ok ? "✓ happy to keep it" : `✗ would rather have ${best.length > 1 ? "pieces" : "piece"} ${list(best)}`;
      });
      const text = happy === 3 ? "Nobody envies anybody. Swap the pieces around: it stays fair, because all three are tied favourites." : `${3 - happy === 1 ? "One person is" : 3 - happy + " people are"} envious.`;
      if (say.textContent !== text) say.textContent = text;
      say.classList.toggle("cc-good", happy === 3);
    }
    const apply = button("Cut at 2.5 cm and 7 cm", () => { state.touch(); const a = state.p, b = state.q; run = tween(900, (t) => { state.p = t === 1 ? 2.5 : a + (2.5 - a) * t; state.q = t === 1 ? 7 : b + (7 - b) * t; move(); }); }, {class: "cc-btn cc-main"});
    host.append(h("div", {class: "cc-solo"}, ...frame(cake.svg)), nums.node, h("div", {class: "cc-row"}, apply),
      h("table", {class: "cc-table"}, h("thead", {html: `<tr><th scope="col">Person</th><th scope="col">Gets</th><th scope="col">Points</th><th scope="col">Verdict</th></tr>`}), body), say);
    move();
    return {state, move};
  };

  root.CakeFigures = {FIG, live: {}, parts: {triangle, freeDot, mark, gridLines, threeTriangle, roomDrawing, floorPlan, fineTriangle, magnified, rowsFor, SECOND}};
  function start() {
    document.querySelectorAll(".cake-figure[data-figure]").forEach((box) => {
      const name = box.dataset.figure, host = h("div", {class: "cc-live"});
      try {
        root.CakeFigures.live[name] = FIG[name](host);
        box.insertBefore(host, box.firstChild); box.classList.add("cc-ready");
      } catch (err) { console.error(`Cake figure "${name}" kept its static picture:`, err); }
    });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start); else start();
})(window);
