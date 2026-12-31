/* The drawings: a layer cake, two knives, and doors in floor plans. All plain SVG.
   Styling lives in attributes, so a drawing can also be saved as a standalone image. */
(function (root) {
  "use strict";
  const C = root.CakeCore, NS = "http://www.w3.org/2000/svg";
  const FONT = "Charter, Georgia, serif";
  const INK = "#2b2622";
  const PIECE = {1: "#0b64a0", 2: "#b3470b", 3: "#0b7056"};
  let uid = 0;

  function el(tag, attrs, parent, text) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) if (attrs[k] !== null && attrs[k] !== undefined) e.setAttribute(k, attrs[k]);
    if (text !== undefined) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }
  const label = (parent, x, y, text, attrs = {}) => el("text", Object.assign(
    {x, y, "font-family": FONT, "font-size": 16, fill: INK, "text-anchor": "middle", "dominant-baseline": "central"}, attrs), parent, text);
  const svgRoot = (w, h, title) => {
    const s = el("svg", {xmlns: NS, viewBox: `0 0 ${w} ${h}`, width: w, height: h, role: "group", "aria-label": title});
    s.uid = "cc" + (++uid);
    return s;
  };
  // Small repeatable irregularities, so the icing looks piped by hand but never changes.
  const wobble = (k) => { const x = Math.sin(k * 127.1 + 11.7) * 43758.5453; return x - Math.floor(x) - .5; };
  const cm = (x) => { const r = Math.round(x * 100) / 100; return String(Object.is(r, -0) ? 0 : r); };

  function gradient(defs, id, stops, attrs) {
    const g = el("linearGradient", Object.assign({id, x1: 0, y1: 0, x2: 0, y2: 1}, attrs), defs);
    stops.forEach(([o, c]) => el("stop", {offset: o, "stop-color": c}, g));
  }
  function definitions(svg) {
    if (svg.hasDefs) return svg.uid;
    svg.hasDefs = true;
    const u = svg.uid, d = el("defs", {}, svg);
    gradient(d, u + "wood", [[0, "#d8ab78"], [.45, "#cd9b66"], [1, "#b98450"]]);
    gradient(d, u + "choc", [[0, "#5d3825"], [.5, "#4a2a1b"], [1, "#3c2014"]]);
    gradient(d, u + "van", [[0, "#fffaf0"], [.6, "#fbf0d8"], [1, "#f3e3bf"]]);
    gradient(d, u + "sponge", [[0, "#edc887"], [1, "#d9a75f"]]);
    gradient(d, u + "steel", [[0, "#fbfdfe"], [.16, "#d5dbdf"], [.42, "#f3f6f8"], [.62, "#aeb7bd"], [.85, "#dfe4e7"], [1, "#8d979e"]], {x2: 1, y2: 0});
    gradient(d, u + "handle", [[0, "#5b4334"], [.35, "#3a2a21"], [1, "#1e1612"]], {x2: 1, y2: 0});
    for (const [id, a, b, c] of [["shellV", "#ffffff", "#fbeed2", "#dcc597"], ["shellC", "#8a5a40", "#52301f", "#301a10"]]) {
      const g = el("radialGradient", {id: u + id, cx: .38, cy: .3, r: .8}, d);
      [[0, a], [.5, b], [1, c]].forEach(([o, s]) => el("stop", {offset: o, "stop-color": s}, g));
    }
    const blur = el("filter", {id: u + "soft", x: "-20%", y: "-30%", width: "140%", height: "170%"}, d);
    el("feGaussianBlur", {stdDeviation: 5}, blur);
    const kn = el("filter", {id: u + "kn", x: "-120%", y: "-10%", width: "360%", height: "125%"}, d);
    el("feDropShadow", {dx: 2.5, dy: 3, stdDeviation: 2.2, "flood-color": "#1c120a", "flood-opacity": .42}, kn);
    return u;
  }

  function board(svg, x, y, w, h) {
    const u = definitions(svg), g = el("g", {}, svg);
    el("rect", {x: x + 2, y: y + 7, width: w, height: h, rx: 20, fill: "#3b2410", opacity: .22, filter: `url(#${u}soft)`}, g);
    el("rect", {x, y, width: w, height: h, rx: 18, fill: `url(#${u}wood)`, stroke: "#9b6b3c", "stroke-width": 1.2}, g);
    for (let k = 1; k < h / 13; k++) {
      const yy = y + k * 13 + wobble(k) * 7, a = wobble(k + 40) * 9;
      el("path", {d: `M${x + 7} ${yy} C${x + w * .3} ${yy + a} ${x + w * .6} ${yy - a} ${x + w - 7} ${yy + a / 2}`,
        fill: "none", stroke: "#8c5a2c", "stroke-width": .7 + Math.abs(wobble(k + 9)), opacity: .2}, g);
    }
    return g;
  }

  // One row of piped shells. Shells never straddle the 3 cm line: each belongs to one icing.
  function piping(g, u, x0, s, y, size, seed) {
    for (const [from, to, fill, line] of [[0, C.CHOCOLATE, "shellC", "#b98163"], [C.CHOCOLATE, C.LENGTH, "shellV", "#ffffff"]]) {
      const n = Math.round((to - from) * s / (size * 1.55)), w = (to - from) * s / n;
      for (let k = 0; k < n; k++) {
        const cx = x0 + from * s + (k + .5) * w, j = wobble(seed + k + from * 31);
        const rx = w * .56, ry = size * (.78 + j * .18), cy = y + j * 1.8;
        // Keep each shell's ink on its own side of the icing boundary and the cake's ends.
        el("ellipse", {cx, cy, rx: k === 0 || k === n - 1 ? w * .5 : rx, ry, fill: `url(#${u}${fill})`, stroke: from ? "#cdb586" : "#2a160d", "stroke-width": .5}, g);
        el("path", {d: `M${cx - rx * .55} ${cy + ry * .1} Q${cx - rx * .3} ${cy - ry * .75} ${cx + rx * .4} ${cy - ry * .45}`,
          fill: "none", stroke: line, "stroke-width": 1.1, opacity: .65, "stroke-linecap": "round"}, g);
      }
    }
  }

  /* A cake from x0, s px per cm. `top` is the visible depth of the icing, `front` the shallow front face. */
  function cake(svg, {x0, y, s, top, front}) {
    const u = definitions(svg), g = el("g", {}, svg), W = C.LENGTH * s, x3 = x0 + C.CHOCOLATE * s, f = y + top;
    el("rect", {x: x0 - 3, y: y + 8, width: W + 12, height: top + front + 3, rx: 8, fill: "#2d1a0c", opacity: .38, filter: `url(#${u}soft)`}, g);
    // Front face: sponge, cream, sponge, cream, sponge.
    el("rect", {x: x0, y: f, width: W, height: front, fill: `url(#${u}sponge)`}, g);
    for (const at of [.4, .72]) {
      let d = `M${x0} ${f + front * at}`;
      for (let k = 1; k <= 48; k++) d += ` L${x0 + W * k / 48} ${f + front * at + wobble(k + at * 90) * front * .05}`;
      el("path", {d, fill: "none", stroke: "#fff6e2", "stroke-width": front * .11}, g);
      el("path", {d, fill: "none", stroke: "#b07a38", "stroke-width": .7, opacity: .4, transform: `translate(0 ${front * .065})`}, g);
    }
    const crumbs = el("g", {fill: "#a8712f", opacity: .5}, g);
    for (let k = 0; k < 110; k++) el("circle", {cx: x0 + W * (wobble(k + 200) + .5), cy: f + front * (.32 + .64 * (wobble(k + 400) + .5)), r: .5 + Math.abs(wobble(k)) * .9}, crumbs);
    el("rect", {x: x0, y: f + front - 3, width: W, height: 3, fill: "#6b421a", opacity: .25}, g);
    // Icing: two toppings that meet in a straight line at exactly 3 cm.
    el("rect", {x: x0, y, width: x3 - x0, height: top, fill: `url(#${u}choc)`}, g);
    el("rect", {x: x3, y, width: x0 + W - x3, height: top, fill: `url(#${u}van)`}, g);
    // It drips a little way down the front.
    const drip = (a, b, fill, seed) => {
      const n = Math.round((b - a) / 19), w = (b - a) / n;
      let d = `M${a} ${f - 2} L${b} ${f - 2} L${b} ${f + front * .16}`;
      for (let k = n - 1; k >= 0; k--) { const l = f + front * (.3 + (wobble(seed + k) + .5) * .3); d += ` C${a + (k + .82) * w} ${l} ${a + (k + .18) * w} ${l} ${a + k * w} ${f + front * .16}`; }
      el("path", {d: d + "Z", fill}, g);
    };
    drip(x0, x3, "#3f2316", 5); drip(x3, x0 + W, "#f7e9c9", 60);
    // Palette-knife strokes.
    const strokes = el("g", {fill: "none", "stroke-linecap": "round"}, g);
    for (let k = 0; k < 34; k++) {
      const choc = k < 9, a = choc ? x0 + 6 : x3 + 6, b = choc ? x3 - 6 : x0 + W - 6;
      const len = 16 + 26 * (wobble(k + 3) + .5), px = a + (b - a - len) * (wobble(k + 70) + .5), py = y + top * (.24 + .54 * (wobble(k + 130) + .5));
      el("path", {d: `M${px} ${py} q${len / 2} ${4 + wobble(k) * 9} ${len} 0`, stroke: choc ? (k % 2 ? "#7b4e37" : "#2c160d") : (k % 2 ? "#ffffff" : "#e2cda0"),
        "stroke-width": choc ? 1.6 : 1.8, opacity: choc ? .55 : .75}, strokes);
    }
    // Chocolate curls on one side, a scatter of vanilla flecks on the other.
    for (let k = 0; k < 11; k++) {
      const px = x0 + 12 + (x3 - x0 - 24) * (wobble(k + 500) + .5), py = y + top * (.28 + .46 * (wobble(k + 530) + .5));
      el("path", {d: `M${px - 4} ${py} q3 -5 8 -1`, fill: "none", stroke: "#9c6a4d", "stroke-width": 2.2, "stroke-linecap": "round", transform: `rotate(${wobble(k + 560) * 170} ${px} ${py})`}, g);
    }
    for (let k = 0; k < 46; k++) el("circle", {cx: x3 + 8 + (x0 + W - x3 - 16) * (wobble(k + 600) + .5), cy: y + top * (.22 + .6 * (wobble(k + 640) + .5)), r: .8, fill: "#6d5633", opacity: .55}, g);
    const size = Math.min(9, top * .12);
    piping(g, u, x0, s, y + size * .75, size, 7);
    piping(g, u, x0, s, f - size * .55, size, 90);
    return {x: (t) => x0 + t * s, top: y, front: f, bottom: f + front, right: x0 + W};
  }

  // Local frame: the cutting edge is the straight line x = 0 from the tip (0, 0) to the heel (0, len).
  function knife(svg, len, handle = 58) {
    const u = definitions(svg), g = el("g", {filter: `url(#${u}kn)`}), w = 17;
    el("path", {d: `M0 0 L0 ${len} L${w} ${len} L${w} 30 Q${w - 1} 9 0 0Z`, fill: `url(#${u}steel)`, stroke: "#6b757c", "stroke-width": .7}, g);
    el("path", {d: `M0 0 L0 ${len} L4 ${len} L4 13 Q3 5 0 0Z`, fill: "#ffffff", opacity: .8}, g);
    el("path", {d: `M4 14 L4 ${len}`, stroke: "#98a3aa", "stroke-width": .6}, g);
    el("path", {d: `M8 ${len * .3} L14 ${len * .22} L14 ${len * .5} L8 ${len * .62}Z`, fill: "#ffffff", opacity: .5}, g);
    el("path", {d: `M0 0 L0 ${len}`, stroke: "#39434a", "stroke-width": 1}, g);
    el("rect", {x: 1, y: len, width: w, height: 7, rx: 1.5, fill: "#7d878d", stroke: "#545d63", "stroke-width": .6}, g);
    const h = len + 7;
    el("path", {d: `M1.5 ${h} L${w + .5} ${h} Q${w - 1} ${h + handle * .5} ${w + 2} ${h + handle - 6} Q${w + 1} ${h + handle} ${w / 2 + 1} ${h + handle} Q1 ${h + handle} 1 ${h + handle - 8} Q3.5 ${h + handle * .5} 1.5 ${h}Z`,
      fill: `url(#${u}handle)`, stroke: "#17100c", "stroke-width": .7}, g);
    for (const t of [.18, .48, .78]) {
      el("circle", {cx: w / 2 + 1, cy: h + handle * t, r: 2.5, fill: "#c9b27a", stroke: "#6e5b2d", "stroke-width": .6}, g);
      el("circle", {cx: w / 2 + .3, cy: h + handle * t - .7, r: .8, fill: "#fff6d8"}, g);
    }
    return g;
  }

  function ruler(svg, x0, s, y, h = 25) {
    const g = el("g", {}, svg);
    el("rect", {x: x0 - 12, y, width: C.LENGTH * s + 24, height: h, rx: 3, fill: "#fbf6e6", stroke: "#8f7a4e", "stroke-width": .8}, g);
    for (let t = 0; t <= 24; t++) {
      const x = x0 + t * s / 2, long = t % 2 === 0;
      el("line", {x1: x, x2: x, y1: y, y2: y + (long ? 8 : 4.5), stroke: INK, "stroke-width": long ? 1.1 : .7}, g);
      if (t % 4 === 0) label(g, x, y + h - 8, String(t / 2), {"font-size": 15, class: "cc-tick"});
    }
    return g;
  }

  // Keep the three number badges apart, however thin the pieces get.
  function spread(xs, gap, lo, hi) {
    const o = xs.slice();
    for (let k = 1; k < o.length; k++) o[k] = Math.max(o[k], o[k - 1] + gap);
    o[o.length - 1] = Math.min(o[o.length - 1], hi);
    for (let k = o.length - 2; k >= 0; k--) o[k] = Math.min(o[k], o[k + 1] - gap);
    o[0] = Math.max(o[0], lo);
    for (let k = 1; k < o.length; k++) o[k] = Math.max(o[k], o[k - 1] + gap);
    return o;
  }

  /* The full cake scene: board, cake, ruler, two knives. Call update(p, q) to move the cuts. */
  const SCENE = {W: 640, H: 384, x0: 56, s: 44, y: 98, top: 92, front: 36};
  function cakeScene(title) {
    const {W, H, x0, s, y, top, front} = SCENE, svg = svgRoot(W, H, title);
    board(svg, 12, 34, W - 24, 316);
    const c = cake(svg, {x0, y, s, top, front});
    const seams = [0, 1].map(() => {
      const g = el("g", {}, svg);
      el("line", {x1: 0, x2: 0, y1: y - 1, y2: c.bottom, stroke: "#1f120a", "stroke-width": 2.2, opacity: .8}, g);
      el("line", {x1: 1.7, x2: 1.7, y1: y, y2: c.bottom, stroke: "#fff", "stroke-width": .8, opacity: .55}, g);
      return g;
    });
    ruler(svg, x0, s, 278);
    const guides = [0, 1].map(() => el("line", {x1: 0, x2: 0, y1: c.bottom, y2: 288, stroke: INK, "stroke-width": 1.3, "stroke-dasharray": "3 2.5"}, svg));
    const brackets = [1, 2, 3].map((k) => el("path", {fill: "none", stroke: PIECE[k], "stroke-width": 2.4, "stroke-linejoin": "round"}, svg));
    // Knife 1 has its handle towards us and its blade lying left of the cut; knife 2 is the reverse.
    const blades = [y - 7, c.bottom + 4].map((tip, k) => {
      const outer = el("g", {}, svg), flip = el("g", {transform: `translate(0 ${tip}) scale(${k ? "1 -1" : "-1 1"})`}, outer);
      const len = k ? c.bottom + 4 - 79 : 309 - (y - 7);
      flip.appendChild(knife(svg, len));
      outer.hit = el("rect", {x: -8, y: 0, width: 44, height: len + 74, fill: "transparent"}, flip);
      const by = k ? 26 : 362;
      el("circle", {cx: k ? 34 : -34, cy: by, r: 12, fill: "#fff", stroke: INK, "stroke-width": 1.3}, outer);
      label(outer, k ? 34 : -34, by + .5, String.fromCharCode(112 + k), {"font-size": 17, "font-style": "italic", class: "cc-tick"});
      return outer;
    });
    const badges = [1, 2, 3].map((k) => {
      const g = el("g", {}, svg);
      el("rect", {x: -39, y: -11, width: 78, height: 22, rx: 11, fill: "#fff", stroke: PIECE[k], "stroke-width": 1.4}, g);
      el("circle", {cx: -28, cy: 0, r: 11, fill: PIECE[k]}, g);
      label(g, -28, .5, String(k), {fill: "#fff", "font-size": 15, "font-weight": 700});
      g.txt = label(g, 11, .5, "", {"font-size": 14});
      return g;
    });
    let last = [4, 8];
    function update(p, q) {
      last = [p, q];
      const big = svg.clientWidth > 0 && svg.clientWidth < 450 ? 1.5 : 1; // larger badges on phones
      const X = [0, p, q, C.LENGTH].map(c.x), w = C.widths(p, q);
      [seams, guides, blades].forEach((set) => set.forEach((g, k) => g.setAttribute("transform", `translate(${X[k + 1]} 0)`)));
      const mid = spread([0, 1, 2].map((k) => (X[k] + X[k + 1]) / 2), 84 * big, x0 - 14 + 44 * big, c.right + 14 - 44 * big);
      brackets.forEach((b, k) => {
        const a = X[k], z = X[k + 1], m = (a + z) / 2, i = Math.min(2, (z - a) / 2);
        b.setAttribute("d", `M${a + i} 238 V244 H${z - i} V238 M${m} 244 L${mid[k]} 250`);
        badges[k].setAttribute("transform", `translate(${mid[k]} ${big > 1 ? 262 : 259}) scale(${big})`);
        badges[k].txt.textContent = cm(w[k]) + " cm";
      });
    }
    update(4, 8);
    if (window.ResizeObserver) new ResizeObserver(() => update(...last)).observe(svg);
    return {svg, update, blades, x: c.x, s, x0};
  }

  /* Several thin cakes stacked above a single ruler. rows: [{who, w, answer}] */
  function cakeStack(rows, title) {
    const x0 = 56, s = 44, rowH = 104, svg = svgRoot(640, rows.length * rowH + 54, title);
    board(svg, 12, 6, 616, rows.length * rowH + 40);
    const cuts = [];
    rows.forEach((r, i) => {
      const y = 36 + i * rowH, c = cake(svg, {x0, y, s, top: 46, front: 19}), [p, q] = C.knives(r.w), X = [0, p, q, 12].map(c.x);
      const head = label(svg, x0, y - 13, "", {"text-anchor": "start", "font-size": 17, class: "cc-head"});
      el("tspan", {"font-weight": 700}, head, r.who);
      el("tspan", {}, head, r.answer ? `, asked about (${r.w.map(cm).join(", ")}), picks piece ${r.answer}` : `: (${r.w.map(cm).join(", ")})`);
      cuts.push(X[1], X[2]);
      for (const x of [X[1], X[2]]) {
        el("line", {x1: x, x2: x, y1: y - 1, y2: c.bottom + 5, stroke: "#fff", "stroke-width": 4.4}, svg);
        el("line", {x1: x, x2: x, y1: y - 1, y2: c.bottom + 5, stroke: "#1f120a", "stroke-width": 1.8}, svg);
      }
      const mid = spread([0, 1, 2].map((k) => (X[k] + X[k + 1]) / 2), 28, x0 + 12, c.right - 12);
      [1, 2, 3].forEach((k) => {
        const on = r.answer === k;
        if (on) el("rect", {x: X[k - 1] + 1.5, y: y + 1.5, width: Math.max(0, X[k] - X[k - 1] - 3), height: 62, fill: "none", stroke: PIECE[k], "stroke-width": 3.4, rx: 2}, svg);
        el("circle", {cx: mid[k - 1], cy: y + 24, r: on ? 14 : 11.5, fill: on ? PIECE[k] : "#fff", stroke: on ? "#fff" : PIECE[k], "stroke-width": 1.8}, svg);
        label(svg, mid[k - 1], y + 24.5, String(k), {fill: on ? "#fff" : PIECE[k], "font-weight": 700, "font-size": on ? 18 : 15});
      });
    });
    const ry = rows.length * rowH + 14;
    ruler(svg, x0, s, ry);
    cuts.forEach((x) => el("path", {d: `M${x} ${ry - 1} l-4.5 -7 h9z`, fill: INK}, svg));
    return svg;
  }

  // ---- Floor plans ----
  const mix = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
  const P = (p) => `${p[0].toFixed(2)} ${p[1].toFixed(2)}`;

  function wall(g, a, b, thick) {
    return el("line", {x1: a[0], y1: a[1], x2: b[0], y2: b[1], stroke: "#3a3733", "stroke-width": thick, "stroke-linecap": "butt"}, g);
  }
  /* A wall from a to b with a doorway in the middle: a gap, two jambs, a hinged leaf and
     the quarter circle it sweeps. The door opens towards the point `into`. */
  function doorway(g, a, b, into, {thick, gap, colour = "#8a4b14"}) {
    const len = Math.hypot(b[0] - a[0], b[1] - a[1]), d = [(b[0] - a[0]) / len, (b[1] - a[1]) / len];
    let n = [-d[1], d[0]];
    if ((into[0] - a[0]) * n[0] + (into[1] - a[1]) * n[1] < 0) n = [-n[0], -n[1]];
    const h = mix(a, b, .5 - gap / len / 2), j = mix(a, b, .5 + gap / len / 2), tip = [h[0] + n[0] * gap, h[1] + n[1] * gap];
    const door = el("g", {}, g);
    wall(door, a, h, thick); wall(door, j, b, thick);
    const sweep = d[0] * n[1] - d[1] * n[0] > 0 ? 0 : 1;
    const arc = `${P(tip)} A${gap} ${gap} 0 0 ${sweep} ${P(j)}`;
    el("path", {d: `M${P(h)} L${arc}Z`, fill: colour, opacity: .09}, door);
    el("path", {d: `M${arc}`, fill: "none", stroke: colour, "stroke-width": Math.max(1, thick * .22), "stroke-dasharray": `${gap * .1} ${gap * .07}`}, door);
    const J = thick * .95;
    for (const e of [h, j]) el("line", {x1: e[0] - n[0] * J, y1: e[1] - n[1] * J, x2: e[0] + n[0] * J, y2: e[1] + n[1] * J, stroke: "#3a3733", "stroke-width": thick * .55}, door);
    el("line", {x1: h[0], y1: h[1], x2: tip[0], y2: tip[1], stroke: colour, "stroke-width": thick * .75, "stroke-linecap": "round"}, door);
    el("circle", {cx: h[0], cy: h[1], r: thick * .5, fill: "#f3d9a4", stroke: "#3a3733", "stroke-width": thick * .14}, door);
    return door;
  }

  root.CakeArt = {el, label, svgRoot, cm, FONT, INK, PIECE, SCENE, cakeScene, cakeStack, wall, doorway, mix, P};
})(window);
