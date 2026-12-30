// The two RoPE diagrams, drawn in the Excalidraw style with real equations as labels.
document.addEventListener("DOMContentLoaded", () => {
  const NS = "http://www.w3.org/2000/svg";
  const make = (tag, parent, attrs = {}, text) => {
    const el = tag === "svg" ? document.createElementNS(NS, tag) : document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
    if (text) el.textContent = text;
    parent.append(el);
    return el;
  };
  // A square drawing area, centred on (0, 0). Labels sit on top of it as HTML.
  const plane = (parent, half) => {
    const box = make("div", parent, { class: "plane" });
    const svg = make("svg", box, { viewBox: `${-half} ${-half} ${2 * half} ${2 * half}`, "aria-hidden": "true" });
    const pen = rough.svg(svg);
    let seed = 1;
    const opts = (o) => ({ stroke: "currentColor", strokeWidth: 1.4, roughness: 0.7, seed: seed++, ...o });
    const line = (x1, y1, x2, y2, o) => svg.append(pen.line(x1, -y1, x2, -y2, opts(o)));
    return {
      circle: (r, o) => svg.append(pen.circle(0, 0, 2 * r, opts(o))),
      dot: (x, y, o) => svg.append(pen.circle(x, -y, 7, opts({ fillStyle: "solid", roughness: 0.3, ...o }))),
      curve: (pts, o) => svg.append(pen.curve(pts.map(([x, y]) => [x, -y]), opts(o))),
      line,
      arrow: (x1, y1, x2, y2, o, back = Math.atan2(y1 - y2, x1 - x2)) => {
        if (x1 !== x2 || y1 !== y2) line(x1, y1, x2, y2, o);
        for (const t of [-0.45, 0.45]) line(x2, y2, x2 + 11 * Math.cos(back + t), y2 + 11 * Math.sin(back + t), o);
      },
      label: (x, y, tex, color) => {
        const el = make("span", box, { class: "tag" });
        el.style.left = `${50 + (50 * x) / half}%`;
        el.style.top = `${50 - (50 * y) / half}%`;
        if (color) el.style.color = color;
        katex.render(tex, el, { throwOnError: false, output: "html" });
      },
    };
  };
  const polar = (r, a) => [r * Math.cos(a), r * Math.sin(a)];

  // Diagram 1: one feature pair rotates by p * theta_j and keeps its length
  document.querySelectorAll(".rope-azimuth").forEach((fig) => {
    fig.replaceChildren(); // the text inside is only for readers without scripts
    fig.setAttribute("role", "img");
    fig.setAttribute("aria-label", "A vector in one feature-pair plane rotates from angle alpha to alpha plus p theta j. Its radius stays the same.");
    const before = "var(--rope-1)", after = "var(--rope-2)";
    const p = plane(fig, 150), R = 105, a0 = Math.PI / 6, a1 = (105 * Math.PI) / 180;
    p.circle(R, { strokeLineDash: [6, 6], roughness: 0.4, stroke: "var(--pst-color-text-muted)" });
    p.arrow(-130, 0, 130, 0);
    p.arrow(0, -130, 0, 130);
    p.arrow(0, 0, ...polar(R, a0), { stroke: before, strokeWidth: 2.4 });
    p.arrow(0, 0, ...polar(R, a1), { stroke: after, strokeWidth: 2.4 });
    const arc = Array.from({ length: 13 }, (_, i) => polar(56, a0 + ((a1 - a0) * i) / 12));
    p.curve(arc, { stroke: after, roughness: 0.3, strokeWidth: 1.8 });
    const tip = arc[12];
    p.arrow(...tip, ...tip, { stroke: after, strokeWidth: 1.8 }, a1 - Math.PI / 2 + 0.2);
    p.curve(Array.from({ length: 7 }, (_, i) => polar(34, (a0 * i) / 6)), { stroke: before, roughness: 0.3 });
    p.label(46, 11, "\\alpha", before);
    p.label(40, 62, "p\\theta_j", after);
    p.label(...polar(R + 17, a0), "x", before);
    p.label(...polar(R + 17, a1), "y", after);
    p.label(66, 25, "r");
    p.label(132, -16, "x_j");
    p.label(26, 130, "x_{j+64}");
    const facts = make("div", fig, { class: "facts" });
    make("strong", facts, {}, "One of 64 planes");
    for (const [name, tex, color] of [
      ["Original angle", "\\alpha", before],
      ["Rotated angle", "\\alpha+p\\theta_j", after],
      ["Frequency", "\\theta_j=\\mathrm{base}^{-2j/d}"],
      ["Radius", "r\\ \\text{(unchanged)}"],
      ["In this model", "d=128,\\ \\mathrm{base}=10^6"],
    ]) {
      const row = make("p", facts, {}, name + ": ");
      const eq = make("span", row);
      if (color) eq.style.color = color;
      katex.render(tex, eq, { throwOnError: false, output: "html" });
    }
  });

  // Diagram 2: the same start vector at positions 0 to 4, in three planes
  document.querySelectorAll(".rope-planes").forEach((fig) => {
    fig.replaceChildren(); // the text inside is only for readers without scripts
    fig.setAttribute("role", "img");
    fig.setAttribute("aria-label", "Rotation at positions 0 to 4 for pairs 0, 16 and 32. Total sweeps are 229.18, 7.25 and 0.23 degrees.");
    const start = 0.6;
    for (const [pair, note] of [[0, "Reference frequency"], [16, "31.6× slower"], [32, "1000× slower"]]) {
      const freq = Math.pow(1e6, (-2 * pair) / 128);
      const cell = make("div", fig, { class: "cell" });
      make("strong", cell, {}, `Pair ${pair}: (${pair}, ${pair + 64})`);
      const p = plane(cell, 125), R = 100;
      p.circle(R, { stroke: "var(--pst-color-text-muted)", roughness: 0.5 });
      p.line(-115, 0, 115, 0, { stroke: "var(--pst-color-border)" });
      p.line(0, -115, 0, 115, { stroke: "var(--pst-color-border)" });
      for (let pos = 0; pos < 5; pos++) {
        const color = `var(--rope-${pos})`, end = polar(R, start + pos * freq);
        p.line(0, 0, ...end, { stroke: color, strokeWidth: 2.2, roughness: pair === 0 ? 0.7 : 0.15 });
        p.dot(...end, { stroke: color, fill: color });
      }
      make("p", cell, {}, `${((4 * freq * 180) / Math.PI).toFixed(2)}° total sweep`);
      make("p", cell, { class: "note" }, note);
    }
    const key = make("div", fig, { class: "key" });
    for (let pos = 0; pos < 5; pos++) {
      const item = make("span", key);
      make("i", item).style.background = `var(--rope-${pos})`;
      item.append(`p = ${pos}`);
    }
  });
});
