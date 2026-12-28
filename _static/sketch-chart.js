// Draws Excalidraw-style boxes and arrows behind every .sketch-chart.
// The text and equations stay ordinary Markdown inside the page.
document.addEventListener("DOMContentLoaded", () => {
  const NS = "http://www.w3.org/2000/svg";
  document.querySelectorAll(".sketch-chart").forEach((chart) => {
    const svg = document.createElementNS(NS, "svg");
    svg.setAttribute("aria-hidden", "true");
    chart.prepend(svg);
    chart.classList.add("drawn");
    const draw = () => {
      const o = chart.getBoundingClientRect();
      svg.replaceChildren();
      svg.setAttribute("width", o.width);
      svg.setAttribute("height", o.height);
      const pen = rough.svg(svg);
      let seed = 1; // fixed, so the drawing never wobbles between redraws
      const style = (extra) => ({ stroke: "currentColor", strokeWidth: 1.4, roughness: 0.8, seed: seed++, ...extra });
      const line = (x1, y1, x2, y2) => svg.append(pen.line(x1, y1, x2, y2, style({ roughness: 0.7 })));
      const rows = [...chart.querySelectorAll(".row")].map((row) =>
        [...row.querySelectorAll(".box")].map((box) => {
          const r = box.getBoundingClientRect();
          return { box, x: r.left - o.left, y: r.top - o.top, w: r.width, h: r.height };
        })
      );
      rows.forEach((row, i) => {
        row.forEach(({ box, x, y, w, h }) => {
          if (box.classList.contains("plain")) return;
          const c = Math.min(14, h / 4);
          const d = `M${x + c} ${y} H${x + w - c} Q${x + w} ${y} ${x + w} ${y + c} V${y + h - c} Q${x + w} ${y + h} ${x + w - c} ${y + h} H${x + c} Q${x} ${y + h} ${x} ${y + h - c} V${y + c} Q${x} ${y} ${x + c} ${y}Z`;
          svg.append(pen.path(d, style({ fill: box.classList.contains("goal") ? "var(--accent)" : "var(--sketch-fill)", fillStyle: "solid" })));
        });
        if (i === rows.length - 1) return;
        const mid = o.width / 2;
        let top = Math.max(...row.map((b) => b.y + b.h)) + 6;
        const end = Math.min(...rows[i + 1].map((b) => b.y)) - 6;
        // Two boxes side by side join into one arrow
        if (row.length > 1 && row[0].y === row[1].y) {
          const a = row[0].x + row[0].w / 2, b = row[1].x + row[1].w / 2, bar = top + 10;
          line(a, top, a, bar); line(b, top, b, bar); line(a, bar, b, bar);
          top = bar;
        }
        const arrow = (x, from) => {
          line(x, from, x, end);
          line(x - 6, end - 8, x, end);
          line(x + 6, end - 8, x, end);
        };
        const next = rows[i + 1];
        // One box leading to two side by side splits into two arrows
        if (row.length === 1 && next.length > 1 && next[0].y === next[1].y) {
          const a = next[0].x + next[0].w / 2, b = next[1].x + next[1].w / 2, bar = top + 10;
          line(mid, top, mid, bar); line(a, bar, b, bar);
          arrow(a, bar); arrow(b, bar);
        } else arrow(mid, top);
      });
    };
    new ResizeObserver(draw).observe(chart);
  });
});
