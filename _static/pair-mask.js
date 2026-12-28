// Demo: which comparisons survive when prompts have different numbers of completions.
document.addEventListener("DOMContentLoaded", () => {
  const root = document.getElementById("pair-mask");
  if (!root) return;
  const Kmax = 4, counts = [4, 3, 2];
  const pairs = [];
  for (let i = 0; i < Kmax; i++) for (let j = i + 1; j < Kmax; j++) pairs.push([i, j]);
  const loss = d => Math.log1p(Math.exp(-d));
  const mean = a => a.reduce((x, y) => x + y, 0) / a.length;

  root.innerHTML = `<table><thead><tr><th scope="col">Prompt</th><th scope="col">Completions</th>${
    pairs.map(([i, j]) => `<th scope="col">${i + 1} vs ${j + 1}</th>`).join("")
  }<th scope="col">Valid pairs</th><th scope="col">Prompt loss</th></tr></thead><tbody>${
    counts.map((k, b) => `<tr><th scope="row">${"ABC"[b]}</th><td><select aria-label="Completions for prompt ${"ABC"[b]}">${
      [2, 3, 4].map(n => `<option${n === k ? " selected" : ""}>${n}</option>`).join("")
    }</select></td>${pairs.map(() => "<td></td>").join("")}<td></td><td></td></tr>`).join("")
  }</tbody></table><p class="result" aria-live="polite"></p>`;

  function draw() {
    const good = [], bad = [];
    root.querySelectorAll("tbody tr").forEach((tr, b) => {
      const K = counts[b], cells = tr.querySelectorAll("td");
      const r = Array.from({ length: Kmax }, (_, s) => (s < K ? K - s : 0));
      const all = pairs.map(([i, j]) => loss(r[i] - r[j]));
      const valid = pairs.map(([, j]) => j < K);
      all.forEach((l, p) => {
        cells[p + 1].textContent = l.toFixed(2);
        cells[p + 1].className = valid[p] ? "on" : "off";
      });
      const kept = all.filter((_, p) => valid[p]);
      cells[pairs.length + 1].textContent = kept.length;
      cells[pairs.length + 2].textContent = mean(kept).toFixed(3);
      good.push(mean(kept)); bad.push(mean(all));
    });
    root.querySelector(".result").textContent =
      `Batch loss with the mask: ${mean(good).toFixed(3)}. Without it: ${mean(bad).toFixed(3)}. ` +
      "Struck-out losses come from padding and are set to zero.";
  }
  root.querySelectorAll("select").forEach((s, b) =>
    s.addEventListener("change", () => { counts[b] = +s.value; draw(); }));
  draw();
});
