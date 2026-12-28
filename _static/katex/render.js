// Renders every equation on the page with KaTeX, the maths renderer Notion uses.
document.querySelectorAll(".math").forEach((el) => {
  const tex = el.textContent.trim().replace(/^\\[([]/, "").replace(/\\[)\]]$/, "")
    .replace(/\\(begin|end)\{equation\}/g, "").trim();
  const anchors = [...el.querySelectorAll("span[id]")]; // link targets Sphinx puts inside
  katex.render(tex, el, { displayMode: el.tagName === "DIV", throwOnError: false });
  el.prepend(...anchors);
});
// An equation only slightly too wide for the column shrinks to fit. Much wider ones scroll.
document.fonts.ready.then(() => document.querySelectorAll("div.math").forEach((el) => {
  const fit = el.clientWidth / el.scrollWidth;
  if (fit < 1 && fit > 0.85) el.style.fontSize = `${Math.floor(fit * 98)}%`;
}));
