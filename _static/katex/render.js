// Renders every equation on the page with KaTeX, the maths renderer Notion uses.
document.querySelectorAll(".math").forEach((el) => {
  const tex = el.textContent.trim().replace(/^\\[([]/, "").replace(/\\[)\]]$/, "")
    .replace(/\\(begin|end)\{equation\}/g, "").trim();
  const anchors = [...el.querySelectorAll("span[id]")]; // link targets Sphinx puts inside
  katex.render(tex, el, { displayMode: el.tagName === "DIV", throwOnError: false });
  el.prepend(...anchors);
});
