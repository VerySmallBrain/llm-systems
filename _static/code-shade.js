// Second shading colour. ":class: tma-2-4" on a code block turns its 2nd to 4th highlighted lines blue.
document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll('[class*="tma-"]').forEach((block) => {
    const lines = block.querySelectorAll(".hll");
    for (const [, from, to] of block.className.matchAll(/\btma-(\d+)-(\d+)\b/g))
      for (let i = +from; i <= +to; i++) lines[i - 1]?.classList.add("tma");
  });
});
