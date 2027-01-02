// Second shading colour. ":class: tma-2-4" on a code block turns its 2nd to 4th highlighted lines blue.
document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll('[class*="tma-"]').forEach((block) => {
    const lines = block.querySelectorAll(".hll");
    for (const [, from, to] of block.className.matchAll(/\btma-(\d+)-(\d+)\b/g))
      for (let i = +from; i <= +to; i++) lines[i - 1]?.classList.add("tma");
  });
  // A map of a whole kernel. ":class: orange-7-25-27" gives its 25th to 27th highlighted lines page 7's colour, and the first of them its number.
  const run = /\b(pink|blue|orange|green|yellow|teal)-(\d+)-(\d+)-(\d+)\b/g;
  document.querySelectorAll('.page-box div[class*="-"]').forEach((block) => {
    const runs = [...block.className.matchAll(run)];
    if (!runs.length) return;
    const lines = block.querySelectorAll(".hll");
    block.classList.add("kernel-map");
    runs.forEach(([, shade, page, from, to]) => {
      for (let i = +from; i <= +to; i++) lines[i - 1]?.classList.add(`shade-${shade}`);
      lines[from - 1]?.setAttribute("data-page", page);
    });
  });
});
