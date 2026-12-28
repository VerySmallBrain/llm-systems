// The menu lists every course, so bring the current chapter into view.
window.addEventListener("load", () => {
  const here = document.querySelector(".course-nav a.current");
  const bar = document.querySelector(".bd-sidebar-primary");
  if (!here || !bar) return;
  const a = here.getBoundingClientRect(), b = bar.getBoundingClientRect();
  if (a.top < b.top || a.bottom > b.bottom) bar.scrollTop += a.top - b.top - bar.clientHeight / 2;
});
