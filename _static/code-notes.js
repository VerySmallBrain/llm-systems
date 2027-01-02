// Notes on code. A "notes" block after a code block holds lines of "code | note". The code gets a number, and the note opens
// in a box on hover, tap or keyboard focus. One button for the whole page also shows every note as a numbered list under its
// code. Paper always gets the list, and without this script it is a plain list.
(() => {
  const box = document.createElement("div");
  box.className = "code-note-box"; box.id = "code-note-box"; box.setAttribute("role", "tooltip"); box.hidden = true;
  let held = null, shown = null, timer = 0;
  const parts = (key) => document.querySelectorAll(`[data-note="${key}"]`);
  const hide = () => { if (shown) parts(shown).forEach((p) => p.classList.remove("on")); shown = held = null; box.hidden = true; };
  const show = (part, note) => {
    clearTimeout(timer);
    if (shown && shown !== part.dataset.note) hide();
    shown = part.dataset.note;
    parts(shown).forEach((p) => p.classList.add("on"));
    box.innerHTML = note; box.hidden = false; box.scrollTop = 0; box.style.maxHeight = "";
    box.classList.toggle("wide", !!box.querySelector("table"));
    const r = part.getBoundingClientRect(), w = box.offsetWidth, edge = 8, under = innerHeight - r.bottom - 16, over = r.top - 16;
    const left = Math.min(Math.max(r.left, edge), document.documentElement.clientWidth - w - edge);
    const below = box.offsetHeight <= under || under >= over;
    box.style.maxHeight = `${Math.max(120, below ? under : over)}px`;
    box.style.left = `${Math.max(left, edge)}px`;
    box.style.top = `${below ? r.bottom + 8 : Math.max(edge, r.top - box.offsetHeight - 8)}px`;
  };
  const mark = (pre, from, to, key, note, number) => {
    const walk = document.createTreeWalker(pre, NodeFilter.SHOW_TEXT), hits = [], lines = [];
    let start = from;  // one unbroken stretch per line, without its indentation
    pre.textContent.slice(from, to).split("\n").forEach((line) => {
      if (line.trim()) lines.push([start + line.search(/\S/), start + line.trimEnd().length]);
      start += line.length + 1;
    });
    for (let at = 0, n; (n = walk.nextNode()); at += n.length)
      lines.forEach(([a, b]) => { if (at < b && at + n.length > a) hits.push([n, Math.max(0, a - at), Math.min(n.length, b - at)]); });
    hits.forEach(([n, a, b], i) => {
      const range = document.createRange(); range.setStart(n, a); range.setEnd(n, b);
      const part = document.createElement("span"); part.className = "code-note"; part.dataset.note = key;
      range.surroundContents(part);
      if (i === hits.length - 1) part.dataset.number = number;
      if (!i) { part.dataset.first = number; part.tabIndex = 0; part.setAttribute("role", "button"); part.setAttribute("aria-describedby", box.id); }
      part.addEventListener("mouseenter", () => { if (!held) show(part, note); else clearTimeout(timer); });
      part.addEventListener("mouseleave", () => { if (!held) timer = setTimeout(hide, 120); });
      part.addEventListener("focus", () => { if (part.matches(":focus-visible")) show(part, note); });
      part.addEventListener("blur", () => { if (!held) hide(); });
      const press = () => { if (held === key) hide(); else { show(part, note); held = key; } };
      part.addEventListener("click", (e) => { e.stopPropagation(); press(); });
      part.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); press(); } });
    });
  };
  // The number goes after the code, or in front of it when the end of the code doesn't fit on the screen
  const place = () => {
    const ends = [...document.querySelectorAll(".code-note[data-number]")];
    document.querySelectorAll(".code-note.in-front").forEach((p) => p.classList.remove("in-front"));
    ends.filter((e) => {
      const pre = e.closest("pre"), box = e.closest("div.highlight") || pre, r = [...e.getClientRects()].pop();
      return r && r.right + pre.scrollLeft + (box === pre ? 0 : box.scrollLeft) > box.getBoundingClientRect().right - 4;
    }).forEach((e) => parts(e.dataset.note).forEach((p) => p.classList.add("in-front")));
  };
  // One button for the whole page. It sits in the site's top bar, which stays on screen, or above the first page without one
  const addSwitch = () => {
    const root = document.documentElement, button = document.createElement("button"), bar = document.querySelector(".article-header-buttons");
    const label = () => { const on = root.classList.contains("notes-list"); button.textContent = on ? "Hide annotations" : "Show annotations"; button.setAttribute("aria-pressed", on); };
    button.type = "button"; button.className = "code-notes-switch";
    button.addEventListener("click", (e) => {
      e.stopPropagation(); hide();
      // The lists push everything down, so keep what you are looking at where it is
      const top = bar ? bar.getBoundingClientRect().bottom : button.getBoundingClientRect().bottom;
      const room = (x) => { const r = x.getBoundingClientRect(); return Math.min(r.bottom, innerHeight) - Math.max(r.top, top); };
      const seen = [...document.querySelectorAll(".page-box > .admonition-title, .page-box div.highlight, .page-box img, .page-box > p")].reduce((a, x) => (a && room(a) >= room(x) ? a : x), null);
      const was = seen?.getBoundingClientRect().top;
      root.style.overflowAnchor = "none"; root.classList.toggle("notes-list"); label();
      if (seen) scrollBy({ top: seen.getBoundingClientRect().top - was, behavior: "instant" });
      requestAnimationFrame(() => { root.style.overflowAnchor = ""; });
    });
    label();
    if (bar) bar.prepend(button); else { button.classList.add("alone"); (document.querySelector(".page-box") || document.querySelector(".code-notes")).before(button); }
  };
  const start = () => {
    document.documentElement.classList.add("notes-js");
    document.body.append(box);
    box.addEventListener("mouseenter", () => clearTimeout(timer));
    box.addEventListener("mouseleave", () => { if (!held) timer = setTimeout(hide, 120); });
    box.addEventListener("click", (e) => e.stopPropagation());
    document.addEventListener("click", hide);
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") hide(); });
    addEventListener("scroll", (e) => { if (!box.hidden && !box.contains(e.target)) hide(); }, { passive: true, capture: true });
    document.querySelectorAll(".code-notes").forEach((list, l) => {
      const pre = list.previousElementSibling?.querySelector("pre");
      if (!pre) return;
      list.querySelectorAll(":scope > p").forEach((item, i) => {
        item.dataset.number = i + 1;
        const code = item.querySelector("code").textContent, more = item.nextElementSibling;
        const note = `<div>${item.querySelector(".code-note-text").innerHTML}</div>` + (more?.classList.contains("code-note-more") ? more.innerHTML : "");
        const [head, tail] = code.split(" ... "), text = pre.textContent;  // "first line ... last line" marks both and what is between
        for (let at = text.indexOf(head), k = 0, end; at >= 0; at = text.indexOf(head, end), k++) {
          end = tail ? text.indexOf(tail, at + head.length) + tail.length : at + head.length;
          if (tail && end < at + head.length) break;
          mark(pre, at, end, `${l}-${i}-${k}`, note, i + 1);
        }
      });
    });
    if (document.querySelector(".code-notes")) addSwitch();
    place(); addEventListener("resize", place); addEventListener("load", place); document.fonts?.ready.then(place);
  };
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start); else start();
})();
