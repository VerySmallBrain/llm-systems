// Notes on code. A "notes" block after a code block holds lines of "code | note". The code is underlined, and the note
// opens in a box on hover, tap or keyboard focus. A button above the code swaps the underlines for a numbered list under the
// code, on every page, until it is pressed again. Paper always gets the numbered list. Without this script it is a plain one.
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
    const walk = document.createTreeWalker(pre, NodeFilter.SHOW_TEXT), hits = [];
    for (let at = 0, n; (n = walk.nextNode()); at += n.length)
      if (at < to && at + n.length > from) hits.push([n, Math.max(0, from - at), Math.min(n.length, to - at)]);
    hits.forEach(([n, a, b], i) => {
      const range = document.createRange(); range.setStart(n, a); range.setEnd(n, b);
      const part = document.createElement("span"); part.className = "code-note"; part.dataset.note = key;
      range.surroundContents(part);
      if (i === hits.length - 1) part.dataset.number = number;
      if (!i) { part.tabIndex = 0; part.setAttribute("role", "button"); part.setAttribute("aria-describedby", box.id); }
      part.addEventListener("mouseenter", () => { if (!held) show(part, note); else clearTimeout(timer); });
      part.addEventListener("mouseleave", () => { if (!held) timer = setTimeout(hide, 120); });
      part.addEventListener("focus", () => { if (part.matches(":focus-visible")) show(part, note); });
      part.addEventListener("blur", () => { if (!held) hide(); });
      const press = () => { if (held === key) hide(); else { show(part, note); held = key; } };
      part.addEventListener("click", (e) => { e.stopPropagation(); press(); });
      part.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); press(); } });
    });
  };
  const root = document.documentElement, switches = [];
  const setList = (on) => {
    root.classList.toggle("notes-list", on);
    switches.forEach((s) => { s.textContent = on ? "Hide the list" : "Show notes as a list"; });
  };
  const addSwitch = (code) => {
    const button = document.createElement("button");
    button.type = "button"; button.className = "code-notes-switch";
    button.addEventListener("click", () => {
      const on = !root.classList.contains("notes-list"), top = button.getBoundingClientRect().top;
      setList(on);
      scrollBy({ top: button.getBoundingClientRect().top - top, behavior: "instant" });
      try { localStorage.setItem("code-notes", on ? "list" : "hover"); } catch {}
    });
    code.before(button); switches.push(button);
  };
  const start = () => {
    root.classList.add("notes-js");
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
        for (let at = pre.textContent.indexOf(code), k = 0; at >= 0; at = pre.textContent.indexOf(code, at + code.length), k++)
          mark(pre, at, at + code.length, `${l}-${i}-${k}`, note, i + 1);
      });
      addSwitch(list.previousElementSibling);
    });
    let saved = null; try { saved = localStorage.getItem("code-notes"); } catch {}
    setList(saved === "list");
  };
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start); else start();
})();
