"""Notes on code, for Sphinx. Straight after a code block, write one "code | note" a line in a "notes" block.
Indented lines under a note belong to it, and can hold more paragraphs or a table.
For a note on several lines, write the first and the last with " ... " between them.
code-notes.js opens each note on hover or tap, or shows them all as a numbered list. Paper gets the list."""
from docutils import nodes
from docutils.parsers.rst import Directive
from docutils.statemachine import StringList
from sphinx.util import logging


class CodeNotes(Directive):
    has_content = True

    def run(self):
        out = nodes.container(classes=["code-notes"])
        out.source, out.line = self.state.document.current_source, self.lineno
        n = 0
        while n < len(self.content):
            line, start = self.content[n], n
            n += 1
            if not line.strip():
                continue
            code, mid, note = line.rpartition(" | ")
            if not mid:
                raise self.error(f'Write each note as "code | note": {line!r}')
            code = code.strip()
            text, _ = self.state.inline_text(note.strip(), self.lineno + start)
            out += nodes.paragraph("", "", nodes.literal(code, code), nodes.Text(" "), nodes.inline("", "", *text, classes=["code-note-text"]))
            while n < len(self.content) and (not self.content[n].strip() or self.content[n].startswith("  ")):
                n += 1
            more = [l[2:] for l in self.content[start + 1:n]]
            if any(l.strip() for l in more):
                body = nodes.container(classes=["code-note-more"])
                self.state.nested_parse(StringList(more, out.source), self.lineno + start + 1, body)
                out += body
        return [out]


def check(app, doctree):
    for notes in doctree.findall(lambda n: isinstance(n, nodes.container) and "code-notes" in n["classes"]):
        before = notes.parent[notes.parent.index(notes) - 1]
        for item in notes.children:
            if not isinstance(item, nodes.paragraph):
                continue
            head, _, tail = item[0].astext().partition(" ... ")
            after = before.astext().partition(head)[2] if isinstance(before, nodes.literal_block) and head in before.astext() else None
            if after is None or tail not in after:
                logging.getLogger(__name__).warning("no code just above this note says %r", item[0].astext(), location=notes)


def setup(app):
    app.add_directive("notes", CodeNotes)
    app.connect("doctree-read", check)
    app.add_css_file("code-notes.css", priority=900)
    app.add_js_file("code-notes.js", priority=900, defer="defer")  # after any script that recolours the code
    return {"version": "1", "parallel_read_safe": True, "parallel_write_safe": True}
