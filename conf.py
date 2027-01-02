# Site settings. Most edits happen in the .md files, not here.
project = "LLM Systems"          # shown at the top of the sidebar
author = "VerySmallBrain"
copyright = "2026, VerySmallBrain"

import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent / "_ext"))
extensions = ["code_notes", "myst_parser", "sphinx_copybutton"]
myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence", "deflist"]
myst_heading_anchors = 4
# Equations: Sphinx loads this script on pages with maths; it draws them with KaTeX (bundled)
mathjax_path = "katex/render.js"
mathjax_options = {"defer": "defer"}
exclude_patterns = ["_build", ".venv", "README.md"]

html_theme = "sphinx_book_theme"
html_title = project
html_static_path = ["_static"]
templates_path = ["_templates"]
html_sidebars = {"**": ["navbar-logo.html", "search-button-field.html", "course-nav.html"]}
html_css_files = ["katex/katex.min.css", "custom.css"]
html_js_files = ["katex/katex.min.js", "pair-mask.js", "course-nav.js", "rough.js", "sketch-chart.js", "rope-figures.js", "code-shade.js", ("shiki/vscode-code.js", {"defer": "defer"})]
html_theme_options = {
    "show_toc_level": 2,
    "home_page_in_toc": False,
    "navbar_persistent": [],
    "use_download_button": False,
    "use_fullscreen_button": False,
    # Sidebar logo: a bishop on a light square, beside the site name
    "logo": {"image_light": "_static/logo-light.svg", "image_dark": "_static/logo-dark.svg", "text": project},
    # GitHub buttons
    "repository_url": "https://github.com/VerySmallBrain/llm-systems",
    "repository_branch": "main",
    "use_repository_button": True,
    "use_issues_button": True,
    "extra_footer": (
        '<p>Notes: <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a>. '
        'Code: MIT.</p>'
    ),
}


# --- Flat sidebar: every course, part and chapter, always visible ---
# Courses come from the list in the main index.md. Their parts are the captioned
# toctrees in each course's own index.md.
def add_course_nav(app, pagename, templatename, context, doctree):
    from docutils import nodes
    from sphinx import addnodes
    from sphinx.environment.adapters.toctree import TocTree

    env = app.env
    root = env.config.root_doc
    # Pages Sphinx makes itself (such as search) have no document of their own.
    current = pagename if pagename in env.found_docs else root

    courses = []
    for course in env.toctree_includes.get(root, []):
        html = ""
        for node in env.get_doctree(course).findall(addnodes.toctree):
            resolved = TocTree(env).resolve(
                current, app.builder, node, prune=False, maxdepth=1,
                titles_only=True, collapse=False, includehidden=True,
            )
            if resolved is None:
                continue
            # Keep one level only, so nothing is ever nested.
            for nested in list(resolved.findall(nodes.bullet_list)):
                if isinstance(nested.parent, nodes.list_item):
                    nested.parent.remove(nested)
            html += app.builder.render_partial(resolved)["fragment"]
        courses.append({"title": env.titles[course].astext(), "nav": html})
    context["courses"] = courses


# --- Pages: one complete idea in a box, with a label and its own number ---
#     :::{page} The label
#     :number: 12
# Pages are numbered in reading order. Using a number twice stops the build.
from docutils import nodes
from docutils.parsers.rst import directives
from docutils.parsers.rst.directives.admonitions import Admonition
from sphinx.util import logging


class Page(Admonition):
    SHADES = ("pink", "blue", "orange", "green", "yellow", "teal")
    option_spec = {"number": directives.positive_int, "intro": directives.unchanged, "shade": lambda v: directives.choice(v, Page.SHADES)}

    def run(self):
        number = self.options.pop("number")
        intro = self.options.pop("intro", None)
        shade = self.options.pop("shade", None)  # the page's own colour, for its number and its shaded lines
        self.options["class"] = ["page-box"] + ([f"shade-{shade}"] if shade else [])
        box = super().run()[0]
        box["ids"].append(f"page-{number}")
        link = nodes.reference("", str(number), refid=f"page-{number}", classes=["page-number"])
        title = box[0]
        label = nodes.inline("", "", *title.children, classes=["page-label"])
        if intro:
            text, messages = self.state.inline_text(" ".join(intro.split()), self.lineno)
            label += nodes.inline("", "", *text, classes=["page-intro"])
        title.clear()
        title += [label, link]
        env = self.state.document.settings.env
        env.page_numbers = getattr(env, "page_numbers", {})
        if number in env.page_numbers:
            logging.getLogger(__name__).warning("page %s is already used in %s", number, env.page_numbers[number], location=(env.docname, self.lineno))
        env.page_numbers[number] = env.docname
        return [box]


def forget_page_numbers(app, env, docname):
    env.page_numbers = {n: d for n, d in getattr(env, "page_numbers", {}).items() if d != docname}


def setup(app):
    app.add_directive("page", Page)
    app.connect("env-purge-doc", forget_page_numbers)
    app.connect("html-page-context", add_course_nav)
