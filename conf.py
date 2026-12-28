# Site settings. Most edits happen in the .md files, not here.
project = "LLM Systems"          # shown at the top of the sidebar
author = "VerySmallBrain"
copyright = "2026, VerySmallBrain"

extensions = ["myst_parser", "sphinx_copybutton"]
myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence", "deflist"]
myst_heading_anchors = 3
mathjax_path = "mathjax/tex-mml-chtml.js"  # bundled copy, works offline
exclude_patterns = ["_build", ".venv", "README.md"]

html_theme = "sphinx_book_theme"
html_title = project
html_static_path = ["_static"]
templates_path = ["_templates"]
html_sidebars = {"**": ["navbar-logo.html", "search-button-field.html", "course-nav.html"]}
html_css_files = ["custom.css"]
html_js_files = ["pair-mask.js"]
html_theme_options = {
    "show_toc_level": 2,
    "home_page_in_toc": False,
    "navbar_persistent": [],
    "use_download_button": False,
    "use_fullscreen_button": False,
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


# --- Flat sidebar: each page lists only the parts and chapters of its own course ---
# A course is a folder with an index.md. Its parts are the captioned toctrees in that file.
def add_course_nav(app, pagename, templatename, context, doctree):
    from docutils import nodes
    from sphinx import addnodes
    from sphinx.environment.adapters.toctree import TocTree

    env = app.env
    folder_index = pagename.split("/")[0] + "/index"
    in_course = "/" in pagename and folder_index in env.found_docs
    source = folder_index if in_course else env.config.root_doc

    # On pages Sphinx makes itself (such as search) there is no document to resolve from.
    current = pagename if pagename in env.found_docs else env.config.root_doc

    html = ""
    for node in env.get_doctree(source).findall(addnodes.toctree):
        resolved = TocTree(env).resolve(
            current, app.builder, node, prune=False, maxdepth=1,
            titles_only=True, collapse=False, includehidden=True,
        )
        if resolved is not None:
            # Keep one level only, so nothing is ever nested.
            for nested in list(resolved.findall(nodes.bullet_list)):
                if isinstance(nested.parent, nodes.list_item):
                    nested.parent.remove(nested)
            html += app.builder.render_partial(resolved)["fragment"]

    context["course_nav"] = html
    context["course_index"] = source
    context["course_title"] = env.titles[source].astext() if in_course else ""


def setup(app):
    app.connect("html-page-context", add_course_nav)
