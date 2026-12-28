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
html_css_files = ["custom.css"]
html_js_files = ["pair-mask.js"]
html_theme_options = {
    "show_navbar_depth": 1,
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
