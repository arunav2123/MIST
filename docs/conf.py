# Configuration of the Sphinx documentation of MIST.
project = "MIST"
copyright = "2026, Arunav Kumar"
author = "Arunav Kumar"
version = "2.5.1"
release = version

extensions = [
    "sphinx.ext.mathjax",
    "sphinx_copybutton",
    "sphinx_design",
]
source_suffix = ".rst"
root_doc = "index"
language = "en"
exclude_patterns = ["_build"]

numfig = True
math_numfig = True
math_eqref_format = "({number})"

# The macros of the equations.
mathjax3_config = {
    "tex": {
        "macros": {
            "B": r"\mathbf{B}",
            "bv": r"\mathbf{b}",
            "av": r"\mathbf{a}",
            "kv": r"\mathbf{k}",
            "nv": r"\mathbf{n}",
            "Bv": r"\hat{\mathbf{B}}",
            "dd": r"\mathrm{d}",
            "T": r"\mathsf{T}",
            "ms": [r"\mathsf{#1}", 1],
            "jump": [r"[\![#1]\!]", 1],
            "sym": r"\operatorname{sym}",
            "Nfp": r"N_\mathrm{fp}",
        }
    }
}

html_theme = "sphinx_book_theme"
html_title = "MIST"
# The project homepage; also the canonical address of each page on Read the Docs.
html_baseurl = "https://arunav2123.github.io/MIST/"
html_theme_options = {
    "show_toc_level": 2,
    "repository_url": "https://github.com/arunav2123/MIST",
    "use_repository_button": True,
    "navigation_with_keys": False,
    "pygments_light_style": "xcode",
    "pygments_dark_style": "monokai",
}
html_static_path = ["_static"]
html_css_files = ["style.css"]
