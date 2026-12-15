# Copyright 2026 qUBshell
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = 'qubshell'
copyright = '2026, Kerman Gallego, Joan Ainaud'
author = 'Kerman Gallego, Joan Ainaud'

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    'sphinx.ext.autodoc',           # Imports modules and generates documentation from docstrings (warning! they run)
    'sphinx.ext.autosummary',       # Generates autodoc summaries
    'sphinx.ext.napoleon',          # Support for Numpy / Google style docstrings (automatic). No if numpydoc
    'sphinx.ext.viewcode',          # Adds links to see the source code
    'sphinx_rtd_theme',             # (sphinx_rtd_theme) read the docs theme / (numpydoc) numpy theme // Each needs to be pip installed
    # 'sphinx_rtd_dark_mode',         # Add dark mode (ONLY IF USING rtd_theme)
    'sphinx.ext.mathjax',           # more general math latex support (e.g. matrices)
    'sphinx.ext.imgconverter',      # Add support to use pdf as image
    'myst_nb',                      # Myst notebooks / Markdown
]

templates_path = ['_templates']
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']

autosummary_generate = True
autodoc_member_order = 'bysource'
autoclass_content = 'both'
autodoc_default_options = {
    'members': True,				# Generate documentation for all members of modules (public, accessible through __all__)
    'undoc-members': False,			# If True: Generate automatic documentation for members of the target module that don’t have a docstring or doc-comment.
    'show-inheritance': True,		# Show inheritance of classes
    #'imported-members': False,		# Include imported members in the documentation
}

# -- Aliases to reference top level import of objects rather than submodular one.
napoleon_type_aliases = {
    # "What appears in docstring" : "Where Sphinx should explicitly link it"
    "Basis": "~qubshell.Basis",
    "Space": "~qubshell.Space",
    "Operator": "~qubshell.Operator",
    "Simulator": "~qubshell.Simulator",
}


# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = 'sphinx_book_theme' # Comment out if using numpydoc or other one
                                # "pydata_sphinx_theme"  # Requires commenting rtd extensions.
html_static_path = ['_static']

html_theme_options = {
    "logo": {
        "image_light": "_static/qubshell-light.svg",
        "image_dark": "_static/qubshell-dark.svg",
    },
}

html_favicon = "_static/qubshell-icon.svg"

# -- Dark mode options for sphinx_rtd_dark_mode ------------------------------

# If True, user stars in dark mode first time (and next time the user preference)
default_dark_mode = True

# -- Common aliases ----------------------------------------------------------

# ex. one can use |version|

# Define an epilog to create always accessible abbreviations
# rst_epilog = """
# """

# Macros for latex
mathjax3_config = {
    "tex": {
        "macros": {
            "ha": r"\hat{a}",
            "had": r"\hat{a}^\dagger",
            "hb": r"\hat{b}",
            "bV": r"\hat{v}",
            # For macros with arguments, e.g., \bold{x} -> \mathbf{x}
            # "bold": [r"\mathbf{#1}", 1]
        }
    }
}


# -- Notebook settings -------------------------------------------------------

# By default we are using MyST-NB
nb_execution_mode = "off"
# nb_execution_excludepatterns = ["pattern1"]

# Enable math parsing inside notebooks and Markdown
myst_enable_extensions = [
    "dollarmath",
    "amsmath",
]

myst_dmath_allow_oneliner = True