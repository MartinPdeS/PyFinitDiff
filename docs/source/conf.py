"""Shared Sphinx configuration for PyFinitDiff."""

from martinpdes_docs import configure

globals().update(
    configure(
        project="PyFinitDiff",
        package="PyFinitDiff",
        version="auto",
        repository="MartinPdeS/PyFinitDiff",
        logo="_static/icon.png",
        logo_alt_text="",
        html_css_files=["layout.css"],
        favicon="_static/favicon.ico",
        gallery_options={"abort_on_example_error": True, "capture_repr": ()},
    )
)
