"""Shared Sphinx configuration for PyFinitDiff."""

from martinpdes_docs import configure

globals().update(
    configure(
        project="PyFinitDiff",
        package="PyFinitDiff",
        version="auto",
        repository="MartinPdeS/PyFinitDiff",
        logo="../images/logo-light.svg",
        logo_text="",
        logo_alt_text="PyFinitDiff home",
        html_theme_options={"logo": {"image_dark": "../images/logo-dark.svg"}},
        gallery_default_thumb="_static/icon.png",
        html_css_files=["layout.css"],
        favicon="_static/favicon.ico",
        gallery_options={"abort_on_example_error": True, "capture_repr": ()},
    )
)
