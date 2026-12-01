"""Shared Sphinx configuration for PyFinitDiff."""

from martinpdes_docs import configure

globals().update(
    configure(
        project="PyFinitDiff",
        package="PyFinitDiff",
        version="auto",
        repository="MartinPdeS/PyFinitDiff",
        logo="../images/logo.png",
        favicon="",
        gallery_options={"abort_on_example_error": True, "capture_repr": ()},
    )
)
