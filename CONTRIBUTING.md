# Developing PyFinitDiff

Use Python 3.10 or later in a virtual environment. Install pip 25.1 or later for dependency group support.

```sh
python -m pip install --upgrade pip
python -m pip install --group readme -e ".[testing,dev,documentation,release]"
make check PYTHON=python
make docs PYTHON=python
make package-check PYTHON=python
```

The documentation uses MartinPdeS-docs. Gallery examples execute headlessly during the Sphinx build. Edit the quickstart example or `readme.yml` and run `make readme PYTHON=python` to refresh the generated README.

The release version is recorded in `pyproject.toml`, `PyFinitDiff/_version.py`, and `conda.recipe/meta.yaml`. Run `make release-check` to check their agreement. For a release, `make tag VERSION=vX.Y.Z` updates the metadata and creates a local tag. `make release patch`, `make release minor`, and `make release major` also push the release commit and tag. GitHub Actions publishes the packages and documentation on a release tag.
