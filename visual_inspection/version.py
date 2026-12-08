"""Application version shared by the HTTP API and image build."""

from importlib.metadata import PackageNotFoundError, version as package_version
import tomllib

from lab03.config import PROJECT


def version():
    try:
        return package_version("visual-inspection")
    except PackageNotFoundError:
        with (PROJECT / "pyproject.toml").open("rb") as source:
            return tomllib.load(source)["project"]["version"]
