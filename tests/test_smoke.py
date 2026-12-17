"""CI smoke: the package imports and declares a version."""

import worldmodel_dx


def test_package_imports_and_declares_version() -> None:
    assert worldmodel_dx.__version__
