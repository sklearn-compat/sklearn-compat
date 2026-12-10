import pytest

import sklearn_compat
from sklearn_compat import __version__


def test_version():
    assert isinstance(__version__, str)


def test_sklearn_version_comparison():
    """Check that `sklearn_version` compares correctly, unlike a version string.

    `"1.10.0" < "1.4"` is True because version strings compare lexicographically,
    which made libraries pick a code path meant for scikit-learn < 1.4 as soon as
    scikit-learn 1.10 was installed.
    """
    from sklearn_compat import parse_version, sklearn_version

    # a `packaging.version.Version` object, not the raw `sklearn.__version__` string
    assert type(sklearn_version).__name__ == "Version"
    assert sklearn_version == parse_version(sklearn_version.base_version)
    assert sklearn_version < parse_version("99.0")
    assert not sklearn_version < parse_version("0.1")

    # the trap this helper avoids
    assert "1.10.0" < "1.4"
    assert not parse_version("1.10.0") < parse_version("1.4")


def test_unknown_attribute():
    with pytest.raises(AttributeError, match="has no attribute"):
        sklearn_compat.this_does_not_exist
