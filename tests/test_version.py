import operator

import pytest

import sklearn_compat
from sklearn_compat import __version__, parse_version, sklearn_version

OPERATORS = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
    "==": operator.eq,
    "!=": operator.ne,
}


def test_version():
    assert isinstance(__version__, str)


def test_sklearn_version_is_a_version_object():
    """Check that `sklearn_version` is a `packaging` version, not the raw string."""
    assert isinstance(sklearn_version, type(parse_version("1.0")))
    assert sklearn_version == parse_version(sklearn_version.base_version)
    assert hash(sklearn_version) == hash(parse_version(sklearn_version.base_version))


@pytest.mark.parametrize("symbol, op", OPERATORS.items())
def test_sklearn_version_compares_with_strings(symbol, op):
    """Check that the `sklearn_version < "1.4"` spelling is semantic, not lexical.

    `"1.10.0" < "1.4"` is True because version strings compare lexicographically,
    which made maintained libraries (e.g. mlxtend 0.25.0) take the wrong branch as
    soon as scikit-learn 1.10 was installed.
    """
    installed = parse_version(sklearn_version.base_version)
    for other in ("0.1", sklearn_version.base_version, "1.4", "99.0"):
        expected = op(installed, parse_version(other))
        assert op(sklearn_version, other) == expected, (symbol, other)


def test_string_comparison_is_lexicographic():
    """The trap: this is why `sklearn_version` exists."""
    assert "1.10.0" < "1.4"
    assert "1.9.1" > "1.4"


def test_unknown_attribute():
    with pytest.raises(AttributeError, match="has no attribute"):
        sklearn_compat.this_does_not_exist
