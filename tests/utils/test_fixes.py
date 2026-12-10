from sklearn_compat.utils.fixes import (
    _is_gil_enabled,
    _IS_32BIT,
    _IS_WASM,
    _in_unstable_openblas_configuration,
)


def test__in_unstable_openblas_configuration():
    _in_unstable_openblas_configuration()


def test__is_gil_enabled():
    assert isinstance(_is_gil_enabled(), bool)


def test__IS_WASM():
    assert not _IS_WASM


def test__IS_32BIT():
    assert not _IS_32BIT
