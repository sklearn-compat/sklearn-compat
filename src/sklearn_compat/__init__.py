__version__ = "0.1.7"


def __getattr__(name):
    # Lazy, so that `import sklearn_compat` stays cheap for `__version__` users.
    if name in ("parse_version", "sklearn_version"):
        from sklearn_compat import _sklearn_compat

        return getattr(_sklearn_compat, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
