"""A minimal stand-in for the Streamlit API so app.py can be executed in tests without a browser.

Widgets return scripted values, and every call is recorded for assertions.
"""
from __future__ import annotations

import types
from pathlib import Path


class Upload:
    def __init__(self, path: Path):
        self.name = path.name
        self._data = path.read_bytes()

    def getvalue(self):
        return self._data


class _Context:
    def __init__(self, st):
        self._st = st

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __getattr__(self, name):
        return getattr(self._st, name)


class StreamlitStub(types.ModuleType):
    def __init__(self):
        super().__init__("streamlit")
        self.calls: list[tuple[str, tuple, dict]] = []
        self.choices: dict[str, object] = {}
        self.upload: Upload | None = None
        self.session_state: dict = {}
        self.sidebar = _Context(self)

    def _record(self, name, *args, **kwargs):
        self.calls.append((name, args, kwargs))

    def texts(self, *names):
        return " ".join(str(a) for n, args, _ in self.calls if not names or n in names for a in args)

    def count(self, name):
        return sum(1 for n, _, _ in self.calls if n == name)

    def cache_resource(self, *args, **kwargs):
        return lambda f: f

    cache_data = cache_resource

    def columns(self, spec, **kwargs):
        n = spec if isinstance(spec, int) else len(spec)
        return [_Context(self) for _ in range(n)]

    def expander(self, *args, **kwargs):
        return _Context(self)

    def spinner(self, *args, **kwargs):
        return _Context(self)

    def radio(self, label, options, *args, **kwargs):
        self._record("radio", label)
        return self.choices.get(label, list(options)[0])

    def selectbox(self, label, options, format_func=str, **kwargs):
        options = list(options)
        labels = [format_func(o) for o in options]
        self._record("selectbox", label, *labels)
        return self.choices.get(label, options[0])

    def slider(self, label, min_value=None, max_value=None, value=None, **kwargs):
        self._record("slider", label)
        return self.choices.get(label, value)

    def file_uploader(self, label, **kwargs):
        self._record("file_uploader", label)
        return self.upload

    def button(self, label, **kwargs):
        self._record("button", label)
        return self.choices.get(label, True)

    def image(self, path, **kwargs):
        assert Path(path).exists(), path
        self._record("image", str(path), kwargs.get("caption", ""))

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *args, **kwargs: self._record(name, *args, **kwargs)
