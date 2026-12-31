"""A pytest plugin that makes this machine answer like a Mac, for tests that forget a stand-in.

    python -m pytest -p pretend_mac tests/test_permissions.py

The unit tests drive the macOS modules with stand-ins. On Linux a test that
leaves one out passes all the same, because what it reaches for is not there:
no pyobjc, no IOKit. On a Mac the same test gets a real answer, such as
"granted" where it expected "unknown", or it moves the real pointer.

With this plugin every test starts on what looks like a Mac. sys.platform is
"darwin". The three reads gazebox makes through ctypes, and
platform.mac_ver(), answer as they did on GitHub's macOS 26 runner. The pyobjc
frameworks import, and a test that uses one of them, or one of the ctypes
reads, fails with the name of what it reached. A test's own stand-ins replace
these as usual, so a test that brings everything it needs never notices.

tests/test_on_a_pretend_mac.py runs the macOS unit tests this way.
"""

import ctypes
import platform
import sys
import types

import pytest

FRAMEWORKS = (
    "objc", "Foundation", "CoreFoundation", "Quartz", "AppKit", "ApplicationServices", "AVFoundation", "Vision",
)  # fmt: skip
MACOS_VERSION = "26.7.3"
# library -> function -> what it returned on the runner: Input Monitoring granted,
# Secure Input off, and a responsible process that is not an app.
SYSTEM_CALLS = {
    "IOKit": {"IOHIDCheckAccess": 0},
    "Carbon": {"IsSecureEventInputEnabled": False},
    "libSystem": {"responsibility_get_pid_responsible_for_pid": 1017},
}


class Framework(types.ModuleType):
    """A pyobjc framework that imports, and tells on whoever uses it."""

    def __init__(self, name: str, reached: list):
        super().__init__(name)
        self.__dict__["_reached"] = reached

    def __getattr__(self, attribute):
        if attribute.startswith("__"):
            raise AttributeError(attribute)  # the import system looking the module over
        self._reached.append(f"{self.__name__}.{attribute}")
        raise AttributeError(f"{self.__name__}.{attribute} is the real framework, not a stand-in")


class Function:
    def __init__(self, name: str, answer, reached: list):
        self._name, self._answer, self._reached = name, answer, reached
        self.argtypes = self.restype = None

    def __call__(self, *args):
        self._reached.append(self._name)
        return self._answer


class Library:
    """A system library opened with ctypes. `real` answers for every symbol but the ones listed."""

    def __init__(self, name: str, reached: list, real=None):
        self._functions = {fn: Function(f"{name}.{fn}", answer, reached) for fn, answer in SYSTEM_CALLS[name].items()}
        self._real = real

    def __getattr__(self, symbol):
        if symbol in self._functions:
            return self._functions[symbol]
        return getattr(self._real, symbol)


def pytest_sessionstart(session):
    """Load, as the machine this really is, whatever a test might otherwise load for the first time as a "Mac".

    A module that asks which platform it is on while it loads would load its
    macOS half, and that half is not here. urllib.request looks for the macOS
    proxy settings, and Python finds its build settings (which numpy.testing
    reads) in a file named after the platform. gazebox's own modules load
    such modules lazily, so all of them are loaded here, before any test.
    """
    import importlib
    import pkgutil
    import sysconfig
    import urllib.request  # noqa: F401

    sysconfig.get_config_vars()
    names = ["numpy.testing"]
    try:
        import gazebox

        names += [f"gazebox.{module.name}" for module in pkgutil.iter_modules(gazebox.__path__) if module.name != "__main__"]
    except ImportError:
        pass
    for name in names:
        try:
            importlib.import_module(name)
        except ImportError:
            pass  # needs something that is not installed here, and then no test loads it either


@pytest.fixture(autouse=True)
def pretend_mac(monkeypatch):
    reached: list[str] = []
    monkeypatch.setattr(sys, "platform", "darwin")
    for name in FRAMEWORKS:
        monkeypatch.setitem(sys.modules, name, Framework(name, reached))
    monkeypatch.setattr(platform, "mac_ver", lambda *args, **kwargs: (MACOS_VERSION, ("", "", ""), "arm64"))

    load_library, cdll = ctypes.cdll.LoadLibrary, ctypes.CDLL

    def load(path, *args, **kwargs):
        for name in ("IOKit", "Carbon"):
            if str(path).endswith(f"/{name}.framework/{name}"):
                return Library(name, reached)
        return load_library(path, *args, **kwargs)

    def open_library(name=None, *args, **kwargs):
        real = cdll(name, *args, **kwargs)
        return Library("libSystem", reached, real) if name is None else real

    monkeypatch.setattr(ctypes.cdll, "LoadLibrary", load)
    monkeypatch.setattr(ctypes, "CDLL", open_library)
    yield
    if reached:
        pytest.fail("reached the real system, not a stand-in: " + ", ".join(dict.fromkeys(reached)), pytrace=False)
