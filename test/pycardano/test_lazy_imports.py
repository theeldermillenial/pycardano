"""``import pycardano`` loads the backends, CIP helpers and tx builder lazily,
with the public API unchanged.

``pycardano`` and ``pycardano.backend`` resolve the chain-context backends,
``pycardano.cip``, ``pycardano.txbuilder``, ``pycardano.change`` and
``pycardano.coinselection`` on first attribute access (PEP 562). These tests
pin that this changes nothing a caller can see:

* ``test/resources/lazy_import_surface.json`` is the surface of both packages
  taken from the code before the change (the eager star-import ``__init__``):
  every name ``dir()`` listed, every name ``from ... import *`` bound, and the
  ``__module__`` / ``__qualname__`` of each object. Regenerate it, only when the
  API changes on purpose, with
  ``python test/pycardano/test_lazy_imports.py > test/resources/lazy_import_surface.json``.
* ``_old_namespace`` rebuilds, from the submodules, the namespace the old eager
  ``__init__`` produced, so every name is also checked for identity.
* Subprocesses check what a fresh ``import pycardano`` loads.
"""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

FIXTURE = Path(__file__).parent.parent / "resources" / "lazy_import_surface.json"

# The old pycardano/__init__.py star-imported these, in this order.
_OLD_ORDER = [
    "address",
    "backend",
    "certificate",
    "change",
    "cip",
    "coinselection",
    "crypto",
    "exception",
    "governance",
    "hash",
    "key",
    "metadata",
    "nativescript",
    "network",
    "plutus",
    "pool_params",
    "serialization",
    "transaction",
    "txbuilder",
    "update",
    "utils",
    "witness",
]
# The old pycardano/backend/__init__.py star-imported these, in this order;
# ``kupo`` was an attribute too, because the Ogmios backends import it.
_OLD_BACKEND_ORDER = ["base", "blockfrost", "cardano_cli", "ogmios_v5", "ogmios_v6"]
_BACKEND_SUBMODULES = _OLD_BACKEND_ORDER + ["kupo"]

# Third-party packages only the lazily loaded modules need.
_HEAVY = [
    "blockfrost",
    "cose",
    "docker",
    "ogmios",
    "pydantic",
    "requests",
    "websocket",
    "websockets",
]
_LAZY_SUBMODULES = [
    "pycardano.backend.blockfrost",
    "pycardano.backend.cardano_cli",
    "pycardano.backend.kupo",
    "pycardano.backend.ogmios_v5",
    "pycardano.backend.ogmios_v6",
    "pycardano.change",
    "pycardano.cip",
    "pycardano.coinselection",
    "pycardano.txbuilder",
]


def _is_dunder(name: str) -> bool:
    return name.startswith("__") and name.endswith("__")


def _describe(obj) -> dict:
    if isinstance(obj, types.ModuleType):
        return {"kind": "module", "name": obj.__name__}
    return {
        "kind": "object",
        "module": getattr(obj, "__module__", None),
        "qualname": getattr(obj, "__qualname__", None),
    }


def _surface(module) -> dict:
    """What a caller sees of ``module``: dir() (dunders left out, they vary
    with the Python version), the names ``import *`` binds, and each object."""
    names = [n for n in dir(module) if not _is_dunder(n)]
    if hasattr(module, "__all__"):
        star = sorted(module.__all__)
    else:
        star = sorted(n for n in dir(module) if not n.startswith("_"))
    return {
        "dir": names,
        "star": star,
        "objects": {n: _describe(getattr(module, n)) for n in names},
    }


def _star_names(module) -> list:
    if hasattr(module, "__all__"):
        return list(module.__all__)
    return [n for n in dir(module) if not n.startswith("_")]


def _old_backend_namespace() -> dict:
    ns = {
        sub: importlib.import_module(f"pycardano.backend.{sub}")
        for sub in _BACKEND_SUBMODULES
    }
    for sub in _OLD_BACKEND_ORDER:
        module = ns[sub]
        for name in _star_names(module):
            ns[name] = getattr(module, name)
    return ns


def _old_namespace() -> dict:
    """The public namespace the old eager ``pycardano/__init__.py`` built."""
    ns: dict = {}
    for sub in _OLD_ORDER:
        if sub == "backend":
            ns.update(_old_backend_namespace())
            continue
        module = importlib.import_module(f"pycardano.{sub}")
        for name in _star_names(module):
            ns[name] = getattr(module, name)
    return ns


@pytest.fixture(scope="module")
def baseline() -> dict:
    return json.loads(FIXTURE.read_text())


def _run(code: str) -> str:
    out = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", code],
        check=True,
        capture_output=True,
        text=True,
    )
    return out.stdout


@pytest.mark.parametrize("package", ["pycardano", "pycardano.backend"])
def test_every_name_resolves_to_the_same_object(baseline, package):
    """(a) Every baseline name resolves, to an object with the same
    ``__module__`` and ``__qualname__`` (or the same module)."""
    module = importlib.import_module(package)
    for name, expected in baseline[package]["objects"].items():
        obj = getattr(module, name)
        actual = _describe(obj)
        if expected["kind"] == "module" or str(expected["module"]).startswith(
            "pycardano"
        ):
            assert actual == expected, name
        else:
            # Re-exported third-party, stdlib or constant objects: their
            # metadata varies with the Python version, so check presence here
            # and identity in the next test.
            assert actual["kind"] == "object", name


@pytest.mark.parametrize("package", ["pycardano", "pycardano.backend"])
def test_names_are_identical_to_the_old_eager_namespace(package):
    """(a) Identity against the namespace the old star imports built."""
    module = importlib.import_module(package)
    old = (
        _old_backend_namespace() if package == "pycardano.backend" else _old_namespace()
    )
    for name, value in old.items():
        assert getattr(module, name) is value, name
    for name in dir(module):
        if _is_dunder(name) or name in old:
            continue
        # Names that were attributes but never star-exported: submodules.
        assert getattr(module, name) is sys.modules[f"{package}.{name}"], name


@pytest.mark.parametrize("package", ["pycardano", "pycardano.backend"])
def test_star_import_binds_every_old_name(baseline, package):
    """(b) ``from package import *`` into a fresh namespace binds every name it
    used to, and no other."""
    ns: dict = {}
    exec(f"from {package} import *", ns)
    ns.pop("__builtins__", None)
    assert sorted(ns) == baseline[package]["star"]
    module = importlib.import_module(package)
    for name, value in ns.items():
        assert value is getattr(module, name), name


@pytest.mark.parametrize("package", ["pycardano", "pycardano.backend"])
def test_dir_matches_baseline(baseline, package):
    """(d) dir() lists the same names, after everything has been loaded."""
    module = importlib.import_module(package)
    names = [n for n in dir(module) if not _is_dunder(n)]
    assert names == baseline[package]["dir"]
    # No helper dunders leak: dir() shows the dunders any package shows.
    plain = {n for n in dir(importlib.import_module("pycardano.crypto"))}
    assert {n for n in dir(module) if _is_dunder(n)} == {
        n for n in plain if _is_dunder(n)
    }


def test_fresh_import_surface_matches_baseline(baseline):
    """(d) dir() and ``__all__`` match before anything is loaded lazily, and
    asking for them loads nothing."""
    out = _run(
        "import json, sys, pycardano, pycardano.backend\n"
        "mods = set(sys.modules)\n"
        "res = {p: {'dir': [n for n in dir(sys.modules[p])"
        " if not (n.startswith('__') and n.endswith('__'))],"
        " 'star': sorted(sys.modules[p].__all__)}"
        " for p in ('pycardano', 'pycardano.backend')}\n"
        "res['loaded'] = sorted(set(sys.modules) - mods)\n"
        "print(json.dumps(res))\n"
    )
    res = json.loads(out)
    for package in ("pycardano", "pycardano.backend"):
        assert res[package]["dir"] == baseline[package]["dir"]
        assert res[package]["star"] == baseline[package]["star"]
    assert res["loaded"] == []


def test_import_pycardano_does_not_load_backends():
    """(c) A fresh ``import pycardano`` loads none of the heavy backend
    dependencies, and none of the lazily loaded submodules."""
    out = _run(
        "import json, sys, pycardano\n"
        f"print(json.dumps(sorted(m for m in {_HEAVY + _LAZY_SUBMODULES!r}"
        " if m in sys.modules)))\n"
    )
    assert json.loads(out) == []


@pytest.mark.parametrize(
    "attribute, loads",
    [
        (
            "OgmiosV6ChainContext",
            [
                "ogmios",
                "pydantic",
                "requests",
                "websockets",
                "pycardano.backend.ogmios_v6",
            ],
        ),
        ("OgmiosV5ChainContext", ["websocket", "pycardano.backend.ogmios_v5"]),
        ("BlockFrostChainContext", ["blockfrost", "pycardano.backend.blockfrost"]),
        ("CardanoCliChainContext", ["docker", "pycardano.backend.cardano_cli"]),
        ("TransactionBuilder", ["pycardano.txbuilder"]),
        ("CIP68Datum", ["pycardano.cip"]),
        ("cip", ["cose", "pycardano.cip"]),
        ("txbuilder", ["pycardano.txbuilder"]),
        ("LargestFirstSelector", ["pycardano.coinselection"]),
        ("SplitByPolicyChange", ["pycardano.change"]),
    ],
)
def test_first_access_loads_the_backend(attribute, loads):
    """(c) Accessing a lazy name loads its module and dependencies, and the
    submodule is an attribute of its package afterwards, as before."""
    out = _run(
        "import json, sys, pycardano\n"
        f"obj = pycardano.{attribute}\n"
        f"loaded = [m for m in {loads!r} if m in sys.modules]\n"
        "subs = all(getattr(sys.modules[m.rpartition('.')[0]], m.rpartition('.')[2])"
        " is sys.modules[m] for m in loaded if m.startswith('pycardano.'))\n"
        "print(json.dumps([loaded, subs]))\n"
    )
    loaded, subs = json.loads(out)
    assert loaded == loads
    assert subs


def test_backend_attribute_access_and_from_import():
    """``pycardano.backend.ogmios_v6`` and ``from pycardano.backend import X``
    work without importing the submodule first."""
    out = _run(
        "import json, sys, pycardano\n"
        "m = pycardano.backend.ogmios_v6\n"
        "from pycardano.backend import BlockFrostChainContext as B\n"
        "from pycardano import KupoOgmiosV6ChainContext as K\n"
        "print(json.dumps([m is sys.modules['pycardano.backend.ogmios_v6'],"
        " B.__module__, K.__module__]))\n"
    )
    assert json.loads(out) == [
        True,
        "pycardano.backend.blockfrost",
        "pycardano.backend.ogmios_v6",
    ]


def test_unknown_attribute_raises_attribute_error():
    import pycardano
    import pycardano.backend

    with pytest.raises(AttributeError):
        pycardano.NoSuchName  # noqa: B018
    with pytest.raises(AttributeError):
        pycardano.backend.NoSuchName  # noqa: B018
    assert not hasattr(pycardano, "NoSuchName")


def test_package_docstrings_unchanged():
    """The packages had no docstring before, so ``__doc__`` stays None."""
    import pycardano
    import pycardano.backend

    assert pycardano.__doc__ is None
    assert pycardano.backend.__doc__ is None


_STATIC_USE = """
from typing import Dict, Union

import pycardano
import pycardano.backend
from pycardano import *
from pycardano.backend import OgmiosV6ChainContext as O6


def use(
    builder: pycardano.TransactionBuilder,
    selector: LargestFirstSelector,
    ogmios: O6,
    blockfrost: pycardano.BlockFrostChainContext,
    cli: pycardano.backend.CardanoCliChainContext,
    change: SplitByPolicyChange,
) -> Transaction:
    selectors: list[UTxOSelector] = [selector, RandomImproveMultiAsset()]
    contexts: list[ChainContext] = [ogmios, blockfrost, cli]
    strategy: ChangeStrategy = change
    datum: CIP68Datum = pycardano.cip.cip68.CIP68Datum(
        metadata={}, version=1, extra=Unit()
    )
    signed: Union[str, Dict] = sign("m", PaymentSigningKey.generate())
    builder.add_input_address(Address.from_primitive("addr"))
    return builder.build_and_sign([], change_address=Address.from_primitive("a"))
"""


def test_static_type_checkers_see_the_lazy_names(tmp_path):
    """Type checkers and IDEs do not run ``__getattr__``. They must still see
    every lazily loaded name with its real type, as they did through the old
    star imports, and ``from pycardano import *`` must still bind them."""
    pytest.importorskip("mypy")
    snippet = tmp_path / "static_use.py"
    snippet.write_text(_STATIC_USE)
    out = subprocess.run(
        [
            sys.executable,
            "-m",
            "mypy",
            "--no-incremental",
            "--follow-imports=silent",
            "--cache-dir",
            str(tmp_path / "mypy-cache"),
            str(snippet),
        ],
        cwd=Path(__file__).parent.parent.parent,
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stdout + out.stderr


if __name__ == "__main__":
    import pycardano
    import pycardano.backend

    json.dump(
        {
            "pycardano": _surface(pycardano),
            "pycardano.backend": _surface(pycardano.backend),
        },
        sys.stdout,
        indent=1,
        sort_keys=True,
    )
    sys.stdout.write("\n")
