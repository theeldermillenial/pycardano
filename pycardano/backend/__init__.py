# flake8: noqa
# :mod:`pycardano.backend.base` is imported eagerly, because the core modules
# (``pycardano.utils``, ``pycardano.txbuilder``, ...) need :class:`ChainContext`.
#
# The concrete backends pull in heavy third-party clients (``blockfrost``,
# ``docker``, ``websocket``, ``ogmios`` and through it ``pydantic``, ``requests``,
# ``websockets``), so they are loaded on first attribute access instead
# (PEP 562 module ``__getattr__``). Every name this package exported before is
# still exported: ``pycardano.backend.OgmiosV6ChainContext``,
# ``from pycardano.backend import BlockFrostChainContext``,
# ``from pycardano.backend import *`` and ``pycardano.backend.ogmios_v6`` all
# resolve to the same objects as before, and ``dir()`` lists the same names.
# (The text lives in a comment, not a docstring, so __doc__ stays None as before.)

import typing as _typing
from importlib import import_module as _import_module

from . import base
from .base import *

if _typing.TYPE_CHECKING:
    # Static type checkers and IDEs do not run ``__getattr__`` below, so they
    # are shown the old star imports. Nothing here runs.
    from .blockfrost import *
    from .cardano_cli import *
    from .ogmios_v5 import *
    from .ogmios_v6 import *

# name -> submodule that defines it. A submodule's own name maps to itself.
_LAZY = {
    "blockfrost": "blockfrost",
    "BlockFrostChainContext": "blockfrost",
    "cardano_cli": "cardano_cli",
    "CardanoCliChainContext": "cardano_cli",
    "CardanoCliNetwork": "cardano_cli",
    "DockerConfig": "cardano_cli",
    # ``kupo`` was an attribute of this package because the Ogmios backends
    # import it; it was never star-imported here.
    "kupo": "kupo",
    "ogmios_v5": "ogmios_v5",
    "OgmiosV5ChainContext": "ogmios_v5",
    "KupoOgmiosV5ChainContext": "ogmios_v5",
    "ogmios_v6": "ogmios_v6",
    "OgmiosV6ChainContext": "ogmios_v6",
    "OgmiosChainContext": "ogmios_v6",
    "KupoOgmiosV6ChainContext": "ogmios_v6",
}

_HIDDEN = frozenset(
    {
        "_import_module",
        "_typing",
        "_LAZY",
        "_HIDDEN",
        "__getattr__",
        "__dir__",
        "__all__",
    }
)

# There was no __all__ before, so ``from pycardano.backend import *`` exported
# every public name in the namespace; __all__ keeps exactly that set at run time.
# Type checkers cannot evaluate it, and a computed __all__ makes them export
# nothing on a star import, so they are left without one, as before.
if not _typing.TYPE_CHECKING:
    __all__ = sorted({n for n in globals() if not n.startswith("_")} | set(_LAZY))


def __getattr__(name: str) -> object:
    try:
        submodule = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    module = _import_module(f"{__name__}.{submodule}")
    value = module if name == submodule else getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list:
    return sorted((set(globals()) | set(_LAZY)) - _HIDDEN)
