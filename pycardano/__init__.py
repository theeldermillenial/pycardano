# flake8: noqa
# The core modules are imported eagerly. The chain-context backends, the CIP
# helpers, the transaction builder and its change and coin-selection strategies
# are loaded on first attribute access instead (PEP 562 module ``__getattr__``),
# because they pull in heavy third-party packages that code which only builds,
# signs or decodes transactions never uses.
#
# The public API is unchanged: every name this package exported before is still
# exported and resolves to the same object (``pycardano.TransactionBuilder``,
# ``from pycardano import OgmiosV6ChainContext``, ``from pycardano import *``,
# ``pycardano.cip``, ``pycardano.txbuilder``), and ``dir(pycardano)`` lists the
# same names. ``test/pycardano/test_lazy_imports.py`` pins this against a
# snapshot of the surface taken before the change.
# (The text lives in a comment, not a docstring, so __doc__ stays None as before.)

import typing as _typing
from importlib import import_module as _import_module

from . import backend
from .address import *
from .backend import base
from .backend.base import *

if _typing.TYPE_CHECKING:
    # Static type checkers and IDEs do not run ``__getattr__`` below, so they
    # are shown the old star imports, in the old order. Nothing here runs.
    from .backend import *

from .certificate import *

if _typing.TYPE_CHECKING:
    from .change import *
    from .cip import *
    from .coinselection import *

from .crypto import *
from .exception import *
from .governance import *
from .hash import *
from .key import *
from .metadata import *
from .nativescript import *
from .network import *
from .plutus import *
from .pool_params import *
from .serialization import *
from .transaction import *

if _typing.TYPE_CHECKING:
    from .txbuilder import *

from .update import *
from .utils import *
from .witness import *

# name -> where it is resolved from on first access. A value that ends with the
# name itself (``"pycardano.cip"`` for ``cip``) is a submodule; anything else is
# an attribute of that module.
_LAZY = {
    # Concrete chain contexts, through pycardano.backend's own lazy loader.
    **dict.fromkeys(
        (
            "blockfrost",
            "BlockFrostChainContext",
            "cardano_cli",
            "CardanoCliChainContext",
            "CardanoCliNetwork",
            "DockerConfig",
            "kupo",
            "ogmios_v5",
            "OgmiosChainContext",
            "OgmiosV5ChainContext",
            "KupoOgmiosV5ChainContext",
            "ogmios_v6",
            "OgmiosV6ChainContext",
            "KupoOgmiosV6ChainContext",
        ),
        "pycardano.backend",
    ),
    "change": "pycardano.change",
    "ChangeStrategy": "pycardano.change",
    "SplitByPolicyChange": "pycardano.change",
    "cip": "pycardano.cip",
    # The CIP modules have no __all__, so ``from .cip import *`` used to export
    # everything they import as well (typing helpers, crc8, ...). Those names
    # stay exported, from the same place.
    **dict.fromkeys(
        (
            "Any",
            "CBORTag",
            "CIP102RoyaltyTokenName",
            "CIP67TokenName",
            "CIP68Datum",
            "CIP68ReferenceNFTName",
            "CIP68TokenName",
            "CIP68UserFTMetadata",
            "CIP68UserFTName",
            "CIP68UserNFTFile",
            "CIP68UserNFTMetadata",
            "CIP68UserNFTName",
            "CIP68UserRFTMetadata",
            "CIP68UserRFTName",
            "Dict",
            "InvalidCIP102Token",
            "InvalidCIP67Token",
            "InvalidCIP68ReferenceNFT",
            "List",
            "Optional",
            "ROYALTY_TOKEN_LABEL",
            "ROYALTY_TOKEN_PAYLOAD",
            "RawEncoder",
            "Required",
            "RoyaltyInfo",
            "RoyaltyRecipient",
            "RoyaltyRecipientNoMinFee",
            "RoyaltyRecipientSomeMinFee",
            "TypedDict",
            "Union",
            "blake2b",
            "calculate_royalty",
            "cip102",
            "cip14",
            "cip67",
            "cip68",
            "cip8",
            "crc8",
            "dataclass",
            "encode",
            "encode_asset",
            "fee_from_chain",
            "fee_to_chain",
            "math",
            "sign",
            "verify",
        ),
        "pycardano.cip",
    ),
    "coinselection": "pycardano.coinselection",
    "LargestFirstSelector": "pycardano.coinselection",
    "RandomImproveMultiAsset": "pycardano.coinselection",
    "UTxOSelector": "pycardano.coinselection",
    "txbuilder": "pycardano.txbuilder",
    "TransactionBuilder": "pycardano.txbuilder",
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

# There was no __all__ before, so ``from pycardano import *`` exported every
# public name in the namespace; __all__ keeps exactly that set at run time.
# Type checkers cannot evaluate it, and a computed __all__ makes them export
# nothing on a star import, so they are left without one, as before.
if not _typing.TYPE_CHECKING:
    __all__ = sorted({n for n in globals() if not n.startswith("_")} | set(_LAZY))


def __getattr__(name: str) -> object:
    try:
        source = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    module = _import_module(source)
    value = module if source == f"{__name__}.{name}" else getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list:
    return sorted((set(globals()) | set(_LAZY)) - _HIDDEN)
