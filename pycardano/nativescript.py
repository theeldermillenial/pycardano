"""Cardano native script"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, List, Type, Union, cast

from nacl.encoding import RawEncoder
from nacl.hash import blake2b

from pycardano._strict import (
    SUM,
    decoding_cbor,
    decoding_protocol_version,
    era_name,
    invalid_key,
    size_mismatch,
)
from pycardano.exception import DeserializeException
from pycardano.hash import SCRIPT_HASH_SIZE, ScriptHash, VerificationKeyHash
from pycardano.serialization import (
    ArrayCBORSerializable,
    IndefiniteList,
    Primitive,
    _array_arity,
    limit_primitive_type,
    list_hook,
)
from pycardano.types import JsonDict

__all__ = [
    "NativeScript",
    "ScriptPubkey",
    "ScriptAll",
    "ScriptAny",
    "ScriptNofK",
    "InvalidBefore",
    "InvalidHereAfter",
]


@dataclass
class NativeScript(ArrayCBORSerializable):
    """A native script (``Timelock``, cardano-ledger-allegra ``Scripts.hs``).

    A decoded native script keeps its original bytes (``Timelock`` is ``MemoBytes``,
    ``Scripts.hs:267``), and its hash is taken over them (``hashScript``,
    cardano-ledger-core ``Core.hs:615``).
    """

    json_tag: ClassVar[str]
    json_field: ClassVar[str]

    _MEMOIZE: ClassVar[bool] = True

    @classmethod
    @limit_primitive_type(list, tuple, IndefiniteList)
    def from_primitive(
        cls: Type[NativeScript], value: Union[list, tuple, IndefiniteList]
    ) -> Union[
        ScriptPubkey, ScriptAll, ScriptAny, ScriptNofK, InvalidBefore, InvalidHereAfter
    ]:
        script_type = value[0] if value else None
        script_cls = (
            _SCRIPT_TYPES.get(script_type) if type(script_type) is int else None
        )
        if script_cls is None:
            if decoding_cbor() and type(script_type) is int:
                if decoding_protocol_version() < 3:
                    raise invalid_key(
                        "(Annotator (MultiSigRaw ShelleyEra))", script_type
                    )
                raise invalid_key(
                    f"(Annotator (TimelockRaw * {era_name()}))", script_type
                )
            raise DeserializeException(f"Unknown script type indicator: {script_type}")
        base: Any = super(NativeScript, script_cls)
        if not decoding_cbor():
            return base.from_primitive(value[1:])
        # ``Summands "TimelockRaw"`` (cardano-ledger-allegra ``Scripts.hs:246-259``)
        # and, for Shelley, ``decodeRecordSum "MultiSig"`` (cardano-ledger-shelley
        # ``Scripts.hs:271-285``): a definite or an indefinite array; the tag, its
        # fields, then the size. Shelley's ``MultiSig`` has no time locks: tags 4
        # and 5 are unknown keys there.
        if decoding_protocol_version() < 3:
            if cast(int, script_type) > ScriptNofK._TYPE:
                raise invalid_key("(Annotator (MultiSigRaw ShelleyEra))", script_type)
            name = "MultiSig"
        else:
            name = "TimelockRaw"
        size = 1 + _array_arity(script_cls)[1]
        if len(value) < size:
            size_mismatch(SUM, name, value, size)
        script = base.from_primitive(list(value[1:size]))
        size_mismatch(SUM, name, value, size)
        return script

    def hash(self) -> ScriptHash:
        cbor_bytes = cast(bytes, self.to_cbor())
        return ScriptHash(
            blake2b(bytes(1) + cbor_bytes, SCRIPT_HASH_SIZE, encoder=RawEncoder)
        )

    @classmethod
    def from_dict(
        cls: Type[NativeScript], script_json: JsonDict
    ) -> Union[
        ScriptPubkey, ScriptAll, ScriptAny, ScriptNofK, InvalidBefore, InvalidHereAfter
    ]:
        """Parse a standard native script dictionary (potentially parsed from a JSON file)."""
        script_primitive = cls._script_json_to_primitive(script_json)
        return cls.from_primitive(script_primitive)

    @classmethod
    def _script_json_to_primitive(
        cls: Type[NativeScript], script_json: JsonDict
    ) -> List[Primitive]:
        """Serialize a standard JSON native script into a primitive array"""
        script_type: str = script_json["type"]
        native_script: List[Primitive] = [JSON_TAG_TO_INT[script_type]]

        for key, value in script_json.items():
            if key == "type":
                continue
            elif key == "scripts":
                native_script.append(cls._script_jsons_to_primitive(value))
            else:
                native_script.append(value)
        return native_script

    @classmethod
    def _script_jsons_to_primitive(
        cls: Type[NativeScript], script_jsons: List[JsonDict]
    ) -> List[List[Primitive]]:
        """Parse a list of JSON scripts into a list of primitive arrays"""
        native_script = [cls._script_json_to_primitive(i) for i in script_jsons]
        return native_script

    def to_dict(self) -> JsonDict:
        """Export to standard native script dictionary (potentially to dump to a JSON file)."""
        script: JsonDict = {}
        for name, value in self.__dict__.items():
            if name == "_cbor_memo":
                continue
            script["type"] = self.json_tag

            if isinstance(value, list):
                script["scripts"] = [i.to_dict() for i in value]
            elif isinstance(value, int):
                script[self.json_field] = value
            else:
                script[self.json_field] = str(value)

        return script


@dataclass
class ScriptPubkey(NativeScript):
    json_tag: ClassVar[str] = "sig"
    json_field: ClassVar[str] = "keyHash"
    _TYPE: int = field(default=0, init=False)

    key_hash: VerificationKeyHash


@dataclass
class ScriptAll(NativeScript):
    json_tag: ClassVar[str] = "all"
    json_field: ClassVar[str] = "scripts"
    _TYPE: int = field(default=1, init=False)

    native_scripts: List[
        Union[
            ScriptPubkey,
            ScriptAll,
            ScriptAny,
            ScriptNofK,
            InvalidBefore,
            InvalidHereAfter,
        ]
    ] = field(metadata={"object_hook": list_hook(NativeScript)})


@dataclass
class ScriptAny(NativeScript):
    json_tag: ClassVar[str] = "any"
    json_field: ClassVar[str] = "scripts"
    _TYPE: int = field(default=2, init=False)

    native_scripts: List[
        Union[
            ScriptPubkey,
            ScriptAll,
            ScriptAny,
            ScriptNofK,
            InvalidBefore,
            InvalidHereAfter,
        ]
    ] = field(metadata={"object_hook": list_hook(NativeScript)})


@dataclass
class ScriptNofK(NativeScript):
    json_tag: ClassVar[str] = "atLeast"
    json_field: ClassVar[str] = "required"
    _TYPE: int = field(default=3, init=False)

    n: int

    native_scripts: List[
        Union[
            ScriptPubkey,
            ScriptAll,
            ScriptAny,
            ScriptNofK,
            InvalidBefore,
            InvalidHereAfter,
        ]
    ] = field(metadata={"object_hook": list_hook(NativeScript)})


@dataclass
class InvalidBefore(NativeScript):
    json_tag: ClassVar[str] = "after"
    json_field: ClassVar[str] = "slot"
    _TYPE: int = field(default=4, init=False)

    before: int


@dataclass
class InvalidHereAfter(NativeScript):
    json_tag: ClassVar[str] = "before"
    json_field: ClassVar[str] = "slot"
    _TYPE: int = field(default=5, init=False)

    after: int


_SCRIPT_TYPES = {
    c._TYPE: c  # type: ignore[attr-defined]
    for c in (
        ScriptPubkey,
        ScriptAll,
        ScriptAny,
        ScriptNofK,
        InvalidBefore,
        InvalidHereAfter,
    )
}

JSON_TAG_TO_INT = {
    ScriptPubkey.json_tag: ScriptPubkey._TYPE,
    ScriptAll.json_tag: ScriptAll._TYPE,
    ScriptAny.json_tag: ScriptAny._TYPE,
    ScriptNofK.json_tag: ScriptNofK._TYPE,
    InvalidBefore.json_tag: InvalidBefore._TYPE,
    InvalidHereAfter.json_tag: InvalidHereAfter._TYPE,
}
