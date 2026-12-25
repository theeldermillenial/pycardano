"""
Pool parameters for stake pool registration certificate.
"""

from __future__ import annotations

import socket
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, List, Optional, Type, Union

from pycardano._strict import (
    RECORD,
    SUM,
    check_arity,
    check_bytes,
    check_tag,
    decoding_cbor,
    dns_name,
    invalid_key,
    optional_word_hook,
    reward_account,
    size_mismatch,
    unit_interval,
    url,
    word16,
    word64,
    word_hook,
)
from pycardano.crypto.bech32 import bech32_decode, decode, encode
from pycardano.exception import DecodingException, DeserializeException
from pycardano.hash import (
    PoolKeyHash,
    PoolMetadataHash,
    RewardAccountHash,
    VerificationKeyHash,
    VrfKeyHash,
)
from pycardano.serialization import (
    SET,
    ArrayCBORSerializable,
    CBORSerializable,
    IndefiniteList,
    OrderedSet,
    _lazy_field_handler,
    limit_primitive_type,
    set_field_hook,
)

__all__ = [
    "PoolId",
    "PoolMetadata",
    "PoolOperator",
    "PoolParams",
    "Relay",
    "SingleHostAddr",
    "SingleHostName",
    "MultiHostName",
    "is_bech32_cardano_pool_id",
]


def is_bech32_cardano_pool_id(pool_id: str) -> bool:
    """Check if a string is a valid Cardano stake pool ID in bech32 format."""
    if pool_id is None or not pool_id.startswith("pool"):
        return False
    return bech32_decode(pool_id) != (None, None, None)


@dataclass(frozen=True)
class PoolId(CBORSerializable):
    value: str

    def __post_init__(self):
        if not is_bech32_cardano_pool_id(self.value):
            raise ValueError(
                "Invalid PoolId format. The PoolId should be a valid Cardano stake pool ID in bech32 format."
            )

    def __str__(self):
        return self.value

    def __repr__(self):
        return self.value

    def to_primitive(self) -> str:
        return self.value

    @classmethod
    @limit_primitive_type(str)
    def from_primitive(cls: Type[PoolId], value: str) -> PoolId:
        return cls(value)


# Port is a Word16 (cardano-ledger-core StakePool.hs; "expected word16").
_PORT = optional_word_hook(word16, "Port")


def _relay_size(values: Any, size: int, before: bool = False) -> None:
    """``decodeRecordSum "StakePoolRelay"`` (cardano-ledger-core
    ``StakePool.hs:443-458``): a definite or an indefinite array; the tag, its fields,
    then the size. ``before`` refuses an array too short to hold the fields."""
    if not decoding_cbor():
        check_arity("StakePoolRelay", values, size)
    elif not before or len(values) < size:
        size_mismatch(SUM, "StakePoolRelay", values, size)


@dataclass(repr=False)
class SingleHostAddr(ArrayCBORSerializable):
    _CODE: int = field(init=False, default=0)

    port: Optional[int]
    ipv4: Optional[Union[str, bytes]]
    ipv6: Optional[Union[str, bytes]]

    def __init__(
        self,
        port: Optional[int] = None,
        ipv4: Optional[Union[str, bytes]] = None,
        ipv6: Optional[Union[str, bytes]] = None,
    ):
        super().__init__()

        self._CODE = 0
        self.port = port

        self.ipv4 = self.bytes_to_ipv4(ipv4)
        self.ipv6 = self.bytes_to_ipv6(ipv6)

    @staticmethod
    def ipv4_to_bytes(ip_address: Optional[str | bytes] = None) -> bytes | None:
        """
        Convert IPv4 address to bytes format.
        Args:
            ip_address: The IPv4 address in human-readable format.

        Returns:
            bytes: IPv4 address in bytes format.
        """
        if isinstance(ip_address, str):
            return socket.inet_aton(ip_address)
        elif isinstance(ip_address, bytes):
            return ip_address
        else:
            return None

    @staticmethod
    def ipv6_to_bytes(ip_address: Optional[str | bytes] = None) -> bytes | None:
        """
        Convert IPv6 address to bytes format.
        Args:
            ip_address: The IPv6 address in human-readable format.

        Returns:
            The IPv6 address in bytes format.
        """
        if isinstance(ip_address, str):
            return socket.inet_pton(socket.AF_INET6, ip_address)
        elif isinstance(ip_address, bytes):
            return ip_address
        else:
            return None

    @staticmethod
    def bytes_to_ipv4(bytes_ip_address: Optional[str | bytes] = None) -> str | None:
        """
        Convert IPv4 address in bytes to human-readable format.
        Args:
            bytes_ip_address: The IPv4 address in bytes format.
        Returns:
            The IPv4 address in human-readable format.
        """
        if isinstance(bytes_ip_address, str):
            return bytes_ip_address
        elif isinstance(bytes_ip_address, bytes):
            return socket.inet_ntoa(bytes_ip_address)
        else:
            return None

    @staticmethod
    def bytes_to_ipv6(bytes_ip_address: Optional[str | bytes] = None) -> str | None:
        """
        Convert IPv6 address in bytes to human-readable format.
        Args:
            bytes_ip_address: The IPv6 address in bytes format.
        Returns:
            The IPv6 address in human-readable format.
        """
        if isinstance(bytes_ip_address, str):
            return bytes_ip_address
        elif isinstance(bytes_ip_address, bytes):
            return socket.inet_ntop(socket.AF_INET6, bytes_ip_address)
        else:
            return None

    def to_primitive(self) -> list:
        return [
            self._CODE,
            self.port,
            self.ipv4_to_bytes(self.ipv4),
            self.ipv6_to_bytes(self.ipv6),
        ]

    @classmethod
    @limit_primitive_type(list, tuple, IndefiniteList)
    def from_primitive(
        cls: Type[SingleHostAddr], values: Union[list, tuple, IndefiniteList]
    ) -> SingleHostAddr:
        if values and check_tag("SingleHostAddr", values[0]) == 0:
            _relay_size(values, 4, before=True)
            # ``decodeIPv4``/``decodeIPv6``: exactly 4 and 16 bytes when present.
            for name, ip, size in (("ipv4", values[2], 4), ("ipv6", values[3], 16)):
                if ip is not None:
                    check_bytes(f"SingleHostAddr {name}", ip, size)
            relay = cls(
                port=_PORT(values[1]),
                ipv4=values[2],
                ipv6=values[3],
            )
            _relay_size(values, 4)
            return relay
        else:
            raise DeserializeException(f"Invalid SingleHostAddr type {values[0]}")


@dataclass(repr=False)
class SingleHostName(ArrayCBORSerializable):
    _CODE: int = field(init=False, default=1)

    port: Optional[int]
    dns_name: Optional[str]

    def __post_init__(self):
        self._CODE = 1

    @classmethod
    @limit_primitive_type(list, tuple, IndefiniteList)
    def from_primitive(
        cls: Type[SingleHostName], values: Union[list, tuple, IndefiniteList]
    ) -> SingleHostName:
        if values and check_tag("SingleHostName", values[0]) == 1:
            _relay_size(values, 3, before=True)
            relay = cls(
                port=_PORT(values[1]),
                # ``DnsName``: text of at most 128 bytes (64 before version 9), never
                # null (cardano-ledger-core ``StakePool.hs:435-449``).
                dns_name=dns_name(values[2]),
            )
            _relay_size(values, 3)
            return relay
        else:
            raise DeserializeException(f"Invalid SingleHostName type {values[0]}")


@dataclass(repr=False)
class MultiHostName(ArrayCBORSerializable):
    _CODE: int = field(init=False, default=2)

    dns_name: Optional[str]

    def __post_init__(self):
        self._CODE = 2

    @classmethod
    @limit_primitive_type(list, tuple, IndefiniteList)
    def from_primitive(
        cls: Type[MultiHostName], values: Union[list, tuple, IndefiniteList]
    ) -> MultiHostName:
        if values and check_tag("MultiHostName", values[0]) == 2:
            _relay_size(values, 2, before=True)
            relay = cls(
                dns_name=dns_name(values[1]),
            )
            _relay_size(values, 2)
            return relay
        else:
            raise DeserializeException(f"Invalid MultiHostName type {values[0]}")


def _relay_unknown_key(cls, code: int) -> DeserializeException:
    # ``decodeRecordSum "StakePoolRelay"`` (cardano-ledger-core ``PoolParams.hs``):
    # a tag no relay has is ``invalidKey``.
    return invalid_key("StakePoolRelay", code)


for _relay in (SingleHostAddr, SingleHostName, MultiHostName):
    setattr(_relay, "_haskell_unknown_key", classmethod(_relay_unknown_key))

Relay = Union[SingleHostAddr, SingleHostName, MultiHostName]


def _decode_metadata_url(value: Any) -> Any:
    url(value, "PoolMetadata url")
    if not isinstance(value, str):
        raise DeserializeException(
            f"PoolMetadata url: expected a text string, got {type(value).__name__}"
        )
    return value


@dataclass(repr=False)
class PoolMetadata(ArrayCBORSerializable):
    """``PoolMetadata`` (cardano-ledger-core ``StakePool.hs:330-334,668-670``): a
    ``Url`` (at most 128 bytes, 64 before version 9) and a hash of any length,
    ``decodeRecordNamed "PoolMetadata" (const 2)``."""

    _HASKELL_DECODER = (RECORD, "PoolMetadata")

    url: str = field(metadata={"object_hook": _decode_metadata_url})
    pool_metadata_hash: PoolMetadataHash


def _decode_margin(value: Any) -> Fraction:
    # ``sppMargin :: UnitInterval``: a tag-30 rational in [0, 1].
    unit_interval(value, "PoolParams margin")
    if not isinstance(value, Fraction):
        raise DeserializeException(
            f"PoolParams margin: expected a rational, got {type(value).__name__}"
        )
    return value


def _decode_pool_reward_account(value: Any) -> RewardAccountHash:
    # ``sppAccountAddress :: AccountAddress`` (``fromCborAccountAddress``).
    return RewardAccountHash.from_primitive(reward_account(value))


_PoolOwners = Union[List[VerificationKeyHash], OrderedSet[VerificationKeyHash]]
_RELAYS_PLAN = _lazy_field_handler(Optional[List[Relay]])  # type: ignore[arg-type]


def _decode_relays(value: Any) -> Any:
    # ``sppRelays :: StrictSeq StakePoolRelay``: ``decodeStrictSeq``, a plain array
    # (definite or not), never null and never a tagged set.
    if decoding_cbor() and not isinstance(value, (list, tuple, IndefiniteList)):
        raise DeserializeException(
            f"PoolParams relays: expected an array, got {type(value).__name__}"
        )
    return _RELAYS_PLAN(value)


@dataclass(repr=False)
class PoolParams(ArrayCBORSerializable):
    """Stake pool parameters (``StakePoolParams``, cardano-ledger-core
    ``StakePool.hs:727-752``). On the CBOR decode path they are exactly nine fields:
    ``id`` is a pycardano extension and never part of the encoding."""

    operator: PoolKeyHash
    vrf_keyhash: VrfKeyHash
    pledge: int = field(metadata={"object_hook": word_hook(word64, "Pledge")})
    cost: int = field(metadata={"object_hook": word_hook(word64, "Cost")})
    margin: Fraction = field(metadata={"object_hook": _decode_margin})
    reward_account: RewardAccountHash = field(
        metadata={"object_hook": _decode_pool_reward_account}
    )
    # ``sppOwners :: Set (KeyHash ..)``: ``decodeSet``.
    pool_owners: _PoolOwners = field(
        metadata={"object_hook": set_field_hook("PoolParams: owners", _PoolOwners, SET)}
    )
    relays: Optional[List[Relay]] = field(
        default=None, metadata={"object_hook": _decode_relays}
    )
    pool_metadata: Optional[PoolMetadata] = None
    id: Optional[PoolId] = field(default=None, metadata={"optional": True})

    @classmethod
    @limit_primitive_type(list, tuple, IndefiniteList)
    def from_primitive(
        cls: Type[PoolParams], values: Union[list, tuple, IndefiniteList]
    ) -> PoolParams:
        if decoding_cbor():
            check_arity("StakePoolParams", values, 9)
        return super().from_primitive(values)


@dataclass(repr=False)
class PoolOperator(CBORSerializable):
    pool_key_hash: PoolKeyHash

    def __init__(self, pool_key_hash: PoolKeyHash):
        self.pool_key_hash = pool_key_hash

    def __repr__(self):
        return f"{self.encode()}"

    def __bytes__(self):
        return self.pool_key_hash.payload

    def encode(self) -> str:
        """Encode the pool key hash in Bech32 format.

        More info about Bech32 `here <https://github.com/bitcoin/bips/blob/master/bip-0173.mediawiki#Bech32>`_.

        Returns:
            str: Encoded pool key hash in Bech32.

        Examples:
            >>> pool_key_hash = PoolKeyHash(bytes.fromhex("cc30497f4ff962f4c1dca54cceefe39f86f1d7179668009f8eb71e59"))
            >>> pool_operator = PoolOperator(pool_key_hash=pool_key_hash)
            >>> print(pool_operator.encode())
            pool1escyjl60l930fswu54xvamlrn7r0r4chje5qp8uwku09j7x68x6
        """
        return encode("pool", self.pool_key_hash.payload)

    @classmethod
    def decode(cls, data: str) -> PoolOperator:
        """Decode a bech32 string into a pool operator object.

        Args:
            data (str): Bech32-encoded string.

        Returns:
            PoolOperator: Decoded pool operator.

        Raises:
            DecodingException: When the input string is not a valid Shelley address.

        Examples:
            >>> pool_operator = PoolOperator.decode("pool1escyjl60l930fswu54xvamlrn7r0r4chje5qp8uwku09j7x68x6")
            >>> pool_key_hash = PoolKeyHash(bytes.fromhex("cc30497f4ff962f4c1dca54cceefe39f86f1d7179668009f8eb71e59"))
            >>> assert pool_operator == PoolOperator(pool_key_hash)
        """
        return cls.from_primitive(data)

    def to_shallow_primitive(self) -> bytes:
        return self.pool_key_hash.to_primitive()

    @classmethod
    @limit_primitive_type(bytes, str)
    def from_primitive(
        cls: Type[PoolOperator], value: Union[bytes, str]
    ) -> PoolOperator:
        # Convert string to bytes
        if isinstance(value, str):
            # Check if bech32 poolid
            if value.startswith("pool"):
                value = bytes(decode(value))
            else:
                try:
                    value = bytes.fromhex(value)
                except Exception as e:
                    raise DecodingException(
                        f"Failed to decode pool id string: {e}"
                    ) from e
        return cls(PoolKeyHash.from_primitive(value))
