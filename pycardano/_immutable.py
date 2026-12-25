"""A mixin for immutable, slotted value classes.

Ledger values are immutable in Haskell, and these classes are used as dict keys and
set members, so assigning to them after construction is refused. A class may name in
``_MUTABLE`` the presentation-only attributes that stay settable (``id_format`` of
governance credentials and DReps): they take no part in equality, hashing or encoding.
"""

from typing import ClassVar, FrozenSet

__all__ = ["ImmutableValue"]

_set = object.__setattr__


class ImmutableValue:
    """Refuses attribute assignment and deletion, except the names in ``_MUTABLE``.

    Constructors set their slots with ``object.__setattr__``. ``copy.copy`` and
    ``copy.deepcopy`` return the value itself when nothing in it can change, and a new
    value built from ``__reduce__`` otherwise.
    """

    __slots__ = ()

    _MUTABLE: ClassVar[FrozenSet[str]] = frozenset()

    def __setattr__(self, name, value):
        if name in self._MUTABLE:
            _set(self, name, value)
            return
        raise AttributeError(f"{self.__class__.__name__} is immutable")

    def __delattr__(self, name):
        raise AttributeError(f"{self.__class__.__name__} is immutable")

    def __copy__(self):
        if not self._MUTABLE:
            return self
        constructor, args = self.__reduce__()[:2]
        return constructor(*args)

    def __deepcopy__(self, memo):
        return self.__copy__()
