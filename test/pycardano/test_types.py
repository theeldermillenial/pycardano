import typeguard

from pycardano.types import check_type, typechecked


def test_types(monkeypatch):
    monkeypatch.setenv("PYCARDANO_NO_TYPE_CHECK", "true")

    assert typeguard.typechecked != typechecked
    assert typeguard.check_type != check_type

    @typechecked
    def func1():
        pass

    @typechecked()
    def func2():
        pass

    check_type()


def test_typeguard_ignore_is_honoured_on_a_typechecked_class():
    # vibe-node pycardano audit, fix #14: typeguard instruments every annotated
    # method of a decorated class; methods marked @typeguard_ignore stay plain.
    import pytest

    @typechecked
    class Checked:
        def checked(self) -> int:
            return "not an int"  # type: ignore[return-value]

        @typeguard.typeguard_ignore
        def ignored(self) -> int:
            return "not an int"  # type: ignore[return-value]

    with pytest.raises(typeguard.TypeCheckError):
        Checked().checked()
    assert Checked().ignored() == "not an int"


def test_decode_hot_path_is_not_typeguard_instrumented():
    from pycardano.serialization import CBORSerializable

    assert getattr(CBORSerializable.to_primitive, "__no_type_check__", False)
    assert getattr(CBORSerializable.from_cbor.__func__, "__no_type_check__", False)
