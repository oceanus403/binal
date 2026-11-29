"""Typed model parameters (``params=``) and the ``Args`` that pass them."""

from typing import Annotated, Any

import pytest

from binal import (
    Args,
    Array,
    BinaryModel,
    Ref,
    SchemaError,
    Sized,
    UInt8,
    UInt16,
    UInt32,
    host_parts,
)


class Chunk(BinaryModel, params={"size": int}):
    body: Annotated[bytes, Sized("size")]


class Row(BinaryModel, params={"n": int}):
    values: Annotated[list[UInt8], Array("n")]


class File(BinaryModel):
    size: UInt16
    chunk: Annotated[Chunk, Args(size="size")]
    rows: Annotated[list[Annotated[Row, Args(n=2)]], Array(2)]
    far: Annotated[Row, Ref(UInt32), Args(n="size")]


def test_args_pass_parameters_to_nested_models_elements_and_ref_targets():
    f = File(
        size=3, chunk=Chunk(b"xyz"), rows=[Row([1, 2]), Row([3, 4])], far=Row([7, 8, 9])
    )
    data = f.encode()
    assert data == bytes.fromhex("0003 78797a 0102 0304 0000000d 070809")
    assert File.decode(data) == f
    # Names and literals are schema: nothing is left to Python.
    assert host_parts(File) == ()


def test_a_model_with_parameters_is_used_inside_a_model_that_passes_them():
    with pytest.raises(SchemaError, match="takes the parameters size"):
        Chunk.decode(b"abc")
    with pytest.raises(SchemaError, match="takes the parameters size"):
        Chunk(b"abc").encode()


def _model(annotation: Any, **namespace: Any) -> None:
    type("Bad", (BinaryModel,), {"__annotations__": {"x": annotation}, **namespace})


@pytest.mark.parametrize(
    ("annotation", "message"),
    [
        (Chunk, "takes the parameters size"),
        (Annotated[Chunk, Args(size=1, extra=2)], "no parameter extra"),
        (Annotated[Chunk, Args(size=b"1")], "is not of type int"),
        (Annotated[bytes, Sized(1), Args(size=1)], "Args applies to a nested model"),
        (Annotated[Chunk | Row, Args(size=1)], "takes parameters"),
    ],
)
def test_args_must_match_the_parameters(annotation, message):
    with pytest.raises(SchemaError, match=message):
        _model(annotation)


def test_parameter_declarations_are_checked():
    with pytest.raises(SchemaError, match="int, bool, bytes, or str"):

        class BadKind(BinaryModel, params={"n": float}):
            x: UInt8

    with pytest.raises(SchemaError, match="both a parameter and a field"):

        class Clash(BinaryModel, params={"x": int}):
            x: UInt8
