import pytest
from hypothesis import given
from hypothesis import strategies as st

from binal import BinaryModel, UInt8, UInt16, UInt32


class Packet(BinaryModel, byte_order="big"):
    version: UInt8
    length: UInt16
    value: UInt32


@given(
    version=st.integers(min_value=0, max_value=255),
    length=st.integers(min_value=0, max_value=65535),
    value=st.integers(min_value=0, max_value=2**32 - 1),
)
def test_integer_round_trip_property(version, length, value):
    packet = Packet(version=version, length=length, value=value)
    assert Packet.decode(packet.encode()) == packet


@given(data=st.binary(min_size=0, max_size=16))
def test_decode_never_crashes_with_unstructured_error(data):
    # Decoding arbitrary bytes must raise a Binal error, never crash
    # with an unrelated exception type leaking internals.
    from binal.errors import BinalError

    try:
        Packet.decode(data)
    except BinalError:
        pass
    except Exception as exc:  # noqa: BLE001 - test guards against leaks
        pytest.fail(f"Unexpected exception type: {type(exc).__name__}: {exc}")
