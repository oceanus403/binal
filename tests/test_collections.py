from typing import Annotated

from binal import Array, BinaryModel, Float32, UInt16


def test_array_count_prefix():
    class SensorData(BinaryModel, byte_order="big"):
        samples: Annotated[list[Float32], Array(count_prefix=UInt16)]

    sensor = SensorData(samples=[1.5, 2.5, 3.5])
    assert SensorData.decode(sensor.encode()) == sensor


def test_array_fixed_count():
    class Matrix(BinaryModel, byte_order="big"):
        values: Annotated[list[Float32], Array(count=16)]

    matrix = Matrix(values=[float(i) for i in range(16)])
    assert len(matrix.encode()) == 64
    assert Matrix.decode(matrix.encode()) == matrix


def test_array_empty():
    class Data(BinaryModel, byte_order="big"):
        items: Annotated[list[Float32], Array(count_prefix=UInt16)]

    assert Data.decode(Data(items=[]).encode()) == Data(items=[])
