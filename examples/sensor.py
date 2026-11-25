"""Sensor data example: a count-prefixed array of floats."""

from typing import Annotated

from binal import Array, BinaryModel, Float32, UInt16


class SensorData(BinaryModel, byte_order="big"):
    samples: Annotated[list[Float32], Array(count_prefix=UInt16)]


def main() -> None:
    sensor = SensorData(samples=[1.5, 2.5, 3.5])
    data = sensor.encode()
    print(data.hex())
    print(SensorData.decode(data))


if __name__ == "__main__":
    main()
