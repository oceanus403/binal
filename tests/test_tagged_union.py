from enum import IntEnum
from typing import Annotated

from binal import (
    BinaryModel,
    EnumField,
    Float32,
    Prefixed,
    TaggedUnion,
    UInt8,
    UInt16,
)


class MessageType(IntEnum):
    TEXT = 1
    POSITION = 2


class TextMessage(BinaryModel, byte_order="big"):
    text: Annotated[str, Prefixed(UInt16, encoding="utf-8")]


class PositionMessage(BinaryModel, byte_order="big"):
    x: Float32
    y: Float32


class Message(BinaryModel, byte_order="big"):
    kind: Annotated[MessageType, EnumField(UInt8)]
    body: Annotated[
        TextMessage | PositionMessage,
        TaggedUnion(
            discriminator="kind",
            variants={
                MessageType.TEXT: TextMessage,
                MessageType.POSITION: PositionMessage,
            },
        ),
    ]


def test_tagged_union_text():
    msg = Message(kind=MessageType.TEXT, body=TextMessage(text="hi"))
    assert Message.decode(msg.encode()) == msg


def test_tagged_union_position():
    msg = Message(kind=MessageType.POSITION, body=PositionMessage(x=1.0, y=2.0))
    assert Message.decode(msg.encode()) == msg
