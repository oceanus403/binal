"""Read, edit, and diagnose a PNG with the schema in `formats/`.

Changing a text chunk changes its length and CRC; the schema declares
both, so encoding computes them.
"""

from pathlib import Path
from typing import Any

from binal import Format

FORMATS = Path(__file__).resolve().parent.parent / "formats"


def set_text(image: dict[str, Any], keyword: str, text: str) -> None:
    """Set a text chunk, adding it after the header if there is none."""
    for chunk in image["chunks"]:
        if chunk["type"] == b"tEXt" and chunk["data"]["keyword"] == keyword:
            chunk["data"]["text"] = text
            # Left out, so encoding computes them again.
            del chunk["length"], chunk["crc"]
            return
    data = {"keyword": keyword, "text": text}
    image["chunks"].insert(1, {"type": b"tEXt", "data": data})


def main() -> None:
    png = Format.load(FORMATS / "png.binal")
    original = (FORMATS / "fixtures" / "image.png").read_bytes()

    image = png.decode("Png", original)
    set_text(image, "Title", "Quarterly report, figure 3")
    set_text(image, "Copyright", "Example Ltd.")
    edited = png.encode("Png", image)

    for chunk in png.decode("Png", edited)["chunks"]:
        print(chunk["type"].decode(), chunk["length"], hex(chunk["crc"]))

    # A damaged file: which field is wrong, and on which bytes.
    damaged = bytearray(edited)
    damaged[20] ^= 0xFF
    print(png.inspect("Png", damaged).explanation)


if __name__ == "__main__":
    main()
