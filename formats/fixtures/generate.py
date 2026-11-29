"""Generate the format fixtures and their expected values.

Each fixture is produced by an independent tool, and its expected
values are extracted by an independent reader, so the schemas in
``formats/`` are checked against implementations that share nothing
with binal:

    ELF     gcc (64-bit LE) / hand-built (32-bit BE)   -> readelf
    ZIP     zipfile                                    -> zipfile
    SQLite  sqlite3 (tables, overflow pages, an index) -> sqlite3
    TIFF    Pillow                                     -> Pillow
    PNG     Pillow                                     -> Pillow
    GIF     Pillow                                     -> Pillow
    WAV     wave                                       -> wave
    tar     tarfile                                    -> tarfile
    gzip    gzip                                       -> gzip
    MP4     ffmpeg                                     -> ffprobe
    PCAPNG  dpkt                                       -> dpkt

Run from the repository root:

    uv run --no-project --with dpkt --with pillow python formats/fixtures/generate.py
"""

from __future__ import annotations

import io
import json
import re
import sqlite3
import struct
import subprocess
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).parent


def save(name: str, data: bytes, expected: object) -> None:
    (HERE / name).write_bytes(data)
    (HERE / f"{name}.json").write_text(
        json.dumps(expected, indent=2, sort_keys=True) + "\n"
    )
    print(f"{name}: {len(data)} bytes")


# -- ELF -----------------------------------------------------------------


def readelf(path: Path) -> dict[str, object]:
    """Header, sections and segments as readelf reports them."""
    header = subprocess.run(
        ["readelf", "-hW", str(path)], check=True, capture_output=True, text=True
    ).stdout
    fields = dict(re.findall(r"^\s+([^:]+):\s+(.*)$", header, re.MULTILINE))
    sections = subprocess.run(
        ["readelf", "-SW", str(path)], check=True, capture_output=True, text=True
    ).stdout
    rows = []
    for line in sections.splitlines():
        m = re.match(
            r"\s+\[\s*(\d+)\]\s+(\S*)\s+(\S+)\s+([0-9a-f]+)\s+([0-9a-f]+)\s+([0-9a-f]+)",
            line,
        )
        if m:
            index, name, _kind, _addr, offset, size = m.groups()
            if index == "0":  # the null section: readelf leaves the name blank
                name = ""
            rows.append(
                {"name": name, "offset": int(offset, 16), "size": int(size, 16)}
            )
    segments = subprocess.run(
        ["readelf", "-lW", str(path)], check=True, capture_output=True, text=True
    ).stdout
    phdrs = [
        {"offset": int(m.group(2), 16), "filesz": int(m.group(3), 16)}
        for m in re.finditer(
            r"^\s+([A-Z_]+|LOOS\+\w+|GNU_\w+)\s+0x([0-9a-f]+)\s+0x[0-9a-f]+\s+0x[0-9a-f]+\s+0x([0-9a-f]+)",
            segments,
            re.MULTILINE,
        )
    ]
    return {
        "class": fields["Class"],
        "data": fields["Data"].split(",")[1].strip(),
        "machine": fields["Machine"],
        "entry": int(fields["Entry point address"], 16),
        "shnum": int(fields["Number of section headers"]),
        "phnum": int(fields["Number of program headers"]),
        "shstrndx": int(fields["Section header string table index"]),
        "sections": rows,
        "segments": phdrs,
    }


def elf64() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "hello.c"
        out = Path(tmp) / "hello"
        src.write_text("int main(void) { return 0; }\n")
        subprocess.run(["gcc", "-Os", "-s", "-o", str(out), str(src)], check=True)
        save("elf64le.bin", out.read_bytes(), readelf(out))


def elf32be() -> None:
    """A minimal 32-bit big-endian ELF (PowerPC) with three sections
    and one segment, built by hand from the ELF specification."""
    text = bytes.fromhex("38600000 4e800020")  # li r3,0 ; blr
    shstrtab = b"\0.text\0.shstrtab\0"
    ehsize, phentsize, shentsize = 52, 32, 40
    text_off = ehsize + phentsize
    shstr_off = text_off + len(text)
    shoff = (shstr_off + len(shstrtab) + 3) & ~3
    header = b"\x7fELF" + bytes([1, 2, 1, 0]) + bytes(8)
    header += struct.pack(
        ">HHIIIIIHHHHHH",
        2,
        20,
        1,
        0x10000000 + text_off,
        ehsize,
        shoff,
        0,
        ehsize,
        phentsize,
        1,
        shentsize,
        3,
        2,
    )
    phdr = struct.pack(
        ">IIIIIIII", 1, 0, 0x10000000, 0x10000000, shoff, shoff, 5, 0x10000
    )
    sections = bytes(shentsize)
    sections += struct.pack(
        ">IIIIIIIIII", 1, 1, 6, 0x10000000 + text_off, text_off, len(text), 0, 0, 4, 0
    )
    sections += struct.pack(
        ">IIIIIIIIII", 7, 3, 0, 0, shstr_off, len(shstrtab), 0, 0, 1, 0
    )
    body = header + phdr + text + shstrtab
    data = body + bytes(shoff - len(body)) + sections
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "elf32"
        path.write_bytes(data)
        save("elf32be.bin", data, readelf(path))


# -- ZIP -----------------------------------------------------------------


def zip_archive() -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(
            zipfile.ZipInfo("readme.txt", (2024, 1, 2, 3, 4, 6)),
            "hello zip\n" * 20,
            compress_type=zipfile.ZIP_DEFLATED,
        )
        z.writestr(
            zipfile.ZipInfo("data/raw.bin", (2024, 1, 2, 3, 4, 6)),
            bytes(range(256)),
            compress_type=zipfile.ZIP_STORED,
        )
        z.writestr(
            zipfile.ZipInfo("data/empty", (2024, 1, 2, 3, 4, 6)),
            b"",
            compress_type=zipfile.ZIP_STORED,
        )
        z.comment = b"binal fixture"
    data = buf.getvalue()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        files = [
            {
                "name": i.filename,
                "method": i.compress_type,
                "crc": i.CRC,
                "compressed_size": i.compress_size,
                "size": i.file_size,
                "offset": i.header_offset,
            }
            for i in z.infolist()
        ]
        comment = z.comment.decode()
    save("archive.zip", data, {"files": files, "comment": comment})


# -- SQLite --------------------------------------------------------------


def sqlite_db() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "db.sqlite"
        con = sqlite3.connect(path)
        con.execute("PRAGMA page_size = 1024")
        con.execute(
            "CREATE TABLE item (id INTEGER PRIMARY KEY, name TEXT, score REAL, data BLOB, n INTEGER)"
        )
        con.executemany(
            "INSERT INTO item VALUES (?, ?, ?, ?, ?)",
            [
                (
                    i,
                    f"item-{i}",
                    i / 4,
                    bytes([i % 256]) * (i % 5),
                    (i * 7919) - 1000 if i % 3 else None,
                )
                for i in range(1, 301)
            ],
        )
        con.commit()
        con.execute("VACUUM")
        con.close()
        con = sqlite3.connect(path)
        page_size = con.execute("PRAGMA page_size").fetchone()[0]
        page_count = con.execute("PRAGMA page_count").fetchone()[0]
        schema = con.execute(
            "SELECT type, name, tbl_name, rootpage, sql FROM sqlite_schema"
        ).fetchall()
        rows = con.execute(
            "SELECT id, name, score, hex(data), n FROM item ORDER BY id"
        ).fetchall()
        con.close()
        save(
            "database.sqlite",
            path.read_bytes(),
            {
                "page_size": page_size,
                "page_count": page_count,
                "schema": [list(r) for r in schema],
                "rows": [list(r) for r in rows],
            },
        )


def sqlite_overflow_db() -> None:
    """Rows larger than a page: their payloads continue in chains of
    overflow pages."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "db.sqlite"
        con = sqlite3.connect(path)
        con.execute("PRAGMA page_size = 512")
        con.execute("CREATE TABLE doc (id INTEGER PRIMARY KEY, body TEXT)")
        con.executemany(
            "INSERT INTO doc VALUES (?, ?)",
            [(i, f"<{i}>" + "lorem ipsum " * (i * 40)) for i in range(1, 9)],
        )
        con.commit()
        con.execute("VACUUM")
        con.close()
        con = sqlite3.connect(path)
        rows = con.execute("SELECT id, body FROM doc ORDER BY id").fetchall()
        schema = con.execute(
            "SELECT type, name, tbl_name, rootpage, sql FROM sqlite_schema"
        ).fetchall()
        page_count = con.execute("PRAGMA page_count").fetchone()[0]
        con.close()
        save(
            "overflow.sqlite",
            path.read_bytes(),
            {
                "page_size": 512,
                "page_count": page_count,
                "schema": [list(r) for r in schema],
                "rows": [list(r) for r in rows],
            },
        )


def sqlite_index_db() -> None:
    """An index b-tree several pages deep, with keys long enough to
    spill into overflow pages."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "db.sqlite"
        con = sqlite3.connect(path)
        con.execute("PRAGMA page_size = 512")
        con.execute("CREATE TABLE tag (id INTEGER PRIMARY KEY, name TEXT)")
        con.execute("CREATE INDEX tag_name ON tag (name)")
        con.executemany(
            "INSERT INTO tag VALUES (?, ?)",
            [
                (
                    i,
                    f"{(i * 37) % 200:03d}-"
                    + "k" * (i % 7) * (60 if i % 25 == 0 else 1),
                )
                for i in range(1, 201)
            ],
        )
        con.commit()
        con.execute("VACUUM")
        con.close()
        con = sqlite3.connect(path)
        schema = con.execute(
            "SELECT type, name, tbl_name, rootpage, sql FROM sqlite_schema"
        ).fetchall()
        # The index holds (name, rowid), in that order.
        entries = con.execute("SELECT name, id FROM tag ORDER BY name, id").fetchall()
        con.close()
        save(
            "index.sqlite",
            path.read_bytes(),
            {
                "page_size": 512,
                "schema": [list(r) for r in schema],
                "entries": [list(r) for r in entries],
            },
        )


# -- TIFF ----------------------------------------------------------------


def tiff_image() -> None:
    from PIL import Image

    img = Image.new("RGB", (5, 3))
    img.putdata([(x * 40, y * 80, 200) for y in range(3) for x in range(5)])
    buf = io.BytesIO()
    img.save(buf, format="TIFF", description="binal fixture")
    data = buf.getvalue()
    back = Image.open(io.BytesIO(data))
    tags = {
        str(tag): len(v) if isinstance(v, tuple) else 1
        for tag, v in back.tag_v2.items()
    }
    save(
        "image.tiff",
        data,
        {
            "width": back.width,
            "height": back.height,
            "tag_counts": tags,
            "description": back.tag_v2[270],
        },
    )


# -- PNG and GIF ---------------------------------------------------------


def png_image() -> None:
    from PIL import Image, PngImagePlugin

    img = Image.new("RGB", (6, 4))
    img.putdata([(x * 40, y * 60, 120) for y in range(4) for x in range(6)])
    info = PngImagePlugin.PngInfo()
    info.add_text("Title", "binal fixture")
    info.add_text("Author", "binal")
    buf = io.BytesIO()
    img.save(buf, format="PNG", pnginfo=info)
    data = buf.getvalue()
    back = Image.open(io.BytesIO(data))
    back.load()
    save(
        "image.png",
        data,
        {
            "width": back.width,
            "height": back.height,
            "mode": back.mode,
            "text": dict(back.text),
        },
    )


def gif_animation() -> None:
    from PIL import Image

    frames = []
    for i in range(3):
        frame = Image.new("P", (8, 5))
        frame.putpalette([0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255])
        frame.putdata([(x + y + i) % 4 for y in range(5) for x in range(8)])
        frames.append(frame)
    buf = io.BytesIO()
    frames[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=[100, 200, 300],
        loop=0,
        optimize=False,
    )
    data = buf.getvalue()
    back = Image.open(io.BytesIO(data))
    durations = []
    for i in range(back.n_frames):
        back.seek(i)
        durations.append(back.info["duration"])
    save(
        "animation.gif",
        data,
        {
            "width": back.width,
            "height": back.height,
            "frames": back.n_frames,
            "durations": durations,
            "loop": back.info["loop"],
        },
    )


# -- WAV, tar, gzip ------------------------------------------------------


def wav_audio() -> None:
    import wave

    samples = b"".join(
        struct.pack("<hh", (i * 997) % 65536 - 32768, -i * 50) for i in range(50)
    )
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(samples)
    data = buf.getvalue()
    with wave.open(io.BytesIO(data), "rb") as r:
        expected = {
            "channels": r.getnchannels(),
            "sample_width": r.getsampwidth(),
            "sample_rate": r.getframerate(),
            "frames": r.getnframes(),
            "samples": r.readframes(r.getnframes()).hex(),
        }
    save("audio.wav", data, expected)


def tar_archive() -> None:
    import tarfile

    files = {
        "docs/readme.txt": b"binal reads tar archives.\n",
        "data.bin": bytes(range(256)) * 3,
        "empty": b"",
    }
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for name in ("docs", *files):
            info = tarfile.TarInfo(name)
            info.mtime = 1_700_000_000
            info.uname = info.gname = "binal"
            if name == "docs":
                info.type = tarfile.DIRTYPE
                info.mode = 0o755
                tar.addfile(info)
            else:
                info.size = len(files[name])
                info.mode = 0o644
                tar.addfile(info, io.BytesIO(files[name]))
    data = buf.getvalue()
    members = []
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        for m in tar.getmembers():
            f = tar.extractfile(m)
            members.append(
                {
                    "name": m.name,
                    "size": m.size,
                    "mode": m.mode,
                    "mtime": m.mtime,
                    "directory": m.isdir(),
                    "user": m.uname,
                    "content": f.read().hex() if f else "",
                }
            )
    save("archive.tar", data, {"members": members})


def gzip_file() -> None:
    import gzip

    content = b"binal reads gzip files. " * 40
    buf = io.BytesIO()
    with gzip.GzipFile(
        filename="notes.txt", mode="wb", fileobj=buf, mtime=1_700_000_000
    ) as g:
        g.write(content)
    data = buf.getvalue()
    with gzip.GzipFile(fileobj=io.BytesIO(data)) as g:
        back = g.read()
        mtime = g.mtime
    save("notes.txt.gz", data, {"content": back.decode(), "mtime": mtime})


# -- MP4 -----------------------------------------------------------------


def mp4_video() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "clip.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc=duration=1:size=32x32:rate=10",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=1",
                "-c:v",
                "mpeg4",
                "-c:a",
                "aac",
                "-shortest",
                "-fflags",
                "+bitexact",
                "-map_metadata",
                "-1",
                str(out),
            ],
            check=True,
        )
        probe = json.loads(
            subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_streams",
                    "-show_format",
                    "-of",
                    "json",
                    str(out),
                ],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
        )
        streams = [
            {
                "codec_type": s["codec_type"],
                "time_base": s["time_base"],
                "duration_ts": s["duration_ts"],
                "nb_frames": int(s["nb_frames"]),
            }
            for s in probe["streams"]
        ]
        save(
            "clip.mp4",
            out.read_bytes(),
            {"streams": streams, "duration": float(probe["format"]["duration"])},
        )


# -- PCAPNG --------------------------------------------------------------


def pcapng_capture() -> None:
    import dpkt

    buf = io.BytesIO()
    writer = dpkt.pcapng.Writer(buf, snaplen=96, linktype=dpkt.pcap.DLT_EN10MB)
    packets = [bytes(range(i, i + 20 + i * 3)) for i in range(5)]
    for i, packet in enumerate(packets):
        writer.writepkt(packet, ts=1_700_000_000 + i * 0.25)
    data = buf.getvalue()
    reader = dpkt.pcapng.Reader(io.BytesIO(data))
    expected = {
        "linktype": reader.datalink(),
        "snaplen": reader.snaplen,
        "packets": [{"ts": ts, "data": pkt.hex()} for ts, pkt in reader],
    }
    save("capture.pcapng", data, expected)


if __name__ == "__main__":
    elf64()
    elf32be()
    zip_archive()
    sqlite_db()
    sqlite_overflow_db()
    sqlite_index_db()
    tiff_image()
    png_image()
    gif_animation()
    wav_audio()
    tar_archive()
    gzip_file()
    mp4_video()
    pcapng_capture()
