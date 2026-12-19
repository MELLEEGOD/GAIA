"""Deterministic A4 typesetting for gaia_paper.md. Uses PDF base fonts only."""
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "gaia_paper.md"
PDF = HERE / "GAIA_Technical_Paper_v1.pdf"
INK = "0.06 0.16 0.25"
TEAL = "0.00 0.39 0.39"
GRAY = "0.28 0.36 0.43"
# Helvetica advances, in thousandths of an em, ASCII space through tilde.
WIDTHS = [
    278,278,355,556,556,889,667,191,333,333,389,584,278,333,278,278,
    *([556]*10),278,278,584,584,584,556,1015,
    667,667,722,722,667,611,778,722,278,500,667,556,833,722,778,667,
    778,722,667,611,722,667,944,667,667,611,278,278,278,469,556,333,
    556,556,500,556,556,278,556,556,222,222,500,222,833,556,556,556,
    556,333,500,278,556,500,722,500,500,500,334,260,334,584,
]


def width(s, size):
    return sum(WIDTHS[ord(c)-32] for c in s) * size / 1000


def render(section, number, total):
    commands = []

    def box(x, y, w, h, color):
        commands.append(f"{color} rg {x} {842-y-h} {w} {h} re f")

    def label(s, x, y, size=11, color=INK, bold=False, limit=546):
        if x + width(s, size) * (1.09 if bold else 1) > limit:
            raise ValueError(f"Page {number} too wide: {s}")
        escaped = re.sub(r"([\\()])", r"\\\1", s)
        commands.append(f"BT /F{1+bold} {size} Tf {color} rg {x} {842-y} Td ({escaped}) Tj ET")

    box(49, 39, 15, 15, TEAL)
    label("GAIA   /   NEURAL OS", 74, 51, 10, INK, True)
    label("TECHNICAL PAPER    /    V1.0", 408, 51, 9, GRAY)
    box(49, 784, 497, 1, TEAL)
    label("RTX 2060     /     PHASES 1 - 9C", 49, 805, 9, GRAY)
    label(f"{number:02}   /   {total:02}", 502, 805, 9, TEAL, True)
    y = 96
    row = 0
    for line in section.strip().splitlines():
        if not line:
            if row:
                y += 10
            row = 0
        elif line.startswith("# "):
            label(line[2:], 49, y, 24, INK, True)
            y += 34
        elif line.startswith("## "):
            label(line[3:], 49, y+6, 13, TEAL, True)
            y += 28
        elif line.startswith("|"):
            cells = [v.strip() for v in line.strip("|").split("|")]
            if set(line) <= set("|- :"):
                continue
            stops = {2: [49, 199, 546], 3: [49, 184, 432, 546],
                     4: [49, 195, 308, 417, 546]}[len(cells)]
            box(49, y-13, 497, 18, INK if not row else
                ("0.91 0.95 0.95" if row%2 else "0.96 0.97 0.98"))
            for s, a, b in zip(cells, stops, stops[1:]):
                label(s, a+7, y+2, 9.6, "1 1 1" if not row else INK, not row, b-4)
            row += 1
            y += 18
        else:
            if line.startswith("> "):
                label(line[2:], 49, y, 10, GRAY)
                y += 23
                continue
            buf = ""
            for word in line.split():
                if width(buf+" "+word, 11.5) > 494:
                    label(buf, 49, y, 11.5)
                    y += 16
                    buf = ""
                buf = (buf+" "+word).strip()
            label(buf, 49, y, 11.5)
            y += 28
    if y > 790:
        raise ValueError(f"Page {number} overflow: {y}")
    return ("\n".join(commands)+"\n").encode("ascii")


def build():
    sections = SOURCE.read_text("ascii").replace("\r", "").split("\n---\n")
    kids = " ".join(f"{5+2*i} 0 R" for i in range(len(sections)))
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>",
               f"<< /Type /Pages /Kids [{kids}] /Count {len(sections)} >>".encode()]
    for font in ("Helvetica", "Helvetica-Bold"):
        objects.append(f"<< /Type /Font /Subtype /Type1 /BaseFont /{font} /Encoding /WinAnsiEncoding >>".encode())
    for i, section in enumerate(sections, 1):
        data = render(section, i, len(sections))
        objects.append((f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
                        f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> "
                        f"/Contents {len(objects)+2} 0 R >>").encode())
        objects.append(f"<< /Length {len(data)} >>\nstream\n".encode()+data+b"endstream")
    output = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for i, obj in enumerate(objects, 1):
        offsets.append(len(output))
        output.extend(f"{i} 0 obj\n".encode()+obj+b"\nendobj\n")
    start = len(output)
    count = len(objects)+1
    output.extend(f"xref\n0 {count}\n0000000000 65535 f \n".encode())
    for offset in offsets:
        output.extend(f"{offset:010} 00000 n \n".encode())
    output.extend(f"trailer\n<< /Size {count} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode())
    return bytes(output)


if __name__ == "__main__":
    PDF.write_bytes(build())
    print(PDF, PDF.stat().st_size, "bytes")
