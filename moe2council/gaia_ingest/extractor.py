"""Bounded, deterministic local document extraction."""
import base64
import hashlib
import io
import os
from pathlib import Path
import re
import zlib

FILE = 2 << 20
TOTAL = 5 << 20
FILES = 128
TOKENS = 32768
EXT = set(".py .cu .cpp .h .ts .tsx .js .md .txt .json .yaml .yml .toml .csv .pdf".split())
IGNORE = set("node_modules __pycache__ build dist target out venv env vendor secrets credentials coverage".split())


def ignored(name):
    stem = name.casefold()
    return (stem.startswith(".") or stem in IGNORE or ":" in name or stem == "gaia_os_state.json" or
            stem.split(".")[0] in {"secret", "secrets", "credentials", "id_rsa", "id_ed25519"})


def repo(root, path):
    from ..gaia_server.agent import inside, read_bytes

    if root is None or not isinstance(path, str) or not path or ".." in Path(path).parts:
        raise ValueError("Expected a folder inside --workspace-root without traversal")
    try:
        relative = (root / path).relative_to(root)
        folder = inside(root, str(relative)) if relative.parts else root
        folder = Path(os.path.realpath(folder, strict=True))
        relative = folder.relative_to(root)
        if not folder.is_dir() or any(map(ignored, relative.parts)):
            raise ValueError
    except (ValueError, OSError):
        raise ValueError("Folder outside workspace, ignored or unavailable") from None
    seen = 0
    for parent, dirs, files in os.walk(folder):
        seen += len(dirs) + len(files)
        if seen > 20000 or len(Path(parent).relative_to(folder).parts) > 48:
            raise ValueError("Repository tree too large")

        def allowed(name):
            if ignored(name):
                return False
            try:
                inside(folder, str((Path(parent)/name).relative_to(folder)))
                return True
            except (OSError, ValueError):
                return False

        dirs[:] = sorted(d for d in dirs if allowed(d))
        for name in sorted(files):
            p = Path(parent)/name
            if p.suffix.lower() not in EXT or not allowed(name) or not p.is_file():
                continue
            relative = p.relative_to(folder).as_posix()
            try:
                yield relative, read_bytes(folder, relative, FILE+1)
            except OSError:
                raise ValueError("Cannot read repository file") from None


def uploads(body):
    items = body.get("files", [body])
    if not isinstance(items, list) or len(items) > FILES:
        raise ValueError("Expected up to 128 files")
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("Expected file objects")
        name = item.get("name", item.get("filename"))
        data = item.get("base64", item.get("content_base64"))
        if not isinstance(name, str) or re.search(r'[/\\:\x00-\x1f]', name) or ignored(name):
            raise ValueError("Expected a plain filename")
        if not isinstance(data, str):
            raise ValueError("Expected base64 file data")
        if len(data) > 4*((FILE+2)//3):
            raise ValueError("Exceeded 2 MiB per file")
        yield name, base64.b64decode(data, validate=True)


def pdf_streams(raw):
    # Basic content streams with literal, hexadecimal and TJ array operands.
    left = TOTAL
    lines = []
    for match in re.finditer(rb"(?s)\bstream\r?\n(.*?)\r?\n?endstream", raw):
        data = match[1]
        header = raw[raw.rfind(b"<<", 0, match.start()):match.start()]
        if b"/FlateDecode" in header:
            decoder = zlib.decompressobj()
            data = decoder.decompress(data, left+1)
            if not decoder.eof:
                raise ValueError("Incomplete or oversized PDF stream")
        elif b"/Filter" in header:
            continue
        left -= len(data)
        if left < 0:
            raise ValueError("Oversized PDF streams")
        for block in re.findall(rb"(?s)\bBT\b(.*?)\bET\b", data):
            parts = []
            for token in re.finditer(rb"(?s)\(((?:\\.|[^\\()])*)\)|<([a-fA-F0-9\s]+)>|Tj|TJ|T\*|Td", block):
                if token[1] is not None:
                    def unescape(m):
                        c = m[1]
                        if c.isdigit():
                            return bytes([int(c, 8) & 255])
                        return {b"n": b"\n", b"r": b"\r", b"t": b"\t"}.get(c, c)
                    value = re.sub(rb"(?s)\\([0-7]{1,3}|.)", unescape, token[1])
                elif token[2]:
                    value = bytes.fromhex(token[2].decode())
                else:
                    parts.append("\n")
                    continue
                parts.append(value.decode("utf-16" if value.startswith(b"\xfe\xff") else "cp1252", "replace"))
            lines.append("".join(parts))
    return "\n".join(lines)


def pdf(raw):
    if not raw.startswith(b"%PDF"):
        raise ValueError("Invalid PDF")
    if re.search(rb"/Encrypt\b", raw):
        raise ValueError("Encrypted PDFs are unsupported")
    try:
        try:
            from pypdf import PdfReader
        except ImportError:
            text = pdf_streams(raw)
        else:
            reader = PdfReader(io.BytesIO(raw), strict=True)
            if reader.is_encrypted:
                raise ValueError("Encrypted PDF")
            pages = []
            remaining = TOTAL
            for page in reader.pages:
                part = page.extract_text() or ""
                remaining -= len(part)
                if remaining < 0 or len(pages) >= 512:
                    raise ValueError("Oversized PDF")
                pages.append(part)
            text = "\n".join(pages)
    except Exception as exc:
        raise ValueError("Invalid, encrypted or oversized PDF") from exc
    if not text.strip():
        raise ValueError("No PDF text layer found (scanned image or unsupported encoding)")
    return text


def extract(files, local):
    total = decoded = 0
    result = {}
    for i, (name, raw) in enumerate(files):
        total += len(raw)
        if i >= FILES or len(raw) > FILE or total > TOTAL:
            raise ValueError("Exceeded 128 files, 2 MiB/file or 5 MiB total")
        ext = Path(name).suffix.lower()
        if ext not in EXT or len(name) > 240 or name in result:
            raise ValueError("Unsupported or duplicate filename")
        if ext == ".pdf":
            text = pdf(raw)
        else:
            try:
                text = raw.decode("utf-8-sig")
                if re.search(r"[\x00-\x08\x0e-\x1f]", text):
                    raise ValueError
            except ValueError:
                if local:
                    continue
                raise ValueError("Expected a UTF-8 text file") from None
        decoded += len(text.encode())
        if decoded > TOTAL:
            raise ValueError("Extracted text too large")
        if text.strip():
            result[name] = (hashlib.sha256(raw).hexdigest(), text.strip())
    if not result:
        raise ValueError("No supported nonempty files")
    return result


def words(text):
    return sorted(set(re.findall(r"[^\W_]{3,}", text.casefold())) -
                  set("the this that with what which when where from for and are how does please tell about only answer".split()))


def chunks(tok, name, text, size):
    # Escape Qwen chat delimiters in untrusted reference material.
    text = text.replace("<|", "< |")
    ids = tok.encode(text, add_special_tokens=False)
    if len(ids) > TOKENS:
        raise ValueError("Source exceeds token limit")
    start = number = 0
    heading = ""
    while start < len(ids):
        number += 1
        label = f"{name}#{number}".replace("<|", "< |")
        sample = tok.decode(ids[start:start+size//2])
        title = re.search(r"(?m)^#{1,6}\s+(.{1,64})", sample)
        if title:
            heading = title[1]
        header = f"Reference [{label}] {heading}\n"
        budget = size - len(tok.encode(header)) - 6
        if budget < 32:
            raise ValueError("File header too long for chunk_tokens")
        end = min(len(ids), start+budget)
        while end > start and end < len(ids) and tok.decode(ids[start:end]).endswith("\ufffd"):
            end -= 1
        if end <= start:
            raise ValueError("Invalid text boundary")
        body = tok.decode(ids[start:end])
        content = header + body + "\n\n"
        prefix = tok.encode("<|im_start|>user\n" + content, add_special_tokens=False)
        if len(prefix) > size:
            raise ValueError("Chunk exceeds token budget")
        yield dict(file=name, label=label, content=content, terms=words(content), tokens=len(prefix))
        if end == len(ids):
            break
        start = max(start+1, end-16)
        while start < end and tok.decode(ids[start:end]).startswith("\ufffd"):
            start += 1
