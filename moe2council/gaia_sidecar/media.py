"""HTTP media validation and deterministic, timing-free chat context."""
import base64
from email.parser import BytesHeaderParser

from . import vision, voice


def unpack(value, audio=False, mime=None, uri=False):
    limit = voice.LIMIT if audio else vision.LIMIT
    if not isinstance(value, str):
        raise ValueError("Expected base64 media")
    if value.startswith("data:"):
        header, _, value = value.partition(",")
        kind, _, encoding = header[5:].partition(";")
        if encoding != "base64" or mime is not None and mime != kind:
            raise ValueError("Invalid media data URI")
        mime = kind
    elif uri:
        raise ValueError("Only local data:image/...;base64 URIs are supported")
    if not 0 < len(value) <= 4*((limit+2)//3):
        raise ValueError("Media missing or too large")
    data = base64.b64decode(value, validate=True)
    if mime is None:
        mime = "audio/wav" if audio else next((k for k, v in vision.MAGIC.items() if data.startswith(v)), "")
    if not isinstance(mime, str) or len(data) > limit:
        raise ValueError("Invalid media type or size")
    return data, mime


def multipart(handler):
    headers = handler.headers
    boundary = headers.get_boundary()
    length = int(headers.get("Content-Length", "0"))
    if (not boundary or not boundary.isascii() or len(boundary) > 70 or
            not 0 < length <= voice.LIMIT+65536 or headers.get("Transfer-Encoding")):
        raise ValueError("Invalid multipart boundary or size")
    raw = handler.rfile.read(length)
    token = b"--"+boundary.encode()
    if len(raw) != length or not raw.startswith(token) or raw.count(token) > 32:
        raise ValueError("Invalid multipart body")
    parts = raw.split(token)
    if parts[-1].strip() != b"--":
        raise ValueError("Incomplete multipart body")
    wav = None
    for part in parts[1:-1]:
        head, sep, payload = part[2:-2].partition(b"\r\n\r\n")
        if not sep or len(head) > 8192 or not part.startswith(b"\r\n") or not part.endswith(b"\r\n"):
            raise ValueError("Invalid multipart field")
        field = BytesHeaderParser().parsebytes(head)
        if field.get_param("name", header="Content-Disposition") == "file":
            if wav is not None or field.get_content_type() != "audio/wav":
                raise ValueError("Expected one audio/wav file")
            wav = payload
    if not wav:
        raise ValueError("Missing audio file")
    return wav, "audio/wav"


def normalize(body, run):
    rows = body.get("messages")
    if not isinstance(rows, list) or not rows:
        return rows
    count = 0
    output = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError("Expected a message object")
        content = row.get("content")
        top = index == len(rows)-1 and "audio_base64" in body
        if not isinstance(content, list) and "audio_base64" not in row and not top:
            output.append(row)
            continue
        if row.get("role") != "user":
            raise ValueError("Media requires a user message")
        parts = content if isinstance(content, list) else [dict(type="text", text=content or "")]
        if top or "audio_base64" in row:
            parts = parts + [dict(type="audio_base64", audio_base64=row.get("audio_base64", body.get("audio_base64")))]
        lines = []
        for part in parts:
            kind = part.get("type") if isinstance(part, dict) else None
            if kind == "text" and isinstance(part.get("text"), str):
                lines.append(part["text"])
                continue
            count += 1
            if count > 8:
                raise ValueError("Too many media attachments")
            if kind == "image_url" and isinstance(part.get(kind), dict):
                result = run("vision", *unpack(part[kind].get("url"), uri=True))
                grid = "; ".join(name+": "+", ".join(colors) for name, colors in
                                 zip(("top", "middle", "bottom"), result["grid"]))
                lines.append(f"[Image {result['width']}x{result['height']}. Dominant colors left to right: "
                             f"{grid}. Brightness {result['brightness']}, contrast {result['contrast']}, "
                             f"edge density {result['edge_density']}." +
                             (f" CLIP scores {result['clip_scores']}" if "clip_scores" in result else "") + "]")
            elif kind in ("audio_base64", "input_audio"):
                value = part.get(kind)
                if kind == "input_audio":
                    if not isinstance(value, dict) or value.get("format") != "wav":
                        raise ValueError("Expected WAV audio")
                    value = value.get("data")
                result = run("voice", *unpack(value, audio=True))
                lines.append("[Audio] "+(result["text"] or "[Silence]"))
            else:
                raise ValueError("Unsupported content part")
        output.append(dict(role="user", content="\n".join(lines)))
    return output
