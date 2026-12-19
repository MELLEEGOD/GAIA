"""Bounded RGB decoding and spatial descriptors for text-only Qwen."""
import io
import struct
import zlib

import torch
import torch.nn.functional as F

LIMIT = 8 << 20
MAGIC = {"image/png": b"\x89PNG\r\n\x1a\n", "image/jpeg": b"\xff\xd8\xff", "image/bmp": b"BM"}


def bounds(w, h):
    if not (0 < w <= 4096 and 0 < h <= 4096 and w*h <= 8388608):
        raise ValueError("Image exceeds 4096 per axis or 8 megapixels")


def png(data):
    pos, chunks = 8, bytearray()
    while True:
        size, tag = struct.unpack_from(">I4s", data, pos)
        end = pos + 8 + size
        if zlib.crc32(data[pos+4:end]) != struct.unpack_from(">I", data, end)[0]:
            raise ValueError("Invalid PNG checksum")
        if pos == 8:
            if tag != b"IHDR" or size != 13:
                raise ValueError("Invalid PNG header")
            w, h, depth, color, comp, filt, interlace = struct.unpack_from(">IIBBBBB", data, 16)
            bounds(w, h)
            if depth != 8 or color not in (0, 2, 4, 6) or comp or filt or interlace:
                raise ValueError("Use non-interlaced 8-bit PNG or install Pillow")
            c = {0: 1, 2: 3, 4: 2, 6: 4}[color]
        elif tag == b"IDAT":
            chunks.extend(data[pos+8:end])
        elif tag == b"IEND":
            break
        pos = end + 4
    stride = w*c + 1
    decoder = zlib.decompressobj()
    raw = bytearray(decoder.decompress(chunks, h*stride + 1))
    if len(raw) != h*stride or not decoder.eof:
        raise ValueError("Invalid PNG length")
    for start in range(0, len(raw), stride):
        mode = raw[start]
        if not mode:
            continue
        if mode > 4:
            raise ValueError("Invalid PNG filter")
        for i in range(start+1, start+stride):
            a = raw[i-c] if i > start+c else 0
            b = raw[i-stride] if start else 0
            d = raw[i-stride-c] if start and i > start+c else 0
            if mode == 4:
                p = a+b-d
                predictor = min((a, b, d), key=lambda v: abs(v-p))
            else:
                predictor = (a, b, (a+b)//2)[mode-1]
            raw[i] = (raw[i]+predictor) & 255
    x = torch.frombuffer(raw, dtype=torch.uint8).view(h, stride)[:, 1:].reshape(h, w, c)
    return x[:, :, :3] if c >= 3 else x[:, :, :1].expand(h, w, 3)


def bmp(data):
    offset, header, w, height, planes, bits, compression = struct.unpack_from("<IIiiHHI", data, 10)
    h = abs(height)
    bounds(w, h)
    stride = ((w*bits+31)//32)*4
    if (header < 40 or offset < header+14 or planes != 1 or bits not in (24, 32)
            or compression or offset+h*stride > len(data)):
        raise ValueError("Expected uncompressed RGB BMP")
    x = torch.frombuffer(bytearray(data), dtype=torch.uint8, offset=offset, count=h*stride)
    x = x.view(h, stride)[:, :w*(bits//8)].reshape(h, w, -1)[:, :, :3]
    return x.flip((0, 2) if height > 0 else (2,))


def decode(data, mime):
    if not 0 < len(data) <= LIMIT or mime not in MAGIC or not data.startswith(MAGIC[mime]):
        raise ValueError("Expected matching PNG, JPEG or BMP up to 8 MiB")
    try:
        try:
            from PIL import Image
        except ImportError:
            if mime == "image/jpeg":
                raise ValueError("JPEG requires Pillow")
            x = (png if mime == "image/png" else bmp)(data)
        else:
            with Image.open(io.BytesIO(data), formats=[mime[6:].upper()]) as im:
                bounds(*im.size)
                x = torch.frombuffer(bytearray(im.convert("RGB").tobytes()), dtype=torch.uint8)
                x = x.view(im.height, im.width, 3)
    except Exception as exc:
        raise ValueError("Invalid or unsupported image or dimensions") from exc
    h, w, _ = x.shape
    # Keep the device working set independent of source resolution.
    sample = F.interpolate(x.permute(2, 0, 1)[None], (288, 288), mode="bilinear", antialias=True)
    return sample[0].float(), dict(width=w, height=h, aspect_ratio=round(w/h, 4))


PALETTE = dict(black=(0,0,0), white=(255,255,255), gray=(128,128,128), red=(255,0,0),
               green=(0,190,0), blue=(0,0,255), yellow=(255,255,0), cyan=(0,255,255),
               magenta=(255,0,255), orange=(255,150,0), purple=(128,0,128))


def spatial(x):
    # Most frequent quantized color per cell, in reading order.
    cells = x.view(3, 3, 96, 3, 96).permute(1, 3, 2, 4, 0).reshape(9, -1, 3)
    r, g, b = (cells.long() >> 5).unbind(-1)
    codes = r*64 + g*8 + b
    hist = x.new_zeros(9, 512).scatter_add_(1, codes, torch.ones_like(codes, dtype=x.dtype))
    mask = (codes == hist.argmax(1, keepdim=True)).unsqueeze(-1)
    colors = (cells*mask).sum(1)/mask.sum(1)
    palette = x.new_tensor(list(PALETTE.values()))
    indices = (colors[:, None]-palette).square().sum(2).argmin(1).tolist()
    names = [list(PALETTE)[i] for i in indices]
    y = (x * x.new_tensor([.299, .587, .114])[:, None, None]).sum(0)/255
    edges = (y.diff(dim=0)[:, :-1].abs() + y.diff(dim=1)[:-1].abs()) > .16
    blocks = F.avg_pool2d(edges.float()[None], 12, 12)
    return dict(grid=[names[i:i+3] for i in (0, 3, 6)], rgb=colors.round().int().tolist(),
                brightness=round(y.mean().item(), 4), contrast=round(y.std().item(), 4),
                edge_density=round(edges.float().mean().item(), 4),
                text_region_density=round((blocks > .18).float().mean().item(), 4))


def clip(path):
    from transformers import CLIPModel, CLIPProcessor
    processor = CLIPProcessor.from_pretrained(path, local_files_only=True)
    model = CLIPModel.from_pretrained(path, local_files_only=True, use_safetensors=True).cpu().eval()

    def classify(x, prompt):
        labels = ["a screenshot", "a document", "a diagram", "a photograph", "a geometric pattern"]
        if prompt:
            labels.append(prompt)
        inputs = processor(text=labels, images=x.byte(), return_tensors="pt", padding=True,
                           truncation=True, max_length=77)
        scores = model(**inputs).logits_per_image[0].softmax(0)
        return dict(clip_scores=dict(zip(labels, scores.tolist())))
    return classify
