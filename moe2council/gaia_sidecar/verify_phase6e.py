"""Run with .buildtools/activate.ps1 active. No network access beyond loopback."""
import base64
import io
import json
import math
import os
import struct
import subprocess
import sys
import wave
import zlib
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")

from ..gaia_server import live_server, verify_live_server as api
from . import vision, voice

AUDIO = "/v1/audio/transcriptions"
IMAGE = "/v1/gaia/vision/analyze"
CHAT = "/v1/chat/completions"


def b64(data):
    return base64.b64encode(data).decode()


def clip(width=2, channels=1, rate=16000):
    data = io.BytesIO()
    with wave.open(data, "wb") as w:
        w.setparams((channels, width, rate, 0, "NONE", ""))
        amp = 1 << (8*width-2)
        samples = [0]*(rate//5) + [round(amp*math.sin(i*880*math.pi/rate)) for i in range(rate//2)] + [0]*(rate//5)
        w.writeframes(b"".join((s+(128 if width == 1 else 0)).to_bytes(
            width, "little", signed=width != 1)*channels for s in samples))
    return data.getvalue()


def pictures():
    def chunk(tag, data):
        return struct.pack(">I", len(data))+tag+data+struct.pack(">I", zlib.crc32(tag+data))
    header = struct.pack(">IIBBBBB", 96, 96, 8, 2, 0, 0, 0)
    row = b"\0"+b"\xff\0\0"*32+b"\xff\xff\xff"*32+b"\0\0\xff"*32
    png = vision.MAGIC["image/png"]+chunk(b"IHDR", header)+chunk(b"IDAT", zlib.compress(row*96))+chunk(b"IEND", b"")
    pixels = (b"\0\xff\0"*32+b"\0\0\0"*32+b"\0\xff\xff"*32)*96
    bmp = struct.pack("<2sI4xIIiiHH24x", b"BM", 54+len(pixels), 54, 40, 96, 96, 1, 24)+pixels
    return [("png", png, "red", "blue"), ("bmp", bmp, "green", "yellow")]


def request(path, body=None):
    with api.request(path, body) as res:
        return json.load(res)


def reject(path, body):
    try:
        request(path, body)
    except HTTPError as exc:
        assert exc.code in (400, 413), exc
    else:
        raise AssertionError("Accepted invalid media")


def message(url):
    return dict(role="user", content=[
        dict(type="text", text="What are the three column colors of this image from left to right? Reply with only the three color names in order."),
        dict(type="image_url", image_url=dict(url=url))])


def verify(server, mode):
    r = server.runtime
    graphs = tuple(g.graph for g in r.decoder.graphs.values())
    def check(m):
        assert m["device"] == mode and m["backend"] and m["latency_ms"] >= 0, m
        assert m["vram_before_mb"] == m["vram_after_mb"] and m["vram_delta_mb"] == 0, m
        assert (m["vram_peak_mb"] > m["vram_before_mb"]) == (mode != "cpu"), m
        assert m["vram_peak_mb"] <= m["vram_peak_reserved_mb"] <= 4608
        print(mode, m["modality"], m["latency_ms"], "ms, allocated before/peak/after, reserved peak/after MiB",
              *(m[k] for k in ("vram_before_mb", "vram_peak_mb", "vram_after_mb",
                               "vram_peak_reserved_mb", "vram_after_reserved_mb")))

    for width in (1, 2, 3):
        for channels in (1, 2):
            x, stats = voice.decode(clip(width, channels, 44100))
            assert .48 <= stats["speech_sec"] <= .52 and 430 < voice.acoustic(x)["zero_crossing_hz"] < 450
    wav = clip()
    with api.request("/v1/gaia/telemetry") as events:
        def event(name):
            assert events.readline().strip() == b"event: "+name
            data = json.loads(events.readline()[6:])
            assert events.readline() == b"\n"
            return data
        event(b"telemetry")
        result = request(AUDIO, dict(audio_base64=b64(wav)))
        check(result)
        assert result["text"] and result["duration_sec"] == .9 and result["speech_sec"] == .5
        assert event(b"sidecar")["modality"] == "voice"
    body = b'--test\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n'+wav+b"\r\n--test--\r\n"
    with urlopen(Request(api.BASE+AUDIO, body, {"Content-Type": "multipart/form-data; boundary=test"})) as res:
        check(json.load(res))
    for data in (wav[:-4], b"RIFF", b"x"*(voice.LIMIT+1)):
        reject(AUDIO, dict(audio_base64=b64(data)))
    reject(AUDIO, dict(audio_base64=b64(wav), mime_type="audio/mp3"))
    print("6E gate 1 PASS")

    reject(CHAT, dict(messages=[message("http://example.invalid/example.png")]))
    reject(IMAGE, dict(image_base64=b64(b"BMbad")))
    reject(IMAGE, dict(image_base64=b64(b"x"*(vision.LIMIT+1))))
    for ext, data, left, right in pictures():
        assert getattr(vision, ext)(data).shape == (96, 96, 3)
        uri = f"data:image/{ext};base64,"+b64(data)
        result = request(IMAGE, dict(image_base64=uri, prompt="Describe"))
        check(result)
        assert result["grid"][0][::2] == [left, right]
        row = message(uri)
        reply = request(CHAT, dict(messages=[row], max_tokens=24, temperature=0))
        text = reply["choices"][0]["message"]["content"].lower()
        print(ext, text, reply["x_gaia_media_context"])
        assert text.strip(" .\n").replace(",", "").split() == result["grid"][0]
        assert reply["x_gaia_telemetry"]["memory"]["graph_recaptures"] == 0
        assert r.recaptures == 0 and graphs == tuple(g.graph for g in r.decoder.graphs.values())
    print("6E gate 2 PASS")
    peak = api.state()["vram"]
    assert max(peak["peak_allocated_gib"], peak["peak_reserved_gib"]) <= 4.5
    print("6E gate 3 PASS", mode, peak)
    status = request("/v1/gaia/sidecar/status")
    assert status["device"] == mode and set(status["last"]) == {"voice", "vision"}
    check(status["last"]["vision"])
    with api.request("/") as res:
        html = res.read().decode()
    assert "http://" not in html and "https://" not in html
    assert all(k in html for k in ("encodeWav", "onpaste", "ondrop", "preview", "audio/transcriptions", "image_url"))
    subprocess.run(["node", "--check"], input=html.split("<script>")[1].split("</script>")[0].encode(), check=True)
    print("6E gate 4 PASS")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("cpu", "cuda_transient"):
        with live_server("127.0.0.1", 0, auto_sleep=False, sidecar_device=sys.argv[1]) as server:
            api.BASE = f"http://127.0.0.1:{server.server_port}"
            Thread(target=server.serve_forever, daemon=True).start()
            try:
                verify(server, sys.argv[1])
            finally:
                server.shutdown()
    else:
        for mode in ("cpu", "cuda_transient"):
            subprocess.run([sys.executable, "-u", "-m", __spec__.name, mode], check=True)
        # 6D chains 6C, 6B, 5C, 5B, TTFT and both pytest suites.
        subprocess.run([sys.executable, "-u", "-m", "moe2council.gaia_server.verify_phase6d"], check=True)
        print("6E gate 5 PASS")
