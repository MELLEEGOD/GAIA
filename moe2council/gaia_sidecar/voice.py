"""16 kHz mono input for local ASR or an explicitly non-linguistic fallback."""
import io
import struct
import subprocess
import tempfile
import wave
from pathlib import Path

import torch
import torch.nn.functional as F

LIMIT = 10 << 20
RATE = 16000


def decode(data):
    if (len(data) > LIMIT or data[:4] != b"RIFF" or data[8:12] != b"WAVE"
            or int.from_bytes(data[4:8], "little") + 8 != len(data)):
        raise ValueError("Expected a PCM WAV up to 10 MiB")
    try:
        with wave.open(io.BytesIO(data)) as wav:
            channels, width, rate, frames, codec, _ = wav.getparams()
            if (channels not in (1, 2) or width not in (1, 2, 3) or codec != "NONE"
                    or not 8000 <= rate <= 192000 or not 0 < frames <= rate * 300):
                raise ValueError("Expected 8/16/24-bit mono/stereo PCM, 8–192 kHz, up to 5 minutes")
            raw = bytearray(wav.readframes(frames + 1))
            if len(raw) != frames * width * channels:
                raise ValueError("Truncated PCM")
    except (wave.Error, EOFError, struct.error, OSError, RuntimeError) as exc:
        raise ValueError("Invalid WAV") from exc
    if width == 2:
        x = torch.frombuffer(raw, dtype=torch.int16).float() / 32768
    else:
        x = torch.frombuffer(raw, dtype=torch.uint8)
        if width == 1:
            x = (x.float() - 128) / 128
        else:
            a, b, c = x.view(-1, 3).unbind(1)
            x = (a.float() + b.float()*256 + c.view(torch.int8).float()*65536) / 8388608
    x = x.view(-1, channels).mean(1)
    if rate != RATE:
        n = max(1, round(frames * RATE / rate))
        x = F.interpolate(x.view(1, 1, 1, -1), (1, n), mode="bilinear",
                          align_corners=False, antialias=True).flatten()
    energy = F.pad(x, (0, -len(x) % 320)).view(-1, 320).square().mean(1)
    active = (energy > max(1e-5, energy.max().item() * .001)).nonzero().flatten()
    speech = x[320*int(active[0]):320*(int(active[-1])+1)] if len(active) else x[:0]
    return speech, dict(duration_sec=frames/rate, speech_sec=len(speech)/RATE)


def acoustic(x):
    if not len(x):
        return dict(text="", transcribed=False, rms=0., zero_crossing_hz=0.)
    rms = x.square().mean().sqrt().item()
    crossings = (x[1:].signbit() != x[:-1].signbit()).sum().item()
    hz = round(crossings * RATE / (2 * len(x)))
    return dict(text=f"[Audio activity, {hz} Hz crossing rate. Speech recognition unavailable.]",
                transcribed=False, rms=round(rms, 5), zero_crossing_hz=hz)


def command(argv):
    """Trusted local argv with a {wav} placeholder. Read plain text from stdout."""
    def transcribe(x):
        with tempfile.TemporaryDirectory() as root:
            path = str(Path(root) / "speech.wav")
            with wave.open(path, "wb") as out:
                out.setparams((1, 2, RATE, 0, "NONE", ""))
                out.writeframes((x.clamp(-1, 1)*32767).short().numpy().tobytes())
            return subprocess.run([a.replace("{wav}", path) for a in argv], check=True,
                                  timeout=120, stdout=subprocess.PIPE, encoding="utf-8").stdout.strip()
    return transcribe


def whisper(path):
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    processor = WhisperProcessor.from_pretrained(path, local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(
        path, local_files_only=True, use_safetensors=True).cpu().eval()

    def transcribe(x):
        def chunk(samples):
            features = processor(samples.numpy(), sampling_rate=RATE, return_tensors="pt")
            ids = model.generate(features.input_features, max_new_tokens=384)
            return processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
        return " ".join(chunk(part) for part in x.split(30 * RATE))
    return transcribe
