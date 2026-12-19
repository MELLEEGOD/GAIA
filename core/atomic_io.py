"""Durable atomic file replacement, including short Windows sharing conflicts."""

import os
from pathlib import Path
import tempfile
import time


_WINDOWS = os.name == "nt"


def atomic_write(path, data):
    atomic_write_chunks(path, (data,))


def atomic_write_chunks(path, chunks):
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix="." + path.name, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            for chunk in chunks:
                stream.write(chunk)
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(12):
            try:
                os.replace(temporary, path)
                break
            except PermissionError as error:
                if not _WINDOWS or getattr(error, "winerror", None) not in (5, 32, 33) or attempt == 11:
                    raise
                # Never unlink the destination to work around a sharing lock.
                time.sleep(min(.01 * 2**attempt, .25))
        if hasattr(os, "O_DIRECTORY"):
            descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
