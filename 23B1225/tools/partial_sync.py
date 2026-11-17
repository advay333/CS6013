"""Keep an append-only progress file (generate_traces.py's `<out>.partial.jsonl`)
mirrored on HF while a long job runs, so a wiped MoLab session loses minutes,
not hours.

    sync = PartialSync(local_path, upload, every_s=600)   # upload(snapshot_path) -> None
    with sync:
        run the job ...                                   # a final upload happens on exit

    restore(local_path, download)                         # download() -> path | None

* Only whole lines are uploaded: the snapshot is the file cut at its last
  newline, so a line being appended at that moment is never shipped torn.
* An upload is skipped when nothing new was written since the last one.
* Upload errors are printed and never stop the job; the next tick retries.
* restore() never shrinks progress: the HF copy replaces the local file only
  if it holds more complete lines.
"""

from __future__ import annotations

import shutil
import tempfile
import threading
from pathlib import Path
from typing import Callable


def whole_lines(path: Path) -> bytes:
    data = path.read_bytes() if path.exists() else b""
    cut = data.rfind(b"\n")
    return data[: cut + 1] if cut >= 0 else b""


def count_lines(path: Path) -> int:
    return whole_lines(path).count(b"\n")


class PartialSync:
    def __init__(self, path, upload: Callable[[Path], None], every_s: float = 600.0, log=print):
        self.path, self.upload, self.every_s, self.log = Path(path), upload, every_s, log
        self.last_sent = -1
        self.uploads = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def push(self) -> bool:
        """Upload the current whole-line snapshot if it grew. Returns True if sent."""
        snap = whole_lines(self.path)
        n = snap.count(b"\n")
        if n == 0 or n == self.last_sent:
            return False
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d) / self.path.name
            tmp.write_bytes(snap)
            try:
                self.upload(tmp)
            except Exception as e:  # noqa: BLE001 - never kill the job over an upload
                self.log(f"[sync] upload of {self.path.name} failed ({type(e).__name__}: {e}); will retry")
                return False
        self.last_sent = n
        self.uploads += 1
        self.log(f"[sync] {self.path.name}: {n} lines on HF")
        return True

    def _loop(self) -> None:
        while not self._stop.wait(self.every_s):
            self.push()

    def __enter__(self) -> "PartialSync":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join(timeout=60)
        self.push()


def restore(path, download: Callable[[], "Path | None"], log=print) -> int:
    """Bring back the HF copy if it is ahead of the local file. Returns lines held."""
    path = Path(path)
    try:
        remote = download()
    except Exception as e:  # noqa: BLE001 - no remote copy yet
        log(f"[sync] no HF copy of {path.name} ({type(e).__name__})")
        remote = None
    local_n = count_lines(path)
    if remote is not None and count_lines(Path(remote)) > local_n:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".restore")
        tmp.write_bytes(whole_lines(Path(remote)))
        shutil.move(str(tmp), str(path))
        log(f"[sync] {path.name}: restored {count_lines(path)} lines from HF (local had {local_n})")
    return count_lines(path)
