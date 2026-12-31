"""Video -> black/white masks. True means dark in the original video."""
import shutil
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent.parent
VIDEO, AUDIO = (next((d / f"bad apple.{kind}" for d in (HERE, HERE.parent) if (d / f"bad apple.{kind}").exists()), HERE / f"bad apple.{kind}")
                for kind in ("mp4", "mp3"))  # in this folder or the one above
CACHE = HERE / "cache" / "frames_120x90.npz"
FPS = 30.0
LEAD = 2  # frames; about how long a part needs to get into place
COLS, ROWS = 120, 90
WEB_COLS, WEB_ROWS = 48, 36


class Frames:
    def __init__(self, packed):
        self.packed = packed

    def __len__(self):
        return len(self.packed)

    def __getitem__(self, i):
        return np.unpackbits(self.packed[i], count=COLS * ROWS).reshape(ROWS, COLS).astype(bool)

    @property
    def duration(self):
        return len(self) / FPS


def shrink(mask, cols, rows):
    """Downscale a mask by majority vote over equal blocks where possible."""
    import cv2
    return cv2.resize(mask.astype(np.float32), (cols, rows), interpolation=cv2.INTER_AREA) > 0.5


def load():
    if not VIDEO.exists():
        raise RuntimeError(f"The Bad Apple video is missing. Put it here: {VIDEO}")
    if CACHE.exists() and CACHE.stat().st_mtime >= VIDEO.stat().st_mtime:
        with np.load(CACHE) as z:
            return Frames(z["packed"])
    import cv2
    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise RuntimeError(f"Can't open the video: {VIDEO}")
    print("First run: preparing frames...")
    out, web = [], []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        out.append(np.packbits(cv2.resize(g, (COLS, ROWS), interpolation=cv2.INTER_AREA) < 128))
        web.append(np.packbits(cv2.resize(g, (WEB_COLS, WEB_ROWS), interpolation=cv2.INTER_AREA) < 128))
    cap.release()
    CACHE.parent.mkdir(exist_ok=True)
    np.savez_compressed(CACHE, packed=np.array(out))
    (HERE / "extension" / "frames.bin").write_bytes(np.array(web).tobytes())
    if AUDIO.exists():
        shutil.copyfile(AUDIO, HERE / "extension" / "bad_apple.mp3")
    return Frames(np.array(out))
