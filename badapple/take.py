"""Notes of a show while it's being filmed: where every piece was, frame by frame. With these and the film of the
real screen, develop.py makes the video. That way nothing that holds the show up can be seen in it."""
import ctypes
import ctypes.wintypes as W
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from . import screen, win

COLUMNS = 13  # see stage.put
SCREEN, NOTES, MOVES = "screen.mkv", "notes.json", "moves.bin"


class _Cursor(ctypes.Structure):
    _fields_ = [("size", W.DWORD), ("flags", W.DWORD), ("handle", W.HANDLE), ("at", W.POINT)]


class _Icon(ctypes.Structure):
    _fields_ = [("icon", W.BOOL), ("x", W.DWORD), ("y", W.DWORD), ("mask", W.HBITMAP), ("colour", W.HBITMAP)]


win.u.GetIconInfo.argtypes = [W.HANDLE, ctypes.POINTER(_Icon)]
win.u.DrawIconEx.argtypes = [W.HDC, ctypes.c_int, ctypes.c_int, W.HANDLE, ctypes.c_int, ctypes.c_int, W.UINT, W.HANDLE, W.UINT]
screen.g.DeleteObject.argtypes = [W.HANDLE]


def pointer():
    """Where the mouse is and which pointer it has, or None if it's hidden."""
    c = _Cursor(ctypes.sizeof(_Cursor))
    win.u.GetCursorInfo(ctypes.byref(c))
    return (c.at.x, c.at.y, c.handle) if c.flags == 1 and c.handle else None


def portrait(handle, size=64):
    """A pointer's picture, see-through around it, and where in it the tip is."""
    i = _Icon()
    if not win.u.GetIconInfo(handle, ctypes.byref(i)):
        return None
    for b in (i.mask, i.colour):
        screen.g.DeleteObject(b)
    pad, seen = screen.Grab(0, 0, size, size), []
    for ground in (0, 255):  # on black and on white: where it differs, you can see through
        pad.view[:] = ground
        win.u.DrawIconEx(pad.dc, 0, 0, handle, 0, 0, 0, None, 3)
        screen.g.GdiFlush()
        seen.append(pad.view[..., 2::-1].astype(np.float32))
    alpha = np.clip(255 - (seen[1] - seen[0]).max(2), 0, 255)
    rgb = seen[0] * 255 / np.maximum(alpha, 1)[..., None]
    return np.dstack((rgb, alpha)).clip(0, 255).astype(np.uint8), i.x, i.y


class Take:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True)
        self.moves, self.rows = open(self.folder / MOVES, "wb"), 0
        self.frames, self.sheets, self.mice = [], set(), {}
        self.pool = ThreadPoolExecutor(1)  # writing big pictures would hold up the show

    def frame(self, t, really, stage):
        """t: when this should be seen, in seconds of the film. really: when it was."""
        for _, _, sheet, _ in stage.cast:
            if sheet.number not in self.sheets:
                self.sheets.add(sheet.number)
                self.pool.submit(np.save, self.folder / f"sheet{sheet.number}.npy", sheet.rgba)
        rows = np.array(stage.rows, np.float32).reshape(-1, COLUMNS)
        rows.tofile(self.moves)
        mouse = pointer()
        if mouse and mouse[2] not in self.mice:
            seen = portrait(mouse[2])
            self.mice[mouse[2]] = seen and (len(self.mice), *seen[1:])
            if seen:
                self.pool.submit(np.save, self.folder / f"mouse{len(self.mice) - 1}.npy", seen[0])
        look = mouse and self.mice[mouse[2]]
        self.frames.append((t, really, stage.turns, self.rows, len(rows), look and (look[0], mouse[0] - look[1], mouse[1] - look[2])))
        self.rows += len(rows)

    def close(self, **about):
        """about: whatever else develop.py needs to know."""
        self.moves.close()
        self.pool.shutdown()
        (self.folder / NOTES).write_text(json.dumps({**about, "frames": self.frames}), encoding="utf8")

    def drop(self):
        """It's not going to be used."""
        self.moves.close()
        self.pool.shutdown()
        shutil.rmtree(self.folder, ignore_errors=True)
