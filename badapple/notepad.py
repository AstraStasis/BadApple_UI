"""Notepad: a blank note types itself into the figures. Your own notes are never written to."""
import ctypes
import subprocess
import time
import numpy as np
import win32con, win32gui
from . import win
from .frames import HERE, shrink

NOTE = HERE / "cache" / "bad apple stage.txt"
EDITS = ("RichEditD2DPT", "Edit", "RICHEDIT50W")


def editors():
    out = set()

    def see(h, _):
        if win32gui.GetClassName(h) == "Notepad":
            try:
                win32gui.EnumChildWindows(h, lambda c, _: win32gui.GetClassName(c) in EDITS and out.add(c) or True, None)
            except win32gui.error:
                pass
        return True

    win32gui.EnumWindows(see, None)
    return out


def text_length(h):
    return win32gui.SendMessage(h, win32con.WM_GETTEXTLENGTH, 0, 0)


class Notepad:
    label = "a blank note types itself into the figures"

    def __init__(self):
        NOTE.parent.mkdir(exist_ok=True)
        NOTE.write_text("")
        before = editors()
        subprocess.Popen(["notepad.exe", str(NOTE)])
        self.edit = 0
        for _ in range(60):
            time.sleep(.1)
            for h in editors() - before:
                top = win32gui.GetAncestor(h, 2)
                if NOTE.stem in win32gui.GetWindowText(top) and win32gui.IsWindowVisible(h) and text_length(h) == 0:
                    self.edit, self.top = h, top
            if self.edit:
                break
        else:
            raise OSError("couldn't get a blank Notepad page (if its tab is already open, close it and try again)")
        self.was = win32gui.GetWindowPlacement(self.top)
        win32gui.ShowWindow(self.top, win32con.SW_MAXIMIZE)
        time.sleep(.5)
        _, _, w, h = win32gui.GetClientRect(self.edit)
        self.rows = max(12, int(h / 20) - 1)
        self.cols = max(24, min(int(w / 9) - 4, round(self.rows * 4 / 3 * 2.1)))
        self.indent = " " * max(0, (int(w / 9) - 4 - self.cols) // 2)
        words = " ".join((HERE / "badapple" / "shapes.py").read_text(encoding="utf8").split())
        need = self.rows * self.cols
        self.ink = np.array(list((words * (need // len(words) + 1))[:need].replace(" ", "·"))).reshape(self.rows, self.cols)
        self.last = None

    def frame(self, mask, t, soon=None):
        if not win32gui.IsWindow(self.edit):
            return False
        m = shrink(mask, self.cols, self.rows)
        page = "\r\n".join(self.indent + "".join(r).rstrip() for r in np.where(m, self.ink, " "))
        if page != self.last:
            self._write(page)
            self.last = page
        return True

    def _write(self, s):
        done = ctypes.c_size_t()
        win.u.SendMessageTimeoutW(win.W.HWND(self.edit), win32con.WM_SETTEXT, 0, ctypes.c_wchar_p(s), 2, 500, ctypes.byref(done))

    def settle(self, k):
        pass

    def close(self):
        if win32gui.IsWindow(self.edit):
            self._write("")
            win32gui.SetWindowPlacement(self.top, self.was)
