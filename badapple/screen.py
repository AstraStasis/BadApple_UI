"""Reads the live screen, and makes our own window see-through, click-through and unseen by it."""
import ctypes
import ctypes.wintypes as W
import os
import numpy as np
import win32con
import win32gui
import win32process
from . import win

u, g, d = win.u, ctypes.WinDLL("gdi32"), ctypes.WinDLL("dwmapi")
u.GetDC.argtypes, u.GetDC.restype = [W.HWND], W.HDC
u.ReleaseDC.argtypes = [W.HWND, W.HDC]
u.SetWindowDisplayAffinity.argtypes = [W.HWND, W.DWORD]
u.SetLayeredWindowAttributes.argtypes = [W.HWND, W.DWORD, ctypes.c_ubyte, W.DWORD]
g.CreateCompatibleDC.argtypes, g.CreateCompatibleDC.restype = [W.HDC], W.HDC
g.CreateDIBSection.argtypes = [W.HDC, ctypes.c_void_p, W.UINT, ctypes.POINTER(ctypes.c_void_p), W.HANDLE, W.DWORD]
g.CreateDIBSection.restype = W.HBITMAP
g.SelectObject.argtypes = [W.HDC, W.HGDIOBJ]
g.BitBlt.argtypes = [W.HDC] + [ctypes.c_int] * 4 + [W.HDC, ctypes.c_int, ctypes.c_int, W.DWORD]
g.CreateRectRgn.restype = W.HANDLE


class Grab:
    """Screenshots of one area, quickly. x, y are real desktop coordinates."""

    def __init__(self, x, y, w, h):
        self.area = x, y, w, h
        self.src = u.GetDC(None)
        self.dc = g.CreateCompatibleDC(self.src)
        head = np.array([40, w, -h, 1 | 32 << 16, 0, 0, 0, 0, 0, 0], np.int32).tobytes()
        bits = ctypes.c_void_p()
        self.bitmap = g.CreateDIBSection(self.src, head, 0, ctypes.byref(bits), None, 0)
        g.SelectObject(self.dc, self.bitmap)
        self.view = np.ctypeslib.as_array(ctypes.cast(bits, ctypes.POINTER(ctypes.c_ubyte)), (h, w, 4))

    def __call__(self):
        x, y, w, h = self.area
        g.BitBlt(self.dc, 0, 0, w, h, self.src, x, y, 0x00CC0020 | 0x40000000)
        return self.view[..., 2::-1].copy()  # RGB


def desktop():
    return tuple(u.GetSystemMetrics(i) for i in (76, 77, 78, 79))


def own_window():
    found = []

    def see(h, _):
        if win32process.GetWindowThreadProcessId(h)[1] == os.getpid() and win32gui.GetClassName(h) == "pygame":
            found.append(h)
        return True
    win32gui.EnumWindows(see, None)
    return found[0]


class _Blur(ctypes.Structure):
    _fields_ = [("flags", W.DWORD), ("on", W.BOOL), ("region", W.HANDLE), ("max", W.BOOL)]


def make_glass(h):
    """Transparent where nothing is drawn. Mouse and keyboard go to whatever is underneath."""
    d.DwmEnableBlurBehindWindow(W.HWND(h), ctypes.byref(_Blur(3, 1, g.CreateRectRgn(0, 0, -1, -1), 0)))
    ex = win32gui.GetWindowLong(h, win32con.GWL_EXSTYLE) & ~win32con.WS_EX_APPWINDOW
    win32gui.SetWindowLong(h, win32con.GWL_EXSTYLE, ex | win32con.WS_EX_LAYERED | win32con.WS_EX_TRANSPARENT
                           | win32con.WS_EX_NOACTIVATE | win32con.WS_EX_TOOLWINDOW)
    u.SetLayeredWindowAttributes(h, 0, 255, 2)


def stay_on_top(h):
    win32gui.SetWindowPos(h, win32con.HWND_TOPMOST, 0, 0, 0, 0,
                          win32con.SWP_NOMOVE | win32con.SWP_NOSIZE | win32con.SWP_NOACTIVATE)


def above(h):
    """Windows covering part of ours. Checking is quick; going back on top isn't, so check first."""
    x0, y0, x1, y1 = win32gui.GetWindowRect(h)
    found, hidden = set(), ctypes.c_int()
    n = win32gui.GetWindow(h, win32con.GW_HWNDPREV)
    while n and len(found) < 50:
        if win32gui.IsWindowVisible(n):
            a, b, A, B = win32gui.GetWindowRect(n)
            d.DwmGetWindowAttribute(W.HWND(n), 14, ctypes.byref(hidden), 4)  # hidden by Windows itself
            if a < x1 and A > x0 and b < y1 and B > y0 and not hidden.value:
                found.add(n)
        n = win32gui.GetWindow(n, win32con.GW_HWNDPREV)
    return found


TASKBARS = "Shell_TrayWnd", "Shell_SecondaryTrayWnd"


def windows(area):
    """Boxes of all windows showing in this area, and of the taskbars there, both counted from its corner.
    Overlays that let the mouse through don't count."""
    x0, y0, x1, y1 = area
    found, bars, hidden = [], [], ctypes.c_int()
    beside = win32con.WS_EX_TRANSPARENT | win32con.WS_EX_NOACTIVATE

    def see(h, _):
        if not win32gui.IsWindowVisible(h) or win32gui.IsIconic(h):
            return True
        a, b, A, B = win32gui.GetWindowRect(h)
        a, b, A, B = max(a, x0) - x0, max(b, y0) - y0, min(A, x1) - x0, min(B, y1) - y0
        kind = win32gui.GetClassName(h)
        if A - a < 3 or B - b < 3 or kind in ("Progman", "WorkerW"):
            return True
        if kind in TASKBARS:
            bars.append((a, b, A, B))
        elif not win32gui.GetWindowLong(h, win32con.GWL_EXSTYLE) & beside and win32process.GetWindowThreadProcessId(h)[1] != os.getpid():
            d.DwmGetWindowAttribute(W.HWND(h), 14, ctypes.byref(hidden), 4)
            if not hidden.value:
                found.append((a, b, A, B))
        return True
    win32gui.EnumWindows(see, None)
    return found, bars


def on_desktop(area):
    """If this area is just the desktop: boxes of the menus and little windows on it. Else None."""
    found = windows(area)[0]
    return found if sum((A - a) * (B - b) for a, b, A, B in found) < .08 * (area[2] - area[0]) * (area[3] - area[1]) else None


def desk(area):
    """What's on the desktop here, or None if there are windows in front of it."""
    if on_desktop(area) is None:
        return None
    from . import icons
    from .wallpaper import Desk
    boxes, step = icons.spots()
    x0, y0, x1, y1 = area
    boxes = [(a - x0, b - y0, A - x0, B - y0) for a, b, A, B in boxes if A > x0 and B > y0 and a < x1 and b < y1]
    return Desk(boxes, step, windows(area)[1])


def unseen(h, yes):
    """Leave our window out of screenshots, so we read the real screen and not ourselves."""
    return bool(u.SetWindowDisplayAffinity(h, 0x11 if yes else 0))


def in_front():
    h = win32gui.GetForegroundWindow()
    try:
        return h, win32gui.GetWindowRect(h), win32gui.GetWindowText(h)
    except win32gui.error:
        return h, None, None
