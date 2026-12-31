"""Thin Win32 helpers. Everything here works on other programs' windows."""
import ctypes
import ctypes.wintypes as W
import win32con, win32gui

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except OSError:
    pass
u = ctypes.WinDLL("user32")

def escape_pressed():
    return bool(u.GetAsyncKeyState(win32con.VK_ESCAPE) & 0x8000)


def desktop_listview():
    """(top-level host, icon view, the list of icons itself)"""
    found = []

    def see(h, _):
        d = win32gui.FindWindowEx(h, 0, "SHELLDLL_DefView", None)
        if d:
            found.append((h, d, win32gui.FindWindowEx(d, 0, "SysListView32", None)))
        return True

    win32gui.EnumWindows(see, None)
    return found[0] if found else (0, 0, 0)
