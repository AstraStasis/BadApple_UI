"""The desktop: your real icons run around and form the figures."""
import winreg
import numpy as np
import pythoncom
import win32con, win32gui
from win32com.client import Dispatch
from win32com.shell import shell, shellcon
from . import shapes, win
from .figure import Figure
from .frames import shrink

LVM_SETITEMPOSITION = 0x1000 + 15
LVM_GETITEMCOUNT = 0x1000 + 4
LVM_GETITEMSPACING = 0x1000 + 51
LVM_SETEXSTYLE = 0x1000 + 54
LVM_GETEXSTYLE = 0x1000 + 55
SNAP = 0x80000
SID_TOP_BROWSER = pythoncom.MakeIID("{4C96BE40-915C-11CF-99D3-00AA004AE837}")


def folder_view():
    windows = Dispatch("Shell.Application").Windows()
    d = windows.FindWindowSW(0, None, 8, 0, 1)
    d = d[0] if isinstance(d, tuple) else d
    sp = d._oleobj_.QueryInterface(pythoncom.IID_IServiceProvider)
    browser = sp.QueryService(SID_TOP_BROWSER, shell.IID_IShellBrowser)
    return browser.QueryActiveShellView().QueryInterface(shell.IID_IFolderView)


def layout():
    """[(name, x, y)] in the same order the icon list uses."""
    fv = folder_view()
    folder = fv.GetFolder(shell.IID_IShellFolder)
    out = []
    for i in range(fv.ItemCount(shellcon.SVGIO_ALLVIEW)):
        pidl = fv.Item(i)
        pidl = [pidl] if isinstance(pidl, bytes) else pidl
        x, y = fv.GetItemPosition(i)
        out.append((folder.GetDisplayNameOf(pidl, shellcon.SHGDN_FORPARSING), x, y))
    return out


def spots():
    """Where the pictures of the icons are on the screen, and how far apart they are. No icons if they're hidden."""
    _, _, lv = win.desktop_listview()
    if not lv or not win32gui.IsWindowVisible(lv):
        return [], (76, 100)
    pythoncom.CoInitialize()
    try:
        fv = folder_view()
        at = [fv.GetItemPosition(i) for i in range(fv.ItemCount(shellcon.SVGIO_ALLVIEW))]
        step = win32gui.SendMessage(lv, LVM_GETITEMSPACING, 0, 0)
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\Shell\Bags\1\Desktop") as key:
                size = winreg.QueryValueEx(key, "IconSize")[0]
        except OSError:
            size = 48
        size = size * win.u.GetDpiForWindow(lv) // 96
        return [(*win32gui.ClientToScreen(lv, (x, y)), *win32gui.ClientToScreen(lv, (x + size, y + size))) for x, y in at], (step & 0xffff, step >> 16)
    except pythoncom.com_error:  # Explorer is busy or restarting
        return [], (76, 100)


def place(lv, i, x, y):
    win32gui.SendMessage(lv, LVM_SETITEMPOSITION, i, (int(y) & 0xffff) << 16 | (int(x) & 0xffff))


def restore(item):
    _, _, lv = win.desktop_listview()
    win32gui.SendMessage(lv, win32con.WM_SETREDRAW, 1, 0)
    now = {name: i for i, (name, _, _) in enumerate(layout())}
    for _ in range(2):  # second pass settles anything that was nudged by a neighbour
        for name, x, y in item["icons"]:
            if name in now:
                place(lv, now[name], x, y)
    win32gui.SendMessage(lv, LVM_SETEXSTYLE, SNAP, SNAP if item["snap"] else 0)
    win32gui.ShowWindow(lv, win32con.SW_SHOWNA if item["visible"] else win32con.SW_HIDE)


class Icons:
    label = "your real icons form the figures"

    def __init__(self, journal, reveal=True):
        _, view, self.lv = win.desktop_listview()
        self.icons = layout()
        n = win32gui.SendMessage(self.lv, LVM_GETITEMCOUNT, 0, 0)
        if n != len(self.icons) or n < 8:
            raise OSError(f"needs at least 8 desktop icons, found {len(self.icons)}")
        if win32gui.GetWindowLong(self.lv, win32con.GWL_STYLE) & 0x100:
            raise OSError("turn off 'Auto arrange icons' first (right-click the desktop > View)")
        self.state = dict(icons=self.icons, visible=bool(win32gui.IsWindowVisible(self.lv)),
                          snap=bool(win32gui.SendMessage(self.lv, LVM_GETEXSTYLE, 0, 0) & SNAP))
        self.journal = journal
        journal.add("icons", **self.state)
        self.shell = Dispatch("Shell.Application") if reveal else None
        if self.shell:
            self.shell.MinimizeAll()
        win32gui.SendMessage(self.lv, LVM_SETEXSTYLE, SNAP, 0)
        win32gui.ShowWindow(self.lv, win32con.SW_SHOWNA)
        self.home = np.array([(x, y) for _, x, y in self.icons], float)
        self.at, self.sent = self.home.copy(), self.home.copy()
        self.flock, self.figure = shapes.Flock(n), Figure()
        l, t, r, b = win32gui.GetWindowRect(self.lv)
        bar = win32gui.FindWindow("Shell_TrayWnd", None)
        bl, bt, br, bb = win32gui.GetWindowRect(bar) if bar else (0, b, 0, b)
        floor = bt if bar and bt > t + 200 else b
        self.unit = min((r - l) / 40, (floor - t) / 30)
        self.origin = np.array([(r - l - 40 * self.unit) / 2 - 38, (floor - t - 30 * self.unit) / 2 - 30])
        self.low, self.high = np.zeros(2), np.array([r - l - 70, floor - t - 76], float)
        self.cast = None

    def frame(self, mask, t, soon=None):
        pts = self.flock.follow(self.figure(shrink(mask, 40, 30)))
        if pts is None:
            goal, self.cast = self.home, None
        else:
            spots = np.clip(self.origin + pts * self.unit, self.low, self.high)
            if self.cast is None:  # first positions: everyone takes the nearest spot
                self.cast = shapes.assign(self.at, spots)[1]
            goal = spots[self.cast]
        self.at += (goal - self.at) * .55
        self._send()
        return True

    def _send(self):
        """One batch with a single repaint; waiting for the reply keeps us from flooding Explorer."""
        post = win32gui.PostMessage
        post(self.lv, win32con.WM_SETREDRAW, 0, 0)
        for i in np.flatnonzero(np.abs(self.at - self.sent).max(1) >= 1):
            x, y = self.at[i]
            post(self.lv, LVM_SETITEMPOSITION, int(i), (int(y) & 0xffff) << 16 | (int(x) & 0xffff))
            self.sent[i] = self.at[i]
        post(self.lv, win32con.WM_SETREDRAW, 1, 0)
        win32gui.SendMessage(self.lv, LVM_GETITEMCOUNT, 0, 0)
        win32gui.InvalidateRect(self.lv, None, True)

    def settle(self, k):
        self.at += (self.home - self.at) * max(.25, k)
        self._send()

    def close(self):
        restore(self.state)
        self.journal.done("icons")
        if self.shell:
            self.shell.UndoMinimizeALL()
