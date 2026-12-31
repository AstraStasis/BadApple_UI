"""Takes the show through your windows: from the one you snipped, to every full-size browser, to the bare desktop
halfway, and back to where it began. It turns to the next one when the picture changes the most anyway."""
import ctypes
import ctypes.wintypes as W
import os
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import win32api
import win32con
import win32gui
import win32process
from . import frames, screen, win
from .sheet import Reader
from .watch import changed

BROWSERS = {"chrome", "msedge", "firefox", "opera", "opera_gx", "brave", "vivaldi", "arc", "zen", "librewolf", "waterfox",
            "chromium", "thorium", "floorp", "duckduckgo", "iexplore", "palemoon", "tor", "yandex", "browser", "whale", "comet", "dia", "helium"}
DESKTOP = "the desktop"
LEEWAY = 6, .3  # it may turn this many seconds sooner or later than evenly, or this much of a stop, whichever is less
SCENE = .3  # the picture has changed completely when this much of it has turned from black to white or back
KINDS = "Progman", "WorkerW", *screen.TASKBARS


class _Input(ctypes.Structure):
    _fields_ = [("kind", W.DWORD), ("rest", ctypes.c_ubyte * 36)]


def shown():
    """Windows that are up, front to back. Not the desktop, the taskbar, overlays, or what belongs to another one."""
    found, hidden = [], ctypes.c_int()

    def see(h, _):
        if win32gui.IsWindowVisible(h) and not win32gui.IsIconic(h) and win32gui.GetClassName(h) not in KINDS:
            screen.d.DwmGetWindowAttribute(W.HWND(h), 14, ctypes.byref(hidden), 4)
            a, b, A, B = win32gui.GetWindowRect(h)
            how = win32gui.GetWindowLong(h, win32con.GWL_EXSTYLE)
            if (not hidden.value and A > a and B > b and not how & (win32con.WS_EX_TOOLWINDOW | win32con.WS_EX_NOACTIVATE)
                    and not win32gui.GetWindow(h, win32con.GW_OWNER) and win32process.GetWindowThreadProcessId(h)[1] != os.getpid()):
                found.append(h)
        return True
    win32gui.EnumWindows(see, None)
    return found


def program(h):
    """Which program a window belongs to, like chrome."""
    try:
        p = win32api.OpenProcess(0x1000, False, win32process.GetWindowThreadProcessId(h)[1])
        name = ctypes.create_unicode_buffer(1024)
        n = W.DWORD(1024)
        ctypes.windll.kernel32.QueryFullProcessImageNameW(W.HANDLE(int(p)), 0, name, ctypes.byref(n))
        return os.path.splitext(os.path.basename(name.value))[0].lower()
    except win32api.error:
        return ""


def full_size(h):
    """Maximised, or covering the whole screen like after F11."""
    a, b, A, B = win32gui.GetWindowRect(h)
    x, y, X, Y = win32api.GetMonitorInfo(win32api.MonitorFromWindow(h, 2))["Monitor"]
    return win32gui.GetWindowPlacement(h)[1] == win32con.SW_SHOWMAXIMIZED or a <= x and b <= y and A >= X and B >= Y


def browsers():
    return [h for h in shown() if full_size(h) and program(h) in BROWSERS]


def bring(h):
    """To the front. Windows only lets a program do that if it was the last to give any input, so it gives some that does nothing."""
    win.u.SendInput(1, ctypes.byref(_Input()), ctypes.sizeof(_Input))
    try:
        win32gui.SetForegroundWindow(h)
    except win32gui.error:
        pass
    if win32gui.GetForegroundWindow() != h:  # it may still refuse while you're typing or clicking
        win.u.SwitchToThisWindow(W.HWND(h), True)


def _plainly(h, yes):
    """Whether it comes and goes at once, without the little animation."""
    screen.d.DwmSetWindowAttribute(W.HWND(h), 3, ctypes.byref(ctypes.c_int(yes)), 4)


class Windows:
    """Your windows, as they are now. back() puts them back like that."""

    def __init__(self, glass=0):
        """glass: the show's own window, which has to stay on top."""
        self.order, self.glass = shown(), glass
        self.down, self.job = [], None

    def show(self, h):
        """h: a window, or DESKTOP."""
        if h == DESKTOP:
            for k in reversed(shown()):  # from the back, so nothing shows up in between
                _plainly(k, True)
                win.u.ShowWindowAsync(k, win32con.SW_SHOWMINNOACTIVE)
                self.down.append(k)
        elif win32gui.IsWindow(h):
            if win32gui.IsIconic(h):
                win.u.ShowWindowAsync(h, win32con.SW_RESTORE)
            bring(h)

    def tidy(self, front, wait=True):
        """Once this one covers the screen, the others can come back behind it. wait: until they have."""
        down, self.down = [k for k in self.down if win32gui.IsWindow(k)], []
        hidden = [k for k in down if k != front and win32gui.IsIconic(k)]
        pin = bool(hidden) and not _pinned(front)
        if pin:  # they'd flash up in front for a moment, so this one is on top of everything until they're there
            _place(front, win32con.HWND_TOPMOST)
            if self.glass:
                screen.stay_on_top(self.glass)

        def come():
            for k in hidden:
                win.u.ShowWindowAsync(k, win32con.SW_SHOWNOACTIVATE)
            t = time.perf_counter()
            while any(map(win32gui.IsIconic, hidden)) and time.perf_counter() - t < 1:
                time.sleep(.01)
            if pin:
                _place(front, win32con.HWND_NOTOPMOST)
            for k in down:
                _plainly(k, False)
        self.job = threading.Thread(target=come)
        self.job.start()
        if wait:
            self.job.join()

    def back(self, front):
        """Everything as it was, with this one in front."""
        if self.job:
            self.job.join()
        for _ in range(10):
            self.show(front)
            if front == DESKTOP:
                return
            if win32gui.GetForegroundWindow() == front or not win32gui.IsWindow(front):
                break
            time.sleep(.05)
        time.sleep(.15 if self.down else 0)
        self.tidy(front)
        above = front
        for h in self.order:
            if h != front and win32gui.IsWindow(h) and not _pinned(h) and not _pinned(above):
                _place(h, above)
                above = h


def _pinned(h):
    return bool(win32gui.GetWindowLong(h, win32con.GWL_EXSTYLE) & win32con.WS_EX_TOPMOST)


def _place(h, behind):
    """Behind another window, or on top of all, without anything else changing."""
    win.u.SetWindowPos(W.HWND(h), W.HWND(behind), 0, 0, 0, 0, win32con.SWP_NOMOVE | win32con.SWP_NOSIZE | win32con.SWP_NOACTIVATE)


def route(first, others):
    """The stops: half of the browsers, the desktop, the other half, and back to the first."""
    others = [h for h in others if h != first]
    if first == DESKTOP and not others:
        return [first]
    half = (len(others) + 1) // 2
    before, after = others[:half], others[half:] or others[:1]
    return [first, *before, DESKTOP, *after, first]


def moments(film, start, end, before, after):
    """Frames at which to turn to the next stop, with so many before and after the desktop, which is right in the middle."""
    first, last = round(start * frames.FPS), min(len(film), round(end * frames.FPS))
    stay = (last - first) / (before + after + 1)
    mid = (first + last) / 2
    left, right = (mid - stay / 2 - first) / before, (last - mid - stay / 2) / after
    even = [first + left * (k + 1) for k in range(before)] + [mid + stay / 2 + right * k for k in range(after)]
    room = min(LEEWAY[0] * frames.FPS, LEEWAY[1] * min(stay, left, right))
    found = []
    for e in even:
        lo, hi = max(1, int(e - room)), min(len(film) - 1, int(e + room))
        pics = np.array([film[i] for i in range(lo - 1, hi + 1)])
        change = (pics[1:] != pics[:-1]).mean((1, 2))
        black = pics[1:].mean((1, 2))
        # Where the whole picture changes nobody misses what was there. All black or white is the next best.
        cost = 1 - np.minimum(change / SCENE, 1) - .6 * ((black > .97) | (black < .03)) + .5 * np.abs(np.arange(lo, hi + 1) - e) / max(1, room)
        found.append(int(lo + cost.argmin() - frames.LEAD))  # parts set off for a picture that much earlier
    return found


class Tour:
    def __init__(self, stage, film, start, end, others=None):
        self.stage, self.windows = stage, Windows(stage.hwnd)
        x0, y0, x1, y1 = stage.area
        x, y = x0 + (stage.box[0] + stage.box[2]) / 2, y0 + (stage.box[1] + stage.box[3]) / 2
        inside = lambda h: (lambda a, b, A, B: a <= x < A and b <= y < B)(*win32gui.GetWindowRect(h))
        self.first = next((h for h in self.windows.order if inside(h)), DESKTOP)
        self.stops = route(self.first, browsers() if others is None else others)
        self.when = []
        if len(self.stops) > 1:
            mid = self.stops.index(DESKTOP, 1)
            self.when = moments(film, start, end, mid, len(self.stops) - 1 - mid)
        self.at, self.known, self.late, self.check = 0, {}, None, None

    def rehearse(self):
        """Has a quick look at every stop before it starts, so that its UI is ready the moment it's needed."""
        s, look, spare = self.stage, self.stage.eye(), queue.Queue()
        s.watch.turn_to(s.scene, 1e6)  # don't mind any of this
        self.known[self.first] = s.now
        helpers = [Reader(), Reader(), s.reader]
        for h in helpers:
            spare.put(h)

        def read(*job):
            h = spare.get()
            try:
                return h(*job)
            finally:
                spare.put(h)
        try:
            with ThreadPoolExecutor(len(helpers)) as pool:
                jobs, before = {}, look()
                for h in dict.fromkeys(self.stops):
                    if h != self.first:
                        self._go(h)
                        before = self._still(look, before, .5 if h == DESKTOP else 1.5)  # a wallpaper may never stop
                        jobs[h] = pool.submit(read, before, s.unit, s.goes_on, s.every, screen.desk(s.area))
                self._go(self.first)
                self._still(look, before)
                for h, job in jobs.items():
                    self.known[h] = s.prepared(*job.result())
        finally:
            for h in helpers[:2]:
                h.close()
        s.turn_to(self.known[self.first])
        s.front = screen.in_front()[:2]

    def _go(self, h):
        self.windows.show(h)
        if h != DESKTOP and self.windows.down:
            time.sleep(.2)
            self.windows.tidy(h)

    def _still(self, look, before, most=1.5):
        """Waits until the window is there and has stopped changing."""
        t, last = time.perf_counter(), None
        while time.perf_counter() - t < most:
            time.sleep(.06)
            now, waited = look(), time.perf_counter() - t
            if waited > .25 and last is not None and changed(now, last).mean() < .01 and (waited > .5 or changed(now, before).mean() > .02):
                break
            last = now
        return now

    def step(self, i):
        """Before frame i is drawn."""
        if self.late and time.perf_counter() > self.late:
            self.windows.tidy(self.stops[self.at], wait=False)
            self.late = None
        if self.check and time.perf_counter() > self.check:
            h, self.check = self.stops[self.at], None
            if h != DESKTOP and win32gui.GetForegroundWindow() != h:
                self.windows.show(h)
        if self.at < len(self.when) and i >= self.when[self.at]:
            self.known[self.stops[self.at]] = self.stage.now  # as it was last
            self.at += 1
            h = self.stops[self.at]
            self.windows.show(h)
            self.check = time.perf_counter() + .1
            self.stage.turn_to(self.known[h])
            if h != DESKTOP and self.windows.down:
                self.late = time.perf_counter() + .5

    def back(self):
        self.windows.back(self.first)
