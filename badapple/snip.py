"""Pick a rectangle with the mouse. The screen stays live underneath; only the cursor changes."""
import ctypes
import tkinter as tk
import win32con
import win32gui
from . import screen, win

SMALLEST = 24
CLEAR = "#010203"


class Snip:
    def __init__(self):
        self.box, self.start = None, None
        self.app = win32gui.GetForegroundWindow()
        x, y, w, h = (win.u.GetSystemMetrics(i) for i in (76, 77, 78, 79))
        self.root = tk.Tk()
        self.sheet = tk.Toplevel(self.root)
        for t in (self.root, self.sheet):
            t.withdraw()
            t.overrideredirect(True)
            t.geometry(f"{w}x{h}+{x}+{y}")
        # One sheet catches the mouse. It's 1/255 visible, as Windows lets clicks through at 0.
        self.root.attributes("-alpha", .0045)
        self.c = tk.Canvas(self.root, width=w, height=h, highlightthickness=0, cursor="crosshair", bg="#808080")
        self.c.pack()
        # The other shows the outline and nothing else. White on black, so it's visible on anything.
        self.sheet.attributes("-transparentcolor", CLEAR)
        self.o = tk.Canvas(self.sheet, width=w, height=h, highlightthickness=0, bg=CLEAR)
        self.o.pack()
        self.lines = [self.o.create_rectangle(0, 0, 0, 0, outline=c, width=n, state="hidden") for c, n in (("black", 3), ("white", 1))]
        self.c.bind("<Button-1>", self.press)
        self.c.bind("<B1-Motion>", self.drag)
        self.c.bind("<ButtonRelease-1>", self.release)
        self.c.bind("<Button-3>", lambda e: self.root.quit())

    def press(self, e):
        self.start = e.x, e.y

    def area(self, e):
        x, y = self.start
        w, h = self.c.winfo_width(), self.c.winfo_height()
        ex, ey = min(max(e.x, 0), w), min(max(e.y, 0), h)
        return min(x, ex), min(y, ey), max(x, ex), max(y, ey)

    def drag(self, e):
        if self.start:
            for i in self.lines:
                self.o.coords(i, *self.area(e))
                self.o.itemconfig(i, state="normal")

    def release(self, e):
        if not self.start:
            return
        a = self.area(e)
        self.start = None
        if a[2] - a[0] >= SMALLEST and a[3] - a[1] >= SMALLEST:
            self.box = a
            self.root.quit()
        else:  # a stray click: carry on waiting
            for i in self.lines:
                self.o.itemconfig(i, state="hidden")

    def _look_around(self):
        if win.escape_pressed():
            self.root.quit()
        self._stay_on_top()
        self.root.after(40, self._look_around)

    def _stay_on_top(self):
        mouse, outline = self.tops
        if screen.above(mouse) - {outline}:
            screen.stay_on_top(mouse)
            screen.stay_on_top(outline)

    def show(self):
        """On top without taking the keyboard, so the app you're in stays the active one."""
        self.tops = []
        for t, through in ((self.root, 0), (self.sheet, win32con.WS_EX_TRANSPARENT)):
            t.update_idletasks()
            h = win32gui.GetAncestor(t.winfo_id(), 2)
            self.tops.append(h)
            ex = win32gui.GetWindowLong(h, win32con.GWL_EXSTYLE)
            win32gui.SetWindowLong(h, win32con.GWL_EXSTYLE, ex | win32con.WS_EX_TOOLWINDOW | win32con.WS_EX_NOACTIVATE
                                   | win32con.WS_EX_LAYERED | through)
            win32gui.SetWindowPos(h, win32con.HWND_TOPMOST, 0, 0, 0, 0, win32con.SWP_NOMOVE | win32con.SWP_NOSIZE
                                  | win32con.SWP_NOACTIVATE | win32con.SWP_SHOWWINDOW)
        self.root.update()
        if self.app and win32gui.GetForegroundWindow() != self.app:  # Tk grabs it while starting up
            try:
                win32gui.SetForegroundWindow(self.app)
            except win32gui.error:
                pass
        self._stay_on_top()

    def ask(self):
        self.show()
        self._look_around()
        self.root.mainloop()
        self.root.destroy()
        for _ in range(2):  # until the outline is really off the screen
            ctypes.windll.dwmapi.DwmFlush()
        return self.box
