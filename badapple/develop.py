"""Puts the video together after the show: the film of your screen, with the show drawn on it from its notes. It has all the
time it needs for that, so every frame is exactly on time, and in between the show's 30 frames a second it adds 30 more."""
import gc
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from fractions import Fraction
from pathlib import Path
import numpy as np
from .frames import AUDIO, HERE
from .take import COLUMNS, MOVES, NOTES, SCREEN

RATE = 60
FADE = .45  # seconds in which one window turns into the next
CATCH_UP = 2.5  # a window can take a moment to show up. The film skips that, and gets back in time over so many seconds
SLOWEST = .9  # it's there by then
NOTICED = .15  # when you switch windows yourself, the show knows so many seconds later at most
IDLE = 1.5  # seconds after which a mouse that isn't moving is left out
WORKERS = 3  # processes that share the drawing
PATCH = 3  # see stage.put
NVIDIA = {"preset": "p5", "rc": "vbr", "cq": "24", "bf": "0", "g": "120", "b": "0", "maxrate": "40M", "bufsize": "80M", "spatial-aq": "1"}
PLAIN = {"preset": "veryfast", "crf": "20", "bf": "0", "g": "120"}


# ---- what was where, at any moment ------------------------------------------------------
class Notes:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.about = n = json.loads((self.folder / NOTES).read_text(encoding="utf8"))
        self.t, self.really, self.turn, self.at, self.n = (np.array(c) for c in list(zip(*n["frames"]))[:5])
        self.mouse = [f[5] for f in n["frames"]]
        self.moves = np.memmap(self.folder / MOVES, np.float32, "r").reshape(-1, COLUMNS) if self.n.sum() else np.zeros((0, COLUMNS), np.float32)
        self.start, self.lead, self.tail, self.shift = n["start"], n["lead"], n["tail"], n["shift"]
        self.total = round((self.lead + self.t[-1] - self.start + self.tail) * RATE)
        # When another window came to the front: from which note on, and when that really was.
        k = np.flatnonzero(np.diff(self.turn)) + 1
        self.cuts, self.cut_really = self.t[k], self.really[k]

    def film(self, n):
        """Which moment of Bad Apple picture n of the video is."""
        return n / RATE - self.lead + self.start

    def _rows(self, k):
        return np.array(self.moves[self.at[k]:self.at[k] + self.n[k]], float)

    def rows(self, t):
        """What to draw at this moment, in between two notes if need be."""
        k = int(np.searchsorted(self.t, t + 1e-6)) - 1
        if k < 0:
            return np.zeros((0, COLUMNS))
        a = self._rows(k)
        if k + 1 >= len(self.t):
            return a
        f = (t - self.t[k]) / (self.t[k + 1] - self.t[k])
        return a if f < .02 else between(a, self._rows(k + 1), f, self.turn[k] == self.turn[k + 1])

    def pointer(self, t):
        """Which pointer and where, if the mouse has just been used."""
        k = int(np.searchsorted(self.t, t + 1e-6)) - 1
        if k < 0 or not self.mouse[k]:
            return None
        near = [m for m in self.mouse[np.searchsorted(self.t, t - IDLE):k + 1] if m]
        if all(m[1:] == near[0][1:] for m in near):
            return None
        a, b = self.mouse[k], self.mouse[min(k + 1, len(self.t) - 1)] or self.mouse[k]
        f = min(1, (t - self.t[k]) / max(1e-6, self.t[min(k + 1, len(self.t) - 1)] - self.t[k]))
        return a[0], a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f


def between(a, b, f, same=True):
    """The rows of a frame that's a bit after a and before b. same: whether both are of the same window."""
    late = f >= .5 and same
    base, other = (b, a) if late else (a, b)
    if not len(a) or not len(b):
        return base
    key = lambda r: (r[:, 0] * 1e6 + r[:, 1]) * 4 + r[:, 2]
    k, m = key(base), key(other)
    order = np.argsort(m)
    at = order[np.searchsorted(m, k, sorter=order).clip(0, len(m) - 1)]
    both = (m[at] == k) & (base[:, 2] != PATCH)
    out, to = base.copy(), other[at]
    g = 1 - f if late else f
    d = to[:, 7:] - base[:, 7:]
    d[:, 4] = (d[:, 4] + 180) % 360 - 180  # turn the short way round
    out[both, 7:] += d[both] * g
    return out


# ---- the film of the screen --------------------------------------------------------------
def opened(path):
    import av
    box = av.open(str(path))
    v = box.streams.video[0]
    v.thread_type = "AUTO"
    return box, v


def stamps(path):
    """When each of its pictures was taken."""
    box, v = opened(path)
    with box:
        return np.sort([float(p.pts * p.time_base) for p in box.demux(v) if p.pts is not None])


def settled(path, moments):
    """For each of these moments: when the screen really began to change into the new window, and when that was
    all there. Or None if hardly anything changed."""
    found = []
    box, v = opened(path)
    with box:
        for c in moments:
            box.seek(int(max(0, c - NOTICED - .1) / v.time_base), stream=v)
            before, last, first, there = None, None, None, None
            for f in box.decode(v):
                t = float(f.pts * f.time_base)
                if t > c + SLOWEST:
                    break
                p = f.planes[0]
                now = np.frombuffer(p, np.uint8).reshape(-1, p.line_size)[::6, :f.width:6].astype(np.int16)
                if t <= c - NOTICED or before is None:
                    before = now
                elif (np.abs(now - last) > 10).mean() > .08:
                    first, there = first or t, t
                last = now
            real = first and (np.abs(last - before) > 10).mean() > .1
            found.append((first, there) if real else None)
    return found


class Screen:
    """Which picture of the film belongs to which moment. Windows that took a while to show up are there at once."""

    def __init__(self, notes, taken, there):
        self.notes, self.taken = notes, taken
        self.cuts = [(c, *s) for c, s in zip(notes.cuts, there) if s]

    def at(self, t):
        now = t + self.notes.shift
        for k, (c, r, s) in enumerate(self.cuts):
            if t >= c - 1e-6:
                then = self.cuts[k + 1][1] - .003 if k + 1 < len(self.cuts) else 1e9
                ahead = s + .002 - (c + self.notes.shift)
                now = min(t + self.notes.shift + max(0, ahead) * max(0, 1 - (t - c) / CATCH_UP), then)
            elif k == 0 or t >= self.cuts[k - 1][0]:
                now = min(now, r - .003)
        return int(np.clip(np.searchsorted(self.taken, now, "right") - 1, 0, len(self.taken) - 1))

    def fading(self, t):
        """The cut that's going on now, and how far along it is."""
        for k, (c, _, _) in enumerate(self.cuts):
            if c - 1e-6 <= t < c + FADE:
                x = (t - c) / FADE
                return k, x * x * (3 - 2 * x)
        return None, 1


# ---- drawing ----------------------------------------------------------------------------
class Painter:
    def __init__(self, notes, size):
        os.environ["SDL_RENDER_DRIVER"], os.environ["SDL_RENDER_SCALE_QUALITY"] = "opengl", "linear"
        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        import pygame
        from pygame._sdl2 import video
        from .stage import put
        self.pg, self.video, self.put, self.notes, self.size = pygame, video, put, notes, size
        pygame.display.init()
        self.window = pygame.Window("Bad Apple", size, hidden=True, borderless=True)
        self.gpu = video.Renderer(self.window, vsync=False)
        self.screen = video.Texture(self.gpu, size, streaming=True)
        self.sheets, self.mice, self.old, self.seen, self.fade = {}, {}, None, None, None

    def _picture(self, name):
        a = np.load(self.notes.folder / name)
        t = self.video.Texture.from_surface(self.gpu, self.pg.image.frombuffer(np.ascontiguousarray(a), (a.shape[1], a.shape[0]), "RGBA"))
        t.blend_mode = 1
        return t

    def _put(self, rows):
        x, y = self.notes.about["corner"]
        for n in np.unique(rows[:, 0]).astype(int).tolist():
            if n not in self.sheets:
                while len(self.sheets) > 5:
                    self.sheets.pop(next(iter(self.sheets)))
                self.sheets[n] = self._picture(f"sheet{n}.npy")
            self.sheets[n] = self.sheets.pop(n)  # used last
        rows[:, 7] += x
        rows[:, 8] += y
        self.put(((int(r[0]), 0, 0, *r[3:]) for r in rows.tolist()), self.sheets)

    def draw(self, t, page, fading=(None, 1)):
        """page: the screen itself, or None if it's the same as last time. Returns the picture, blue first."""
        which, k = fading
        rows = self.notes.rows(t)
        floor = rows[:, 2] == PATCH
        if which is not None and which != self.fade:  # from what's there without anyone on it
            old = self.gpu.to_surface() if self._ground(self.seen) else None
            self.old = old and self.video.Texture.from_surface(self.gpu, old)
            if self.old:
                self.old.blend_mode = 1
        self.fade = which
        if page is not None:
            self.screen.update(self.pg.image.frombuffer(page, self.size, "BGRA"))
        self.seen = rows[floor].copy()
        self._ground(rows[floor])
        if which is not None and self.old and k < 1:
            self.old.alpha = int(255 * (1 - k))
            self.old.draw()
        self._put(rows[~floor])
        mouse = self.notes.pointer(t)
        if mouse:
            n, x, y = mouse
            if n not in self.mice:
                self.mice[n] = self._picture(f"mouse{n}.npy")
            self.mice[n].draw(None, self.pg.FRect(x - self.notes.about["screen"][0], y - self.notes.about["screen"][1], *self.mice[n].get_rect().size))
        return self.gpu.to_surface()

    def _ground(self, patches):
        """The screen, and clean background where something has left."""
        if patches is None:
            return False
        self.gpu.clear()
        self.screen.draw()
        self._put(patches.copy())
        return True

    def close(self):
        self.sheets = self.mice = self.old = self.screen = self.gpu = None
        self.window.destroy()


def work(folder, first, last, path):
    """Makes the pictures from first up to last, and says how far it is."""
    import av
    notes, plan = Notes(folder), json.loads((Path(folder) / "plan.json").read_text())
    screen = Screen(notes, np.array(plan["taken"]), plan["there"])
    run_in = max(0, first - round(FADE * RATE) - 2)  # one window may be turning into the next right here
    wanted = [screen.at(notes.film(n)) for n in range(run_in, last)]
    pages, done, failed = queue.Queue(6), queue.Queue(6), []
    box, v = opened(Path(folder) / SCREEN)
    size = v.width, v.height

    def reading():
        try:
            need, k = sorted(set(wanted)), 0
            box.seek(int(max(0, screen.taken[need[0]] - .01) / v.time_base), stream=v)
            for f in box.decode(v):
                i = int(np.abs(screen.taken - float(f.pts * f.time_base)).argmin())
                if i == need[k]:
                    pages.put((i, np.ascontiguousarray(f.to_ndarray(format="bgra", src_colorspace="ITU709"))))
                    k += 1
                    if k == len(need):
                        return
            raise RuntimeError("the film of the screen is shorter than it should be")
        except Exception as e:
            failed.append(e)
            pages.put(None)

    def writing():
        try:
            with av.open(str(path), "w", format="matroska") as to:
                out, k = encoder(to, size), 0
                while (pic := done.get()) is not None:
                    a = np.frombuffer(pic.get_buffer().raw, np.uint8).reshape(size[1], size[0], 4)
                    f = av.VideoFrame.from_ndarray(a, "bgra").reformat(format="yuv420p", dst_colorspace="ITU709")
                    f.pts, f.time_base, k = k, Fraction(1, RATE), k + 1
                    to.mux(out.encode(f))
                to.mux(out.encode(None))
        except Exception as e:
            failed.append(e)
            while done.get() is not None:
                pass
    threads = [threading.Thread(target=t, daemon=True) for t in (reading, writing)]
    for t in threads:
        t.start()
    painter, now = Painter(notes, size), None
    for n, i in zip(range(run_in, last), wanted):
        page = None
        if i != now:
            got = pages.get()
            if got is None:
                break
            now, page = got
        t = notes.film(n)
        pic = painter.draw(t, page, screen.fading(t))
        if n >= first:
            done.put(pic)
            if n % 20 == 0:
                print(n - first, flush=True)
        if failed:
            break
    done.put(None)
    threads[1].join()
    painter.close()
    if failed:
        raise failed[0]
    print("done", flush=True)


def encoder(box, size):
    """The best way to make a video that works on this computer."""
    from av.error import FFmpegError
    from .camera import plain_colours
    for name, how in (("h264_nvenc", NVIDIA), ("libx264", PLAIN)):
        import av
        try:
            c = av.CodecContext.create(name, "w")
            c.width, c.height, c.pix_fmt, c.time_base, c.framerate, c.options = *size, "yuv420p", Fraction(1, RATE), Fraction(RATE), how
            c.open()
        except FFmpegError:
            continue
        out = box.add_stream(name, rate=RATE, options=how)
        out.width, out.height, out.pix_fmt = *size, "yuv420p"
        plain_colours(out.codec_context)
        return out
    raise RuntimeError("no way to make a video on this computer")


# ---- the whole thing --------------------------------------------------------------------
def music(start, seconds, before, fade):
    """The song from there on, with silence before it. fade: seconds in which it ends, if it's cut short."""
    import av
    rate, bits = 48000, []
    with av.open(str(AUDIO)) as box:
        to = av.AudioResampler("fltp", "stereo", rate)
        for f in box.decode(audio=0):
            bits += [r.to_ndarray() for r in to.resample(f)]
    song = np.concatenate(bits, 1)[:, round(start * rate):][:, :round(seconds * rate)]
    n = min(song.shape[1], round(fade * rate))
    if n:
        song[:, -n:] *= np.linspace(1, 0, n, dtype=np.float32) ** 2
    return np.pad(song, ((0, 0), (round(before * rate), 0))).astype(np.float32), rate


def join(parts, notes, path):
    """Puts the pieces behind each other, with the song."""
    import av
    boxes = [av.open(str(p)) for p in parts]
    with av.open(str(path), "w", format="mp4", options={"movflags": "faststart"}) as to:
        out = to.add_stream_from_template(boxes[0].streams.video[0])
        song = None
        if notes.about["sound"]:
            sound, rate = music(notes.start, notes.about["played"], notes.lead, .8 if notes.about["short"] else 0)
            song = to.add_stream("aac", rate=rate, layout="stereo", options={"b": "256k"})
        base = 0
        for box in boxes:
            v, last = box.streams.video[0], 0
            for p in box.demux(v):
                if p.pts is None:
                    continue
                n = round(p.pts * p.time_base * RATE)
                last = max(last, n + 1)
                p.time_base, p.pts, p.dts, p.duration = Fraction(1, RATE), base + n, base + n, 1
                p.stream = out
                to.mux(p)
            base += last
            box.close()
        if song:
            for k in range(0, sound.shape[1], 1024):
                f = av.AudioFrame.from_ndarray(np.ascontiguousarray(sound[:, k:k + 1024]), "fltp", "stereo")
                f.sample_rate, f.pts, f.time_base = rate, k, Fraction(1, rate)
                to.mux(song.encode(f))
            to.mux(song.encode(None))


def develop(folder, path, tell=lambda share: None, workers=WORKERS):
    """Makes the video of a take. tell: gets to know how far it is, from 0 to 1."""
    folder = Path(folder)
    notes = Notes(folder)
    taken = stamps(folder / SCREEN)
    there = settled(folder / SCREEN, notes.cut_really + notes.shift)
    (folder / "plan.json").write_text(json.dumps({"taken": taken.tolist(), "there": there}))
    edges = [round(notes.total * k / workers) for k in range(workers + 1)]
    parts = [folder / f"part{k}.mkv" for k in range(workers)]
    how_far, said = [0] * workers, [""] * workers
    helpers = [subprocess.Popen([sys.executable, "-m", "badapple.develop", "--part", str(folder), str(a), str(b), str(p)], cwd=HERE, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS)
               for a, b, p in zip(edges, edges[1:], parts)]

    def listen(k):
        for line in helpers[k].stdout:
            said[k] = (said[k] + line)[-3000:] if not line.strip().isdigit() else said[k]
            if line.strip().isdigit():
                how_far[k] = int(line)
    ears = [threading.Thread(target=listen, args=(k,), daemon=True) for k in range(workers)]
    try:
        for e in ears:
            e.start()
        while any(h.poll() is None for h in helpers) and not any(h.poll() for h in helpers):
            tell(.98 * sum(how_far) / notes.total)
            time.sleep(.1)
    finally:
        for h in helpers:
            if h.poll() is None:
                h.kill()
            h.wait(10)
    for e, h in zip(ears, helpers):
        e.join(5)
        h.stdout.close()
    for k, h in enumerate(helpers):
        if not said[k].strip().endswith("done"):
            raise RuntimeError(f"Couldn't put the video together.\n{said[k]}")
    half = path.with_name(path.stem + " (unfinished).mp4")
    join(parts, notes, half)
    half.replace(path)
    tell(1)


def show(folder, path):
    """Does it with a little window that says how far it is, and then shows you the file."""
    import tkinter as tk
    from tkinter import ttk
    root = tk.Tk()
    root.title("Bad Apple Everywhere")
    root.resizable(False, False)
    says = tk.StringVar(value="Putting the video together...")
    tk.Label(root, textvariable=says, padx=24, pady=12).pack()
    bar = ttk.Progressbar(root, length=320, maximum=1)
    bar.pack(padx=24, pady=(0, 18))
    root.update_idletasks()
    root.geometry(f"+{root.winfo_screenwidth() - root.winfo_reqwidth() - 40}+{root.winfo_screenheight() - root.winfo_reqheight() - 110}")
    root.protocol("WM_DELETE_WINDOW", root.withdraw)  # closing the window doesn't stop it, or the show would be lost
    far, failed = [0], []

    def run():
        try:
            develop(folder, path, lambda x: far.__setitem__(0, x))
        except Exception as e:
            failed.append(e)
    job = threading.Thread(target=run, daemon=True)
    job.start()

    def look():
        bar["value"] = far[0]
        says.set(f"Putting the video together... {far[0]:.0%}")
        root.after(200, look) if job.is_alive() else root.destroy()
    look()
    root.mainloop()
    if failed:
        raise failed[0]
    clear(folder)
    subprocess.Popen(f'explorer /select,"{path}"')


def clear(folder):
    """The film of the screen and the notes aren't needed any more. They show your whole screen, so make sure they're gone."""
    if (Path(folder) / NOTES).exists():
        gc.collect()  # a file that's still open can't be deleted
        for _ in range(20):
            shutil.rmtree(folder, ignore_errors=True)
            if not Path(folder).exists():
                break
            time.sleep(.25)


if __name__ == "__main__":
    if sys.argv[1] == "--part":
        work(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
    else:
        try:
            show(Path(sys.argv[1]), Path(sys.argv[2]))
        except Exception as e:
            import traceback
            import win32api
            (HERE / "cache" / "last error.txt").write_text(traceback.format_exc(), encoding="utf8")
            win32api.MessageBox(0, f"{e}\n\nWhat was filmed is still in\n{sys.argv[1]}", "Bad Apple Everywhere", 0x30)
