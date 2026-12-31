"""Films the screen without the show in it, in a process of its own. The graphics card does nearly all the work,
so the show doesn't notice. What the show looked like is added later, see develop.py."""
import subprocess
import sys
import threading
import time
from fractions import Fraction
from pathlib import Path

RATE = 60
TICKS = 90000  # per second
NVIDIA = {"preset": "p3", "rc": "constqp", "qp": "14", "bf": "0", "g": "60"}
PLAIN = {"preset": "ultrafast", "crf": "12", "bf": "0", "g": "60"}


class Camera:
    def __init__(self, path):
        self.helper = subprocess.Popen(
            [sys.executable, "-m", "badapple.camera", str(path)], cwd=Path(__file__).parent.parent, text=True,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW)

    def ready(self):
        """Waits until it can start right away."""
        said = self.helper.stdout.readline().strip()
        if said != "ready":
            raise RuntimeError(f"Can't film the screen: {said or 'the camera stopped by itself'}")

    def roll(self, t0):
        """Film from now on. t0: which moment on time.perf_counter() counts as 0 in the film."""
        self._say(f"roll {t0!r}")

    def cut(self):
        self._say("cut")
        said = self.helper.stdout.readline().strip()
        self.helper.wait(20)
        if not said.startswith("done"):
            raise RuntimeError(f"The camera stopped halfway: {said or 'no reason given'}")
        return int(said.split()[1])

    def _say(self, what):
        try:
            self.helper.stdin.write(what + "\n")
            self.helper.stdin.flush()
        except OSError:
            pass  # it's gone; cut() says so

    def close(self):
        self.helper.kill()
        self.helper.wait(5)


def source():
    """Pictures of the screen at a steady rate, and how far the graphics card's clock is behind ours."""
    import av.filter
    from av.error import FFmpegError
    lost = None
    while True:
        try:
            g = av.filter.Graph()
            last = g.add("ddagrab", f"framerate={RATE}:draw_mouse=0")
            for name, how in (("hwdownload", None), ("format", "bgra"), ("scale", "out_color_matrix=bt709:out_range=tv:flags=neighbor"),
                              ("format", "yuv444p"), ("buffersink", None)):
                now = g.add(name, how) if how else g.add(name)
                last.link_to(now)
                last = now
            g.configure()
            behind = 1e9
            while True:
                f = last.pull()
                t = float(f.pts * f.time_base)
                behind, lost = min(behind + 1e-6, time.perf_counter() - t), None  # it's never ahead, and sometimes picked up late
                yield f, t + behind
        except FFmpegError:  # the screen is locked, or Windows asks for permission, or its size changes
            lost = lost or time.perf_counter()
            if time.perf_counter() - lost > 5:
                raise
            time.sleep(.2)


def plain_colours(c):
    """Say which kind of video colours these are, the usual ones for HD, or every player guesses for itself."""
    c.color_range, c.colorspace, c.color_primaries, c.color_trc = 1, 1, 1, 1


def main():
    import av
    heard, t0 = [], None

    def listen():
        for line in sys.stdin:
            heard.append(line.split())
        heard.append(["cut"])  # the show is gone
    threading.Thread(target=listen, daemon=True).start()
    said, box, n, before = False, None, 0, -1
    for f, t in source():
        if not said:
            box, out = opened(sys.argv[1], (f.width, f.height))
            print("ready", flush=True)
            said = True
        while heard:
            what = heard.pop(0)
            if what[0] == "roll":
                t0 = float(what[1])
            else:
                for p in out.encode(None):
                    box.mux(p)
                box.close()
                print("done", n, flush=True)
                return
        if t0 is not None and t > t0:
            f.pts, f.time_base = max(before + 1, round((t - t0) * TICKS)), Fraction(1, TICKS)
            before, n = f.pts, n + 1
            for p in out.encode(f):
                box.mux(p)


def opened(path, size):
    """The file, and a stream that is known to work on this computer."""
    import av
    from av.error import FFmpegError
    for name, how in (("h264_nvenc", NVIDIA), ("libx264", PLAIN)):
        box = av.open(str(path), "w", format="matroska")
        out = box.add_stream(name, rate=RATE, options=how)
        out.width, out.height, out.pix_fmt = *size, "yuv444p"
        out.codec_context.time_base = Fraction(1, TICKS)
        plain_colours(out.codec_context)
        try:
            out.codec_context.open()
            return box, out
        except FFmpegError:
            box.close()
    raise RuntimeError("no way to make a video on this computer")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"{type(e).__name__}: {e}".replace("\n", " "), flush=True)
