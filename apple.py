"""Bad Apple everywhere: drag a box over any part of the screen, and it plays there."""
import argparse
import ctypes
import subprocess
import sys
import threading
import time
import traceback
import win32api
import win32event
from badapple import snip, win
from badapple.frames import HERE


LEAD, TAIL = 1.0, 1.0  # seconds of plain screen before and after the show in a video


def play(act, film, sound=True, start=0.0, seconds=None, halt=lambda: False, cue=lambda i: None, take=None):
    """cue: gets to know which frame comes next. take: notes down what it looks like, see take.py."""
    from badapple import frames
    music = None
    if sound:
        try:
            import pygame
            pygame.mixer.init()
            music = pygame.mixer.music
            music.load(str(frames.AUDIO))
            music.play(start=start)
        except Exception as e:
            print(f"Playing without sound: {e}")
            music = None
    end = min(film.duration, start + seconds if seconds else film.duration)
    t0, t, shown, last = time.perf_counter() - start, start, 0, -1
    if take:
        take.t0, take.played, take.whole = t0, 0, False
    try:
        while True:
            if win.escape_pressed() or halt():
                break
            t = time.perf_counter() - t0
            if t >= end:
                for k in range(20):
                    act.settle((k + 1) / 20)
                    if take:
                        take.frame(end + (k + 1) / frames.FPS, time.perf_counter() - t0, act)
                    time.sleep(.02)
                if take:
                    take.whole = True
                break
            i = min(int(t * frames.FPS), len(film) - 1)
            if i == last:
                time.sleep(.002)
                continue
            last = i
            cue(i)
            if not act.frame(film[i], t, film[min(i + frames.LEAD, len(film) - 1)]):
                break
            shown += 1
            if take:
                take.frame(i / frames.FPS, t, act)
                take.played = min(end, (i + 1) / frames.FPS) - start
    finally:
        if music:
            music.stop()
    return shown / max(.001, min(t, end) - start)


def alone():
    """Starting it again stops the one that's playing and takes over."""
    stop = win32event.CreateEvent(None, True, False, "BadAppleEverywhereStop")
    lock = win32event.CreateMutex(None, False, "BadAppleEverywhere")
    if win32event.WaitForSingleObject(lock, 0) == win32event.WAIT_TIMEOUT:
        win32event.SetEvent(stop)
        if win32event.WaitForSingleObject(lock, 8000) == win32event.WAIT_TIMEOUT:
            raise SystemExit("The one that's already playing won't stop.")
    win32event.ResetEvent(stop)
    return lock, lambda: win32event.WaitForSingleObject(stop, 0) == win32event.WAIT_OBJECT_0


def record(stage, film, a, halt, tour):
    """Plays while filming. The video is put together afterwards, by a process of its own."""
    from badapple.camera import Camera
    from badapple.frames import AUDIO
    from badapple.take import SCREEN, Take
    where = HERE / "recordings"
    name = f"Bad Apple {time.strftime('%Y-%m-%d %H.%M.%S')}"
    take = Take(where / f"{name} (parts)")
    camera = Camera(take.folder / SCREEN)
    kernel, good = ctypes.windll.kernel32, False
    kernel.SetThreadExecutionState(0x80000003)  # nobody touches the mouse for minutes, but don't let the screen go dark
    try:
        if tour:
            tour.rehearse()
        camera.ready()
        began = time.perf_counter()
        camera.roll(began)
        time.sleep(LEAD)
        speed = play(stage, film, not a.mute, a.start, a.seconds, halt, tour.step if tour else lambda i: None, take)
        time.sleep(TAIL if take.whole else .1)
        good = camera.cut() > 0 and take.played > 1
        take.close(start=a.start, lead=LEAD, tail=TAIL if take.whole else 0, shift=take.t0 - began, corner=stage.area[:2], screen=(0, 0),
                   sound=not a.mute and AUDIO.exists(), played=take.played, short=not take.whole or bool(a.seconds))
    finally:
        kernel.SetThreadExecutionState(0x80000000)
        camera.close()
        if not good:
            take.drop()
    if good:
        video = where / f"{name}.mp4"
        subprocess.Popen([sys.executable, "-m", "badapple.develop", str(take.folder), str(video)], cwd=HERE, creationflags=subprocess.CREATE_NO_WINDOW,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"Putting the video together. It shows up by itself when it's done:\n{video}")
    return speed


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--desktop", action="store_true", help="your real desktop icons perform instead")
    a.add_argument("--notepad", action="store_true", help="a blank Notepad page performs instead")
    a.add_argument("--box", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"), help="skip the snipping")
    a.add_argument("--bold", action="store_true", help="make writing in the figure stand out more than it really does")
    a.add_argument("--words", action="store_true", help="only words, icons and buttons move, not bars, rows and panels")
    a.add_argument("--raw", action="store_true", help=argparse.SUPPRESS)  # how it is now anyway
    a.add_argument("--record", action="store_true", help="make a video of it, while it goes through your full-size browsers and the desktop by itself")
    a.add_argument("--tour", action="store_true", help="go through them without making a video")
    a.add_argument("--stay", action="store_true", help="with --record: don't switch windows, only follow you when you do")
    a.add_argument("--visible", action="store_true", help="let other screen recorders see it (then it can't follow what you do)")
    a.add_argument("--mute", action="store_true")
    a.add_argument("--start", type=float, default=0, metavar="SECONDS")
    a.add_argument("--seconds", type=float, metavar="N", help="stop after N seconds")
    a = a.parse_args()
    if a.visible and (a.record or a.tour) or a.record and (a.desktop or a.notepad):
        raise SystemExit("--record and --tour only go with a snipped spot, and not with --visible.")
    lock, halt = alone()

    box = a.box
    if not (box or a.desktop or a.notepad):
        # Load the heavy parts while the mouse is busy, so the show starts sooner.
        ready = threading.Thread(target=lambda: __import__("badapple.stage"), daemon=True)
        s = snip.Snip()
        ready.start()
        box = s.ask()
        ready.join()
        if not box:
            return

    from badapple import frames, icons
    from badapple.journal import Journal, recover
    recover({"icons": icons.restore})
    film, act, tour = frames.load(), None, None
    try:
        if a.desktop:
            act = icons.Icons(Journal())
        elif a.notepad:
            from badapple.notepad import Notepad
            act = Notepad()
        else:
            from badapple.stage import Stage
            act = Stage(box, recordable=a.visible, bold=a.bold, every=not a.words)
            if a.tour or a.record and not a.stay:
                from badapple.tour import Tour
                tour = Tour(act, film, a.start, min(film.duration, a.start + a.seconds) if a.seconds else film.duration)
        if (a.record or a.tour) and not act.watch:
            raise RuntimeError("This Windows can't keep the show out of the film of the screen, so recording doesn't work here.")
        print("Playing. Press Esc to stop.")
        if a.record:
            speed = record(act, film, a, halt, tour)
        else:
            if tour:
                tour.rehearse()
            speed = play(act, film, not a.mute, a.start, a.seconds, halt, tour.step if tour else lambda i: None)
        print(f"Done ({speed:.0f} frames a second).")
    finally:
        if act:
            act.close()
        if tour:
            tour.back()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log = HERE / "cache" / "last error.txt"
        log.parent.mkdir(exist_ok=True)
        log.write_text(traceback.format_exc(), encoding="utf8")
        if sys.stderr is None:  # started without a console, so say it in a small box
            win32api.MessageBox(0, str(e), "Bad Apple Everywhere", 0x30)
        else:
            raise
