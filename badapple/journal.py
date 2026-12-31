"""Remembers how things were, on disk, before anything is touched."""
import json
from .frames import HERE

PATH = HERE / "cache" / "restore.json"


class Journal:
    def __init__(self, path=PATH):
        self.path, self.items = path, []

    def add(self, kind, **state):
        self.items.append({"kind": kind, **state})
        self._save()

    def done(self, kind, **match):
        self.items = [i for i in self.items if not (
            i["kind"] == kind and all(i.get(k) == v for k, v in match.items()))]
        self._save()

    def _save(self):
        if not self.items:
            self.path.unlink(missing_ok=True)
            return
        self.path.parent.mkdir(exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.items), encoding="utf8")
        tmp.replace(self.path)


def recover(restorers, path=PATH):
    """Undo whatever a crashed run left behind. Returns how many things were put back."""
    if not path.exists():
        return 0
    items, left, fixed = json.loads(path.read_text(encoding="utf8")), [], 0
    for item in items:
        try:
            restorers[item["kind"]](item)
            fixed += 1
        except Exception as e:
            print(f"Couldn't restore {item['kind']}: {e}")
            left.append(item)
    j = Journal(path)
    j.items = left
    j._save()
    return fixed
