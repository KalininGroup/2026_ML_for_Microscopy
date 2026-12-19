"""The judges that come with the tool. Each is a folder here, with a function called judge (its format: shared/interface/judgement.py) and a
card.json: its date, how it decides in a sentence, and what was measured with it. Nothing else in the app may hold words, limits or numbers
of one judge. "--judge v5" uses another one than the default. A new version comes in with: uv run shared/app/judge_numbers.py take PATH:FUNCTION v8"""
import importlib, json, pathlib
from . import cards, plain

DEFAULT = "v7"  # the judge of the tool. To change it, change this line and nothing else

HERE, BEFORE = pathlib.Path(__file__).resolve().parent, {"built_in_judge": "v5", "without_models": "v5", "v6": "v6"}  # results from before can name judges that are gone


def names():
    return sorted(f.parent.name.replace("_", ".") for f in HERE.glob("*/card.json"))


def shipped(spec):
    """The name of the judge that "built-in", "sample" or a name stands for. None for a judge from outside."""
    return DEFAULT if spec in ("built-in", "sample") else spec if spec in names() else None


def ours(name):
    """The name of the judge of ours, also one that is gone, that made some results. None for one from outside."""
    return shipped(name) or BEFORE.get(name)


def folder(name):
    return HERE / name.replace(".", "_")  # Python cannot import a folder with a point in its name


def card(name):
    return json.loads((folder(name) / "card.json").read_text(encoding="utf-8"))


def page(text, spec="built-in"):
    """A page of the docs, with the numbers of the judge that is in use."""
    name = shipped(spec)
    return cards.fill(text, name and card(name), card)


def files(name):
    """What its answers depend on: its own files, and those of v5, on which later ones build. Not the card."""
    return sorted({HERE / "plain.py", *(f for d in {name, "v5"} for f in folder(d).rglob("*") if f.suffix in (".py", ".json") and f.name != "card.json")})


def load(name):
    return importlib.import_module(f".{folder(name).name}", __name__).judge


def __getattr__(name):
    """A judge in a file from outside may build on what v5 is made of: from mask_inbox.judge import checks, CFG, N"""
    if name.startswith("__"):
        raise AttributeError(name)
    return getattr(importlib.import_module(".v5", __name__), name)
