"""The app around the judge. The format of a judge: shared/interface/judgement.py."""
import os, pathlib, sys

NAME, SHOWN = "grounded", "Grounded"  # the command, and the name that people read.
REPOSITORY = "https://github.com/will700/mic-hackathon"  # where strangers get the code. Also written in the docs. To move it, change it in both
PASSWORD = f"{NAME.upper()}_PASSWORD"  # the environment variable that opens --listen
SECRET = f"{NAME.upper()}_WEBHOOK_SECRET"  # and the one that signs messages to the lab, if the tool should not make one itself
FORMAT = 8          # raise it when the files in a results folder change shape, or when an old result may be wrong. Every case is then judged again
HERE = pathlib.Path(__file__).resolve().parent
SHARED = HERE.parents[1]  # shared/, where the interface checker and the lamella split live. Not there once the app is installed

# A new kind of object is one line here. Class 0 is always the background. "thin" things (membranes, one or two pixels
# wide) are kept when a picture is made smaller, instead of being outvoted by what is around them.
# "free" ones get their name and classes from the person (kinds.py). So ask a run or a case for its classes, and not this list.
# "deep": our judge takes only volumes of it (True) or only flat images (False). Its limits were never measured on the other.
OBJECTS = {
    "lamella": {"name": "Lamella", "classes": ["Background", "Platinum", "Lamella", "Crack", "Vacuum"], "deep": False},
    "vesicle": {"name": "Vesicles", "classes": ["Background", "Vesicle"], "thin": True, "deep": True},
    "placenta": {"name": "Placenta", "classes": ["Background", "Tissue"], "deep": True},
    "other": {"name": "Another object", "classes": ["Background", "Object"], "free": True},  # with its name: "other:Nucleus"
}


def docs(base):
    """The list of our docs as https://llmstxt.org wants it, for coding agents. Made from the list of pages. base: what goes before a page's file name."""
    import re
    head, text, rest = (HERE / "docs/README.md").read_text(encoding="utf-8").split("\n\n", 2)
    return f"# {SHOWN}\n\n> {text}\n\n" + re.sub(r"\]\((?=[\w-]+\.md)", lambda m: f"]({base}", rest.partition("\n## Credits")[0])  # a function, as the \\U in C:\\Users would mean something


def home():
    """Where this user's own settings are. RuntimeError if the account has no home folder."""
    return pathlib.Path(os.environ.get("APPDATA" if os.name == "nt" else "XDG_CONFIG_HOME") or pathlib.Path.home() / ".config") / NAME


def version():
    import importlib.metadata, tomllib
    try:
        return importlib.metadata.version(NAME)
    except importlib.metadata.PackageNotFoundError:  # started from the repository
        return tomllib.loads((HERE.parent / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]


class Problem(Exception):
    """Something went wrong and a person can act on it. The message is shown to them as it is. Problem(what is wrong, details, what to do)"""

    def __str__(self):  # else two or three parts are printed as a tuple
        return str(self.args[0]) if self.args else ""


def say_utf8():
    """What we print can hold any file name. Windows sends it to a file or another program in an old alphabet, and one letter that is
    not in there would stop the run."""
    for out in (sys.stdout, sys.stderr):
        out.reconfigure(encoding="utf-8", errors="backslashreplace")
