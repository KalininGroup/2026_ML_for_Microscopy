"""Optional fonts for the paper and film. Only the exact recorded inputs are accepted."""
from pathlib import Path
import hashlib
import json
from urllib.request import Request, urlopen

from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont


def main():
    src = Path(__file__).with_name("fonts.json")
    registry = json.loads(src.read_text(encoding="utf-8-sig"))
    out = src.resolve().parents[1] / "media" / "fonts"
    out.mkdir(exist_ok=True, parents=True)
    for name, item in registry["download"].items():
        target = out / name
        if target.parent != out or not item["url"].startswith(
            "https://raw.githubusercontent.com/google/fonts/" + registry["ref"] + "/ofl/"
        ):
            raise ValueError(name)
        if target.exists():
            data = target.read_bytes()
        else:
            with urlopen(Request(item["url"], headers={"User-Agent": "STEM-figure-replay"}), timeout=70) as stream:
                data = stream.read(8 * 1024 * 1024)
        if hashlib.sha256(data).hexdigest() != item["sha256"]:
            raise ValueError("Font or license digest mismatch: " + name)
        if not target.exists():
            target.write_bytes(data)
        print("verified", name)
    for filename, stem, weights in [
        ("SourceSans3[wght].ttf", "SourceSans3", (400, 500, 600, 700)),
        ("SourceSerif4[opsz,wght].ttf", "SourceSerif4", (400, 600)),
    ]:
        instance = TTFont(out / filename)
        for value in weights:
            axes = {"wght": value}
            if stem == "SourceSerif4":
                axes["opsz"] = 36
            face = instantiateVariableFont(instance, axes, inplace=False, updateFontNames=True)
            face.save(out / (stem + "-" + str(value) + ".ttf"))


if __name__ == "__main__":
    main()
