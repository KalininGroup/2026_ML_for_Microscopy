"""Puts the judge's checker into the package while it is built. Its one home is shared/interface/judgement.py."""
import pathlib
from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class Checker(BuildHookInterface):
    def initialize(self, version, build_data):
        home = pathlib.Path(self.root).parent / "interface/judgement.py"
        if home.exists():
            build_data["force_include"][str(home)] = "mask_inbox/judgement.py"
        elif not (pathlib.Path(self.root) / "mask_inbox/judgement.py").exists():  # it is there when built from a source archive
            raise FileNotFoundError(f"{home} is missing. Build the app inside the whole repository.")
