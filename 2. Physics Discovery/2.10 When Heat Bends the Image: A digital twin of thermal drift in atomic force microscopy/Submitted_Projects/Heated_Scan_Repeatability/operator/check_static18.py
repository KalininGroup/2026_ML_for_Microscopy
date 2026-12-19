"""Inspect the 18N adapter contract. Never import a scientific module or read a data file."""
from __future__ import annotations

import argparse
import ast
from pathlib import Path


HERE = Path(__file__).resolve().parent


def source(path):
    data = path.read_text(encoding="utf-8")
    tree = ast.parse(data, filename=path.name)
    compile(tree, path.name, "exec")
    return tree


def need(ok, message):
    if not ok:
        raise ValueError(message)


def declarations(tree):
    return {v.name: v for v in tree.body if isinstance(v, ast.FunctionDef)}


def mapping(tree, name):
    nodes = [n for n in ast.walk(tree) if isinstance(n, ast.Assign)
             and any(getattr(t, "id", None) == name for t in n.targets)]
    need(len(nodes) == 1, f"Expected one {name} declaration")
    return nodes[0].value


def check(base, noise):
    application = source(HERE/"observed18.py")
    previous = declarations(source(base/"observed.py"))
    helpers = declarations(source(base/"forms16.py"))
    controller = declarations(source(noise/"controller18.py"))
    need({"_approval","withheld","prepare_arrays","_temperature_prefix"} <= previous.keys(),
         "The adjacent observed input API has changed")
    need({"allowance","require"} <= helpers.keys(), "The input form helpers have changed")
    need({"basis","through_s","error_mK"} <= {a.arg for a in previous["prepare_arrays"].args.kwonlyargs},
         "The array preparation request differs")
    need(len(controller["prepare"].args.args) == 1 and len(controller["bounds"].args.args) == 5,
         "The public controller signature has changed")
    outputs = mapping(controller["bounds"], "output")
    need(isinstance(outputs, ast.Call) and ast.unparse(outputs.func) == "dict",
         "Check the controller result structure")
    keys = {kw.arg for kw in outputs.keywords}
    need(keys == set(ast.literal_eval(mapping(application, "METHODS"))),
         "The requested comparison roster differs from the controller")
    names = ast.literal_eval(mapping(application, "DEPENDENCIES"))
    calls = [n for n in ast.walk(application) if isinstance(n, ast.Call)]
    used = sorted(ast.unparse(call) for call in calls
                  if isinstance(call.func, ast.Attribute)
                  and isinstance(call.func.value, ast.Name) and call.func.value.id in names)
    need(used == sorted([
        "controller18.prepare(rescan15.setup())", "rescan15.setup()",
        "controller18.bounds(setup, packet.knots, packet.readings, packet.baseline, packet.error_K)",
    ]), "Unapproved numerical entry point or changed argument order")
    need(sum(ast.unparse(c.func) == "observed.prepare_arrays" for c in calls) == 1,
         "The historical parser must be reused")
    for name in names:
        module = source(noise/(name+".py"))
        for node in ast.walk(module):
            if isinstance(node, ast.Import):
                imports = {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                imports = {(node.module or "").split(".")[0]}
            else:
                continue
            need(not imports.intersection({"trial","guard","launch","engine"}), "Private import in "+name)
    print(f"PASS   {len(names)} module interfaces and {len(keys)} controller outputs")
    print("Source inspection only. No solver, examples, trial or instrument accessed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=HERE)
    parser.add_argument("--noise", type=Path, default=HERE.parent/"noise")
    args = parser.parse_args()
    check(args.base, args.noise)
