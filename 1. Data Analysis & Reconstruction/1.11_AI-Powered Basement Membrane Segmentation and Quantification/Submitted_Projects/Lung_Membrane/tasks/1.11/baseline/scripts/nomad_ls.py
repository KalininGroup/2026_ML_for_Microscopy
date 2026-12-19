"""Recursively list the NOMAD upload raw dir (no login). Usage: python nomad_ls.py"""
import json, urllib.request, urllib.parse
B = "https://nomad.physik.hu-berlin.de/backend/api/v1/uploads/NE1mfyAZTMGXYMzBg_bhCQ/rawdir/"
def ls(path):
    out, after = [], None
    while True:
        u = B + urllib.parse.quote(path) + "?page_size=500" + (f"&page_after_value={after}" if after else "")
        d = json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "python"})))
        out += d["directory_metadata"]["content"]
        after = d["pagination"].get("next_page_after_value")
        if not after: return out
def walk(path, depth=0):
    for e in ls(path):
        p = (path + "/" if path else "") + e["name"]
        print(f"{'  '*depth}{'F' if e['is_file'] else 'D'} {e['size']:>12} {p}")
        if not e["is_file"] and ".ipynb_checkpoints" not in p: walk(p, depth + 1)
walk("")
