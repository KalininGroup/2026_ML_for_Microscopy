"""Challenge 3.13 skill factory: Claude writes a microscope skill, the twin runs it, the outcome goes back, until it holds on all development seeds.
The finished skill is plain Python with vendor AutoScript calls; no LLM is used when it runs.
python factory.py <task> --port 7524 [--iters 10] [--start old_skill.py] [--out folder]
Needs the `claude` command line tool (signed in), a running simulator and MLM3_DIR (see README.md). Every call, token count and test run is
logged in <out>/logs/<task>.jsonl. For this package only paths, --out, --model and the --remote options were changed; loop and prompt are as they were run."""
import argparse, json, re, shlex, subprocess, sys, tempfile, time; from pathlib import Path
R = Path(__file__).resolve().parent; DEV = [101, 102, 103, 104]; MODEL = "claude-opus-5-5"
SYSTEM = "You are a skill factory for transmission electron microscopes. You write robust, fast, self-calibrating Python routines for Thermo Fisher AutoScript. Reply with one short paragraph of reasoning and exactly one fenced code block."
API = open(R / "api_notes.md").read()
def sh(c, t=1800): r = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t); return r.stdout + (r.stderr[-1500:] if r.returncode else "")
def claude(prompt):
    t = time.time(); r = subprocess.run(["claude", "-p", "--model", MODEL, "--output-format", "json", "--tools", "", "--system-prompt", SYSTEM, "--strict-mcp-config", "--setting-sources", "", "--no-session-persistence"], input=prompt, capture_output=True, text=True, timeout=1500, cwd=tempfile.gettempdir())
    d = json.loads(r.stdout); u = d.get("usage", {})
    if d.get("is_error"): raise SystemExit("claude: " + str(d.get("result"))[:300])
    return d["result"], dict(seconds=round(time.time() - t), input_tokens=sum(u.get(k, 0) or 0 for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")), output_tokens=u.get("output_tokens"))
def main():
    global MODEL
    p = argparse.ArgumentParser(); p.add_argument("task"); p.add_argument("--port", type=int, default=7524); p.add_argument("--iters", type=int, default=10); p.add_argument("--host", default="", help="user@computer with the simulator, if it is not this one"); p.add_argument("--remote-dir", default="factory313", help="folder there that holds bench.py and work/"); p.add_argument("--remote-python", default="python3"); p.add_argument("--out", default=str(R / "runs")); p.add_argument("--model", default=MODEL); p.add_argument("--start", default=""); p.add_argument("--resume", action="store_true"); a = p.parse_args()
    MODEL = a.model; OUT = Path(a.out).resolve()
    for d in ("logs", "skills", "work"): (OUT / d).mkdir(parents=True, exist_ok=True)
    lg = open(OUT / f"logs/{a.task}.jsonl", "a"); T0 = time.time()
    def log(**k): k["t"] = round(time.time() - T0); lg.write(json.dumps(k) + "\n"); lg.flush(); print(a.task, {q: (str(v)[:260]) for q, v in k.items()}, flush=True)
    def bench(mode, f, seeds):
        if a.host: sh(f"scp -q {f} {a.host}:{a.remote_dir}/work/"); return sh(f"ssh -o BatchMode=yes {a.host} 'cd {a.remote_dir} && TEM_TWIN_LEAN=1 {a.remote_python} -u bench.py {mode} work/{Path(f).name} {a.task} {a.port} {' '.join(map(str, seeds))}'")
        return sh(" ".join(map(shlex.quote, [sys.executable, "-u", str(R / "bench.py"), mode, str(f), a.task, str(a.port), *map(str, seeds)])))
    spec = open(R / "tasks.md").read().split("## " + a.task + "\n")[1].split("\n## ")[0]; hist = []; best = (-1, None); cur = None
    def test(code, tag):
        nonlocal best
        f = OUT / f"work/{a.task}_{tag}.py"; f.write_text(code); t = time.time(); o = bench("skill", f, DEV); rows = []
        for l in o.splitlines():
            try: rows.append(json.loads(l))
            except ValueError: pass
        ok = [r for r in rows if r.get("ok")]; mt = sum(r.get("seconds", 300) for r in rows) / max(len(rows), 1); sc = len(ok) / len(DEV) / (1 + mt / 300)
        log(kind="test", tag=tag, passed=f"{len(ok)}/{len(DEV)}", mean_s=round(mt, 1), score=round(sc, 4), twin_s=round(time.time() - t), runs=[{k: r.get(k) for k in ("seed", "ok", "seconds", "check", "error", "refused")} for r in rows] or o[-600:])
        if sc > best[0]: best = (sc, code); (OUT / f"skills/{a.task}.py").write_text(code)
        return sc, len(ok), "\n".join(l[:3600] for l in o.splitlines())[-14000:]
    if a.start: cur = open(a.start).read(); sc, n, o = test(cur, "start"); hist.append(("the starting skill", cur, o))
    if a.resume:                                               # moved to another machine: repeat the earlier measurements, then go on
        for f in sorted((OUT / "work").glob(f"{a.task}_probe*.py"), key=lambda f: int(re.findall(r"\d+", f.stem)[-1])):
            n = int(re.findall(r"\d+", f.stem)[-1]); o = bench("probe", f, [DEV[(n - 1) % 4]]); hist.append(("measurement", f.read_text(), o[-9000:])); log(kind="replayed probe", step=n)
    i0 = len(hist) if a.resume else 0
    for i in range(i0, a.iters):
        h = "\n\n".join(f"### Step {k + 1}: {t}\n```python\n{c if k >= len(hist) - 2 else c[:700] + ' ...(shortened)'}\n```\nOutcome:\n{o if k >= len(hist) - 3 else o[:900]}" for k, (t, c, o) in enumerate(hist))
        q = f"""# Task
{spec}

Score of a skill = success rate over unseen seeds / (1 + mean time / 300 s): it must be right every time first, and then fast.

# Rules
{API}

# What was done so far (development seeds {DEV}; the final test uses other seeds)
{h or 'nothing yet'}

# Your move (step {i + 1} of {a.iters}; best so far {best[0]:.3f})
Either a measurement: a block that starts with the line `# PROBE` (a script with `m` and `params` defined, on seed {DEV[i % 4]}; print compact numbers, under 150 lines; it also may not read the truth), when a fact about the instrument is missing.
Or the complete skill file: a block that starts with the line `# SKILL`, with SKILL = {{"name": "{a.task}", "task": "{a.task}", "instrument": "TEM", "description": ..., "parameters": {{...}}}} and run(microscope, **params). Print compact diagnostics inside run: they come back to you. Never tune to one seed."""
        ans, use = claude(q); m = re.search(r"```(?:python)?\s*\n(.*?)```", ans, re.S); code = m.group(1) if m else ""; log(kind="llm", step=i + 1, **use, prompt_chars=len(q), what="probe" if "# PROBE" in code[:200] else "skill", reasoning=ans.split("```")[0][:900])
        if not code: hist.append(("no code block", "", "The reply had no code block.")); continue
        if "# PROBE" in code[:200]:
            f = OUT / f"work/{a.task}_probe{i + 1}.py"; f.write_text(code); t = time.time(); o = bench("probe", f, [DEV[i % 4]]); log(kind="probe", step=i + 1, twin_s=round(time.time() - t), out=o[:600]); hist.append(("measurement", code, o[-9000:]))
        else:
            sc, n, o = test(code, f"v{i + 1}"); hist.append((f"skill, {n}/4 passed, score {sc:.3f}", code, o))
            if n == 4 and sc > .9: break
    log(kind="end", best=round(best[0], 4))
if __name__ == "__main__": main()
