"""Starts the official test (mlm3.gui_agent) with its own ports, so that two tests at once do not share a simulator.

By default the simulators always use the same ports: a second test would connect to the simulator of the first one and both would
go wrong. Only the ports change here, and what was opened is closed at the end; the tasks and the score are those of the challenge.
With --no-start the usual ports are used (simulators that are already open)."""
import os, random, socket, subprocess, sys, time
from mlm3 import edmore, gui_agent as ga

KEYS = ("port", "link", "wb", "page")


def _free(port):
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def private_ports():
    """Adds a free step to all the ports; child programs inherit the same one (variable MLM3_PORTS)."""
    step = os.environ.get("MLM3_PORTS")
    if step is None:
        ports = [g[k] for g in ga.GUIS.values() for k in KEYS if k in g] + [8320]
        steps = [n * 1000 for n in range(1, 40)]
        random.shuffle(steps)
        step = next(n for n in steps if all(_free(p + n) for p in ports))
        os.environ["MLM3_PORTS"] = str(step)
    for g in ga.GUIS.values():
        for k in KEYS:
            if k in g:
                g[k] += int(step)


def start_twins(guis, log=print):
    """Like the one in mlm3.gui_agent, but the SEM simulator also gets its ports, and we check that all of them have started."""
    root, procs = edmore.setup(), []
    env = dict(os.environ, TEM_TWIN_WAVE_CACHE=os.environ.get("TEM_TWIN_WAVE_CACHE", "1"))
    for g in guis:
        c = ga.GUIS[g]
        if c["kind"] == "TEM":
            cmd, cwd = ["-m", "tem_twin3", "--no-browser", "--port", c["port"], "--link-port", c["link"], "--workbench-port", c["wb"],
                        *c["args"]], "talos-twin"
        else:
            cmd, cwd = ["-m", "sem_twin", "--no-browser", "--api-port", c["port"], "--page-port", c["page"], "--workbench-port",
                        c["page"] + 10], "sem-twin"
        log("starting %s: %s" % (g, " ".join(map(str, cmd[1:]))), flush=True)
        procs.append(subprocess.Popen([sys.executable, *map(str, cmd)], cwd=root / "vendor" / cwd, env=env,
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
    time.sleep(25)
    for g, p in zip(guis, procs):
        if p.poll() is not None:
            for q in procs:
                q.terminate()
            sys.exit("The %s simulator did not start." % g)
    return procs


if "--no-start" not in sys.argv:
    private_ports()
    ga.start_twins = start_twins

def summary(res):
    """Plain summary at the end: score of each microscope, tasks passed and which ones failed."""
    names = {"sem": "SEM", "tem200": "TEM 200 kV", "tem300": "TEM 300 kV"}
    print("\n" + "-" * 60)
    for g, score in res["per_gui"].items():
        rows = [r for r in res["runs"] if r["gui"] == g and r["task"] != "parse_gui"]
        bad = ["%s (layout %s)" % (r["task"], r["layout_seed"]) for r in rows if not r["ok"]]
        print("%-11s score %.3f   tasks passed: %d of %d   failed: %s" % (
            names[g], score, len(rows) - len(bad), len(rows), ", ".join(bad) or "none"))
    if len(res["per_gui"]) < len(names):
        print("(The total below counts the microscopes that were not tested as 0.)")
    print("-" * 60)


if __name__ == "__main__":
    run = ga.evaluate

    def evaluate(*a, **k):
        res = run(*a, **k)
        summary(res)
        return res

    ga.evaluate = evaluate
    ga.main()
