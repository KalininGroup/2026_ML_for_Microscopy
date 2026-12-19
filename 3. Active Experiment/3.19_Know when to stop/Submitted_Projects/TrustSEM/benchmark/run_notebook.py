# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""Runs archive/notebook_16dec/TrustSEM.ipynb cell by cell with the Jupyter kernel and saves the outputs inside the file."""
import json
import queue
import sys
import time
from pathlib import Path

from jupyter_client.manager import KernelManager

RAIZ = Path(__file__).resolve().parent.parent
ruta = Path(sys.argv[1]) if len(sys.argv) > 1 else RAIZ / "archive/notebook_16dec/TrustSEM.ipynb"
nb = json.loads(ruta.read_text())
km = KernelManager()
km.kernel_cmd = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
km.start_kernel(cwd=str(RAIZ))
kc = km.client(); kc.start_channels(); kc.wait_for_ready(timeout=120)
fallos = 0
for n, c in enumerate(nb["cells"], 1):
    if c["cell_type"] != "code":
        continue
    t0 = time.time(); c["outputs"] = []
    msg_id = kc.execute("".join(c["source"]))
    while True:
        try:
            m = kc.get_iopub_msg(timeout=1500)
        except queue.Empty:
            raise SystemExit(f"celda {n}: sin respuesta")
        if m["parent_header"].get("msg_id") != msg_id:
            continue
        t, d = m["msg_type"], m["content"]
        if t == "stream":
            c["outputs"].append({"output_type": "stream", "name": d["name"], "text": d["text"].splitlines(True)})
        elif t in ("display_data", "execute_result"):
            o = {"output_type": t, "data": d["data"], "metadata": d.get("metadata", {})}
            if t == "execute_result": o["execution_count"] = d["execution_count"]
            c["outputs"].append(o)
        elif t == "error":
            fallos += 1
            c["outputs"].append({"output_type": "error", "ename": d["ename"], "evalue": d["evalue"], "traceback": d["traceback"]})
            print(f"ERROR en la celda {n}: {d['ename']}: {d['evalue']}")
        elif t == "status" and d["execution_state"] == "idle":
            break
    c["execution_count"] = n
    print(f"celda {n:2d} lista en {time.time() - t0:5.1f} s · {len(c['outputs'])} salidas", flush=True)
kc.stop_channels(); km.shutdown_kernel(now=True)
ruta.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
print("errores:", fallos, "· guardado", ruta, f"{ruta.stat().st_size / 1e6:.2f} MB")
