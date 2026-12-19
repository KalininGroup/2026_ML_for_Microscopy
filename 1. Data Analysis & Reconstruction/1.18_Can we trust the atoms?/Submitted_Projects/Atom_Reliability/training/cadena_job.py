"""Varios entrenamientos seguidos en una maquina y una sola evaluacion al final. --plan directo|datos"""
import argparse, os, subprocess, sys
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--plan"); p.add_argument("--desde", type=int, default=0); p.add_argument("--hasta", type=int, default=99); p.add_argument("--quick", type=int, default=0); a, _ = p.parse_known_args()
B = dict(arch="restormer", loss="atoms", lam=.03, defects=.8, scan=.7, white=.5, plus="lacunaridad", mu=.1); FT = dict(init="m_restormer", lr=2e-4, iters=2500)
PLAN = {
    # la red pinta directamente donde hay atomos, sin limpiar; igual en todo lo demas a m_restormer. Despues, fotos reales con modelo fisico
    "directo": [dict(B, run="d_mapa", target="mapa", iters=8000), dict(B, run="d_mapa_fis", target="mapa", init="d_mapa", lr=2e-4, iters=2500, real=1., fis=1)],
    # mas datos: BiFeO3 (mitad), fotos reales con menos peso y todo junto. Control ya hecho: r_restormer_ctrl
    "datos": [dict(B, **FT, run="r_bfo", bfo=.25), dict(B, **FT, run="r_real03", real=.3), dict(B, **FT, run="r_todo", bfo=.25, real=.3)],
    # unificar con Oscar: su red con su receta, con mas datos, con nuestra receta y con nuestra receta + su perdida de bordes
    # cruzar limpiar y localizar: control del mapa (mismos pasos, sin fotos), mapa con todos los datos, y promedios sin entrenar
    "cruce": [dict(B, run="d_mapa_ctrl", target="mapa", init="d_mapa", lr=2e-4, iters=2500), dict(B, run="d_todo", target="mapa", init="d_mapa", lr=2e-4, iters=2500, real=1., fis=1, bfo=.25)],
    # segunda semilla del par clave: limpiar frente a localizar
    "semilla_l": [dict(B, run="m_restormer_s1", iters=8000, seed=1)], "semilla_m": [dict(B, run="d_mapa_s1", target="mapa", iters=8000, seed=1)],
    # respetar el vacio en fotos reales: las dos redes del cruce, con columnas reales borradas o corridas
    "huecos": [dict(B, **FT, run="h_limpia", rh=1.), dict(B, run="h_mapa", target="mapa", init="d_mapa_fis", lr=2e-4, iters=2500, real=1., fis=1, rh=1.)],
    # misma receta, mismos datos, misma salida (imagen limpia): solo cambia la red. Comparar con m_restormer, m_restormer_s1 y o_resunet_receta
    "misma_receta": [dict(B, arch="nafnet", run="m_nafnet", iters=8000), dict(B, arch="unet", run="m_unet", iters=8000), dict(B, arch="oscar_resunet", run="m_resunet_s1", iters=8000, seed=1)],
    # AtomDuo (x_huecos) + escenas 3D: igual que h_limpia, pero parte de la red que ya vio 3D y sigue viendolo. La red del mapa no cambia
    "duo3d": [dict(B, **dict(FT, init="malla2_enlaces_s1"), run="h_limpia3d", rh=1., esc=.25)],
    "oscar": [dict(prog="oscar_train.py", net="oscar_resunet", run="o_resunet"), dict(prog="oscar_train.py", net="oscar_nafnet", run="o_nafnet"), dict(run="o_resunet_10k", arch="oscar_resunet", loss="oscar", iters=8000), dict(B, arch="oscar_resunet", run="o_resunet_receta", iters=8000), dict(B, arch="oscar_resunet", run="o_resunet_bordes", plus="lacunaridad+bordes", iters=8000)]}[a.plan][a.desde:a.hasta]
import boot; W = Path("/tmp/r118"); W.mkdir(exist_ok=True); boot.ready(W, dino=False, sets=("ladder", "training", "experimental")); names = []; bad = 0
for c in PLAN:
    c = dict(c); s = ""; prog = c.pop("prog", "train_atoms.py")
    if a.quick: s = "_humo"; c.update({} if prog != "train_atoms.py" else dict(iters=a.quick, eval_scenes=4)); c["init"] = c["init"] + (s if c.get("init", "").startswith("d_") else "") if c.get("init") else ""
    c["run"] += s; ck = Path("/opt/ml/checkpoints/ck.pt"); ck.exists() and ck.unlink(); arg = [v for k, w in c.items() if w != "" for v in (f"--{k}", str(w))]; print("+", arg, flush=True); r = subprocess.run([sys.executable, prog, *arg]).returncode; bad += r != 0; r or names.append(c["run"])
names += ["x_limpia_mapa", "x_todo_mapa"] if a.plan == "cruce" else []
names += ["x_huecos"] if a.plan == "huecos" else []
names += ["x_huecos3d"] if a.plan == "duo3d" else []
if not a.quick and names: bad += subprocess.run([sys.executable, "gpu_eval_job.py", "--nets", ",".join(names), "--tag", a.plan + (str(a.desde) if a.desde or a.hasta < 99 else "")]).returncode != 0
if not a.quick and a.plan == "huecos":
    for j in ("real_huecos2_job.py", "bfo_huecos_job.py"): bad += subprocess.run([sys.executable, j, "--redes", "m_restormer,h_limpia,d_mapa_fis,h_mapa,x_limpia_mapa,x_huecos"]).returncode != 0
if not a.quick and a.plan == "duo3d":   # mismas fotos para las cuatro combinaciones
    for j in ("real_huecos2_job.py", "bfo_huecos_job.py"): bad += subprocess.run([sys.executable, j, "--redes", "m_restormer,h_limpia3d,x_enlaces,x_huecos,x_huecos3d", "--sal", "duo3d"]).returncode != 0
sys.exit(int(bad > 0))
