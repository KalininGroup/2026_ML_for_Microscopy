# claude drives a microscope through tools. manual loop so every call gets logged
# (the log + saved images are what go in the video / summary later)
import os, io, json, time, base64
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import anthropic

MODEL = os.environ.get("MIC_MODEL", "claude-opus-5-5")
SPENT = {"in": 0, "out": 0}   # running token totals, so callers can enforce a dollar cap


def dollars():
    # claude-opus-5-5 list price, $4 / $20 per million tokens
    return (4 * SPENT["in"] + 20 * SPENT["out"]) / 1e6


def png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=80, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def img_block(data):
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                         "data": base64.standard_b64encode(data).decode()}}


def show(a, title="", extent=None):
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(a, cmap="cividis", origin="lower", extent=extent)
    ax.set_title(title)
    return png(fig)


def plot(x, ys, labels=None, title="", xlabel=""):
    fig, ax = plt.subplots(figsize=(5, 3))
    for i, y in enumerate(np.atleast_2d(ys)):
        ax.plot(x, y, label=None if labels is None else labels[i])
    if labels:
        ax.legend()
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    return png(fig)


class Run:
    def __init__(self, name="run"):
        self.dir = os.path.join("runs", time.strftime("%m%d-%H%M%S") + "-" + name)
        os.makedirs(self.dir, exist_ok=True)
        self.n = 0

    def log(self, **kw):
        with open(os.path.join(self.dir, "log.jsonl"), "a") as f:
            f.write(json.dumps(kw, default=str) + "\n")

    def save_png(self, data, tag):
        self.n += 1
        p = os.path.join(self.dir, f"{self.n:03d}_{tag}.png")
        open(p, "wb").write(data)
        return p


def run_agent(task, tools, system="", max_steps=30, effort="high", name="run"):
    """tools: list of dicts with name, description, input_schema, fn.
    fn(**input) returns (text, [png bytes]) """
    client = anthropic.Anthropic()
    R = Run(name)
    fns = {t["name"]: t["fn"] for t in tools}
    defs = [{k: t[k] for k in ("name", "description", "input_schema")} for t in tools]
    messages = [{"role": "user", "content": task}]
    R.log(step=0, task=task, system=system)

    for step in range(1, max_steps + 1):
        resp = client.beta.messages.create(
            model=MODEL, max_tokens=16000, system=system, tools=defs, messages=messages,
            output_config={"effort": effort},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        )
        SPENT["in"] += resp.usage.input_tokens; SPENT["out"] += resp.usage.output_tokens
        messages.append({"role": "assistant", "content": resp.content})
        for b in resp.content:
            if b.type == "text" and b.text.strip():
                print(f"\n[claude] {b.text}")
                R.log(step=step, text=b.text)
        if resp.stop_reason == "refusal":
            print("refused:", resp.stop_details)
            break
        if resp.stop_reason == "pause_turn":
            continue
        if resp.stop_reason != "tool_use":
            break

        results = []
        for b in resp.content:
            if b.type != "tool_use":
                continue
            print(f"  -> {b.name}({json.dumps(b.input)})")
            try:
                text, images = fns[b.name](**b.input)
                content = [{"type": "text", "text": text}] + [img_block(im) for im in images]
                paths = [R.save_png(im, b.name) for im in images]
                R.log(step=step, tool=b.name, input=b.input, result=text, images=paths)
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": content})
            except Exception as e:
                R.log(step=step, tool=b.name, input=b.input, error=repr(e))
                results.append({"type": "tool_result", "tool_use_id": b.id,
                                "content": f"Error: {e!r}", "is_error": True})
        messages.append({"role": "user", "content": results})

    print(f"\nlog in {R.dir}")
    return messages, R


# ---- tool sets ----

def afm_tools(afm):
    nm = 1e9
    last = {}

    def scan_image(channel="HeightRetrace", I=None, trace="forward", direction="horizontal"):
        a = afm.scan([channel], I=I, trace=trace, direction=direction)[0].T
        last["img"] = a
        txt = (f"{channel}, I={I}, {direction} {trace}. shape {a.shape}, "
               f"range {a.min():.3g} to {a.max():.3g}, std {a.std():.3g}")
        return txt, [show(a, f"{channel} I={I}", afm.extent)]

    def trace_retrace(I, coord=0.0):
        f = afm.line(coord, "horizontal", I=I, trace="forward")[0].ravel()
        b = afm.line(coord, "horizontal", I=I, trace="backward")[0].ravel()
        gt = afm.line(coord, "horizontal")[0].ravel()
        err = np.mean(np.abs(f - b)) * nm
        x = np.linspace(afm.extent[0], afm.extent[1], len(f)) * 1e6
        im = plot(x, [gt * nm, f * nm, b * nm], ["no PID", "trace", "retrace"],
                  f"I={I}, line y={coord*1e6:.2f} um", "x (um)")
        return f"I={I}: mean |trace - retrace| = {err:.3f} nm", [im]

    def spectrum_at(x, y):
        afm.go_to(x, y)
        e, s = afm.spectrum()
        return (f"spectrum at ({x:.3g}, {y:.3g}) m, {s.shape[0]} channels x {s.shape[1]} points",
                [plot(e, s, title=f"({x*1e6:.2f}, {y*1e6:.2f}) um")])

    return [
        {"name": "scan_image", "fn": scan_image,
         "description": "Acquire a full 256x256 AFM image over 5x5 um. channel is one of "
                        f"{afm.channels}. I is the feedback integral gain (None = ideal feedback, "
                        "real instruments need about 0.5-30). trace forward/backward, direction horizontal/vertical.",
         "input_schema": {"type": "object", "properties": {
             "channel": {"type": "string"}, "I": {"type": ["number", "null"]},
             "trace": {"type": "string", "enum": ["forward", "backward"]},
             "direction": {"type": "string", "enum": ["horizontal", "vertical"]}}}},
        {"name": "trace_retrace", "fn": trace_retrace,
         "description": "Scan one horizontal line forward and backward at integral gain I and report "
                        "the mean height mismatch in nm. coord is the y position in meters (-2.5e-6 to 2.5e-6).",
         "input_schema": {"type": "object", "properties": {
             "I": {"type": "number"}, "coord": {"type": "number"}}, "required": ["I"]}},
        {"name": "spectrum_at", "fn": spectrum_at,
         "description": "Move the tip to (x, y) in meters and take a spectroscopy measurement.",
         "input_schema": {"type": "object", "properties": {
             "x": {"type": "number"}, "y": {"type": "number"}}, "required": ["x", "y"]}},
    ]


def stem_tools(stem):
    def overview():
        ny, nx = stem.image.shape
        return f"HAADF overview, {ny} x {nx} pixels (row, col)", [show(stem.image, "overview")]

    def eels(row, col):
        s = stem.spectrum(row, col)
        e = stem.energy
        top = e[np.argsort(s)[-3:]]
        return (f"EELS at ({row}, {col}), {len(s)} channels, energy axis {e[0]:.3g} to {e[-1]:.3g}. "
                f"strongest channels at {np.round(top, 3).tolist()}", [plot(e, s, title=f"({row}, {col})")])

    return [
        {"name": "overview", "fn": overview, "description": "Get the HAADF overview image.",
         "input_schema": {"type": "object", "properties": {}}},
        {"name": "eels", "fn": eels,
         "description": "Acquire an EELS spectrum at pixel (row, col) of the overview image. Each "
                        "acquisition costs beam dose, so use as few as needed.",
         "input_schema": {"type": "object", "properties": {
             "row": {"type": "integer"}, "col": {"type": "integer"}}, "required": ["row", "col"]}},
    ]
