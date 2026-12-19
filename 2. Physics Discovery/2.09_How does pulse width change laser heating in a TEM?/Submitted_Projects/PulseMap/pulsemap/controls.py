"""Small notebook workbench. Callbacks run exactly the same finite-volume solver."""

from dataclasses import replace
from io import BytesIO
import ipywidgets as widgets
from .study import Transfer
from .figures import interactive_plot


def dashboard(cfg):
    def bar(value, low, high, step, title):
        return widgets.FloatSlider(
            value=value,
            min=min(value, low),
            max=max(value, high),
            step=step,
            description=title,
            readout_format=".2f",
            continuous_update=False,
            style={"description_width": "125px"},
            layout=widgets.Layout(width="395px", max_width="100%"),
        )

    controls = {
        "power_mW": bar(cfg.power_mW, 0, 15, 0.1, "Power (mW)"),
        "short_us": bar(cfg.short_us, 1, 1500, 1, "Short (µs)"),
        "long_ms": bar(cfg.long_ms, 2, 20, 0.1, "Reference (ms)"),
        "tau_us": bar(cfg.tau_us, 1, 1000, 1, "Rim τ (µs)"),
        "k_mo": bar(59, 20, 90, 1, "Hot k (W/m K)"),
        "loading": bar(1, 0.5, 1.25, 0.05, "Relative load"),
        "edge_factor": bar(1, 0.25, 2, 0.05, "Edge R factor"),
        "k_film": bar(0, 0, 43, 1, "Film k (W/m K)"),
    }
    output = widgets.Image(
        format="png", layout=widgets.Layout(width="980px", max_width="100%")
    )
    defaults = {k: c.value for k, c in controls.items()}
    suspended = False

    def draw(_=None):
        if suspended:
            return
        vals = {k: v.value for k, v in controls.items()}
        case = replace(
            cfg,
            **{k: vals.pop(k) for k in ("power_mW", "short_us", "long_ms", "tau_us")},
        )
        fig = interactive_plot(case, Transfer(**vals))
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=135, bbox_inches="tight")
        output.value = buf.getvalue()

    def reset(_):
        nonlocal suspended
        suspended = True
        for k, c in controls.items():
            c.value = defaults[k]
        suspended = False
        draw()

    button = widgets.Button(description="Reset inputs", icon="undo")
    for c in controls.values():
        c.observe(draw, names="value")
    button.on_click(reset)
    draw()
    grid = widgets.Box(
        list(controls.values()),
        layout=widgets.Layout(display="flex", flex_flow="row wrap"),
    )
    return widgets.VBox([grid, button, output])


def passivity_lab():
    """CW-only exploration. An incompatible fit cannot modify any simulation."""
    from .study import BEAM, D_MO, SLOPE, edge_for

    obs = widgets.Dropdown(
        options=[
            ("Whole disk", "mean"),
            ("Centre", 0.0),
            ("Half radius", 0.5),
            ("Outer ring", 0.9),
        ],
        value="mean",
        description="Probe",
    )
    k = widgets.FloatSlider(value=59, min=10, max=100, step=1, description="k (W/m K)")
    eta = widgets.FloatSlider(
        value=1.0, min=0.25, max=1.0, step=0.01, description="Delivery"
    )
    a = widgets.FloatSlider(value=6, min=3, max=8, step=0.1, description="Bare A (%)")
    out = widgets.HTML()

    def update(_=None):
        edge = edge_for(k.value, a.value / 100, obs.value, eta.value)
        kmin = (
            BEAM.shape(obs.value)
            * BEAM.overlap()
            * (a.value / 100)
            * eta.value
            / (D_MO * 1000 * SLOPE)
        )
        valid = edge >= 0.0
        status = "Passive fit" if valid else "Incompatible assumptions"
        color = "#006b61" if valid else "#a3401e"
        out.value = (
            f"<p style='background:white;border-left:4px solid {color};padding:10px;color:#142f44'>"
            f"<b style='color:{color}'>{status}</b> &nbsp; Required edge resistance "
            f"{edge * 1e-6:+.3f} MK/W &nbsp; · &nbsp; Minimum k {kmin:.2f} W/(m K)</p>"
        )

    items = [obs, k, eta, a]
    for c in items:
        c.observe(update, names="value")
    update()
    return widgets.VBox(
        [
            widgets.Box(
                items, layout=widgets.Layout(display="flex", flex_flow="row wrap")
            ),
            out,
        ]
    )
