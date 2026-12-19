"""Compare the four measuring sessions with the settings stored in the files (run after the notebook).

Reads results/scores.csv and results/settings_that_vary.csv, writes results/sessions.csv and sessions.png.
"""
import pandas as pd

t = pd.read_csv("results/scores.csv").set_index("name")
s = pd.read_csv("results/settings_that_vary.csv", index_col=0)
p = "spm_probe_calibration_"
t["sensitivity_nm_per_V"] = s[p + "deflection_sensitivity"] * 1e9
t["setpoint_mV"] = s["z_ctrl_setpoint_value"] * 1e3
t["setpoint_nN"] = s["z_ctrl_setpoint_value"] * s[p + "deflection_sensitivity"] * s[p + "spring_constant"] * 1e9
t["wave_amplitude_mV"] = s["wavemode_amplitude_value"] * 1e3
t["elongation"] = t.corr_along_nm / t.corr_across_nm
cols = ["sensitivity_nm_per_V", "setpoint_mV", "setpoint_nN", "wave_amplitude_mV", "corr_along_nm", "corr_across_nm", "elongation",
        "lag_px", "signal_rms", "noise_rms", "agreement", "line_jitter", "score"]
out = t.groupby("group")[cols].mean().sort_values("sensitivity_nm_per_V")

if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.to_csv("results/sessions.csv")
    print(out.round(3).T)
    print("wave amplitude, Bob (mV):", t[t.series == "Bob"].groupby("group").wave_amplitude_mV.agg(["min", "max"]).round(2).to_dict("index"))
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 3, figsize=(8.2, 2.5), layout="constrained")
    u = t[t.group != "Bob 19-26"]
    ax[0].scatter(u.sensitivity_nm_per_V, u.corr_along_nm, s=14, color="#c2410c", label="along scan lines")
    ax[0].scatter(u.sensitivity_nm_per_V, u.corr_across_nm, s=14, color="#2a78d6", label="across")
    ax[0].set_ylim(0, 10); ax[0].legend(frameon=False, fontsize=8.5, loc="upper left"); ax[0].set_title("Grain width (nm)", loc="left", fontsize=10)
    ax[1].scatter(u.sensitivity_nm_per_V, 1000 * u.signal_rms, s=14, color="#374151"); ax[1].set_title("Repeatable roughness (pm)", loc="left", fontsize=10)
    ax[2].scatter(u.sensitivity_nm_per_V, u.lag_px * u.pixel_nm, s=14, color="#374151"); ax[2].set_title("Trace/retrace lag (nm)", loc="left", fontsize=10)
    ax[1].set_ylim(140, 230); ax[2].set_ylim(0, 7)
    for a in ax:
        a.set_xlabel("Detector calibration (nm per V)"); a.set_xlim(150, 400)
    for x, n in u.groupby("series").sensitivity_nm_per_V.mean().items():
        ax[1].annotate(x, (n, 224), ha={"Diana": "right", "Clara": "left"}.get(x, "center"), fontsize=8.5, color="#6b7280",
                       xytext=({"Diana": 8, "Clara": -2}.get(x, 0), 0), textcoords="offset points")
    fig.savefig("results/sessions.png", dpi=200)
