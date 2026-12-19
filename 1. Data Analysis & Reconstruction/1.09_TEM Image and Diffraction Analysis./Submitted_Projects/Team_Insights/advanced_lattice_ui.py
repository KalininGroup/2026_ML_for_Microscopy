
import streamlit as st
import numpy as np
import json
import zipfile
import io
import hashlib

from advanced_diffraction import analyse_known_material


def read_pattern(raw):

    if len(raw) > 16 * 1024 * 1024:
        raise ValueError("Maximum upload size is 16 MB.")

    with zipfile.ZipFile(io.BytesIO(raw)) as archive:

        info = archive.getinfo("pattern.npy")

        if info.file_size > 16 * 1024 * 1024:
            raise ValueError("Pattern array is too large.")

        array_bytes = archive.read(info)

    stream = io.BytesIO(array_bytes)

    version = np.lib.format.read_magic(stream)

    if version == (1, 0):
        shape, order, dtype = (
            np.lib.format.read_array_header_1_0(stream)
        )
    elif version == (2, 0):
        shape, order, dtype = (
            np.lib.format.read_array_header_2_0(stream)
        )
    else:
        raise ValueError("Unsupported array format.")

    if (
        len(shape) != 2
        or min(shape) < 16
        or max(shape) > 1024
        or dtype.kind not in "biuf"
        or dtype.itemsize > 8
    ):
        raise ValueError("Unsupported pattern dimensions or type.")

    pattern = np.load(
        io.BytesIO(array_bytes),
        allow_pickle=False
    )

    return pattern


def render_advanced_lattice():

    st.title("Advanced Lattice Analysis")

    st.caption(
        "Known-material lattice measurement with expanded search"
    )

    st.info(
        "Choose a material whose identity is independently known. "
        "This mode is not intended for unknown-crystal classification."
    )

    materials = {
        "Gold": "au",
        "Silicon": "si",
        "Strontium titanate": "sto"
    }

    material = st.selectbox(
        "Known material",
        list(materials)
    )

    calibration = st.number_input(
        "Reciprocal-space calibration (inverse A per pixel)",
        min_value=0.001,
        max_value=0.100,
        value=0.008,
        step=0.0001,
        format="%.6f"
    )

    uploaded = st.file_uploader(
        "Upload diffraction pattern (.npz)",
        type=["npz"]
    )

    confirmed = st.checkbox(
        "I have verified the material identity and calibration."
    )

    if uploaded is None:
        return

    raw = uploaded.getvalue()

    try:
        pattern = read_pattern(raw)

        p = np.asarray(pattern, dtype=float)

        if not np.isfinite(p).all() or p.mean() <= 0:
            raise ValueError("Invalid pattern intensities.")

        lo, hi = np.percentile(p, [1, 99])

        preview = np.clip(
            (p - lo) / max(hi - lo, 1e-12), 0, 1
        )

        st.image(
            preview,
            caption="Uploaded diffraction pattern",
            clamp=True
        )

    except Exception:
        st.error(
            "Invalid NPZ pattern. Expected a valid "
            "numeric pattern array up to 1024 x 1024."
        )
        return

    result_id = hashlib.sha256(
        raw + f"{material}:{calibration}".encode()
    ).hexdigest()

    if st.button("Analyze Lattice", disabled=not confirmed):

        try:
            result = analyse_known_material(
                pattern,
                calibration,
                materials[material]
            )

            result["calibration_invA_per_px"] = calibration
            result["calibration_source"] = "Manual input"

            st.session_state["advanced_lattice_result"] = {
                "id": result_id,
                "result": result
            }

        except Exception as exc:
            st.error(
                f"Analysis failed: {type(exc).__name__}"
            )

    saved = st.session_state.get("advanced_lattice_result")

    if confirmed and saved and saved["id"] == result_id:

        result = saved["result"]

        a, b, c = st.columns(3)

        a.metric(
            "Lattice parameter (Å)",
            f'{result["lattice_parameter_A"]:.5f}'
        )

        b.metric(
            "Lattice change",
            f'{result["lattice_change_percent"]:+.3f}%'
        )

        c.metric(
            "Indexed peaks",
            f'{result["indexed_peaks"]}/{result["detected_peaks"]}'
        )

        if result["requires_review"]:
            st.warning("Manual scientific review required.")
        else:
            st.success("Passes provisional screening.")

        st.json(result)

        st.caption(
            "Lattice variation is not proof of physical strain. "
            "Calibration and indexing uncertainties must be assessed."
        )

        st.download_button(
            "Download Analysis",
            json.dumps(result, indent=2),
            file_name="Advanced_Lattice_Result.json",
            mime="application/json"
        )
