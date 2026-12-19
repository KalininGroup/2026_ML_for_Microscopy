import pandas as pd


def compare_results(ref_path="predictions_from_TEMview.csv", ours_path="predictions_part_A.csv", out_path="comparison.csv", show=True):
    """
    Compare our output .csv values to predictions.csv, case by case (differences are ours - ref).
    Saves everything to out_path and returns it as a DataFrame indexed by case, with each value next to its match:
        d_defocus_nm     defocus difference (nm)
        d_defocus_pct    |defocus difference| as % of |ref defocus|
        d_astig_nm       astigmatism difference (nm)
        d_axis_deg       axis difference (deg), wrapped to [-90, 90)
    """
    cols = ["defocus_nm", "astigmatism_nm", "astigmatism_deg"]
    ref = pd.read_csv(ref_path, index_col="case")[cols]
    ours = pd.read_csv(ours_path, index_col="case")[cols]
    m = ref.join(ours, how="outer", lsuffix="_ref", rsuffix="_ours").dropna(how="all")

    m["d_defocus_nm"] = m["defocus_nm_ours"] - m["defocus_nm_ref"]
    m["d_defocus_pct"] = 100 * m["d_defocus_nm"].abs() / m["defocus_nm_ref"].abs()
    m["d_astig_nm"] = m["astigmatism_nm_ours"] - m["astigmatism_nm_ref"]
    m["d_astig_pct"] = 100 * m["d_astig_nm"].abs() / m["astigmatism_nm_ref"].abs()

    ## 1 vs 179 deg subtracts to -178 but they're really 2 deg apart from symmetry +90, % 180, -90 to correct just in case
    m["d_axis_deg"] = (m["astigmatism_deg_ours"] - m["astigmatism_deg_ref"] + 90) % 180 - 90


    csv_m = m.rename(columns={"astigmatism_deg_ref": "axis_deg_ref",
        "astigmatism_deg_ours": "axis_deg_ours",
        "d_defocus_nm": "diff_defocus_nm",
        "d_defocus_pct": "diff_defocus_percent",      
        "d_astig_nm": "diff_astig_nm",
        "d_astig_pct": "diff_astig_percent",
        "d_axis_deg": "diff_axis_deg",
    })

    csv_columns = [
        "defocus_nm_ref", "defocus_nm_ours", "diff_defocus_nm", "diff_defocus_percent",
        "astigmatism_nm_ref", "astigmatism_nm_ours", "diff_astig_nm", "diff_astig_percent",
        "axis_deg_ref", "axis_deg_ours", "diff_axis_deg"]
    
    csv_m[csv_columns].round(2).to_csv(out_path)

    if show:
        print(f"{len(m)} cases, {m['defocus_nm_ours'].isna().sum()} with no solution in {ours_path}; saved to {out_path}")
        ## case scores from readme (5 nm, 3 nm, 10 deg)
        print(f"median |d defocus| {m['d_defocus_nm'].abs().median():.1f} nm, within 5 nm: {(m['d_defocus_nm'].abs() <= 5).sum()}")
        print(f"median |d astig|   {m['d_astig_nm'].abs().median():.1f} nm, within 3 nm: {(m['d_astig_nm'].abs() <= 3).sum()}")
        print(f"median |d axis|    {m['d_axis_deg'].abs().median():.1f} deg, within 10 deg: {(m['d_axis_deg'].abs() <= 10).sum()}")
        print("\nbiggest defocus differences:")
        print(m.sort_values("d_defocus_nm", key=abs, ascending=False).head(10).to_string())

    return m
