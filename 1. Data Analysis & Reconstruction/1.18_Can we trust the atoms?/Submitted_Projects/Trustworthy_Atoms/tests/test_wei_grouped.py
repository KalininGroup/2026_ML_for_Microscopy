from atoms_challenge.wei_grouped import cross_validate, family


def test_material_family_merges_layer_counts_and_orientations():
    assert family("WS2_1L[0001]") == family("WS2[0001]") == "WS2"
    assert family("SrTiO3[001]") == family("SrTiO3[111]")


def test_selecting_a_setting_excludes_the_whole_held_out_reference_group():
    rows = []
    for material, group, scores in (
        ("target", "shared", (1.0, 0.0)),
        ("different-label", "shared", (1.0, 0.0)),
        ("development", "other", (0.0, 1.0)),
    ):
        for setting, f1 in zip(("first", "second"), scores):
            rows.append({"family": material, "group_id": group, "method": setting, "f1": f1})
    selected = cross_validate(rows, ("first", "second"))
    assert [row["selected_setting"] for row in selected if row["family"] == "target"] == ["second"]
    assert [row["selected_setting"] for row in selected if row["family"] == "development"] == ["first"]
