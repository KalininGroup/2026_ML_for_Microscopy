#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
require_solver
check_grid() {
    python -u extension/verify_lattice.py --solver "$SOLVER_ROOT" --input "$1" --threads 1
}
case "${1:-}" in
  reference)
    mkdir -p work/operator offgrid reference
    if [[ ! -s "$O/ipt_105_55_08_operator.npz" ]]; then
        (cd work/operator && IPT_NPROC=4 bash ../../replicate/operator/run_offgrid.sh && python ../../replicate/operator/extract.py)
        cp work/operator/midpoint.npz "$O/ipt_105_55_08_operator.npz"
    fi
    if [[ ! -s "$O/ipt_105_60_08.npz" ]]; then
        IPT_NPROC=8 bash scripts/solver_offgrid.sh 1.05 6 .8 0 4 work/solver_runs/ipt_105_60_08
        python scripts/solver_extract.py work/solver_runs/ipt_105_60_08 "$O/ipt_105_60_08"
    fi
    cp "$O/ipt_105_60_08.npz" offgrid/ipt_105_60_80.npz
    cp "$O/ipt_105_55_08_operator.npz" reference/
    python scripts/real_features.py
    cp results/real/{blind_fit,features}.json reference/
    python landmarks/interior.py --ipt "$O/ipt_105_60_08.npz" --features reference/features.json --out features
    python landmarks/peak_sets.py --ipt "$O/ipt_105_60_08.npz" --out features
    ;;
  cpu)
    python -u design/sweep_extension.py --solver "$SOLVER_ROOT" --out runs --threads 4 --angles 1.03 1.07
    python -u design/sweep_extension.py --solver "$SOLVER_ROOT" --out runs --threads 2 --angles 1.01 1.09
    EXTENSION_OUT=external IPT_NPROC=2 bash design/external.sh
    python replicate/prepare_inputs.py
    python extension/qualified.py --out qualified --cpu105 offgrid/ipt_105_60_80.npz
    ;;
  boundary)
    python -u extension/run_grid.py --solver "$SOLVER_ROOT" --out expand --stage all --devices "$D"
    check_grid expand
    python -u extension/run_grid.py --solver "$SOLVER_ROOT" --out expand_cpu --stage anchor --devices cpu --threads 2
    ;;
  midway)
    for part in dev confirm; do
        python -u extension/interlaced.py --solver "$SOLVER_ROOT" --out interlaced --stage "$part" --devices "$D"
        check_grid interlaced
    done
    python extension/interpolate.py --interlaced interlaced --stage both --out interpolation --final
    ;;
  compare)
    python extension/analyze_real.py --grid expand --cpu-anchors expand_cpu --extra qualified --reference reference --cache fit_cache --precision 64 --out final_boundary --final --devices "$D"
    python extension/interpolate.py --interlaced interlaced --offgrid qualified --operator reference/ipt_105_55_08_operator.npz --stage both --out interpolation_all --final
    python extension/angle_evidence.py --mesh interlaced --boundary expand --cache fit_cache --out angular --features reference/features.json --devices "$D"
    ;;
  thermal)
    for tag in reference pilot resolution paired; do
        out="thermal_$tag"
        if [[ "$tag" == paired ]]; then out=thermal_grid; fi
        python -u extension/thermal_solver.py --solver "$SOLVER_ROOT" --out "$out" --stage "$tag" --devices "$D"
        check_grid "$out"
    done
    python -u extension/thermal_analysis.py --out temperature --reference thermal_reference --cpu105 offgrid/ipt_105_60_80.npz --pilot thermal_pilot --resolution thermal_resolution --grid thermal_grid --cache fit_cache --devices "$D"
    ;;
  shifted)
    python -u specificity/solve.py --solver "$SOLVER_ROOT" --out cube --stage anchor --devices "$D"
    check_grid cube
    python -u specificity/solve.py --solver "$SOLVER_ROOT" --out cube --stage rest --devices "$D"
    check_grid cube
    ;;
  quarter)
    python -u risk/solve.py --solver "$SOLVER_ROOT" --out quarter --stage all --devices "$D"
    check_grid quarter
    ;;
  orbitals)
    python -u interaction/other_temperatures.py --original fields --solver "$SOLVER_ROOT" --out fields_thermal --devices "$D"
    ;;
  interaction)
    test -f thermal_reference/th105_e06_r8_T116/states/nu_+1.50.npz
    for pass in check reference grid verify; do
        python -u interaction/grid.py --solver "$SOLVER_ROOT" --out fields --stage "$pass" --devices "$D" --state thermal_reference/th105_e06_r8_T116/states/nu_+1.50.npz
    done
    python -u interaction/contrast.py --root fields --reference thermal_reference --thermal thermal_grid --cache fit_cache --out field_results --stage grid --devices "$D"
    ;;
  *) echo 'Stages are reference, cpu, boundary, midway, compare, thermal, shifted, quarter, interaction and orbitals' >&2; exit 2 ;;
esac
