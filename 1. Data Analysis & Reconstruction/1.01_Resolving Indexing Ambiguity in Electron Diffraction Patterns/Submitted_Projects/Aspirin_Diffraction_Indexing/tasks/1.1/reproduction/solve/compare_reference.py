"""Post-solve comparison of a FROZEN blind model with the supplied reference CIF.

This is the only program in the project that opens the reference structure.  It
refuses to run unless a freeze record exists and the SHA-256 of every model file
named in it still matches, so the reference cannot influence the solution.

Usage: compare_reference.py FREEZE.json REFERENCE.cif OUT.json

For each frozen model the non-hydrogen atoms are matched to the reference with
cctbx Euclidean model matching (allowed origin shifts and inversion of the
space group), once in the model's own axis labelling and once with a and c
exchanged ((x,y,z) -> (z,-y,x)); the comparison reports matched atoms out of 13,
RMS and maximum distance, and element agreement."""
import sys, os, json, hashlib
import numpy as np
import iotbx.cif
from cctbx import crystal, xray, sgtbx, uctbx
from cctbx import euclidean_model_matching as emma
from cctbx.array_family import flex


def sha(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def load_structure(path):
    xs = list(iotbx.cif.reader(file_path=path).build_crystal_structures().values())[0]
    sel = flex.bool([sc.scattering_type.strip().upper() not in ('H', 'D') and not sc.label.upper().startswith('H')
                     for sc in xs.scatterers()])
    return xs.select(sel)


def exchange_ac(xs):
    """Same atoms described with a and c exchanged: a'=c, b'=-b, c'=a."""
    cb = sgtbx.change_of_basis_op('z,-y,x')
    return xs.change_basis(cb)


def to_reference_setting(xs, ref):
    """Express model in the reference space-group setting if the groups agree up to setting."""
    return xray.structure(crystal_symmetry=ref.crystal_symmetry(), scatterers=xs.scatterers())


def match(ref, mod, tol=1.0):
    sps = ref.crystal_symmetry().special_position_settings()
    m1 = emma.model(sps, positions=[emma.position(sc.label, sc.site) for sc in ref.scatterers()])
    m2 = emma.model(sps, positions=[emma.position(sc.label, sc.site) for sc in mod.scatterers()])
    mm = emma.model_matches(m1, m2, tolerance=tol, models_are_diffraction_index_equivalent=False,
                            break_if_match_with_no_singles=False)
    if not mm.refined_matches:
        return dict(matched=0)
    best = mm.refined_matches[0]
    uc = ref.unit_cell()
    pairs = []
    for i, j in best.pairs:
        d = float(best.calculate_shortest_dist((i, j)))
        a = ref.scatterers()[i]; b = mod.scatterers()[j]
        pairs.append(dict(reference=a.label, model=b.label, distance=d,
                          same_element=a.scattering_type.strip().upper()[:1] == b.scattering_type.strip().upper()[:1]))
    ds = np.array([p['distance'] for p in pairs])
    return dict(matched=len(pairs), n_reference=int(ref.scatterers().size()), n_model=int(mod.scatterers().size()),
                rms=float(np.sqrt((ds ** 2).mean())), max=float(ds.max()), within_0p5=int((ds < 0.5).sum()),
                elements_agree=int(sum(p['same_element'] for p in pairs)), pairs=pairs,
                operation=str(best.rt.r.elems) + ' + ' + str(tuple(round(float(x), 4) for x in best.rt.t.elems)))


def main(freeze_path, ref_path, out_path):
    fz = json.load(open(freeze_path))
    base = os.path.dirname(os.path.abspath(freeze_path))
    for rel, h in fz['files'].items():
        p = os.path.join(base, rel)
        if not os.path.exists(p) or sha(p) != h:
            raise SystemExit(f'REFUSED: frozen file {rel} is missing or changed; the reference is not opened.')
    ref = load_structure(ref_path)
    rep = dict(freeze=os.path.abspath(freeze_path), freeze_utc=fz.get('utc'), reference=os.path.abspath(ref_path),
               reference_sha256=sha(ref_path), reference_space_group=str(ref.space_group_info()),
               reference_cell=[round(x, 4) for x in ref.unit_cell().parameters()],
               reference_non_h_atoms=int(ref.scatterers().size()), comparisons={})
    for rel in fz['files']:
        if not rel.endswith('.cif'):
            continue
        mod = load_structure(os.path.join(base, rel))
        entry = dict(model_space_group=str(mod.space_group_info()), model_cell=[round(x, 4) for x in mod.unit_cell().parameters()])
        for name, m in (('as_labelled', mod), ('a_c_exchanged', exchange_ac(mod))):
            same_group = m.space_group_info().type().number() == ref.space_group_info().type().number() and \
                str(m.space_group_info()) == str(ref.space_group_info())
            if not same_group:
                entry[name] = dict(matched=0, note=f'space-group setting {m.space_group_info()} differs from reference {ref.space_group_info()}')
                continue
            entry[name] = match(ref, to_reference_setting(m, ref))
        rep['comparisons'][rel] = entry
    json.dump(rep, open(out_path, 'w'), indent=1)
    for rel, e in rep['comparisons'].items():
        for name in ('as_labelled', 'a_c_exchanged'):
            r = e[name]
            if r.get('matched'):
                print(f"{rel:45s} {name:14s} matched {r['matched']}/{r['n_reference']}  rms {r['rms']:.3f} A  max {r['max']:.3f} A  elements {r['elements_agree']}/{r['matched']}")
            else:
                print(f"{rel:45s} {name:14s} no match ({r.get('note', 'no refined match')})")
    return rep


if __name__ == '__main__':
    main(*sys.argv[1:4])
