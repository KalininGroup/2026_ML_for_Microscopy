"""Reproduce fixed controls using only OWN public nominal specimen coordinates.

No client, practice instance, camera observable, private endpoint or scorer.
Does not modify the frozen controls used in the reserved experiment.
"""
import argparse,json
from pathlib import Path
import numpy as np
from tem_twin3.column_oracle.identifiability import NominalModel
from collect_http import X,Y

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args()
    path=Path(a.output)
    if path.exists():raise FileExistsError('Refusing derivation overwrite')
    model=NominalModel('L1')
    def specimen(u,view=1.):
        model.reset();model.set_lens('c3_lens',1.);model.set_lens('intermediate_lens',view);model.set_specimen(False)
        model.set_deflector('beam_deflector_upper',*u[:2]);model.set_deflector('beam_deflector_lower',*u[2:])
        value,_=model.observables();return value[:4].copy()
    h=.01;columns=[]
    for i in range(4):
        step=np.zeros(4);step[i]=h;columns.append((specimen(step)-specimen(-step))/(2*h))
    jac=np.column_stack(columns);scale=np.array([1e-7,1e-7,1e-4,1e-4]);results={}
    for axis,index,frozen in [('x',2,X),('y',3,Y)]:
        target=np.zeros(4);target[index]=.005
        command=np.linalg.solve(jac/scale[:,None],target/scale)
        actual=(specimen(command)-specimen(-command))/2
        half=(specimen(command/2)-specimen(-command/2))/2
        other=(specimen(command,1.06)-specimen(-command,1.06))/2
        results[axis]=dict(command=command.tolist(),frozen_control_max_difference=float(max(abs(command-np.array(frozen)))),
            own_nominal_specimen_delta=actual.tolist(),half_delta=half.tolist(),projection_1p06_delta=other.tolist(),
            accepted=bool(np.linalg.norm(actual[:2])<1e-9 and np.linalg.norm(actual[2:]-target[2:])/.005<.01))
    out=dict(origin='Separate public NominalModel only; not actual-instance state',jacobian=jac.tolist(),
        scaled_condition_number=float(np.linalg.cond(jac/scale[:,None])),results=results,
        changes_frozen_controls=False,acquisitions=0,scorer_called=False)
    path.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))

if __name__=='__main__':main()
