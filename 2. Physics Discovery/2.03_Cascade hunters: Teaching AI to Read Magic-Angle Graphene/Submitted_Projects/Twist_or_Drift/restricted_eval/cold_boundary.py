"""Calculate the fixed 60-point outer catalogue at 6 K with the matched thermal runner."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'extension'))
from run_grid import design
from extended_parameters import write_params
import thermal_solver

def colder(stage):
    if stage!='paired':raise ValueError('Use --stage paired for the complete outer catalogue')
    return [(*p,6.)for p in design('all')]

if __name__=='__main__':
    thermal_solver.write_params=write_params
    thermal_solver.design=colder
    thermal_solver.main()
