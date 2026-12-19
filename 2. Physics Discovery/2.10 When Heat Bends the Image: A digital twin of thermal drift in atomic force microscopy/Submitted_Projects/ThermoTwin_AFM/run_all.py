from argparse import Namespace
from thermoafm_mvp import run
if __name__ == '__main__':
    run(Namespace(peak_K=2.,ramp_s=120.,hold_s=140.,cool_s=190.,tail_s=800.,line_rate_hz=.4,scan_lines=128,pixels_per_line=256,width_um=10.,height_um=10.,noise_scale=1.,filter_s=2.,seed=7,output='results'))
