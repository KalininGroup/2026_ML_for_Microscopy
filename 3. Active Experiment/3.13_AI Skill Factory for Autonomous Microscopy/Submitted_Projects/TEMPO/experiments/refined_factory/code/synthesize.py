"""Generate numeric decisions for four EDMORE simulator adapters."""
from pathlib import Path
import json,sys,subprocess
from claude_model import complete
ROOT=Path('experiments/full-01')
TASKS={
'eucentric_height':"""Estimate signed tilt parallax. xs=[row_shift_pixels,column_shift_pixels,peak_quality], ys=[positive_sine_span,pixel_nm]. Return correction in nm as Euclidean shift length times pixel_nm divided by span with sign of column. Return 0 for sub-230nm residual. Return sentinel 200000 for quality<12, span<.001, invalid pixel scale, ambiguous nonzero vertical-only shift or absolute correction>115000 nm. Use sqrt builtin.""",
'center_c2_aperture':"""xs and ys contain 1 to 46 pairwise slopes of beam walk on the respective axes. Design a robust two-axis estimator resistant to gross outliers (median, optionally refine with robust residual weights). Target slopes (1600,-1200), response per micrometer (+348,-348). Return tuple of signed corrections in micrometers, each clipped to +/-9. Constant data must give exact linear correction. No loops over both axes together unless simple.""",
'find_particles':"""Infer membership from blurred particle measurements xs=[equivalent_diameter_nm,axis_ratio], ys=[min_size,max_size,min_aspect,max_aspect]. Return bool. Round aspect request [1,1.6], needle request [3,50]. Calibrated optical blur maps true needle to measured ratio above 2.3, round otherwise, corrected equivalent diameter is .80 times measured for needle and .86 for round. Apply inclusive size window and match class. Reject nonphysical diameters or ratios <1. For other aspect windows use measured ratio directly.""",
'raster_count':"""Decide whether to count a component. xs=[row_start,row_stop,col_start,col_stop] exclusive stops. ys=[square_image_side_pixels,nm_per_pixel,roi_width_nm,roi_height_nm,cos_angle,sin_angle]. Return bool. Reject image boundary contact, spans <4 or >=50, elongation >=2.4. Convert exact box center relative to image center (pixels indexed 0..side-1) to nm, transform column x and row y to stage (cos*x+sin*y,sin*x-cos*y), require strictly inside centered ROI."""}
BASE="""Write one short Python function def choose(xs, ys): for an offline TEM simulator. Return raw Python only. Both args are numeric lists. Use numeric literals up to 1e9, assignments, if, return, arithmetic except **, tuples, indexing, booleans. Only calls allowed: abs,len,range,int,float,round,sum,min,max,sorted,sqrt. No attributes, strings, imports, annotations, comprehensions, mutation, nested functions, exceptions or while. Loops only for i in range(len(xs)) or for v in xs or ys. No explanations. """
def draft(task,feedback=''):
    folder=ROOT/task
    folder.mkdir(parents=True,exist_ok=True)
    d=folder/str(1+len(list(folder.glob('*/request.txt'))))
    d.mkdir()
    prompt=BASE+TASKS[task]+feedback
    (d/'request.txt').write_text(prompt)
    data=complete(prompt,2400)
    (d/'proposal.txt').write_text(data.pop('answer'))
    (d/'usage.json').write_text(json.dumps(data,indent=2))
    print(task,d.name,data['estimated_usd'],flush=True)
    return d
if __name__=='__main__':
    for t in TASKS:
        if not (ROOT/t).exists():draft(t)

def repair(task):
    for i in range(1,5):
        d=ROOT/task/str(i)
        if not d.exists():d=draft(task,feedback if i>1 else '')
        p=subprocess.run([sys.executable,'check_kernel.py',str(d)],capture_output=True,text=True,timeout=10)
        if p.returncode==0:return (d/'kernel.txt').read_text()
        error=(p.stderr.strip().splitlines() or ['timeout'])[-1][:450]
        (d/'failure.txt').write_text(error)
        print(task,error,flush=True)
        feedback='\nFix previous code:\n'+(d/'proposal.txt').read_text()[:4000]+'\nFailed test: '+error+'\n'+{
        'center_c2_aperture':'Divide target minus measured by NEGATIVE 348 for Y. Use plain median for exact outlier rejection.',
        'find_particles':'Measured ratio 2.3 or less belongs to round, above to needle. Do not compare measured aspect to nominal limits for these two classes.',
        'raster_count':'Use (start+stop-1)/2 for BOTH pixel centers, (side-1)/2 for image center.',
        'eucentric_height':'Check sign and units.'}[task]
    raise RuntimeError(task+' exhausted repair attempts')
