"""Runs the held-out fits on all train images (for the selector) and the wide fits on the test images.
Usage:  python launch.py N      (N = number of CPU cores to use; leave 1-2 free)
Set STEM_DATA to the folder that holds train-00000-of-00001.parquet and test-00000-of-00001.parquet (default: ./data).
Safe to stop and re-run: finished parts (marked by a .done file) are skipped, unfinished ones start over."""
import sys, os, subprocess, time, zipfile, glob
N = int(sys.argv[1]); here = os.path.dirname(os.path.abspath(__file__)); os.chdir(here); os.makedirs('logs', exist_ok=True)
for mode in ('trainall', 'test'):
    procs = []
    for p in range(N):
        if os.path.exists('logs/%s_%d.done' % (mode, p)): continue
        log = open('logs/%s_%d.log' % (mode, p), 'w')
        procs.append((p, subprocess.Popen([sys.executable, '-I', 'runwide.py', mode, str(p), str(N)], stdout=log, stderr=subprocess.STDOUT)))
    t0 = time.time()
    while procs:
        time.sleep(30)
        for p, pr in list(procs):
            if pr.poll() is not None:
                procs.remove((p, pr))
                if pr.returncode == 0: open('logs/%s_%d.done' % (mode, p), 'w').close()
                else: print('PART FAILED', mode, p, 'see logs/%s_%d.log' % (mode, p), flush=True)
        print('%s: %d parts still running, %d min' % (mode, len(procs), (time.time() - t0) / 60), flush=True)
with zipfile.ZipFile('results_wide.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for f in sorted(glob.glob('wide_trainall_*.pkl') + glob.glob('wide_test_*.pkl')): z.write(f)
print('ALL DONE -> send results_wide.zip back')
