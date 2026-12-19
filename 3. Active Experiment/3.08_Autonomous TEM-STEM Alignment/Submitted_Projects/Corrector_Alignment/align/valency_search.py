# Valency searches for the corrector work. results land in cache/valency.json (repeats are free)
import sys
sys.path.insert(0, ".")
from mickit import valency

Q = [
    "measuring probe aberrations from a Ronchigram in an aberration-corrected STEM",
    "segmented Ronchigram autocorrelation function aberration measurement",
    "local magnification Ronchigram probe shift aberration coefficients",
    "automated aberration correction STEM Ronchigram machine learning experimental",
    "Ronchigram dataset experimental open data aberrations",
    "aberration measurement noise drift robustness Ronchigram amorphous carbon",
]
for q in Q if len(sys.argv) < 2 else sys.argv[1:]:
    print("=" * 100, "\nQUERY:", q)
    print(valency.search(q)[:3500])
print("\nbilled calls this run:", valency.calls_made)
