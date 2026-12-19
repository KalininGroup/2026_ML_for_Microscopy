"""Interface checks using deliberately artificial numbers, no thermal histories."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import screen

def four(z):
    return (z,)*4

cold = (0, 0., four(0.), (four(0.),four(0.)))
def vector(sw,ne=.0044):
    return (sw,.008,.0105,ne)
def row(i,y,z=.022):
    return (i, .5, y, (vector(z),vector(z)))

def check(*items,e=.001):
    return screen.inspect((cold,*items), error_K=e)

assert check()["status"]=="unsupported"
first = row(1,vector(.022))
assert check(first)["status"]=="uncontradicted"
assert check(row(1,vector(.015)),e=.003)["reason"]=="first heating increment"
assert check(row(1,vector(.022,.002)))["probe"]=="NE"
hot = row(2,vector(.022,.1))
hot = (*hot[:3],(hot[2],hot[2]))
drop = row(3,vector(.022,.060))
assert check(first,hot,drop,e=.003)["reason"]=="negative lag innovation"
# The two-tick average is fine. Only the second window contradicts the input.
hi = check(row(1,vector(.020)),row(2,vector(.025)))
lo = check(row(1,vector(.024)),row(2,vector(.019)))
for result,direction in ((hi,"high"),(lo,"low")):
    assert result["tick"]==2 and result["windows"][0]=={
        "probe":"SW","first":2,"last":2,"direction":direction}
# The two probes require incompatible rate bins despite passing the wide box.
pattern=(.020,.0098,.0105,.0044)
pred=((.020,.007,.0105,.0044),vector(.023),(.026,.009,.0105,.0044))
two=screen.inspect([(0,0.,four(0.),(four(0.),)*3),(1,.5,pattern,pred)],
                   rates=(.95,1.,1.05),error_K=.001)
assert two["reason"]=="no shared rate" and len(two["windows"])==2
try:
    check(row(2,four(.022)))
except ValueError:
    pass
else:
    raise AssertionError("missed a missing tick")
print("PASS: first rise, sign, lag, all-window contradiction, common clock, skipped tick")
