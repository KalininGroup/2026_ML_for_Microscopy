"""Frozen inputs for two- and five-depth paired report certificates."""
from fractions import Fraction as F
from itertools import product
HEIGHTS={'two':('3.7473288486','4.1000000000'),
         'five':('3.529366090223','3.747328848625','4.100000000000','4.452671151375','4.670633909777')}
XS={key:tuple(F(t)-F('3.5') for t in heights)for key,heights in HEIGHTS.items()}
L=F('1.2')
TV=F('115.532')
EPS=F('.021')
KAPPA=F('.1335147195')
BANDS={'near':F('.217'),'far':F('.9075')}
OUTSIDE={'near':(F(0),)+tuple(F(k,200)for k in range(72,241)),
         'far':tuple(F(k,200)for k in range(151))+(L,)}
VERTICES=tuple(product(map(F,('.396','.400','.404')),map(F,('-.005','0','.005'))))
