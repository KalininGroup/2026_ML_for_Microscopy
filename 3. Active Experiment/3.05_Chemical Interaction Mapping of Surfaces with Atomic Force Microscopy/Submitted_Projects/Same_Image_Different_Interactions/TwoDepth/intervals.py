"""Outward fixed-point intervals for the preflight. Standard library only."""
from fractions import Fraction as F
from math import isqrt, factorial
from functools import lru_cache

D = 44
S = 10**D


def integer(x):
    return x.numerator // x.denominator


def ceiling(x):
    return -integer(-x)


def fmt(v, digits):
    w = str(abs(v)).zfill(digits + 1)
    return ("-" if v < 0 else "") + w[:-digits] + "." + w[-digits:]


class I:
    __slots__ = ("l", "h")

    def __init__(self, x, y=None):
        if y is None:
            y = x
        assert not isinstance(x, float) and not isinstance(y, float)
        a, b = F(x), F(y)
        assert a <= b
        self.l, self.h = integer(a * S), ceiling(b * S)

    @classmethod
    def box(cls, lo, hi):
        assert lo <= hi
        v = object.__new__(cls)
        v.l, v.h = lo, hi
        return v

    def as_str(self, d=12):
        q = 10 ** (D-d)
        return [fmt(self.l//q, d), fmt(-((-self.h)//q), d)]

    def __repr__(self):
        return str(self.as_str())

    def __add__(self, x):
        t = iv(x)
        return I.box(self.l+t.l, self.h+t.h)

    __radd__ = __add__

    def __neg__(self):
        return I.box(-self.h, -self.l)

    def __sub__(self, x):
        return self + (-iv(x))

    def __rsub__(self, x):
        return -self + iv(x)

    def __abs__(self):
        if self.l >= 0:
            return self
        return -self if self.h < 0 else I.box(0, max(-self.l, self.h))

    def __mul__(self, x):
        if isinstance(x, int):
            a, b = self.l*x, self.h*x
            return I.box(min(a,b),max(a,b))
        t = iv(x)
        w = self.l*t.l, self.l*t.h, self.h*t.l, self.h*t.h
        return I.box(min(w)//S, -((-max(w))//S))

    __rmul__ = __mul__

    def __truediv__(self, x):
        if isinstance(x, int) and x > 0:
            return I.box(self.l//x, -((-self.h)//x))
        t = iv(x)
        assert t.l > 0 or t.h < 0
        return self * I.box((S*S)//t.h, -((-S*S)//t.l))

    def __rtruediv__(self, x):
        return iv(x)/self

    def __pow__(self, n):
        assert isinstance(n,int)
        if n < 0:
            return 1 / self**(-n)
        if n == 0:
            return I(1)
        if n == 1:
            return self
        w = self**(n//2)
        square = w*w
        return self*square if n%2 else square

    def __lt__(self, x):
        return self.h < iv(x).l

    def __gt__(self, x):
        return self.l > iv(x).h

    def sqrt(self):
        assert self.l >= 0
        a = isqrt(S*self.l)
        b = isqrt(S*self.h)
        return I.box(a,b+int(b*b < S*self.h))


def iv(x):
    return x if isinstance(x, I) else I(x)


def pi_atan(q):
    a = sum(F((-1)**j, q**(2*j+1)*(2*j+1)) for j in range(36))
    b = a+F(1, q**73*73)
    return I(a,b)


PI = 16*pi_atan(5)-4*pi_atan(239)
assert PI > '3.1415926535897932384626433832795028841' and PI < '3.1415926535897932384626433832795028843'
U = I.box(-1,1)


def trig(x, sine):
    x = iv(x)
    assert abs(x) < 10
    y = -x*x
    a = x if sine else I(1)
    r = a
    for n in range(2+int(sine), 102, 2):
        a = (a*y)/(n*(n-1))
        r = r+a
    # Degree 100 for cosine and 101 for sine. All omitted tails fit.
    assert 10**101*S < factorial(101)
    return r + U


def sin(x):
    return trig(x, True)


def cos(x):
    return trig(x, False)


@lru_cache(maxsize=50000)
def exp_endpoint(x):
    # Reduce [-100,100] to [-.098,.098]. Expand to degree 28.
    assert abs(x) <= 100*S and 2*S < 10**29*factorial(29)
    y = I.box(x,x)/1024
    a = I(1)
    for k in range(28, 0, -1):
        a = 1 + a*y/k
    a = a+U
    for k in range(10):
        a = a*a
    return a


def exp(x):
    y = iv(x)
    return I.box(exp_endpoint(y.l).l, exp_endpoint(y.h).h)


def M(s, A=I('0.4')):
    # Semicircle moment. For |s*A| <= 1, all ratios after term 24
    # are smaller than .001 and the remainder is below one unit.
    y = (s*A/2)**2
    assert y.h <= S//4
    a = I(1)
    r = a
    for n in range(1,25):
        a = a*y/(n*(n+1))
        r = r+a
    assert 2*S < 4**25*factorial(25)*factorial(26)
    return r + I.box(0,1)
