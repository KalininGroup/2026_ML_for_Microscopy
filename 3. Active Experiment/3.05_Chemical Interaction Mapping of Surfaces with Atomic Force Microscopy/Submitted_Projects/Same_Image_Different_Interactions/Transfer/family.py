"""Sealed roster generator. No decision or ideal work function in this module."""
from fractions import Fraction as F
from hashlib import shake_256

# Rows give longitudinal direction cosine, carrier and slow/third wave numbers,
# carrier and slow field strengths, and ratio of third to slow field.
# Q waves are collinear. The third wave of U, V and W is perpendicular.
PARAM = {
    'Q':('12/13','.725','.415',None,'.79','.99',None),
    'U':('4/5',  '.720','.410','1.080','.75','.95','1/2'),
    'V':('3/4',  '.750','.420','1.080','.76','.98','4/9'),
    'W':('4/5',  '.680','.430','1.020','.77','.96','1/5'),
}
SIGN = {'X':1,'Y':-1,'U':1,'V':-1,'W':-1}
SLOTS = tuple(SIGN)
ORDER = ('U-two','X-five','W-two','Y-five','V-two',
         'U-five','X-two','W-five','Y-two','V-five')
TARGET = {'X':'near','Y':'far','U':'near','V':'far','W':'middle'}


def perturbations(nonce,group):
    # Exact binary fractions. The ranges are symmetric, excluding their endpoints.
    material = b'TwoDepth-transfer-01|'+bytes.fromhex(nonce)+group.encode('ascii')
    raw = shake_256(material).digest(12)
    return [F(int.from_bytes(raw[2*i:2*i+2],'big')*2-65535,65536) for i in range(6)]


def roster(nonce):
    assert len(nonce)==64
    out={}
    for name in SLOTS:
        group = 'Q' if name in ('X','Y') else name
        e,k,q,h,b,c,u = PARAM[group]
        v = perturbations(nonce,group)
        k = F(k)+F('.002')*v[0]
        q = F(q)+F('.002')*v[1]
        h = 2*k-q if group=='Q' else F(h)+F('.002')*v[2]
        b = F(b)+F('.010')*v[3]
        c = F(c)+F('.010')*v[4]
        u = None if group=='Q' else F(u)+F('.002')*v[5]
        assert F('.4')<=q<k<h<=F('1.2')
        out[name] = dict(group=group,sign=SIGN[name],ex=e,carrier=str(k),slow=str(q),third=str(h),
                         carrier_field=str(b),slow_field=str(c),ratio=None if u is None else str(u))
    return out
