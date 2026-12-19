def choose(xs, ys):
    sx = sorted(xs)
    sy = sorted(ys)
    nx = len(sx)
    ny = len(sy)
    if nx % 2 == 1:
        mx = sx[nx // 2]
    else:
        mx = (sx[nx // 2 - 1] + sx[nx // 2]) / 2
    if ny % 2 == 1:
        my = sy[ny // 2]
    else:
        my = (sy[ny // 2 - 1] + sy[ny // 2]) / 2
    cx = (1600 - mx) / 348
    cy = (-1200 - my) / -348
    if cx > 9:
        cx = 9
    if cx < -9:
        cx = -9
    if cy > 9:
        cy = 9
    if cy < -9:
        cy = -9
    return (cx, cy)