def choose(xs, ys):
    row = xs[0]
    col = xs[1]
    quality = xs[2]
    span = ys[0]
    pixel_nm = ys[1]
    if quality < 12:
        return 200000
    if span < 0.001:
        return 200000
    if pixel_nm <= 0:
        return 200000
    if row != 0 and col == 0:
        return 200000
    length = sqrt(row * row + col * col)
    sign = 1
    if col < 0:
        sign = -1
    if col == 0:
        sign = 0
    correction = length * pixel_nm / span * sign
    if abs(correction) > 115000:
        return 200000
    if abs(correction) < 230:
        return 0
    return correction