def choose(xs, ys):
    n = len(xs)
    coarse = [-3000, -2000, -1000, 0, 1000, 2000, 3000]
    if n < 7:
        return (coarse[n], False)
    best_i = 0
    best_v = ys[0]
    for i in range(7):
        if ys[i] < best_v:
            best_v = ys[i]
            best_i = i
    cb = xs[best_i]
    c1 = cb - 300
    c2 = cb + 300
    c3 = cb - 600
    c4 = cb + 600
    if c1 < -3800:
        c1 = -3800
    if c2 > 3800:
        c2 = 3800
    if c3 < -3800:
        c3 = -3800
    if c4 > 3800:
        c4 = 3800
    if n < 11:
        cands = [c1, c2, c3, c4]
        return (cands[n - 7], False)
    best_i = 0
    best_v = ys[0]
    for i in range(11):
        if ys[i] < best_v:
            best_v = ys[i]
            best_i = i
    fb = xs[best_i]
    f1 = fb - 80
    f2 = fb + 80
    f3 = fb - 160
    f4 = fb + 160
    if f1 < -3800:
        f1 = -3800
    if f2 > 3800:
        f2 = 3800
    if f3 < -3800:
        f3 = -3800
    if f4 > 3800:
        f4 = 3800
    if n < 15:
        cands = [f1, f2, f3, f4]
        return (cands[n - 11], False)
    best_i = 0
    best_v = ys[0]
    for i in range(len(xs)):
        if ys[i] < best_v:
            best_v = ys[i]
            best_i = i
    bx = xs[best_i]
    left_y = 0.0
    right_y = 0.0
    have_left = 0
    have_right = 0
    for i in range(len(xs)):
        if abs(xs[i] - (bx - 80)) < 1:
            left_y = ys[i]
            have_left = 1
        if abs(xs[i] - (bx + 80)) < 1:
            right_y = ys[i]
            have_right = 1
    if have_left == 1 and have_right == 1:
        denom = left_y - 2.0 * best_v + right_y
        if denom > 1e-05 or denom < -1e-05:
            delta = 40.0 * (left_y - right_y) / denom
            est = bx + delta
            if est < -3800:
                est = -3800
            if est > 3800:
                est = 3800
            return (est, True)
    return (bx, True)