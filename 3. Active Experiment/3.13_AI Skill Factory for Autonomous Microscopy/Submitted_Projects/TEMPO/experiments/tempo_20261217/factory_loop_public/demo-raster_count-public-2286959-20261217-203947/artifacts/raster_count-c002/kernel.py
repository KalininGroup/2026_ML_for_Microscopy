def choose(xs, ys):
    row_start = xs[0]
    row_stop = xs[1]
    col_start = xs[2]
    col_stop = xs[3]
    side = ys[0]
    nm_per_pixel = ys[1]
    roi_w = ys[2]
    roi_h = ys[3]
    cos_a = ys[4]
    sin_a = ys[5]
    if row_start <= 0 or col_start <= 0 or row_stop >= side or (col_stop >= side):
        return False
    row_span = row_stop - row_start
    col_span = col_stop - col_start
    if row_span < 4 or col_span < 4 or row_span >= 50 or (col_span >= 50):
        return False
    big = max(row_span, col_span)
    small = min(row_span, col_span)
    if big >= 2.4 * small:
        return False
    center_row = (row_start + row_stop - 1) / 2.0
    center_col = (col_start + col_stop - 1) / 2.0
    img_center = (side - 1) / 2.0
    y_px = center_row - img_center
    x_px = center_col - img_center
    x_nm = x_px * nm_per_pixel
    y_nm = y_px * nm_per_pixel
    sx = cos_a * x_nm + sin_a * y_nm
    sy = sin_a * x_nm - cos_a * y_nm
    half_w = roi_w / 2.0
    half_h = roi_h / 2.0
    if sx <= -half_w or sx >= half_w or sy <= -half_h or (sy >= half_h):
        return False
    return True