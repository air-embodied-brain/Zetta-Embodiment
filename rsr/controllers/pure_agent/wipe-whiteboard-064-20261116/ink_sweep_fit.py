"""Fit source marker artwork within the force-bearing swept area."""
import numpy as np


def contact_pixel(y, z, width, height, z0, n):
    return (int(round((y / width + .5) * (n - 1))),
            int(round((z-z0) / height * (n - 1))))


def erase_contact(cv, mask, y, z, width, height, z0, value):
    cv.ellipse(mask, contact_pixel(y, z, width, height, z0, mask.shape[0]),
               (11, 13), 0, 0, 360, value, -1)


def fit_ink(cv, alpha, trail, width, height, z0, last_frame_s):
    # Use the same contact footprint and time limit as the sequential renderer.
    if not np.isfinite(trail).all():
        raise ValueError("Invalid force-bearing contact trail")
    coverage = np.zeros_like(alpha)
    for time, y, z, force in trail:
        if time <= last_frame_s and force > 0:
            erase_contact(cv, coverage, y, z, width, height, z0, 1)
    alpha = alpha.copy()
    alpha[alpha <= 30] = 0  # These pixels never generate visible ink geometry.
    rows, cols = np.nonzero(alpha)
    if not len(rows) or not coverage.any():
        raise ValueError("Cannot fit ink without visible source ink and wipe coverage")
    top, left = int(rows.min()), int(cols.min())
    crop = alpha[top:rows.max()+1, left:cols.max()+1]
    cy, cx = (np.mean(rows), np.mean(cols))
    original_leftover = int(np.count_nonzero((alpha > 0) & (coverage == 0)))
    for scale in (1., .95, .90, .85, .80, .75, .70, .65, .60, .55, .50, .45, .40, .35, .30, .25):
        w, h = max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale))
        art = crop if scale == 1 else cv.resize(crop, (w, h), interpolation=cv.INTER_AREA)
        art = art.copy()
        art[art <= 30] = 0
        mask = (art > 0).astype(np.float32)
        if not mask.any():
            continue
        misses = cv.matchTemplate((1-coverage).astype(np.float32), mask, cv.TM_CCORR)
        yy, xx = np.nonzero(misses < .5)
        if not len(xx):
            continue
        rr, cc = np.nonzero(mask)
        py, px = rr.mean(), cc.mean()
        best = np.argmin((yy + py - cy)**2 + (xx + px - cx)**2)
        y, x = int(yy[best]), int(xx[best])
        result = np.zeros_like(alpha)
        result[y:y+h, x:x+w] = art
        assert not np.any((result > 0) & (coverage == 0))
        return result, dict(original_visible_pixels=len(rows), original_visible_pixels_outside_sweep=original_leftover,
                            fitted_visible_pixels=int(mask.sum()), scale=scale,
                            board_yz_centroid_shift_mm=[float((x+px-cx)*width/(alpha.shape[1]-1)*1000),
                                                        float((y+py-cy)*height/(alpha.shape[0]-1)*1000)],
                            fitted_visible_pixels_outside_sweep=0)
    raise ValueError("The source artwork could not fit within the force-bearing wipe footprint")

