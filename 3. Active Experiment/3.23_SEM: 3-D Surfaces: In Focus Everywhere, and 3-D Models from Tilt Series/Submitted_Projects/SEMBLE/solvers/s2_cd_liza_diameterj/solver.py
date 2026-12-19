"""Sparse multi-detector focus stacking for S2 silk paper."""
import numpy as np

from acquisition import silk as instrument
from acquisition import stacks
from mlm3.sem.api import Z_TOP_MM, image_angle_deg, move_stage
from solvers.s2_cd_multidetector_optimization import focus, slopes, substrate_grow, tilt_stereo


# Depth of field and nominal relief in um, with the focus window in pixels.
PROFILES = {'S2-c': (33, 70, 21), 'S2-d': (7, 60, 35)}


def tilted_frames(session, wd):
    twin = session.twin
    start = twin.GetStagePosition()
    if start[0] or not np.allclose(start[4:6], 0):
        raise RuntimeError('Silk paper tilt acquisition needs a zero-tilt, zero-rotation field')
    levels = np.percentile(wd[::4, ::4], [25, 75])
    if np.ptp(levels) < .0005:
        levels = np.percentile(wd[::4, ::4], [5, 95])
    if np.ptp(levels) < .0005:
        levels = levels.mean() + np.array([-.0005, .0005])
    instrument.write(twin, 'DP_DETECTOR_TYPE', 'InLens')
    records = []
    try:
        move_stage(twin, t_deg=5.)
        if abs(twin.GetStagePosition()[4] - 5.) > .001:
            raise RuntimeError('Stage did not reach +5 degrees')
        images = []
        for level in levels:
            frame, record = instrument.grab(session, float(level), 'InLens')
            images.append(frame)
            records.append(record)
    finally:
        move_stage(twin, t_deg=0.)
        if not np.allclose(start, twin.GetStagePosition(), rtol=0, atol=1e-9):
            raise RuntimeError('Stage did not return to the scored field')
    instrument.grab(session, float(np.median(wd)), 'InLens')
    return images, dict(records=records, angle=image_angle_deg(twin), pivot_wd_mm=Z_TOP_MM-start[3]*1000)


class SilkPaperMultidetector:
    name = 's2_cd_liza_diameterj'
    label = 'S2 Silk Paper'
    tasks = tuple(PROFILES)
    params = {}

    def solve(self, ep, params):
        from solvers.s2_cd_liza_diameterj import diameterj

        session, task = ep.session, ep.task
        twin = session.twin
        dof, relief, window = PROFILES[task]
        use_tilt = task == 'S2-c'
        stage = twin.GetStagePosition()
        if abs(instrument.read(twin, 'AP_APERTURESIZE') * 1e6 - 20) > .1:
            instrument.write(twin, 'DP_APERTURE', 0)
        for key in ('AP_STIG_X', 'AP_STIG_Y', 'AP_BRIGHTNESS', 'AP_CONTRAST'):
            instrument.write(twin, key, 0. if key.startswith('AP_STIG') else 50.)
        wd0 = 1000 * stacks.setup_s2(session, detector='InLens', petar=True)
        cache = {}

        def shot(detector, height, segment=None):
            key = (detector, round(float(height), 6), segment)
            if key not in cache:
                instrument.write(twin, 'DP_DETECTOR_TYPE', detector)
                if segment:
                    instrument.write(twin, 'DP_ABSD_SEGMENT', segment)
                frame, record = instrument.grab(session, wd0-height*.001, detector)
                if twin.GetStagePosition() != stage:
                    raise RuntimeError('Stage moved during the focus stack')
                if segment and instrument.read(twin, 'DP_ABSD_SEGMENT') != segment:
                    raise RuntimeError('Unexpected BSD quadrant')
                cache[key] = frame, record
            return cache[key]

        ep.progress('Scout the WD range')
        pad = max(6, relief*.16)
        scout_z = np.linspace(-pad, relief+pad, 5 if use_tilt else 9)
        scout = np.stack([focus.energy(shot('InLens', x)[0], window)[::16, ::16] for x in scout_z])
        z = focus.plan(scout, scout_z, dof)
        ep.log('focus_grid', planes=len(z), min_wd_mm=wd0-z[-1]*.001, max_wd_mm=wd0-z[0]*.001)

        ep.progress('Acquire the InLens, SE2 and BSD stacks')
        il = [shot('InLens', x)[0] if use_tilt or i % 2 == 0 or i == len(z)-1 else None
              for i, x in enumerate(z)]
        se2, se_meta = zip(*(shot('SE2', x) for x in z))
        frames = (il, se2)
        quadrant_z = z[len(z)//4]
        bsd = np.stack([shot('aBSD', quadrant_z, segment)[0] for segment in 'ABCD'])

        ep.progress('Reconstruct SE2 All-in-Focus and height')
        height, mask, source, lens, image = focus.reconstruct(frames, z, window)
        if not use_tilt:
            height = focus.reconstruct(frames, z, window, ('scale', 'confidence', 'pores'))[0]
        wd = np.array([record['wd_mm'] for record in se_meta], dtype=np.float32)[source]
        span = float(z[-1]-z[0])
        pitch = se_meta[0]['pixel_nm'] / 1000
        final = slopes.refine(height, lens, mask, bsd, image_angle_deg(twin), pitch, span, min(2, dof*.1))
        final[mask] = height[mask]

        if use_tilt:
            ep.progress('Acquire the +5 degree InLens images and refine the substrate')
            images, metadata = tilted_frames(session, wd)
            final, _ = tilt_stereo.stereo(final, lens, images, metadata, wd0-z[0]*.001, span)
            added, _, anchor = substrate_grow.expand_substrate(final, mask, frames, z, pitch)
            final = substrate_grow.apply_extension(final, added, anchor)
        ep.progress('Refine the substrate from the InLens pore mask')
        substrate_image, substrate_record = max(
            (capture for key, capture in cache.items() if key[0] == 'InLens'),
            key=lambda capture: capture[1]['wd_mm'],
        )
        final, added, anchor, fibres = diameterj.extend_substrate(final, height, substrate_image)
        radius_um = .70 if use_tilt else .35
        final, geodesic_added = diameterj.extend_connected_substrate(
            final, substrate_image, fibres, added, anchor,
            substrate_record['pixel_nm'] / 1000, radius_um,
        )
        ep.log('substrate_correction', wd_mm=substrate_record['wd_mm'],
               diameterj_pixels=int(added.sum()), geodesic_pixels=geodesic_added,
               geodesic_radius_um=radius_um, anchor_um=anchor)
        return {'image': image, 'focus_wd_mm': wd, 'height_um': final}


SOLVER = SilkPaperMultidetector()
