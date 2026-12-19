"""Exact 40-node model contrast and one- or four-thermometer ramp timing."""
import csv,json
from pathlib import Path as P
import numpy as np
import reset_bound as rb
import repeat15 as rep
def rows(software,table,heartbeat=None):
    physics,raster=rep._load(P(software))
    net=physics.apparatus();r,U,b=physics.modes(net);ids=np.array(list(physics.CORNERS.values()))
    summary=json.loads((P(table)/'summary.json').read_text())
    out=[];ticks=[]
    for letter in ['A','B']:
        data=summary['cases'][letter]
        first=float(data['first_exposure_s'])
        p=physics.exact(net,np.asarray(data['stage_knots_s_K']),np.arange(257.))
        amp=rb.modal_amplitudes(net,U,p[-1])
        sensor=rb.stage_sensor_factors(net,r,U,ids,physics.LAG,first)
        gain=sensor['upper_nm_per_K']
        info=list(csv.DictReader((P(table)/letter/'waits.csv').open()))
        assert len(info)==3601
        temp=np.array([[float(w[channel+'_relative_K'])for channel in rep.CHANNELS]for w in info])
        assert np.isfinite(temp).all()and temp.min()>=-1.e-9
        sample=np.array([float(w['peak_3d_nm'])for w in info])
        assert np.all((temp*gain).min(axis=1)>=sample-1e-8)
        def passed(y,level):
            hit=np.flatnonzero(y<=level)
            return int(hit[0])if len(hit)else None
        def val(key,i):return float(info[i][key]) if i is not None else None
        rul=rb.certified_peaks(r,amp,first);assert rul['norm_monotone']
        periodic=np.array([rb.repeated_tail(r,amp,first,256,w)[0]for w in range(3601)])
        for w in range(3601):
            ticks.append(dict(programme=letter,wait_s=w,peak_xyz_nm=sample[w],repeated_peak_bound_nm=periodic[w],peak_height_nm=val('max_abs_image_change_nm',w),
             rms_height_nm=val('rms_image_change_nm',w),sensor_bound_nm=float((gain*temp[w]).min()),ne_mK=temp[w,3]*1000,
             ne_bound_nm=49.393*temp[w,3],upper_triangle_nm=val('triangle_nm',w),upper_abel_nm=val('abel_nm',w),
             uniform_nm=val('uniform_proxy_nm',w),simple_clock_nm=val('uniform_forecast_nm',w)))
        for lim in (.2,1.,2.):
            exact=rb.minimum_wait(r,amp,first,lim)
            assert exact==passed(sample,lim)
            repeat=rb.repeated_wait(r,amp,first,256,lim)
            assert repeat==passed(periodic,lim)
            for label,series in [('cold_start_equivalent',sample),('periodic',periodic),
                   ('uniform_temp',np.array([float(v['uniform_proxy_nm'])for v in info])),
                   ('homogeneous_decay',np.array([float(v['uniform_forecast_nm'])for v in info])),
                   ('unsigned_bound',np.array([float(v['triangle_nm'])for v in info])),
                   ('abel_bound',np.array([float(v['abel_nm'])for v in info])),
                   ('four_sensors',(temp*gain).min(axis=1)),
                   *[('NE_plus_%dmK'%k,49.393*(temp[:,3]+.001*k))for k in (0,5,10,20,25)]]:
                w=passed(series,lim)
                out.append(dict(programme=letter,target_nm=lim,method=label,extra_s=w,wait_vs_min_s=w-exact if w is not None else None,
                 pair_wall_s=512+w if w is not None else None,peak_at_wait_nm=val('peak_3d_nm',w),image_rms_at_wait_nm=val('rms_image_change_nm',w),
                 reached=w is not None and sample[w]<=lim+1e-9,periodic_upper_nm=float(periodic[w])if w is not None else None,
                 first_pixel_s=first))
        if heartbeat:heartbeat()
    return out,ticks
