# s3_tilt_series

Records a tilt series (the stage re-centres the region and the focus is found again at every view), then builds
the 3D model from the focus stack of the view nearest to zero tilt with `reconstruction/s3.py`. The tilted views are
saved with their geometry and are not used by the model yet.
