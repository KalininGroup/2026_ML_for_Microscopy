# Detector interface

Call run(m, size_nm, aspect). Both ranges are positive finite inclusive pairs. The simulator requests 10–30, 20–60 or 40–120 nm and either [1,1.6] or [3,50]. The aspect band selects a projected shape family. Arbitrary bands and other specimen types have not been validated.

The skill reads m.specimen.stage.position.x and y in metres and m.optics.magnification.value, available_values, intensity and focusing.tem.defocus. It uses acquisition.acquire_camera_image with CameraType.BM_CETA. Acquire 2048 pixels at the initial magnification with intensity 0.65 and exposure argument 4. Switch to the nearest nominal 9000, intensity 0.69 and defocus −8 µm, then acquire 4096 pixels with exposure argument 6. The image supplies data and metadata.binary_result.pixel_size.x in metres. Restore magnification, defocus and intensity even on exceptions. Never move the stage.

Return a dictionary containing positions_nm, a list of finite numeric [x,y] pairs in the starting stage frame, absolute in nm. The selection square extends 3000 nm from the start on each axis. An empty list means no detections. Invalid ranges and malformed survey data can raise. Acquisition failures propagate to the caller. No reference labels, evaluator functions, prior trial records, files or network services are inputs to the skill.

The external grader greedily accepts the first unused target within half its volume-equivalent diameter plus 5 nm. F1 must reach 0.60. The factory should score complete ordered sessions and log exceptions even for graded passes. Avoid changing camera settings to improve one example without rerunning downstream raster.
