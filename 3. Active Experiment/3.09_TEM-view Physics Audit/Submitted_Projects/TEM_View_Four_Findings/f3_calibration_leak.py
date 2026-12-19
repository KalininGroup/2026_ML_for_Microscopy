import json
import temview_kit as tk

# --- settings ---
OUT = "results/f3_calibration_leak.json"
SECRET = {"magCal": 1.05, "camLCal": 1.037, "ellip": 0.021, "ellipAng": 33}   # a 'mystery' instrument

# --- a miscalibrated instrument, then the restricted (Sealed) microscope a submission gets ---
m = tk.connect()
pr = dict(m.profile())
pr.update(SECRET)
m.set_profile(pr)
tem = tk.Sealed(m, budget=10)
res = {"secret_profile": SECRET}
tem.set(mode="tem", specimen="au", kV=200, fov_nm=20)
res["tem_calibration"] = tem.acquire().calibration
tem.set(mode="stem", specimen="sto", kV=200, fov_nm=4)
res["stem_calibration"] = tem.acquire().calibration
tem.set(mode="diff", specimen="au", kV=200, camera_length_mm=1000)
res["diff_calibration"] = tem.acquire().calibration
res["nominal_tem_pixel_A"] = 20 * 10 / 224
for k, v in res.items():
    print(k, v)
print("TEM pixel / nominal = %.4f (secret magCal %.3f)" % (res["tem_calibration"]["pixel_A"] / res["nominal_tem_pixel_A"],
                                                          SECRET["magCal"]))
import json as _j
_j.dump(res, open(OUT, "w"), indent=1)
print("wrote", OUT)
