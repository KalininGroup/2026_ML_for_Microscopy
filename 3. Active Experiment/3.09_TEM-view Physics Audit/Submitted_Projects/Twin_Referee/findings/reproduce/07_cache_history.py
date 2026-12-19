import numpy as np
import temview_kit as tk

# One TEM image of gold at two magnification calibrations 9e-5 apart, asked for in a single session and in new sessions.
def image(tem, mag):
    tem.set_profile({**tem.profile(), "magCal": mag})
    tem.set(mode="tem", specimen="au", kV=200, corrector=False, fov_nm=20, defocus_nm=-90, dose=400)
    return np.array(tem.acquire()["image"], float)

def new_session(mag):
    tem = tk.connect()
    out = image(tem, mag)
    tem.close()
    return out

tem = tk.connect()
image(tem, 0.96876)
same_session = image(tem, 0.96885)       # asked for right after 0.96876, in the same session
tem.close()
lower, right, right_again = new_session(0.96876), new_session(0.96885), new_session(0.96885)

print(f"two new sessions give the same image at 0.96885: {np.array_equal(right, right_again)}")
print(f"the same session returns the 0.96876 image instead: {np.array_equal(same_session, lower)}")
print(f"the right image differs from it by up to {100 * np.abs(right - lower).max() / right.mean():.1f} % of the mean intensity")
