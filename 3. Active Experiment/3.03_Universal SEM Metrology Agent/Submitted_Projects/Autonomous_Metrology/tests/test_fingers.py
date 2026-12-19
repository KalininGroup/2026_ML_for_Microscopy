import numpy as np

from microscopy.segment.fingers import fix_finger_types

CLASSES = {"background": 0, "moving_finger": 1, "fixed_finger": 2, "anchor": 3, "moving_body": 4}


def comb():
    m = np.zeros((300, 400), np.uint8)
    m[:, 350:] = 3
    for k in range(6):
        y = 20 + 45 * k
        m[y : y + 12, (0 if k % 2 else 40) : (350 if k % 2 == 0 else 320)] = 2 if k % 2 == 0 else 1
    return m


def test_wrong_types_are_corrected_from_the_anchor():
    true = comb()
    wrong = true.copy()
    wrong[true == 1] = 2  # what the model does: everything fixed
    assert (fix_finger_types(wrong, CLASSES, 0.2) == true).all()


def test_finger_whose_end_is_out_of_view_follows_its_neighbours():
    true = comb()
    true[200:, 300:] = 0  # anchor ends at y=200
    cut = np.rot90(true[:, :330]).copy()  # no anchor left in view: nothing to decide with
    assert (fix_finger_types(cut, CLASSES, 0.2) == cut).all()
    slanted = comb()[:215]  # last finger (moving or fixed) cut by the border stays right
    wrong = np.where(slanted == 1, 2, slanted).astype(np.uint8)
    assert (fix_finger_types(wrong, CLASSES, 0.2) == slanted).all()
