import cv2
import numpy as np

from page_segmentation.shadow import remove_fold_shadow


def page():
    """Twenty lines of "p"-like letters, black on white."""
    img = np.full((1000, 1200), 255, np.uint8)
    for y in range(60, 860, 40):
        for x in range(100, 1100, 22):
            cv2.rectangle(img, (x, y), (x + 12, y + 18), 0, 3)
    img[60:92, 99:103] = 0  # the tail of the first letter
    return img


def grains(img, x0=84, x1=108):
    rng = np.random.default_rng(1)
    out = img.copy()
    spots = np.argwhere(rng.random((900, x1 - x0)) < 0.04)
    for y, x in spots:
        out[y:y + 2, x0 + x:x0 + x + 2] = 0
    return out


def test_a_clean_page_stays_the_same():
    img = page()
    assert remove_fold_shadow(img) is img


def test_a_rule_beside_the_text_is_no_shadow():
    img = page()
    img[40:900, 88:91] = 0
    assert remove_fold_shadow(img) is img


def test_grains_go_and_letters_stay():
    clean, dirty = page(), grains(page())
    out = remove_fold_shadow(dirty)
    between = np.zeros(clean.shape, dtype=bool)
    for y in range(122, 840, 40):
        between[y:y + 16, 84:108] = True
    # (a grain on the edge of a letter's row can stay)
    assert (out[between] == 0).sum() < 0.1 * (dirty[between] == 0).sum()
    assert (out[clean == 0] == 0).mean() > 0.999  # no letter lost
    assert (out[60:92, 99:103] == 0).mean() > 0.95  # nor its tail
    # the same at the right edge
    assert (remove_fold_shadow(dirty[:, ::-1])[:, ::-1] == out).mean() > 0.999


def test_a_thick_letter_is_no_shadow_but_a_black_band_is():
    clean = page()
    clean[60:79, 100:112] = 0  # a smudged letter
    dirty = grains(clean)
    dirty[300:500, 84:94] = 0
    out = remove_fold_shadow(dirty)
    assert (out[62:77, 102:110] == 0).all()
    assert (out[300:500, 84:94] == 255).all()
