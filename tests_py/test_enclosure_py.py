"""Tests for the `enclosure_py` Rust extension."""

import random

import pytest

import enclosure_py


def encloses(outer, inner):
    return outer[0] <= inner[0] and outer[1] >= inner[1] and outer[2] <= inner[2] and outer[3] >= inner[3]


def brute_force(rects):
    pairs = [
        (outer, inner)
        for outer in range(len(rects))
        for inner in range(len(rects))
        if outer != inner and encloses(rects[outer], rects[inner]) and (
            rects[outer] != rects[inner] or outer < inner
        )
    ]
    return sorted(pairs)


def test_version():
    assert isinstance(enclosure_py.__version__, str)
    assert enclosure_py.__version__


def test_nested_chain():
    rects = [(0, 10, 0, 10), (1, 9, 1, 9), (2, 8, 2, 8)]
    assert enclosure_py.find_enclosures(rects) == [(0, 1), (0, 2), (1, 2)]


def test_disjoint_and_partial_overlap():
    rects = [(0, 10, 0, 10), (5, 15, 5, 15), (20, 30, 20, 30)]
    assert enclosure_py.find_enclosures(rects) == []


def test_shared_side_still_encloses():
    assert enclosure_py.find_enclosures([(0, 10, 0, 10), (0, 9, 1, 9)]) == [(0, 1)]


def test_identical_rectangles_reported_once():
    assert enclosure_py.find_enclosures([(0, 10, 0, 10), (0, 10, 0, 10)]) == [(0, 1)]


def test_empty_and_single():
    assert enclosure_py.find_enclosures([]) == []
    assert enclosure_py.find_enclosures([(0, 1, 0, 1)]) == []


def test_accepts_lists_and_floats():
    assert enclosure_py.find_enclosures([[0.0, 10.0, 0.0, 10.0], [1.5, 9.5, 1.5, 9.5]]) == [(0, 1)]


def test_invalid_rectangle_raises():
    with pytest.raises(ValueError):
        enclosure_py.find_enclosures([(10, 0, 0, 10)])  # l > r
    with pytest.raises(ValueError):
        enclosure_py.find_enclosures([(0, 10, 10, 0)])  # b > t
    with pytest.raises(ValueError):
        enclosure_py.find_enclosures([(0, 10, 0)])  # too few coordinates
    with pytest.raises(ValueError):
        enclosure_py.find_enclosures([(0, 10, 0, 10, 5)])  # too many coordinates


def test_random_against_brute_force():
    rng = random.Random(42)
    for n in (2, 5, 12, 30):
        for _ in range(4):
            rects = []
            for _ in range(n):
                l, b = rng.randint(0, 9), rng.randint(0, 9)
                rects.append((l, l + 1 + rng.randint(0, 9), b, b + 1 + rng.randint(0, 9)))
            assert enclosure_py.find_enclosures(rects) == brute_force(rects), f"n={n}"
