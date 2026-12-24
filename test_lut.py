"""Run with: python -m pytest"""

import cv2
import numpy as np
import pytest

from lut import apply_lut, build_lut, full_table, idw, load_cube, read_pairs, recolour, save_cube


@pytest.fixture
def autumn():
    return read_pairs("looks/autumn.csv")


@pytest.fixture
def photo():
    return cv2.resize(cv2.imread("images/skardu.jpg"), (480, 270), interpolation=cv2.INTER_AREA)


def test_every_pair_reaches_its_target(autumn):
    source, target = autumn
    assert np.allclose(idw(source, source, target), target, atol=1e-6)


def test_a_colour_given_twice_gets_the_average():
    source = np.array([[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]])
    target = np.array([[0.2, 0.5, 0.5], [0.4, 0.5, 0.5]])
    assert np.allclose(idw(source[:1], source, target), [[0.3, 0.5, 0.5]])


def test_pairs_that_change_nothing_leave_every_colour_alone(photo):
    colours = np.random.default_rng(0).random((20, 3))
    lut = build_lut(colours, colours)
    assert np.array_equal(recolour(photo, full_table(lut)), photo)


def test_cube_file_comes_back_the_same(tmp_path, autumn):
    lut = build_lut(*autumn)
    save_cube(tmp_path / "autumn.cube", lut, "autumn")
    assert np.allclose(load_cube(tmp_path / "autumn.cube"), lut, atol=1e-6)


def test_red_changes_fastest_in_a_cube_file(tmp_path):
    grey = np.array([[0.5, 0.5, 0.5]])
    save_cube(tmp_path / "same.cube", build_lut(grey, grey, size=3))
    values = (tmp_path / "same.cube").read_text().splitlines()[4:7]
    assert values == ["0.000000 0.000000 0.000000", "0.500000 0.000000 0.000000", "1.000000 0.000000 0.000000"]


def test_an_unfinished_cube_file_is_refused(tmp_path):
    (tmp_path / "broken.cube").write_text("LUT_3D_SIZE 3\n0 0 0\n")
    with pytest.raises(ValueError):
        load_cube(tmp_path / "broken.cube")


def test_values_outside_the_range_are_cut_off(photo):
    """A .cube file from another program can hold values a little below 0 or above 1."""
    grey = np.array([[0.5, 0.5, 0.5]])
    lut = build_lut(grey, grey) * 1.4 - 0.2
    slow = np.rint(apply_lut(photo[..., ::-1] / 255, lut) * 255)[..., ::-1]
    assert slow.min() == 0 and slow.max() == 255
    assert np.abs(recolour(photo, full_table(lut)) - slow).max() <= 1


def test_the_table_stays_close_to_the_real_answer(photo, autumn):
    """The table only holds 33 steps a side. Blending between them should be off by far less than anyone can see."""
    colours = photo[..., ::-1].reshape(-1, 3) / 255
    exact = np.clip(idw(colours, *autumn), 0, 1)
    assert np.abs(apply_lut(colours, build_lut(*autumn)) - exact).mean() * 255 < 0.2


def test_the_fast_way_matches_the_slow_way(photo, autumn):
    lut = build_lut(*autumn)
    slow = np.rint(apply_lut(photo[..., ::-1] / 255, lut) * 255)[..., ::-1]
    assert np.abs(recolour(photo, full_table(lut)) - slow).max() <= 1
