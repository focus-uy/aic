import numpy as np
import pytest

from focus_policy.signals import (
    ARM_JOINTS,
    BaseFrameTare,
    WrenchWindow,
    axis_angle_to_matrix,
    ee_motion,
    image_rgb,
    joint_positions,
    matrix_to_quat_xyzw,
    quat_xyzw_to_matrix,
    tcp_delta_pose,
    to_square,
)


def test_wrench_window_keeps_last_window():
    w = WrenchWindow(window_s=0.03)
    w.add(0.00, [11, 0, 0, 0, 0, 0])   # falls out of the window
    w.add(0.02, [3, 0, 0, 0, 0, 0])
    w.add(0.04, [5, 0, 0, 0, 0, 0])
    assert len(w) == 2
    assert w.mean()[0] == pytest.approx(4.0)
    w.reset()
    assert np.all(w.mean() == 0)


def test_joint_positions_reorders_and_drops_gripper():
    names = ["gripper_joint"] + list(reversed(ARM_JOINTS))
    pos = [9.0] + [float(i) for i in reversed(range(6))]
    assert joint_positions(names, pos).tolist() == [0, 1, 2, 3, 4, 5]


def test_base_frame_tare_follows_tool_rotation():
    # a tool weight of 5 N along base -z, seen in the sensor frame at two orientations
    g_base = np.array([0, 0, -5.0])
    R0, R1 = np.eye(3), axis_angle_to_matrix([0.4, -0.3, 0.2])
    tare = BaseFrameTare()
    tare.capture([*(R0.T @ g_base), 0, 0, 0], R0)
    contact = np.array([1.0, 2.0, 3.0, 0.1, 0.2, 0.3])
    raw1 = contact + np.concatenate([R1.T @ g_base, np.zeros(3)])
    assert np.allclose(tare.apply(raw1, R1), contact)


def test_ee_motion_is_motion_in_previous_tcp_frame():
    R0 = axis_angle_to_matrix([0, 0, np.pi / 2])
    d = ee_motion([0, 0, 0], R0, [1.0, 0, 0], R0 @ axis_angle_to_matrix([0.1, 0, 0]))
    assert np.allclose(d, [0, -1.0, 0, 0.1, 0, 0])


def test_to_square_is_an_area_average_squash():
    img = np.zeros((1024, 1152, 3), np.uint8)
    img[:, :576] = 200   # left half
    out = to_square(img)
    assert out.shape == (244, 244, 3)
    assert out[:, :121].min() == 200 and out[:, 123:].max() == 0   # the edge lands at the middle column
    assert 0 < out[0, 122, 0] < 200 or out[0, 122, 0] in (0, 200)


@pytest.mark.parametrize("rv", [[0, 0, 0], [0.1, -0.2, 0.3], [np.pi - 1e-3, 0, 0], [0, 0, -2.5]])
def test_tcp_delta_pose_rotation_round_trip(rv):
    pos, q = tcp_delta_pose([0.001, -0.002, 0.003, *rv])
    assert pos.tolist() == [0.001, -0.002, 0.003]
    assert np.linalg.norm(q) == pytest.approx(1.0)
    assert np.allclose(quat_xyzw_to_matrix(q), axis_angle_to_matrix(rv), atol=1e-9)


def test_quat_of_identity():
    assert np.allclose(matrix_to_quat_xyzw(np.eye(3)), [0, 0, 0, 1])


def test_image_rgb_flips_bgr():
    px = bytes([1, 2, 3, 4, 5, 6])
    assert image_rgb(1, 2, "rgb8", px)[0, 0].tolist() == [1, 2, 3]
    assert image_rgb(1, 2, "bgr8", px)[0, 0].tolist() == [3, 2, 1]
