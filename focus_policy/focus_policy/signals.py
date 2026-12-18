"""ROS-free conversions between aic's messages and the signals the Isaac-trained policies use.

Isaac's standalone inference (focus-uy main project, ``scripts/inference``) is the reference:
  * ``observation.state`` = 6 arm joint positions + the wrist wrench averaged over the last 1/30 s, minus a tare
    captured at the episode's start pose and kept in base_link (``sensors/ft.py`` WrenchWindow, BaseFrameWrenchTare,
    which is aic_controller's own tare rule);
  * the residual also sees the joint velocities and the TCP motion achieved since the previous tick
    (``collection/frame_capture.py`` end_effector_frame_delta);
  * the action is an ``ee_delta`` in the current TCP frame (xyz + axis-angle), which aic_controller composes
    with the TCP pose when sent as a MotionUpdate in ``gripper/tcp`` (``robot/aic_bridge.py`` send_tcp_delta);
  * cameras are 244x244 RGB uint8.
"""

from __future__ import annotations

from collections import deque

import numpy as np

ARM_JOINTS = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)
WRENCH_WINDOW_S = 1.0 / 30.0


class WrenchWindow:
    """Mean over the last ``window_s`` (sim time) of the raw wrist wrench (sensor frame)."""

    def __init__(self, window_s: float = WRENCH_WINDOW_S) -> None:
        self.window_s = window_s
        self._buf: deque = deque()

    def add(self, t: float, raw6) -> None:
        self._buf.append((t, np.asarray(raw6, np.float64)))
        while self._buf and self._buf[0][0] < t - self.window_s - 1e-9:
            self._buf.popleft()

    def reset(self) -> None:
        self._buf.clear()

    def __len__(self) -> int:
        return len(self._buf)

    def mean(self) -> np.ndarray:
        if not self._buf:
            return np.zeros(6)
        return np.mean([w for _, w in self._buf], axis=0)


class BaseFrameTare:
    """Software tare, Isaac's BaseFrameWrenchTare (= aic_controller's rule): the bias is captured once, at a
    no-contact pose, rotated into base_link with the TCP orientation, and rotated back into the current tool frame
    on every apply, so the tool's weight stays cancelled when the gripper tilts. The policy does this itself
    because the challenge disables /aic_controller/tare_force_torque_sensor during evaluation (aic_engine tares
    once, before the cable is attached)."""

    def __init__(self) -> None:
        self.bias_base = np.zeros(6)

    def capture(self, raw6, R_tcp) -> None:
        w = np.asarray(raw6, np.float64)
        R = np.asarray(R_tcp, np.float64)
        self.bias_base = np.concatenate([R @ w[:3], R @ w[3:]])

    def apply(self, raw6, R_tcp) -> np.ndarray:
        R = np.asarray(R_tcp, np.float64)
        bias = np.concatenate([R.T @ self.bias_base[:3], R.T @ self.bias_base[3:]])
        return np.asarray(raw6, np.float64) - bias


def joint_positions(names, positions) -> np.ndarray:
    """The 6 arm joints in ``ARM_JOINTS`` order from a JointState's (name, position) or (name, velocity)."""
    idx = {n: i for i, n in enumerate(names)}
    return np.array([positions[idx[j]] for j in ARM_JOINTS], np.float64)


def quat_xyzw_to_matrix(q) -> np.ndarray:
    x, y, z, w = (float(v) for v in q)
    n = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def matrix_to_axis_angle(R) -> np.ndarray:
    R = np.asarray(R, np.float64)
    th = float(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)))
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th < 1e-9:
        return w / 2
    if np.pi - th < 1e-6:  # near pi: the axis from the symmetric part
        A = (R + np.eye(3)) / 2
        k = np.sqrt(np.clip(np.diag(A), 0, None))
        i = int(np.argmax(k))
        k = A[:, i] / max(k[i], 1e-12)
        return k / np.linalg.norm(k) * th
    return w / (2 * np.sin(th)) * th


def ee_motion(prev_pos, prev_R, pos, R) -> np.ndarray:
    """TCP motion from the previous tick to this one, in the previous TCP frame: [dx,dy,dz, rx,ry,rz]
    (Isaac's end_effector_frame_delta: inv(M_prev) @ M_cur)."""
    prev_R = np.asarray(prev_R, np.float64)
    dp = prev_R.T @ (np.asarray(pos, np.float64) - np.asarray(prev_pos, np.float64))
    return np.concatenate([dp, matrix_to_axis_angle(prev_R.T @ np.asarray(R, np.float64))])


def axis_angle_to_matrix(v) -> np.ndarray:
    v = np.asarray(v, np.float64)
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def matrix_to_quat_xyzw(R) -> np.ndarray:
    R = np.asarray(R, np.float64)
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s]
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s]
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s, (R[1, 0] - R[0, 1]) / s]
    q = np.asarray(q)
    return q / np.linalg.norm(q)


def tcp_delta_pose(delta) -> tuple[np.ndarray, np.ndarray]:
    """A policy ``ee_delta`` [dx,dy,dz, rx,ry,rz] as a ``gripper/tcp`` pose target (position, quat xyzw)."""
    d = np.asarray(delta, np.float64).reshape(6)
    return d[:3].copy(), matrix_to_quat_xyzw(axis_angle_to_matrix(d[3:]))


def image_rgb(height: int, width: int, encoding: str, data) -> np.ndarray:
    """A sensor_msgs/Image's pixels as (H, W, 3) RGB uint8."""
    img = np.frombuffer(bytes(data) if not isinstance(data, (bytes, bytearray)) else data, np.uint8)
    img = img.reshape(height, width, -1)[:, :, :3]
    return img[:, :, ::-1] if encoding.lower().startswith("bgr") else img


def to_square(img: np.ndarray, size: int = 244) -> np.ndarray:
    """A wrist frame as the policy's (size, size, 3) RGB input: a plain, anisotropic resize. Isaac renders the same
    Basler camera (aperture 20.955 x 18.627 mm = 1152:1024, focal 22.48 mm, 50 deg horizontal field of view) straight
    into 244x244 (main project scripts/resip_lab/scene_cfg.py add_wrist_cameras), so the policy was trained on this
    squashed view. Each anti-aliased Isaac pixel averages the scene over its footprint, which an area-averaging
    downsample of the 1152x1024 frame reproduces (bilinear would alias)."""
    if img.shape[:2] == (size, size):
        return np.ascontiguousarray(img)
    import cv2

    return np.ascontiguousarray(cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA))
