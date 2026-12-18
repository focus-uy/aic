"""focus-uy's learned insertion policy as an aic ``Policy``: a lerobot Diffusion Policy, optionally with a ResiP residual,
run the way the Isaac standalone runs it (``make aic-infer``, main project ``scripts/inference/run_inference.py``).

Participant side. It uses only the challenge's official interfaces, so it runs unchanged in the challenge's
evaluation: ``get_observation`` (wrist cameras), /joint_states, /fts_broadcaster/wrench and
/aic_controller/controller_state in, ``move_robot`` (MotionUpdate) out. No /scoring, no ground truth, no tare service
(disabled in evaluation: the policy tares in software), nothing that changes how the simulation runs.

The model code is not reimplemented: it is the main project's own (``scripts/`` on FOCUS_POLICY_SRC):
  DP alone        inference.policy_adapter.PolicyAdapter, one policy step per control tick
  DP + residual   resip.agent.load_agent: the seeded diffusion base + the residual's mean, deterministic

Per insert_cable call (one episode), as Isaac's AicDrive does after a reset: hold the current pose for 0.3 s, capture the
wrench tare (BaseFrameTare), reset the policy, then one control tick every 16 ms of sim time (Isaac: 8 physics steps of
2 ms), the first tick only priming the previous TCP pose:
  state   the training dataset's observation.state layout (meta/info.json via inference.policy_meta), from
          joint_positions (/joint_states) and wrench (/fts_broadcaster/wrench, mean of the last 1/30 s, tared)
  images  the newest wrist frames (20 Hz), resized 1152x1024 -> 244x244 RGB as Isaac renders them (signals.to_square)
  action  ee_delta -> MotionUpdate in gripper/tcp, stiffness 1000/500, damping 170/65, no wrench feedback
          (the gains configs/base/eval_heldout.yaml trains and evaluates under)
The policy has no notion of "done": an episode returns after FOCUS_POLICY_MAX_TICKS ticks, or at the task's time limit
minus a margin, whichever is first.

Env: FOCUS_POLICY_CKPT (DP checkpoint dir), FOCUS_POLICY_RESIDUAL (residual .pt; unset = DP alone), FOCUS_POLICY_SRC
(the main project's scripts/), FOCUS_POLICY_MAX_TICKS (0 = until the time limit), FOCUS_POLICY_SEED (torch seed of
episode 0, +1 per episode; 777), FOCUS_POLICY_DEVICE (cuda if available).
Evaluation extras, off unless set: FOCUS_POLICY_TRACE_DIR (per-episode timing / input diagnostics in episodes.jsonl, and
the policy's camera inputs as ep<N>.mp4 every FOCUS_POLICY_VIDEO_EVERY episodes, default 1).
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
from aic_control_interfaces.msg import ControllerState, MotionUpdate, TrajectoryGenerationMode
from aic_model.policy import Policy
from geometry_msgs.msg import Point, Pose, Quaternion, Vector3, Wrench, WrenchStamped
from rclpy.callback_groups import ReentrantCallbackGroup
from sensor_msgs.msg import JointState
from std_msgs.msg import Header

from focus_policy.signals import (
    BaseFrameTare,
    WrenchWindow,
    ee_motion,
    image_rgb,
    joint_positions,
    quat_xyzw_to_matrix,
    tcp_delta_pose,
    to_square,
)

TICK_S = 8 / 500.0
SETTLE_S = 0.3  # Isaac AIC_RESET_SETTLE_S
TIME_LIMIT_MARGIN_S = 5.0
INPUT_TIMEOUT_S = 30.0  # wall time to wait for the first joint state, controller state and wrench of an episode
STIFFNESS = [1000.0, 1000.0, 1000.0, 500.0, 500.0, 500.0]
DAMPING = [170.0, 170.0, 170.0, 65.0, 65.0, 65.0]
CAMS = ("center", "left", "right")
CAMERA_PERIOD_S = 0.05  # the challenge's wrist cameras: 20 Hz


def _stamp(h) -> float:
    return h.stamp.sec + h.stamp.nanosec * 1e-9


def _wrench6(w) -> list[float]:
    return [w.force.x, w.force.y, w.force.z, w.torque.x, w.torque.y, w.torque.z]


class EpisodeVideo:
    """The policy's three camera inputs side by side (left | center | right), H.264 at the camera rate."""

    def __init__(self, path: Path, fps: int, size: int = 244) -> None:
        import av

        self._c = av.open(str(path), "w")
        self._s = self._c.add_stream("libx264", rate=fps)
        self._s.width, self._s.height, self._s.pix_fmt = 3 * size, size, "yuv420p"
        self._s.options = {"crf": "28", "preset": "veryfast"}

    def add(self, rgb: np.ndarray) -> None:
        import av

        for p in self._s.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24")):
            self._c.mux(p)

    def close(self) -> None:
        for p in self._s.encode():
            self._c.mux(p)
        self._c.close()


class FocusPolicy(Policy):
    def __init__(self, parent_node):
        super().__init__(parent_node)
        src = os.environ.get("FOCUS_POLICY_SRC", "")
        if not src or not Path(src, "inference", "policy_adapter.py").is_file():
            raise RuntimeError(f"FOCUS_POLICY_SRC={src!r} is not the main project's scripts/ dir")
        if src not in sys.path:
            sys.path.insert(0, src)
        import torch

        self._torch = torch
        self.ckpt = os.environ["FOCUS_POLICY_CKPT"]
        self.residual = os.environ.get("FOCUS_POLICY_RESIDUAL") or None
        self.max_ticks = int(os.environ.get("FOCUS_POLICY_MAX_TICKS", "0"))
        self.seed = int(os.environ.get("FOCUS_POLICY_SEED", "777"))
        trace = os.environ.get("FOCUS_POLICY_TRACE_DIR")
        self.trace = Path(trace) if trace else None
        self.video_every = int(os.environ.get("FOCUS_POLICY_VIDEO_EVERY", "1"))
        if self.trace:
            self.trace.mkdir(parents=True, exist_ok=True)
        self.state_signals = self._state_layout()
        torch.set_num_threads(int(os.environ.get("FOCUS_POLICY_TORCH_THREADS", "2")))  # leave the cores to the sim
        device = torch.device(os.environ.get("FOCUS_POLICY_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu"))
        t0 = time.time()
        if self.residual:
            from resip.agent import load_agent

            self.agent, self.adapter = load_agent(self.residual, device, self.ckpt, 1), None
            state_dim = self.agent.obs.state_dim
        else:
            from inference.policy_adapter import PolicyAdapter

            self.agent, self.adapter = None, PolicyAdapter(self.ckpt, device, "ensemble:-0.01", 1)
            state_dim = int(self.adapter._policy.config.input_features["observation.state"].shape[0])
        if state_dim != 6 * len(self.state_signals):
            raise ValueError(f"the policy's state is {state_dim}-dim, signals {self.state_signals} give "
                             f"{6 * len(self.state_signals)}")
        warm_s = self._warm_up(state_dim)
        self.get_logger().info(
            f"FocusPolicy: DP {self.ckpt} + residual {self.residual} on {device} (loaded in {time.time() - t0:.1f}s, "
            f"of which {warm_s:.1f}s warm-up), "
            f"state {self.state_signals}, max ticks {self.max_ticks or 'time limit'}")

        node = parent_node
        cg = ReentrantCallbackGroup()
        self._lock = threading.Lock()
        self._js = None
        self._cs = None
        self._wrench = WrenchWindow()
        node.create_subscription(JointState, "/joint_states", self._on_js, 10, callback_group=cg)
        node.create_subscription(ControllerState, "/aic_controller/controller_state", self._on_cs, 10,
                                 callback_group=cg)
        node.create_subscription(WrenchStamped, "/fts_broadcaster/wrench", self._on_wrench, 50, callback_group=cg)
        self._episode = 0

    def _warm_up(self, state_dim: int) -> float:
        """One full policy decision (a diffusion re-plan) on blank inputs, then a reset: CUDA's lazy initialisation and
        cuDNN's autotuning happen here, in aic_model's configure window, instead of stalling the first episode's first
        re-plan (~0.7 s, which a real-time world doesn't wait for)."""
        torch = self._torch
        t0 = time.time()
        state = torch.zeros(1, state_dim)
        cams = {c: np.zeros((244, 244, 3), np.uint8) for c in CAMS}
        if self.agent is not None:
            frame = {"observation.state.joint_velocities": np.zeros(6, np.float32),
                     "observation.state.ee_delta": np.zeros(6, np.float32)}
            self.agent.tick(state, frame, cams, deterministic=True)
            self.agent.reset()
        else:
            self.adapter(state, cams)
            self.adapter.reset()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.time() - t0

    def _state_layout(self) -> list[str]:
        """The observation.state signals, in order, from the training dataset's meta/info.json, resolved the way
        the Isaac standalone resolves them (inference.policy_meta: train_config.json's dataset root, then its HF
        repo). Only signals this node can produce are accepted, and the policy must act in ee_delta at gripper_tcp."""
        from inference.policy_meta import resolve_end_effector, resolve_signal_layout

        layout = resolve_signal_layout(self.ckpt)
        if layout is None:
            raise RuntimeError(f"cannot resolve the training dataset's meta/info.json for {self.ckpt}: make it "
                               "available at the root its train_config.json names (or allow the HF download)")
        state, action = layout
        unknown = set(state) - {"joint_positions", "wrench"}
        if unknown:
            raise ValueError(f"state signals {sorted(unknown)} are not available (state: {state})")
        if action != ["ee_delta"]:
            raise ValueError(f"action {action} is not supported (expected ['ee_delta'])")
        ee = resolve_end_effector(self.ckpt)
        if ee != "gripper_tcp":
            raise ValueError(f"policy end effector {ee!r}; this node drives gripper/tcp")
        return state

    # ---- subscriptions ----------------------------------------------------------------------------------------
    def _on_js(self, msg):
        with self._lock:
            self._js = msg

    def _on_cs(self, msg):
        with self._lock:
            self._cs = msg

    def _on_wrench(self, msg):
        with self._lock:
            self._wrench.add(_stamp(msg.header), _wrench6(msg.wrench))

    # ---- helpers ----------------------------------------------------------------------------------------------
    def _now(self) -> float:
        return self.time_now().nanoseconds * 1e-9

    def _wait_until(self, t_sim: float) -> None:
        while self._now() < t_sim:
            time.sleep(0.0005)

    def _send_delta(self, delta, move_robot) -> None:
        pos, q = tcp_delta_pose(delta)
        move_robot(motion_update=MotionUpdate(
            # a fresh stamp makes aic_controller re-anchor the gripper/tcp target on the current TCP pose
            header=Header(frame_id="gripper/tcp", stamp=self.time_now().to_msg()),
            pose=Pose(position=Point(x=float(pos[0]), y=float(pos[1]), z=float(pos[2])),
                      orientation=Quaternion(x=float(q[0]), y=float(q[1]), z=float(q[2]), w=float(q[3]))),
            target_stiffness=np.diag(STIFFNESS).flatten().tolist(),
            target_damping=np.diag(DAMPING).flatten().tolist(),
            feedforward_wrench_at_tip=Wrench(force=Vector3(), torque=Vector3()),
            wrench_feedback_gains_at_tip=[0.0] * 6,
            trajectory_generation_mode=TrajectoryGenerationMode(mode=TrajectoryGenerationMode.MODE_POSITION)))

    def _read(self):
        """(arm joint positions, velocities, TCP position, TCP rotation, raw wrench mean, wrench samples in window)."""
        with self._lock:
            js, cs = self._js, self._cs
            w, n = self._wrench.mean(), len(self._wrench)
        q = joint_positions(js.name, js.position)
        qd = joint_positions(js.name, js.velocity) if len(js.velocity) else np.zeros(6)
        p = cs.tcp_pose
        pos = np.array([p.position.x, p.position.y, p.position.z])
        R = quat_xyzw_to_matrix([p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w])
        return q, qd, pos, R, w, n

    # ---- episode ----------------------------------------------------------------------------------------------
    def insert_cable(self, task, get_observation, move_robot, send_feedback, **kwargs):
        ep = self._episode
        self._episode += 1
        torch = self._torch
        t_begin = self._now()
        wall0 = time.time()
        while self._js is None or self._cs is None or len(self._wrench) == 0:
            if time.time() - wall0 > INPUT_TIMEOUT_S:
                missing = [n for n, ok in (("/joint_states", self._js is not None),
                                           ("/aic_controller/controller_state", self._cs is not None),
                                           ("/fts_broadcaster/wrench", len(self._wrench) > 0)) if not ok]
                self.get_logger().error(f"FocusPolicy: no data on {missing} after {INPUT_TIMEOUT_S:.0f} s; giving up")
                return False
            time.sleep(0.05)

        # Isaac AicDrive.reset: hold the current pose, let arm and cable settle, tare
        t_end = self._now() + SETTLE_S
        while self._now() < t_end:
            self._send_delta(np.zeros(6), move_robot)
            self.sleep_for(TICK_S)
        tare = BaseFrameTare()
        _, _, _, R, w, _ = self._read()
        tare.capture(w, R)
        if self.agent is not None:
            self.agent.reset()
        else:
            self.adapter.reset()
        torch.manual_seed(self.seed + ep)

        budget = int((task.time_limit - TIME_LIMIT_MARGIN_S - (self._now() - t_begin)) / TICK_S)
        n_ticks = min(self.max_ticks, budget) if self.max_ticks > 0 else budget
        trace = self.trace is not None
        video = None
        if trace and self.video_every > 0 and ep % self.video_every == 0:
            video = EpisodeVideo(self.trace / f"ep{ep:02d}.mp4", fps=round(1.0 / CAMERA_PERIOD_S))
        cams, cam_stamp, cam_frames, cam_missed = None, None, 0, 0
        late, wrench_n, prev, policy_s, tick_s = [], [], None, [], []
        t_next = t_start = self._now()
        wall0 = time.time()
        k = 0
        for k in range(n_ticks):
            self._wait_until(t_next)
            if trace:
                late.append(self._now() - t_next)
                w0 = time.perf_counter()
            obs = get_observation()
            if obs is not None:
                st = _stamp(obs.center_image.header)
                if st != cam_stamp:
                    if cam_stamp is not None and st > cam_stamp:
                        cam_missed += max(0, int(round((st - cam_stamp) / CAMERA_PERIOD_S)) - 1)
                    cam_stamp, cam_frames = st, cam_frames + 1
                    cams = {c: to_square(image_rgb((im := getattr(obs, f"{c}_image")).height, im.width,
                                                   im.encoding, im.data)) for c in CAMS}
                    if video is not None:
                        video.add(np.concatenate([cams[c] for c in ("left", "center", "right")], 1))
            q, qd, pos, R, w, n = self._read()
            if prev is None or cams is None:  # priming tick (Isaac: the first frame has no predecessor), or no image yet
                prev = (pos, R)
                self._send_delta(np.zeros(6), move_robot)
                t_next += TICK_S
                continue
            parts = {"joint_positions": q, "wrench": tare.apply(w, R)}
            state = torch.from_numpy(np.concatenate([parts[s] for s in self.state_signals]).astype(np.float32))
            p0 = time.perf_counter()
            if self.agent is not None:
                frame = {"observation.state.joint_velocities": qd.astype(np.float32),
                         "observation.state.ee_delta": ee_motion(prev[0], prev[1], pos, R).astype(np.float32)}
                delta, _ = self.agent.tick(state.unsqueeze(0), frame, cams, deterministic=True)
            else:
                delta = self.adapter(state.unsqueeze(0), cams).detach().cpu().numpy()
            prev = (pos, R)
            self._send_delta(np.asarray(delta, np.float64).reshape(6), move_robot)
            if trace:
                policy_s.append(time.perf_counter() - p0)
                tick_s.append(time.perf_counter() - w0)
                wrench_n.append(n)
            if k % 125 == 0:
                send_feedback(f"tick {k}/{n_ticks}")
            t_next += TICK_S
        self._send_delta(np.zeros(6), move_robot)
        if video is not None:
            video.close()
        if trace:
            late = np.asarray(late) if late else np.zeros(1)
            info = {"episode": ep, "dp": self.ckpt, "residual": self.residual,
                    "ticks": k + 1, "sim_s": self._now() - t_start, "wall_s": time.time() - wall0,
                    "cam_frames": cam_frames, "cam_missed": cam_missed,
                    "late_ms_median": float(np.median(late) * 1e3), "late_ms_max": float(np.max(late) * 1e3),
                    "late_ticks": int((late > TICK_S).sum()),
                    **{f"{name}_ms_{stat}": float(fn(v) * 1e3) if len(v) else None
                       for name, v in (("policy", policy_s), ("tick", tick_s))
                       for stat, fn in (("median", np.median), ("p95", lambda a: np.percentile(a, 95)), ("max", np.max))},
                    "wrench_samples_per_tick": float(np.mean(wrench_n)) if wrench_n else 0.0,
                    "tare_base": tare.bias_base.tolist()}
            with open(self.trace / "episodes.jsonl", "a") as f:
                f.write(json.dumps(info) + "\n")
            self.get_logger().info(f"FocusPolicy episode end: {json.dumps(info)}")
        return True
