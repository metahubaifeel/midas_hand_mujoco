#!/usr/bin/env python3
"""Replay a recorded MIDAS teleop trajectory in MuJoCo."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from midas_hand_retargeter.constants import ACTIVE_JOINT_NAMES


def default_manipulation_scene() -> Path:
    return Path(__file__).resolve().parent / "midas_description" / "midas_manipulation_scene.xml"


def default_hand_scene() -> Path:
    return Path(__file__).resolve().parent / "midas_description" / "midas_whole_hand.xml"


def load_recording(path: Path) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    data = np.load(path, allow_pickle=False)
    timestamps = np.asarray(data["timestamps"], dtype=np.float64)
    positions = np.asarray(data["positions"], dtype=np.float64)
    if "joint_names" in data:
        joint_names = tuple(str(name) for name in data["joint_names"].tolist())
    else:
        joint_names = ACTIVE_JOINT_NAMES
    if positions.ndim != 2 or positions.shape[1] != len(joint_names):
        raise ValueError(
            f"Expected positions shape (T, {len(joint_names)}), got {positions.shape}"
        )
    return timestamps, positions, joint_names


def build_actuator_map(model: mujoco.MjModel) -> dict[str, int]:
    actuator_id: dict[str, int] = {}
    for actuator_index in range(model.nu):
        joint_id = int(model.actuator_trnid[actuator_index, 0])
        joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
        if joint_name:
            actuator_id[joint_name] = actuator_index
    return actuator_id


def apply_joint_targets(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    actuator_id: dict[str, int],
    joint_names: tuple[str, ...],
    joint_values: np.ndarray,
) -> None:
    for name, value in zip(joint_names, joint_values, strict=True):
        actuator_index = actuator_id.get(name)
        if actuator_index is None:
            continue
        lower, upper = model.actuator_ctrlrange[actuator_index]
        data.ctrl[actuator_index] = float(np.clip(value, lower, upper))


def replay(
    *,
    recording: Path,
    xml_path: Path,
    speed: float = 1.0,
    loop: bool = False,
    no_viewer: bool = False,
    steps_per_frame: int = 30,
) -> None:
    timestamps, positions, joint_names = load_recording(recording)
    if len(timestamps) < 2:
        raise ValueError("Recording must contain at least two frames.")

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    actuator_id = build_actuator_map(model)

    duration = float(timestamps[-1] - timestamps[0])
    print(
        f"Loaded {len(timestamps)} frames ({duration:.2f}s) from {recording}\n"
        f"Scene: {xml_path.name} | joints: {len(joint_names)}"
    )

    def run_once() -> None:
        start_wall = time.monotonic()
        reference_t0 = float(timestamps[0])
        frame_index = 0

        if no_viewer:
            while frame_index < len(timestamps):
                apply_joint_targets(
                    model, data, actuator_id, joint_names, positions[frame_index]
                )
                for _ in range(steps_per_frame):
                    mujoco.mj_step(model, data)
                frame_index += 1
            print(f"Headless replay complete: frames={len(timestamps)}")
            return

        with mujoco.viewer.launch_passive(model, data) as viewer:
            while viewer.is_running():
                elapsed = (time.monotonic() - start_wall) * max(speed, 1e-6)
                target_time = reference_t0 + elapsed
                while (
                    frame_index + 1 < len(timestamps)
                    and timestamps[frame_index + 1] <= target_time
                ):
                    frame_index += 1

                apply_joint_targets(
                    model, data, actuator_id, joint_names, positions[frame_index]
                )
                for _ in range(steps_per_frame):
                    mujoco.mj_step(model, data)
                viewer.sync()

                if target_time >= timestamps[-1]:
                    break
                time.sleep(0.001)

    while True:
        run_once()
        if not loop:
            break
        print("Looping replay...")


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay a recorded MIDAS teleop trajectory.")
    parser.add_argument("recording", type=Path, help="Path to .npz recording.")
    parser.add_argument(
        "--xml",
        type=Path,
        default=None,
        help="MuJoCo XML scene. Defaults to manipulation scene if it exists.",
    )
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier.")
    parser.add_argument("--loop", action="store_true", help="Loop playback.")
    parser.add_argument("--no-viewer", action="store_true", help="Run headless.")
    parser.add_argument("--steps", type=int, default=30, help="MuJoCo steps per recorded frame.")
    args = parser.parse_args()

    xml_path = args.xml
    if xml_path is None:
        xml_path = (
            default_manipulation_scene()
            if default_manipulation_scene().exists()
            else default_hand_scene()
        )

    replay(
        recording=args.recording,
        xml_path=xml_path,
        speed=args.speed,
        loop=args.loop,
        no_viewer=args.no_viewer,
        steps_per_frame=args.steps,
    )


if __name__ == "__main__":
    main()
