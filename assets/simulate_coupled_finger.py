#!/usr/bin/env python3
"""
simulate_coupled_finger.py

Launch the MIDAS finger MJCF and impose PIP-DIP/linkage coupling from a lookup table.

Default joint names in the uploaded XML:
    PIP active joint       : revolute_2_0
    DIP passive/mimic     : revolute_1_0
    linkage passive/mimic : revolute_5_0

Keyboard controls in interactive mode:
    = or ] : increase PIP target
    - or [ : decrease PIP target
    0      : reset PIP target to 0
    S      : toggle sine mode on/off
    K      : toggle kinematic/direct-qpos mode on/off
    Esc    : close viewer

Two execution modes:
    actuator mode, default:
        send position targets to the PIP, DIP, and linkage actuators.
        This behaves like a virtual mimic controller.

    kinematic mode, with --kinematic:
        directly write qpos for PIP, DIP, and linkage.
        This is best for verifying the geometric lookup table and mesh motion.
        It is not dynamic simulation.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Dict

import numpy as np

import mujoco
import mujoco.viewer

from fourbar_lookup import FourBarPipDipMapping, PipDipLookup


PIP_JOINT = "revolute_2_0"
DIP_JOINT = "revolute_1_0"
LINKAGE_JOINT = "revolute_5_0"
MCP_ABAD_JOINT = "revolute_3_0"
MCP_PITCH_JOINT = "revolute_4_0"


def name2id(model: mujoco.MjModel, obj_type, name: str) -> int:
    obj_id = mujoco.mj_name2id(model, obj_type, name)
    if obj_id < 0:
        raise RuntimeError(f"Could not find {name!r} in the MuJoCo model.")
    return obj_id


def joint_qpos_addr(model: mujoco.MjModel, joint_name: str) -> int:
    joint_id = name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    return int(model.jnt_qposadr[joint_id])


def find_actuator_for_joint(model: mujoco.MjModel, joint_name: str) -> int:
    """
    Find the first actuator that uses the given joint as its transmission target.
    Works for the position actuators in this XML.
    """
    joint_id = name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)

    for actuator_id in range(model.nu):
        if int(model.actuator_trnid[actuator_id, 0]) == joint_id:
            return actuator_id

    raise RuntimeError(
        f"No actuator found for joint {joint_name!r}. "
        "Either add a position actuator in XML or run with --kinematic."
    )


def set_joint_qpos(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    qpos_addr: Dict[str, int],
    joint_name: str,
    q: float,
) -> None:
    data.qpos[qpos_addr[joint_name]] = q


def generate_lookup_if_needed(args: argparse.Namespace) -> None:
    csv_path = Path(args.lookup_csv)

    if csv_path.exists() and not args.regenerate_lookup:
        return

    mapping = FourBarPipDipMapping(
        A=(args.ground_x, args.ground_y),
        pip_len=args.pip_len,
        cross_len=args.cross_len,
        distal_mount_len=args.distal_mount_len,
        branch=args.branch,
        pip_sign=args.pip_sign,
        dip_sign=args.dip_sign,
        linkage_sign=args.linkage_sign,
    )

    mapping.save_csv(
        csv_path,
        q_min=np.deg2rad(args.qmin_deg),
        q_max=np.deg2rad(args.qmax_deg),
        n=args.lookup_n,
    )

    print(f"Generated lookup table: {csv_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run coupled MIDAS finger in MuJoCo.")
    parser.add_argument("--xml", default="midas_finger_lookup.xml", help="MJCF XML file.")
    parser.add_argument("--lookup-csv", default="pip_dip_linkage_lookup.csv", help="Lookup CSV file.")
    parser.add_argument("--regenerate-lookup", action="store_true", help="Regenerate lookup CSV before launch.")

    # Lookup geometry defaults matching the uploaded XML.
    parser.add_argument("--ground-x", type=float, default=-0.005, help="A_x relative to PIP joint, meters.")
    parser.add_argument("--ground-y", type=float, default=0.012, help="A_y relative to PIP joint, meters.")
    parser.add_argument("--pip-len", type=float, default=0.033, help="PIP-to-DIP length, meters.")
    parser.add_argument("--cross-len", type=float, default=0.033, help="Linkage base-to-tip length, meters.")
    parser.add_argument("--distal-mount-len", type=float, default=0.012, help="DIP-to-distal-pin distance, meters.")
    parser.add_argument("--branch", type=int, default=-1, choices=[-1, 1], help="Four-bar assembly branch.")
    parser.add_argument("--pip-sign", type=float, default=-1.0, help="Simulator PIP sign to geometric PIP sign.")
    parser.add_argument("--dip-sign", type=float, default=1.0, help="Geometric DIP sign to simulator DIP sign.")
    parser.add_argument("--linkage-sign", type=float, default=1.0, help="Geometric linkage sign to simulator linkage sign.")

    parser.add_argument("--qmin-deg", type=float, default=0.0, help="Minimum PIP angle for lookup table, deg.")
    parser.add_argument("--qmax-deg", type=float, default=80.0, help="Maximum PIP angle for lookup table, deg.")
    parser.add_argument("--lookup-n", type=int, default=801, help="Number of lookup-table samples.")

    parser.add_argument("--kinematic", action="store_true", help="Directly write qpos instead of using position actuators.")
    parser.add_argument("--sine", action="store_true", help="Start in automatic sine motion mode.")
    parser.add_argument("--amp-deg", type=float, default=35.0, help="Sine amplitude in degrees.")
    parser.add_argument("--offset-deg", type=float, default=35.0, help="Sine offset in degrees.")
    parser.add_argument("--freq-hz", type=float, default=0.15, help="Sine frequency in Hz.")
    parser.add_argument("--step-deg", type=float, default=2.0, help="Keyboard increment in degrees.")
    parser.add_argument("--print-rate", type=float, default=5.0, help="Status print rate in Hz.")

    args = parser.parse_args()

    generate_lookup_if_needed(args)
    lookup = PipDipLookup.from_csv(args.lookup_csv)

    model = mujoco.MjModel.from_xml_path(args.xml)
    data = mujoco.MjData(model)

    qpos_addr = {
        PIP_JOINT: joint_qpos_addr(model, PIP_JOINT),
        DIP_JOINT: joint_qpos_addr(model, DIP_JOINT),
        LINKAGE_JOINT: joint_qpos_addr(model, LINKAGE_JOINT),
        MCP_ABAD_JOINT: joint_qpos_addr(model, MCP_ABAD_JOINT),
        MCP_PITCH_JOINT: joint_qpos_addr(model, MCP_PITCH_JOINT),
    }

    actuator_id = {}
    if not args.kinematic:
        for joint in [PIP_JOINT, DIP_JOINT, LINKAGE_JOINT, MCP_ABAD_JOINT, MCP_PITCH_JOINT]:
            actuator_id[joint] = find_actuator_for_joint(model, joint)

    state = {
        "q_pip_target": np.deg2rad(args.offset_deg),
        "sine": bool(args.sine),
        "kinematic": bool(args.kinematic),
        "close": False,
    }

    q_min = float(lookup.q_pip[0])
    q_max = float(lookup.q_pip[-1])

    def set_targets(q_pip: float) -> Dict[str, float]:
        q_pip = float(np.clip(q_pip, q_min, q_max))
        passive = lookup.evaluate(q_pip, clamp=True)

        q_dip = passive["q_dip"]
        q_linkage = passive["q_linkage_base"]

        if state["kinematic"]:
            set_joint_qpos(model, data, qpos_addr, MCP_ABAD_JOINT, 0.0)
            set_joint_qpos(model, data, qpos_addr, MCP_PITCH_JOINT, 0.0)
            set_joint_qpos(model, data, qpos_addr, PIP_JOINT, q_pip)
            set_joint_qpos(model, data, qpos_addr, DIP_JOINT, q_dip)
            set_joint_qpos(model, data, qpos_addr, LINKAGE_JOINT, q_linkage)
            data.qvel[:] = 0.0
            mujoco.mj_forward(model, data)
        else:
            # Hold MCP joints fixed at zero and command coupled PIP/DIP/linkage targets.
            data.ctrl[actuator_id[MCP_ABAD_JOINT]] = 0.0
            data.ctrl[actuator_id[MCP_PITCH_JOINT]] = 0.0
            data.ctrl[actuator_id[PIP_JOINT]] = q_pip
            data.ctrl[actuator_id[DIP_JOINT]] = q_dip
            data.ctrl[actuator_id[LINKAGE_JOINT]] = q_linkage
            mujoco.mj_step(model, data)

        return {
            "q_pip": q_pip,
            "q_dip": q_dip,
            "q_linkage": q_linkage,
        }

    def key_callback(keycode: int) -> None:
        # These key codes match ASCII for common keys in GLFW.
        if keycode in (ord("="), ord("]")):
            state["q_pip_target"] += np.deg2rad(args.step_deg)
            state["q_pip_target"] = float(np.clip(state["q_pip_target"], q_min, q_max))
        elif keycode in (ord("-"), ord("[")):
            state["q_pip_target"] -= np.deg2rad(args.step_deg)
            state["q_pip_target"] = float(np.clip(state["q_pip_target"], q_min, q_max))
        elif keycode == ord("0"):
            state["q_pip_target"] = 0.0
        elif keycode in (ord("S"), ord("s")):
            state["sine"] = not state["sine"]
            print(f"\nSine mode: {state['sine']}")
        elif keycode in (ord("K"), ord("k")):
            state["kinematic"] = not state["kinematic"]
            data.qvel[:] = 0.0
            print(f"\nKinematic/direct-qpos mode: {state['kinematic']}")
        elif keycode == 256:  # Esc
            state["close"] = True

    print("\nLaunching MuJoCo viewer.")
    print("Controls: = or ] increase PIP, - or [ decrease PIP, 0 reset, S sine, K kinematic/direct-qpos.")
    print(f"Lookup range: {np.rad2deg(q_min):.2f} deg to {np.rad2deg(q_max):.2f} deg")
    print(f"Initial mode: {'kinematic/direct-qpos' if state['kinematic'] else 'actuator targets'}")
    print(f"Initial motion: {'sine' if state['sine'] else 'interactive'}\n")

    t0 = time.time()
    last_print = 0.0

    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        while viewer.is_running() and not state["close"]:
            now = time.time()
            sim_time = now - t0

            if state["sine"]:
                q_pip_target = np.deg2rad(args.offset_deg) + np.deg2rad(args.amp_deg) * math.sin(
                    2.0 * math.pi * args.freq_hz * sim_time
                )
                state["q_pip_target"] = float(np.clip(q_pip_target, q_min, q_max))
            else:
                state["q_pip_target"] = float(np.clip(state["q_pip_target"], q_min, q_max))

            with viewer.lock():
                q = set_targets(state["q_pip_target"])

            viewer.sync()

            if now - last_print > 1.0 / max(args.print_rate, 1e-6):
                last_print = now
                print(
                    "\r"
                    f"PIP target={np.rad2deg(q['q_pip']):7.2f} deg | "
                    f"DIP={np.rad2deg(q['q_dip']):8.2f} deg | "
                    f"linkage={np.rad2deg(q['q_linkage']):8.2f} deg | "
                    f"{'kinematic' if state['kinematic'] else 'actuator'}"
                    "     ",
                    end="",
                    flush=True,
                )

            time.sleep(0.001)

    print("\nViewer closed.")


if __name__ == "__main__":
    main()
