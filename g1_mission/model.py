"""Модель G1 29 DOF (MuJoCo) с дополнениями: точки ладоней (site) и, для симуляции,
коллизионные формы кистей (в исходной модели кисти только визуальные)."""
import os

import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G1_XML = os.path.join(ROOT, "unitree_mujoco", "unitree_robots", "g1", "g1_29dof.xml")

LEG_JOINTS = [f"{s}_{j}_joint" for s in ("left", "right")
              for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
WAIST_JOINTS = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
ARM_JOINTS = [f"{s}_{j}_joint" for s in ("left", "right")
              for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                        "wrist_roll", "wrist_pitch", "wrist_yaw")]
# Индексы моторов в LowCmd/LowState (unitree_hg): ноги 0..11, талия 12..14, руки 15..28
ARM_MOTOR_IDX = list(range(15, 29))
WAIST_MOTOR_IDX = [12, 13, 14]

# Точка контакта ладони в системе wrist_yaw_link (внутренняя поверхность кисти).
# При нулевых углах кисти предплечье смотрит вперёд (+x), ладонь — внутрь.
PALM_SITE = {"left": (0.115, -0.040, 0.010), "right": (0.115, 0.040, 0.010)}
HAND_BOX = {"left": ((0.110, -0.012, 0.010), (0.060, 0.030, 0.048)),
            "right": ((0.110, 0.012, 0.010), (0.060, 0.030, 0.048))}

# Группа геомов, которые видит симулированный лидар (сцена, не робот)
SCENE_GROUP = 4


def robot_spec(hand_collision=False):
    spec = mujoco.MjSpec.from_file(G1_XML)
    for side in ("left", "right"):
        b = spec.body(f"{side}_wrist_yaw_link")
        b.add_site(name=f"{side}_palm", pos=list(PALM_SITE[side]), size=[0.01, 0.01, 0.01],
                   rgba=[1, 0.2, 0.2, 1], group=5)
        if hand_collision:
            pos, size = HAND_BOX[side]
            b.add_geom(name=f"{side}_hand_col", type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(pos),
                       size=list(size), rgba=[0.3, 0.3, 0.3, 0.0], group=3,
                       friction=[1.5, 0.02, 0.001], condim=4, density=0,
                       contype=2, conaffinity=2)  # только со сценой, не с телом робота
    tb = spec.body("torso_link")
    # Livox MID-360 на голове (примерно: над torso_link ~0.42 м)
    tb.add_site(name="lidar", pos=[0.0, 0.0, 0.42], size=[0.02, 0.02, 0.02], group=5)
    # RealSense D435 в голове (config.CAM_XYZ/CAM_RPY; у камеры MuJoCo взгляд по -z, верх по +y)
    from . import config as C
    from .vision import rot_rpy
    R = rot_rpy(*C.CAM_RPY)
    Rmj = np.column_stack([R @ [0, -1, 0], R @ [0, 0, 1], R @ [-1, 0, 0]])
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, Rmj.flatten())
    tb.add_camera(name="head_cam", pos=list(C.CAM_XYZ), quat=list(q), fovy=SIM_CAM_FOVY)
    return spec


SIM_CAM_FOVY = 42.0     # град, вертикальный угол обзора цветной камеры D435


def joint_qpos_adr(m, names):
    return np.array([m.jnt_qposadr[m.joint(n).id] for n in names])


def joint_dof_adr(m, names):
    return np.array([m.jnt_dofadr[m.joint(n).id] for n in names])
