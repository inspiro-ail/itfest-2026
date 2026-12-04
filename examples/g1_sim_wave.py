"""
Пример низкоуровневого управления Unitree G1 (29 DOF) в симуляторе MuJoCo.

1) Запустите симулятор (в отдельном терминале):
       cd unitree_mujoco\\simulate_python
       python unitree_mujoco.py
2) Запустите этот скрипт:
       python examples\\g1_sim_wave.py

Робот плавно переходит в нулевую позу, затем машет правой рукой.

Для НАСТОЯЩЕГО робота: domain id = 0 и IP вашего Ethernet-адаптера, к которому
подключен G1 (например 192.168.123.222); робот должен быть в режиме отладки
(debug mode), иначе его собственный контроллер будет конфликтовать с вашими
командами. На реальном роботе сначала тестируйте с малыми kp и на подвесе!
"""
import sys
import time

import numpy as np

from unitree_sdk2py.core.channel import (
    ChannelFactoryInitialize,
    ChannelPublisher,
    ChannelSubscriber,
)
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.utils.crc import CRC
from unitree_sdk2py.utils.thread import RecurrentThread

SIM_DOMAIN_ID = 1  # должен совпадать с DOMAIN_ID в unitree_mujoco/simulate_python/config.py
NUM_MOTOR = 29

# Индексы суставов (см. unitree_mujoco/unitree_robots/g1/g1_joint_index_dds.md)
R_SHOULDER_PITCH, R_SHOULDER_ROLL, R_ELBOW = 22, 23, 25

KP = np.array([60, 60, 60, 100, 40, 40] * 2 + [60, 40, 40] + [40] * 14, dtype=float)
KD = np.array([1, 1, 1, 2, 1, 1] * 2 + [1, 1, 1] + [1] * 14, dtype=float)


class G1Controller:
    def __init__(self):
        self.dt = 0.002
        self.t = 0.0
        self.state = None
        self.q_start = None
        self.cmd = unitree_hg_msg_dds__LowCmd_()
        self.crc = CRC()

        self.pub = ChannelPublisher("rt/lowcmd", LowCmd_)
        self.pub.Init()
        self.sub = ChannelSubscriber("rt/lowstate", LowState_)
        self.sub.Init(self.on_state, 10)

    def on_state(self, msg: LowState_):
        self.state = msg

    def target(self) -> np.ndarray:
        q = np.zeros(NUM_MOTOR)
        ramp = min(self.t / 2.0, 1.0)  # 2 секунды плавного перехода
        q = (1 - ramp) * self.q_start + ramp * q
        if self.t > 2.0:  # махание рукой
            w = self.t - 2.0
            q[R_SHOULDER_PITCH] = -1.2
            q[R_SHOULDER_ROLL] = -0.3 + 0.4 * np.sin(2 * np.pi * 0.8 * w)
            q[R_ELBOW] = 0.3
        return q

    def step(self):
        self.t += self.dt
        q_des = self.target()
        self.cmd.mode_pr = 0
        self.cmd.mode_machine = self.state.mode_machine
        for i in range(NUM_MOTOR):
            m = self.cmd.motor_cmd[i]
            m.mode = 1
            m.q = float(q_des[i])
            m.dq = 0.0
            m.tau = 0.0
            m.kp = float(KP[i])
            m.kd = float(KD[i])
        self.cmd.crc = self.crc.Crc(self.cmd)
        self.pub.Write(self.cmd)

    def run(self):
        print("Жду rt/lowstate от симулятора/робота...")
        while self.state is None:
            time.sleep(0.1)
        self.q_start = np.array([self.state.motor_state[i].q for i in range(NUM_MOTOR)])
        print("Связь есть, начинаю управление. Ctrl+C для выхода.")
        RecurrentThread(interval=self.dt, target=self.step, name="control").Start()
        while True:
            time.sleep(1.0)
            rpy = self.state.imu_state.rpy
            print(f"t={self.t:5.1f}s  IMU rpy = [{rpy[0]:+.2f}, {rpy[1]:+.2f}, {rpy[2]:+.2f}]")


if __name__ == "__main__":
    # python g1_sim_wave.py              -> симулятор (domain 1, авто-интерфейс)
    # python g1_sim_wave.py 192.168.123.222 -> реальный робот (domain 0, IP адаптера)
    if len(sys.argv) > 1:
        ChannelFactoryInitialize(0, sys.argv[1])
    else:
        ChannelFactoryInitialize(SIM_DOMAIN_ID)
    G1Controller().run()
