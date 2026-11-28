"""Minimal example: connect, move, speak.

Run with the robot on its Wi-Fi AP (default 172.31.1.1:5551):

    python examples/01_connect_and_drive.py
"""

from pycozmo_ng import Cozmo


def main() -> None:
    cozmo = Cozmo()
    with cozmo.connect():
        cozmo.set_head_angle(30.0)  # degrees
        cozmo.drive_wheels(left_mmps=50.0, right_mmps=50.0, duration=2.0)
        cozmo.say("Hello, I am Cozmo")


if __name__ == "__main__":
    main()
