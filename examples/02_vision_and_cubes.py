"""Vision: start the camera and read cube detections.

python examples/02_vision_and_cubes.py
"""

import time

from pycozmo_ng import Cozmo
from pycozmo_ng.cubes.identity import to_cube_id


def main() -> None:
    cozmo = Cozmo()
    with cozmo.connect():
        cozmo.vision.start()  # camera + detection pipeline
        cozmo.set_origin()  # world origin = current pose
        time.sleep(2.0)  # let a few frames arrive

        print("battery:", round(cozmo.sensors.battery_voltage, 2), "V")
        for det in cozmo.vision.latest_detections:
            cube_id = to_cube_id(int(det.cube_index))
            distance = f"{det.distance:.2f} m" if det.distance else "unknown"
            print(f"cube {cube_id}: confidence {det.confidence:.2f}, distance {distance}")


if __name__ == "__main__":
    main()
