"""Start the 3D web viewer and browser remote control.

    python examples/04_web_viewer.py

Then open http://<this-machine-ip>:8765 in a browser (WASD drive, click to
navigate, click a cube to approach, Z to dock).
"""

from pycozmo_ng import Cozmo


def main() -> None:
    cozmo = Cozmo()
    with cozmo.connect():
        cozmo.web_viewer.start()  # http://<machine-ip>:8765
        cozmo.vision.start()
        cozmo.enable_remote_control()
        cozmo.set_origin()
        print("Open the web viewer in a browser, then Ctrl-C to stop.")
        cozmo.run()


if __name__ == "__main__":
    main()
