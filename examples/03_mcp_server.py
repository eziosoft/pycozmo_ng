"""Serve the MCP endpoint so an LLM client can drive the robot.

Requires the optional extra:

    pip install 'pycozmo-ng[mcp]'

Then point an MCP client at the printed URL (default port 8767):

    python examples/03_mcp_server.py
"""

from pycozmo_ng import Cozmo


def main() -> None:
    cozmo = Cozmo()
    with cozmo.connect():
        cozmo.vision.start()
        cozmo.mcp.start()  # http://<this-machine-ip>:8767/mcp
        print("MCP endpoint:", cozmo.mcp.url)
        cozmo.run()  # blocks until Ctrl-C


if __name__ == "__main__":
    main()
