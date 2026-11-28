# Examples

Small, runnable scripts — each a thin use of the public `Cozmo` API. They all
assume a Wi-Fi connection to the robot already exists (join the `Cozmo_XXXXXXXX`
network first; see the README).

```bash
python examples/01_connect_and_drive.py    # connect, move, speak
python examples/02_vision_and_cubes.py     # camera + cube detections
python examples/03_mcp_server.py           # MCP endpoint for LLM clients
python examples/04_web_viewer.py           # 3D web viewer + browser driving
```

Pass `host=`/`port=` to `cozmo.connect(...)` when the robot is not on its
default AP address (`172.31.1.1:5551`).