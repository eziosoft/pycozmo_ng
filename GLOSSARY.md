# PyCozmo-NG

Language for the PyCozmo-NG library. Canonical coordinate frames and related
vocabulary (world / body / camera / **scene frame**, scene yaw, **Browser
action**, **Frame sink**) live in `CONTEXT.md` and are referenced, not
duplicated, here.

## Language

### Web viewer

**Scene entity**:
A fused landmark drawn in the scene frame — a light cube, a seen face, the
charger marker or an ArUco marker — owned as one concept: presence epochs,
target pose, sprite label, per-frame pose following. The face canvas on the
robot is *not* a scene entity; it is the robot's display.
_Avoid_: marker object, world object, mesh

**Robot box**:
The robot's own box, rendered from its local pose, not asserted by a fusion
source. Not a scene entity.
_Avoid_: robot marker
