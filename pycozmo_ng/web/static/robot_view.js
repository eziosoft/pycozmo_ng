// Robot view — the robot's rendered body (real Cozmo OBJ model, original Anki
// SDK assets) and the floor camera overlay: a canvas-texture plane parented to
// the robot, fed live from the /floor-video MJPEG stream in body frame.
//
// The floor camera is on the robot's bottom; the projected image shows the
// floor area around the robot in body frame. The overlay must follow the
// robot, so it is parented to the robot group. floor_w/height_mm and
// floor_center_mm are (forward, left) body-frame values from the server.

import * as THREE from 'three';
import { OBJLoader } from 'three/addons/loaders/OBJLoader.js';
import { MTLLoader } from 'three/addons/loaders/MTLLoader.js';

// Real Cozmo mesh (original Anki SDK, assets/cozmo.obj + cozmo.mtl — materials
// only, no texture). Authored in millimetres-per-~9.76-unit forward extent.
const ROBOT_MODEL_OBJ_URL = '/models/cozmo.obj';
const ROBOT_MODEL_MTL_URL = '/models/cozmo.mtl';
// Model-native axes (X forward, Y left, Z up) -> robot-local (X left, Y up,
// Z forward). A proper rotation (det = +1), so the model is not mirrored.
const ROBOT_MODEL_CORRECTION = new THREE.Matrix4().set(
  0, 1, 0, 0,
  0, 0, 1, 0,
  1, 0, 0, 0,
  0, 0, 0, 1
);
// Model forward extent (native units) is scaled to this many mm — matches the
// old placeholder box length (90) so the robot footprint is unchanged.
const ROBOT_MODEL_LEN_MM = 90;

// OBJ groups that make up the two moving assemblies (see assets/cozmo.obj).
// The head pitches about the neck; the fork + arms translate up with the lift.
const HEAD_PART_GROUPS = [
  'head_geo', 'front_Screen_geo', 'eye_L_geo', 'eye_R_geo', 'screenEdge_geo',
  'eyeLid_R_top_geo', 'eyeLid_L_top_geo', 'eyeLid_L_btm_geo', 'eyeLid_R_btm_geo',
  'backScreen_mat', 'overscan_1_geo',
];
// Rig pivots in MODEL space (cm), taken verbatim from the original SDK's OpenGL
// viewer (src/cozmo/opengl.py). The head pitches about the model's Y (left) axis
// at the neck; the lift arms rotate about the upper/lower arm joints and the
// fork counter-rotates about its own pivot so it stays vertical. The pivots are
// children of the model group, so they inherit its scale + change-of-basis.
const HEAD_PIVOT_X = -1.1, HEAD_PIVOT_Z = 4.75;
const UPPER_ARM_PIVOT_X = -3.73, UPPER_ARM_PIVOT_Z = 4.47;
const LOWER_ARM_PIVOT_X = -3.74, LOWER_ARM_PIVOT_Z = 3.27;
const FORK_PIVOT_X = 3.0, FORK_PIVOT_Z = 3.4;
// The lift arm's angle in the model's default (forks-down) pose; the SDK
// subtracts it so the animated lift angle is 0 at rest.
const LIFT_ANGLE_IN_DEFAULT_POSE_DEG = -11.36;

async function loadRobotModel() {
  const mtl = await new MTLLoader().loadAsync(ROBOT_MODEL_MTL_URL);
  mtl.preload();
  const model = await new OBJLoader().setMaterials(mtl).loadAsync(ROBOT_MODEL_OBJ_URL);

  // Scale model units -> millimetres (uniform, by the longest side).
  let bbox = new THREE.Box3().setFromObject(model);
  const size = bbox.getSize(new THREE.Vector3());
  const maxDim = Math.max(size.x, size.y, size.z);
  if (maxDim > 0) model.scale.setScalar(ROBOT_MODEL_LEN_MM / maxDim);
  model.quaternion.setFromRotationMatrix(ROBOT_MODEL_CORRECTION);

  // Recenter: bottom on the ground (Y=0), centred left-right, and matching the
  // old box's slight backward offset (Z=-5).
  bbox = new THREE.Box3().setFromObject(model);
  const c = bbox.getCenter(new THREE.Vector3());
  model.position.set(-c.x, -bbox.min.y, -5 - c.z);
  return model;
}

export function createRobotView(scene) {
  // ---------------------------------------------------------------------
  // Robot box
  // ---------------------------------------------------------------------
  function createRobot() {
    const group = new THREE.Group();

    // Body sub-group: only this tilts with pitch/roll (COZMO-93). The floor
    // overlay stays on the parent group so a tilted body never swings the
    // (large) floor plane up in front of the camera and hides the robot.
    const body = new THREE.Group();
    body.rotation.order = 'YXZ';
    group.add(body);
    group.userData.body = body;

    const geo = new THREE.BoxGeometry(56, 70, 90);
    const wire = new THREE.LineSegments(
      new THREE.EdgesGeometry(geo),
      new THREE.LineBasicMaterial({ color: 0x9ea9a3 })
    );
    body.add(wire);
    const fill = new THREE.Mesh(
      geo,
      new THREE.MeshLambertMaterial({
        color: 0x9287d7,
        transparent: true,
        opacity: 0.2,
      })
    );
    body.add(fill);

    fill.position.set(0, 35, -5);
    wire.position.set(0, 35, -5);

    // Camera marker at body [10, 0, 38]: the physical camera, 10 mm ahead of
    // the pose origin and 38 mm up. Landmark localization uses [0, 0, 38] —
    // 10 mm behind this marker — because the grab fork is part of the model
    // and enters the cube (COZMO-96). The marker is re-parented to the head
    // pivot below so it follows head pitch with the lens it marks.
    const camGeo = new THREE.SphereGeometry(3, 12, 8);
    const camMat = new THREE.MeshBasicMaterial({ color: 0xe0a530 });
    const camMarker = new THREE.Mesh(camGeo, camMat);
    camMarker.position.set(0, 38, 10);
    body.add(camMarker);

    // Swap the placeholder box for the real Cozmo OBJ model (materials only).
    // The model is parented to the body sub-group, so it tilts with attitude.
    // Its head and lift assemblies are split into SDK rig pivots (model space)
    // so they can be animated from telemetry (head_angle / lift angle).
    loadRobotModel().then(
      (model) => {
        body.add(model);
        body.updateMatrixWorld(true);

        // Head pivot (neck). Rotates about the model's Y (left) axis.
        const headPivot = new THREE.Group();
        headPivot.position.set(HEAD_PIVOT_X, 0, HEAD_PIVOT_Z);
        model.add(headPivot);
        // Upper/lower arm pivots (lift).
        const upperArm = new THREE.Group();
        upperArm.position.set(UPPER_ARM_PIVOT_X, 0, UPPER_ARM_PIVOT_Z);
        model.add(upperArm);
        const lowerArm = new THREE.Group();
        lowerArm.position.set(LOWER_ARM_PIVOT_X, 0, LOWER_ARM_PIVOT_Z);
        model.add(lowerArm);
        // Fork: follows the upper arm, then counter-rotates about its own pivot
        // so it always hangs vertically (two nested pivots, as in the SDK).
        const forkFollow = new THREE.Group();
        forkFollow.position.set(UPPER_ARM_PIVOT_X, 0, UPPER_ARM_PIVOT_Z);
        model.add(forkFollow);
        const forkLevel = new THREE.Group();
        // Position is relative to forkFollow (which sits at the upper-arm pivot),
        // so it must be FORK - UPPER, not the absolute FORK — otherwise the fork
        // is double-offset and swings back instead of staying under the arms.
        forkLevel.position.set(FORK_PIVOT_X - UPPER_ARM_PIVOT_X, 0, FORK_PIVOT_Z - UPPER_ARM_PIVOT_Z);
        forkFollow.add(forkLevel);
        model.updateMatrixWorld(true);

        const meshes = [];
        model.traverse((c) => {
          if (c.isMesh) meshes.push(c);
        });
        for (const m of meshes) {
          const nm = m.name || '';
          if (HEAD_PART_GROUPS.some((g) => nm.includes(g))) headPivot.attach(m);
          else if (nm.includes('fork_geo')) forkLevel.attach(m);
          else if (nm.includes('uprArm')) upperArm.attach(m);
          else if (nm.includes('lwrArm')) lowerArm.attach(m);
        }

        // Move the camera marker onto the head pivot so it pitches with the
        // head (the lens lives on the head). attach() preserves its world
        // pose, so it stays exactly at body [10, 0, 38] while the head is
        // straight.
        headPivot.attach(camMarker);

        body.remove(fill);
        body.remove(wire);
        geo.dispose();
        fill.material.dispose();
        wire.material.dispose();

        group.userData.headPivot = headPivot;
        group.userData.upperArm = upperArm;
        group.userData.lowerArm = lowerArm;
        group.userData.forkFollow = forkFollow;
        group.userData.forkLevel = forkLevel;
      },
      () => {
        // Model unavailable — keep the placeholder box.
      }
    );

    return group;
  }
  const robot = createRobot();
  // Yaw (Y) stays on the robot group; pitch (X) / roll (Z) tilt the body
  // sub-group only. Body +X fwd / +Y left / +Z up map to the robot-local
  // +Z fwd / +X left / +Y up, so pitch→rotation.x, roll→rotation.z.
  robot.userData = {
    heading: 0, targetHeading: 0,
    pitch: 0, targetPitch: 0,
    roll: 0, targetRoll: 0,
    headDeg: 0, targetHeadDeg: 0,   // head pitch (deg, + = up) from telemetry
    liftAngleDeg: 0, targetLiftAngleDeg: 0,  // raw lift arm angle (deg) from telemetry
    pos: new THREE.Vector3(0, 40, 0),
    targetPos: new THREE.Vector3(0, 40, 0),
    body: robot.userData.body,
  };
  scene.add(robot);

  // ---------------------------------------------------------------------
  // Floor camera overlay — canvas texture parented to robot (body-frame)
  // ---------------------------------------------------------------------
  let floorW = 600, floorH = 600;
  let floorCenterX = 200, floorCenterY = 0;
  const floorCanvas = document.createElement('canvas');
  // Start square; resized to match actual floor image on first frame
  floorCanvas.width = 120;
  floorCanvas.height = 120;
  const floorCtx = floorCanvas.getContext('2d');

  const floorTex = new THREE.CanvasTexture(floorCanvas);
  floorTex.minFilter = THREE.NearestFilter;
  floorTex.magFilter = THREE.NearestFilter;

  const floorOverlayGeo = new THREE.PlaneGeometry(floorH, floorW);  // left_extent, forward_extent
  const floorOverlayMat = new THREE.MeshBasicMaterial({
    map: floorTex,
    transparent: true,
    opacity: 0.7,
    side: THREE.DoubleSide,
    depthWrite: false,
  });
  const floorOverlay = new THREE.Mesh(floorOverlayGeo, floorOverlayMat);
  floorOverlay.rotation.x = -Math.PI / 2;
  floorOverlay.rotation.z = Math.PI;
  floorOverlay.renderOrder = 3;  // above occupancy, below path/nav
  // Position: body frame (X forward, Y left) → robot local (Z forward, X left, Y up)
  floorOverlay.position.set(floorCenterY, 2, floorCenterX);
  robot.add(floorOverlay);  // body-frame — follows the robot

  function applyFloorSize(size) {
    if (!size || size.length < 2) return;
    floorW = size[0];  // forward_extent (body X)
    floorH = size[1];  // left_extent (body Y)
    floorOverlay.geometry.dispose();
    // PlaneGeometry(width, height): after the mesh rotation (x=-PI/2, z=PI)
    //   width  → robot-local X (left/right)  = left_extent  = floorH
    //   height → robot-local Z (forward/back) = forward_extent = floorW
    // The floor image's columns = body Y (left), rows = body X (forward),
    // so width must carry left_extent and height forward_extent.
    floorOverlay.geometry = new THREE.PlaneGeometry(floorH, floorW);
  }

  function applyFloorCenter(center) {
    if (!center || center.length < 2) return;
    floorCenterX = center[0];  // forward offset (body X)
    floorCenterY = center[1];  // left offset (body Y)
    // Body frame (X forward, Y left) → robot local (Z forward, X left, Y up)
    floorOverlay.position.set(floorCenterY, 2, floorCenterX);
  }

  // MJPEG stream — img auto-updates, we copy to canvas each frame
  const floorImg = new Image();
  floorImg.src = '/floor-video';
  floorImg.onload = () => {
    // First frame arrived — match canvas to image size, start copying
    floorCanvas.width = floorImg.naturalWidth || 120;
    floorCanvas.height = floorImg.naturalHeight || 120;
    // Areas the camera can't see (zero-filled by cv2.remap) come through
    // as black; drop them to alpha=0 so the occupancy map shows underneath.
    const BLACK_THRESHOLD = 24;
    function makeBlackTransparent() {
      const imgData = floorCtx.getImageData(0, 0, floorCanvas.width, floorCanvas.height);
      const d = imgData.data;
      for (let i = 0; i < d.length; i += 4) {
        if (d[i] < BLACK_THRESHOLD && d[i + 1] < BLACK_THRESHOLD && d[i + 2] < BLACK_THRESHOLD) {
          d[i + 3] = 0;
        }
      }
      floorCtx.putImageData(imgData, 0, 0);
    }

    function updateFloorTexture() {
      if (floorImg.naturalWidth > 0) {
        // Re-size canvas if image dimensions changed (e.g. different config)
        if (floorCanvas.width !== floorImg.naturalWidth ||
            floorCanvas.height !== floorImg.naturalHeight) {
          floorCanvas.width = floorImg.naturalWidth;
          floorCanvas.height = floorImg.naturalHeight;
        }
        floorCtx.drawImage(floorImg, 0, 0, floorCanvas.width, floorCanvas.height);
        makeBlackTransparent();
        floorTex.needsUpdate = true;
      }
      requestAnimationFrame(updateFloorTexture);
    }
    updateFloorTexture();
  };

  // Per-frame rig update — the one home for how the rendered robot follows
  // telemetry (COZMO-93): eases heading, body attitude, head pitch and the
  // lift arms toward their targets and applies them to the SDK rig pivots.
  // No-op until the first pose arrives (hasPose false). index.html calls this
  // beside entities.tick(); the rig no longer lives in the page.
  const _tmpPos = new THREE.Vector3();
  function tick(hasPose) {
    if (!hasPose) return;
    const ud = robot.userData;

    // Heading — ease along the shortest arc.
    let diff = ud.targetHeading - ud.heading;
    while (diff > Math.PI) diff -= 2 * Math.PI;
    while (diff < -Math.PI) diff += 2 * Math.PI;
    ud.heading += diff * 0.25;
    robot.rotation.y = ud.heading;

    // Body attitude (deg -> rad). The box's forward is +Z / up is +Y: a
    // nose-up pitch needs a NEGATIVE rotation.x; a roll-right needs a POSITIVE
    // rotation.z. Only the body sub-group tilts (the floor overlay stays level).
    ud.pitch += (ud.targetPitch - ud.pitch) * 0.25;
    ud.roll += (ud.targetRoll - ud.roll) * 0.25;
    ud.body.rotation.x = -THREE.MathUtils.degToRad(ud.pitch);
    ud.body.rotation.z = THREE.MathUtils.degToRad(ud.roll);

    // Head pitch about the neck (model Y / left axis).
    if (ud.headPivot) {
      ud.headDeg += (ud.targetHeadDeg - ud.headDeg) * 0.35;
      ud.headPivot.rotation.y = -THREE.MathUtils.degToRad(ud.headDeg);
    }

    // Lift arms rotate about the upper/lower joints; the fork counter-rotates
    // to stay vertical. The default-pose offset makes the angle 0 at rest.
    if (ud.upperArm) {
      ud.liftAngleDeg += (ud.targetLiftAngleDeg - ud.liftAngleDeg) * 0.35;
      const la = THREE.MathUtils.degToRad(-(ud.liftAngleDeg - LIFT_ANGLE_IN_DEFAULT_POSE_DEG));
      ud.upperArm.rotation.y = la;
      ud.lowerArm.rotation.y = la;
      ud.forkFollow.rotation.y = la;
      ud.forkLevel.rotation.y = -la;
    }

    // Position ease.
    _tmpPos.copy(ud.targetPos);
    robot.position.lerp(_tmpPos, 0.25);
    ud.pos.copy(robot.position);
  }

  return { robot, tick, applyFloorSize, applyFloorCenter };
}
