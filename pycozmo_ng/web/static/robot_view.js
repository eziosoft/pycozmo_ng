// Robot view — the robot's rendered body (wireframe box + camera marker)
// and the floor camera overlay: a canvas-texture plane parented to the
// robot, fed live from the /floor-video MJPEG stream in body frame.
//
// The floor camera is on the robot's bottom; the projected image shows the
// floor area around the robot in body frame. The overlay must follow the
// robot, so it is parented to the robot group. floor_w/height_mm and
// floor_center_mm are (forward, left) body-frame values from the server.

import * as THREE from 'three';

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

    const camGeo = new THREE.SphereGeometry(3, 12, 8);
    const camMat = new THREE.MeshBasicMaterial({ color: 0xe0a530 });
    const camMarker = new THREE.Mesh(camGeo, camMat);
    camMarker.position.set(0, 38, 30);
    body.add(camMarker);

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

  return { robot, applyFloorSize, applyFloorCenter };
}
