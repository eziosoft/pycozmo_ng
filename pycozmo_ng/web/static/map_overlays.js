// Map overlays — the ground-plane layers rendered in world frame:
// the occupancy map (base64 PNG texture), the robot's path trail and the
// A* planned path. Each is a stationary mesh added to the scene once;
// state pushes only update textures, geometry and draw ranges.

import * as THREE from 'three';

export function createMapOverlays(scene) {
  // ---------------------------------------------------------------------
  // Occupancy map overlay — base64 PNG texture in world frame
  // ---------------------------------------------------------------------
  const OCC_GRID_SIZE = 2000;  // mm, must match OccupancyMap.grid_size_mm
  const OCC_CANVAS_SIZE = 400;  // texture resolution in pixels
  const occCanvas = document.createElement('canvas');
  occCanvas.width = OCC_CANVAS_SIZE;
  occCanvas.height = OCC_CANVAS_SIZE;
  const occCtx = occCanvas.getContext('2d');

  const occTex = new THREE.CanvasTexture(occCanvas);
  occTex.minFilter = THREE.NearestFilter;
  occTex.magFilter = THREE.NearestFilter;

  const occOverlayGeo = new THREE.PlaneGeometry(OCC_GRID_SIZE, OCC_GRID_SIZE);
  const occOverlayMat = new THREE.MeshBasicMaterial({
    map: occTex,
    transparent: true,
    opacity: 0.35,
    side: THREE.DoubleSide,
    depthWrite: false,
  });
  const occOverlay = new THREE.Mesh(occOverlayGeo, occOverlayMat);
  occOverlay.rotation.x = -Math.PI / 2;
  occOverlay.rotation.z = Math.PI;  // match floor overlay; image rows already forward-up/left-left
  occOverlay.renderOrder = 2;       // above grid, below floor feed
  occOverlay.position.set(0, 1, 0);
  scene.add(occOverlay);  // world frame — stationary, does not rotate with robot

  function applyOccupancyPng(pngBase64) {
    if (!pngBase64) return;
    const img = new Image();
    img.onload = () => {
      // Scale up the occupancy image to fill the canvas
      // regardless of grid resolution (e.g. 40x40 @ 5cm cells
      // or 400x400 @ 5mm cells).
      occCtx.clearRect(0, 0, OCC_CANVAS_SIZE, OCC_CANVAS_SIZE);
      occCtx.imageSmoothingEnabled = false;
      occCtx.drawImage(img, 0, 0, OCC_CANVAS_SIZE, OCC_CANVAS_SIZE);
      occTex.needsUpdate = true;
    };
    img.src = 'data:image/png;base64,' + pngBase64;
  }

  function applyOccupancyOrigin(origin) {
    if (!origin || origin.length < 2) return;
    // origin is world-frame (X fwd, Y left) → scene (X=left, Z=fwd)
    occOverlay.position.set(origin[1], 1, origin[0]);
  }

  // ---------------------------------------------------------------------
  // Path trail (COZMO-27)
  // ---------------------------------------------------------------------
  const PATH_MAX_POINTS = 5000;
  const pathPositions = new Float32Array(PATH_MAX_POINTS * 3);
  const pathGeometry = new THREE.BufferGeometry();
  pathGeometry.setAttribute('position', new THREE.BufferAttribute(pathPositions, 3));
  pathGeometry.setDrawRange(0, 0);

  const pathMaterial = new THREE.LineBasicMaterial({ color: 0x4ade80 });
  const pathLine = new THREE.Line(pathGeometry, pathMaterial);
  pathLine.renderOrder = 4;  // above both ground overlays
  scene.add(pathLine);
  let pathPointCount = 0;

  function setPathTrail(pts) {
    pathPointCount = Math.min(pts.length, PATH_MAX_POINTS);
    for (let i = 0; i < pathPointCount; i++) {
      pathPositions[i * 3]     = pts[i][0];
      pathPositions[i * 3 + 1] = pts[i][1];
      pathPositions[i * 3 + 2] = pts[i][2];
    }
    pathGeometry.attributes.position.needsUpdate = true;
    pathGeometry.setDrawRange(0, pathPointCount);
    return pathPointCount;
  }

  // ---------------------------------------------------------------------
  // A* planned path (rendered as a magenta line)
  // ---------------------------------------------------------------------
  const ASTAR_MAX_POINTS = 500;
  const astarPositions = new Float32Array(ASTAR_MAX_POINTS * 3);
  const astarGeometry = new THREE.BufferGeometry();
  astarGeometry.setAttribute('position', new THREE.BufferAttribute(astarPositions, 3));
  astarGeometry.setDrawRange(0, 0);

  const astarMaterial = new THREE.LineBasicMaterial({
    color: 0xe040e0,
    transparent: true,
    opacity: 0.9,
    depthWrite: false,
  });
  const astarLine = new THREE.Line(astarGeometry, astarMaterial);
  astarLine.renderOrder = 5;  // above path trail
  scene.add(astarLine);
  let astarPointCount = 0;

  function setAstarPath(waypoints) {
    if (!waypoints || waypoints.length < 2) {
      astarGeometry.setDrawRange(0, 0);
      astarPointCount = 0;
      return;
    }
    astarPointCount = Math.min(waypoints.length, ASTAR_MAX_POINTS);
    for (let i = 0; i < astarPointCount; i++) {
      astarPositions[i * 3]     = waypoints[i][0];
      astarPositions[i * 3 + 1] = waypoints[i][1];
      astarPositions[i * 3 + 2] = waypoints[i][2];
    }
    astarGeometry.attributes.position.needsUpdate = true;
    astarGeometry.setDrawRange(0, astarPointCount);
  }

  return {
    applyOccupancyPng,
    applyOccupancyOrigin,
    setPathTrail,   // returns the clamped point count for the HUD
    setAstarPath,
  };
}
