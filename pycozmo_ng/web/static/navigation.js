// Navigation markers — double-click-to-navigate on the ground plane and
// the target ring / dashed line drawn from the robot to the target.
// The page reports each robot pose through `onRobotPose`; markers clear
// when the robot arrives within 30 mm of the target.

import * as THREE from 'three';

const DOUBLE_CLICK_MS = 350;

export function createNavigation({ scene, camera, panel, robot, entities, actions }) {
  // Double-click-to-navigate: raycasting on ground plane (COZMO-28)
  const raycaster = new THREE.Raycaster();
  const mouse = new THREE.Vector2();
  const groundPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);

  const targetMarker = new THREE.Mesh(
    new THREE.RingGeometry(15, 25, 32),
    new THREE.MeshBasicMaterial({ color: 0x9287d7, side: THREE.DoubleSide, transparent: true, opacity: 0.8 })
  );
  targetMarker.rotation.x = -Math.PI / 2;
  targetMarker.position.y = 2;
  targetMarker.renderOrder = 5;
  targetMarker.visible = false;
  scene.add(targetMarker);

  const navLineGeo = new THREE.BufferGeometry();
  navLineGeo.setAttribute('position', new THREE.Float32BufferAttribute([0,0,0, 0,0,0], 3));
  const navLineMat = new THREE.LineDashedMaterial({ color: 0x9287d7, dashSize: 10, gapSize: 5 });
  const navLine = new THREE.Line(navLineGeo, navLineMat);
  navLine.visible = false;
  navLine.renderOrder = 5;
  scene.add(navLine);

  let navTarget = null;
  let lastClickTime = 0;

  function onViewerClick(event) {
    const now = performance.now();
    if (now - lastClickTime > DOUBLE_CLICK_MS) {
      lastClickTime = now;
      return;
    }
    lastClickTime = 0;
    performNavigation(event);
  }

  function performNavigation(event) {
    if (event.button !== 0) return;

    const rect = panel.getBoundingClientRect();
    mouse.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    mouse.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;

    raycaster.setFromCamera(mouse, camera);

    // Cube picking is entity knowledge (which mesh belongs to which
    // cube) — scene_entities.js resolves the hit to a cube id.
    const cubeId = entities.pickCubeId(raycaster);
    if (cubeId) {
      actions.approachCube(cubeId);
      return;
    }

    const hit = new THREE.Vector3();
    const intersected = raycaster.ray.intersectPlane(groundPlane, hit);

    if (intersected) {
      hit.x = Math.max(-1000, Math.min(1000, hit.x));
      hit.z = Math.max(-1000, Math.min(1000, hit.z));
      hit.y = 2;  // just above the overlays, below nothing on the trail

      navTarget = hit.clone();
      targetMarker.position.copy(hit);
      targetMarker.visible = true;

      const rp = robot.position;
      const positions = navLine.geometry.attributes.position.array;
      positions[0] = rp.x; positions[1] = 2; positions[2] = rp.z;
      positions[3] = hit.x; positions[4] = 2; positions[5] = hit.z;
      navLine.geometry.attributes.position.needsUpdate = true;
      navLine.computeLineDistances();
      navLine.visible = true;

      actions.navigateTo(hit.x, hit.z);
    }
  }

  function cancelNavigation() {
    navTarget = null;
    targetMarker.visible = false;
    navLine.visible = false;
    actions.cancelNavigation();
  }

  panel.addEventListener('click', onViewerClick);
  panel.addEventListener('contextmenu', (e) => { e.preventDefault(); cancelNavigation(); });
  window.addEventListener('keydown', (e) => { if (e.key === 'Escape') cancelNavigation(); });

  // Robot pose arrived (scene-frame x/z). Clears the nav markers once the
  // robot is within 30 mm of the double-clicked target.
  function onRobotPose(sceneX, sceneZ) {
    if (!navTarget) return;
    const dx = sceneX - navTarget.x;
    const dz = sceneZ - navTarget.z;
    if (Math.sqrt(dx*dx + dz*dz) < 30) {
      navTarget = null;
      targetMarker.visible = false;
      navLine.visible = false;
    }
  }

  return { onRobotPose };
}
