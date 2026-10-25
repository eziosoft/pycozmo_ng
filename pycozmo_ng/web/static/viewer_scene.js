// Viewer scene — owns the renderer, scene, camera and orbit controls,
// plus the static dressing they need to be usable: lighting, ground grid,
// axes and the floor plane. Returns the raw four; the page composes
// everything else (robot, overlays, entities) on top of them.

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

export function createViewerScene() {
  const panel = document.getElementById('viewer-canvas-wrap');

  // ---------------------------------------------------------------------
  // Renderer
  // ---------------------------------------------------------------------
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(window.devicePixelRatio);
  renderer.setClearColor(0x0d1110);
  panel.appendChild(renderer.domElement);
  renderer.setSize(panel.clientWidth, panel.clientHeight);

  // ---------------------------------------------------------------------
  // Scene + camera
  // ---------------------------------------------------------------------
  const scene = new THREE.Scene();

  const camera = new THREE.PerspectiveCamera(
    45, panel.clientWidth / panel.clientHeight, 0.1, 5000
  );
  camera.position.set(200, 100, 200);
  camera.lookAt(0, 0, 0);

  // ---------------------------------------------------------------------
  // Controls
  // ---------------------------------------------------------------------
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.12;
  controls.target.set(0, 0, 0);

  // ---------------------------------------------------------------------
  // Lighting
  // ---------------------------------------------------------------------
  const ambientLight = new THREE.AmbientLight(0x404040, 0.6);
  scene.add(ambientLight);

  const dirLight = new THREE.DirectionalLight(0xffffff, 1.0);
  dirLight.position.set(0, 300, -200);
  scene.add(dirLight);

  const backLight = new THREE.DirectionalLight(0xffffff, 0.4);
  backLight.position.set(0, 200, 400);
  scene.add(backLight);

  // ---------------------------------------------------------------------
  // Grid (2000mm, 20 divisions = 100mm spacing)
  // ---------------------------------------------------------------------
  const grid = new THREE.GridHelper(2000, 20, 0x3d4842, 0x252c29);
  grid.material.opacity = 0.5;
  grid.material.transparent = true;
  grid.position.y = 0.15;   // clear of the floor plane below and geometry bottoms above
  grid.renderOrder = 1;
  scene.add(grid);

  // ---------------------------------------------------------------------
  // Axes (RGB = XYZ, 100mm)
  // ---------------------------------------------------------------------
  const axes = new THREE.AxesHelper(100);
  scene.add(axes);

  // ---------------------------------------------------------------------
  // Floor plane
  // ---------------------------------------------------------------------
  const floorGeo = new THREE.PlaneGeometry(4000, 4000);
  const floorMat = new THREE.MeshLambertMaterial({ color: 0x252c29, side: THREE.DoubleSide });
  const floor = new THREE.Mesh(floorGeo, floorMat);
  floor.rotation.x = -Math.PI / 2;
  floor.position.y = -0.1;
  scene.add(floor);

  return { panel, renderer, scene, camera, controls };
}
