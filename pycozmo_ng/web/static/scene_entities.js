/**
 * Scene entities — landmark entities drawn in the Three.js scene frame:
 * light cubes, seen faces, the charger marker and ArUco markers.
 *
 * One module owns all of them: presence reconciliation, target poses, sprite
 * labels, per-frame lerp/slerp, carried-cube pinning and disposal. The page
 * (index.html) only dispatches each broadcast's payload into sync() and calls
 * tick() once per frame.
 *
 * Interface — everything a caller must know:
 *
 *   const entities = createSceneEntities(scene, { faceNames, faceTypes });
 *   entities.sync(kind, list)  // kind: 'cubes' | 'faces' | 'charger' | 'arucos'
 *                              // 'charger' receives one payload or null
 *                              //   (null = never fused yet); the others a
 *                              //   list of that kind. Reconciles presence
 *                              //   against the list and returns the live-
 *                              //   entity count ('charger': 0/1).
 *   entities.tick(robotPose)   // per-frame pose pass. robotPose is
 *                              // { position, heading } or null while no
 *                              // robot pose exists (then nothing is pinned
 *                              // to the forks).
 *   entities.pickCubeId(raycaster)  // id of the cube under a raycast hit
 *                              // (double-click approach picking), or null.
 *
 * The builders, the OBJ model cache, the ArUco texture cache, the label
 * factory and disposal are implementation, not interface.
 */

import * as THREE from 'three';
import { OBJLoader } from 'three/addons/loaders/OBJLoader.js';
import { MTLLoader } from 'three/addons/loaders/MTLLoader.js';

// --- Entity geometry & appearance (this module is their only consumer) ---

const CUBE_COLORS = [0xff4444, 0x4444ff, 0x44cc44];
// 3D cube models: OBJ geometry + MTL material (with Kd texture) served by
// the viewer server from <static>/models/ - e.g. /models/cube.obj with the
// per-cube /models/cubeN.mtl + /models/cubeN.jpg texture pair.
const CUBE_MODEL_OBJ_URL = '/models/cube.obj';
// model-local -> detector cube-canonical orientation (see loadCubeModel).
const CUBE_MODEL_CORRECTION = new THREE.Matrix4().set(
  0, -1, 0, 0,
  0, 0, 1, 0,
  -1, 0, 0, 0,
  0, 0, 0, 1
);
// Carried cube (rides the forks): rendered locked to the robot pose.
const CARRY_FWD_MM = 55;          // cube centre ahead of the robot origin
const CARRY_H_MM = 114;           // forks up: MAX_LIFT_HEIGHT(92) + half cube
const CARRY_CUBE_OPACITY = 0.85;  // carried cubes render more solid
const CUBE_OPACITY = 0.45;
// Cube geometry size (mm) comes from the per-cube "size" the state payload
// carries (CUBE_SIZE_MM in state_builder.py) - the client does not mirror it.
// Charger marker (COZMO-65): thin sticker on the dock; the fused payload
// carries its width/height (CHARGER_WIDTH_MM/HEIGHT_MM in state_builder.py).
const CHARGER_COLOR = 0x00ff40;    // matches the annotated-stream overlay
const CHARGER_THICK_MM = 6;
// ArUco markers: textured plane sized by the per-ID size_mm from the
// world map; the bitmap comes from GET /aruco-texture?id=N (rendered
// server-side with the same dictionary detection uses).
const ARUCO_LABEL_COLOR = '#ff00ff';  // matches the annotated-stream overlay
const ARUCO_THICK_MM = 3;             // edge outline only - texture carries the face
const FACE_GLOBE_RADIUS = 12;

// Per-frame lerp/slerp factor shared by every entity kind.
const LERP = 0.35;

const _tmpPos = new THREE.Vector3();
const _tmpQuat = new THREE.Quaternion();

export function createSceneEntities(scene, options = {}) {
  const faceNames = options.faceNames || [];
  const faceTypes = options.faceTypes || [];

  // Cubes/faces use the string ids from the state payload ("cube_1",
  // "face_0"); ArUco uses the numeric marker id.
  const cubeGroups = {};
  const cubeModelPromises = {};  // cube id (e.g. "cube_1") -> load promise<{mesh, material}>
  const faceGroups = {};
  const arucoGroups = {};        // marker id (number) -> THREE.Group
  const arucoTextureCache = {};  // marker id -> THREE.Texture (fetched once)
  let chargerGroup = null;

  // -----------------------------------------------------------------------
  // Sprite labels — one factory for every kind
  // -----------------------------------------------------------------------
  function drawLabelText(ctx, width, height, text, color) {
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = 'rgba(0, 0, 0, 0.6)';
    ctx.fillRect(0, 0, width, height);
    ctx.font = 'bold 36px monospace';
    ctx.fillStyle = color;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, width / 2, height / 2);
  }

  function createLabel(parent, text, color, yOffset) {
    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d');
    canvas.width = 512;
    canvas.height = 64;
    drawLabelText(ctx, canvas.width, canvas.height, text, color);

    const texture = new THREE.CanvasTexture(canvas);
    texture.minFilter = THREE.LinearFilter;
    const material = new THREE.SpriteMaterial({ map: texture, depthTest: false });
    const sprite = new THREE.Sprite(material);
    sprite.scale.set(60, 8, 1);
    sprite.position.set(0, yOffset, 0);
    parent.add(sprite);
    return { sprite, canvas, ctx, texture, material, color };
  }

  function updateLabel(label, text) {
    const { ctx, canvas, texture } = label;
    drawLabelText(ctx, canvas.width, canvas.height, text, label.color);
    texture.needsUpdate = true;
  }

  function disposeLabel(label) {
    if (label) {
      label.texture.dispose();
      label.material.dispose();
    }
  }

  // -----------------------------------------------------------------------
  // Shared pose helpers
  // -----------------------------------------------------------------------
  function quatFromRows(rows) {
    const m = new THREE.Matrix4();
    m.set(
      rows[0][0], rows[0][1], rows[0][2], 0,
      rows[1][0], rows[1][1], rows[1][2], 0,
      rows[2][0], rows[2][1], rows[2][2], 0,
      0, 0, 0, 1
    );
    return new THREE.Quaternion().setFromRotationMatrix(m);
  }

  // Remove every registered id that is not present in `seen`.
  function reconcileSeen(groups, seen, remove, keyFn = (k) => k) {
    for (const k of Object.keys(groups)) {
      if (!seen.has(keyFn(k))) remove(k);
    }
  }

  // -----------------------------------------------------------------------
  // Cubes (light cubes 1–3)
  // -----------------------------------------------------------------------
  function loadCubeModel(id, cubeSize) {
    const cached = cubeModelPromises[id];
    if (cached) return cached;

    const cubeNum = parseInt(id.replace('cube_', ''), 10);
    const promise = (async () => {
      const [objGroup, materialCreator] = await Promise.all([
        new OBJLoader().loadAsync(CUBE_MODEL_OBJ_URL),
        new MTLLoader().loadAsync(`/models/cube${cubeNum}.mtl`),
      ]);
      const mesh = objGroup.children.find((c) => c.isMesh);
      if (!mesh) throw new Error(`cube ${cubeNum}: no mesh found in ${CUBE_MODEL_OBJ_URL}`);
      const material = materialCreator.getAsArray()[0];
      if (!material) throw new Error(`cube ${cubeNum}: MTL ${CUBE_MODEL_OBJ_URL} produced no material`);

      // The OBJ is authored in centimeters; the viewer scene is millimeters.
      const box = new THREE.Box3().setFromObject(mesh);
      const size = box.getSize(new THREE.Vector3());
      const maxDim = Math.max(size.x, size.y, size.z);
      if (maxDim > 0) mesh.scale.setScalar(cubeSize / maxDim);
      // The OBJ authors face_0 on +X with the marker's up toward -Z, but the
      // detector's cube-canonical frame is +X right, +Y up, +Z forward with
      // face_0 at -Z. Pre-rotate the model so its local frame matches that
      // canonical; the per-frame world rotation then lands the right face front.
      mesh.quaternion.setFromRotationMatrix(CUBE_MODEL_CORRECTION);
      mesh.material = material;
      if (material.map) {
        // The OBJ UVs are authored v-down (DirectX convention): v=0 is the top
        // of the atlas. Three.js textures default to flipY=true (OpenGL, v=0 at
        // bottom), which flips the atlas vertically so every face samples the
        // wrong marker. Load it unflipped so the UVs land on the right regions.
        material.map.flipY = false;
        material.map.colorSpace = THREE.SRGBColorSpace;
        material.map.needsUpdate = true;
      }
      material.transparent = true;
      material.opacity = CUBE_OPACITY;
      return { mesh, material };
    })();
    promise.catch(() => {
      // Allow a retry on the next createCube for this cube.
      delete cubeModelPromises[id];
    });
    cubeModelPromises[id] = promise;
    return promise;
  }

  function createCube(id, size) {
    const group = new THREE.Group();
    const idx = parseInt(id.replace('cube_', ''), 10) - 1;
    const color = CUBE_COLORS[idx] || 0x00ccaa;

    const geo = new THREE.BoxGeometry(size, size, size);
    const wire = new THREE.LineSegments(
      new THREE.EdgesGeometry(geo),
      new THREE.LineBasicMaterial({ color: 0xe3e8e6 })
    );
    group.add(wire);

    const mat = new THREE.MeshLambertMaterial({
      color,
      transparent: true,
      opacity: CUBE_OPACITY,
    });
    const mesh = new THREE.Mesh(geo, mat);
    group.add(mesh);

    const axLen = size * 0.6;
    const axGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, 0, 0),
      new THREE.Vector3(axLen, 0, 0),
    ]);
    const redLine = new THREE.Line(axGeo, new THREE.LineBasicMaterial({ color: 0xff0000 }));
    group.add(redLine);

    const ayGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, 0, 0),
      new THREE.Vector3(0, axLen, 0),
    ]);
    const greenLine = new THREE.Line(ayGeo, new THREE.LineBasicMaterial({ color: 0x00ff00 }));
    group.add(greenLine);

    const azGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, 0, 0),
      new THREE.Vector3(0, 0, axLen),
    ]);
    const blueLine = new THREE.Line(azGeo, new THREE.LineBasicMaterial({ color: 0x0000ff }));
    group.add(blueLine);

    const label = createLabel(group, 'Cube ' + (idx + 1), '#ffffff', size / 2 + 10);
    label.sprite.visible = false;

    group.userData = { targetPos: new THREE.Vector3(), targetQuat: new THREE.Quaternion(), label, carried: false, fillMat: mat };
    scene.add(group);
    cubeGroups[id] = group;

    // Swap the placeholder box for the real OBJ model + textured MTL material.
    loadCubeModel(id, size).then(
      ({ mesh: modelMesh, material: modelMat }) => {
        group.remove(mesh);
        group.remove(wire);
        mesh.geometry.dispose();
        wire.geometry.dispose();
        const modelWire = new THREE.LineSegments(
          new THREE.EdgesGeometry(modelMesh.geometry),
          new THREE.LineBasicMaterial({ color: 0xe3e8e6 })
        );
        // modelMesh is scaled from centimetres to millimetres; the wire is built
        // from the raw (centimetre) geometry, so it must take the same scale or
        // it renders as a tiny cube inside the full-size model.
        modelWire.scale.copy(modelMesh.scale);
        modelWire.quaternion.copy(modelMesh.quaternion);
        group.add(modelWire);
        group.add(modelMesh);
        group.userData.fillMat = modelMat;
      },
      () => {
        // Model unavailable — keep rendering the placeholder box.
      }
    );

    return group;
  }

  function removeCube(id) {
    const g = cubeGroups[id];
    if (g) {
      const label = g.userData.label;
      if (label) {
        label.texture.dispose();
        label.material.dispose();
      }
      g.traverse((child) => {
        if (child.isMesh) {
          child.geometry.dispose();
          const mat = child.material;
          const materials = Array.isArray(mat) ? mat : [mat];
          for (const m of materials) {
            m.dispose();
            if (m.map) m.map.dispose();
          }
        }
      });
      delete cubeModelPromises[id];
      scene.remove(g);
      delete cubeGroups[id];
    }
  }

  function setCubeCarried(g, carried) {
    if (g.userData.carried === carried) return;
    g.userData.carried = carried;
    if (g.userData.fillMat) {
      g.userData.fillMat.opacity = carried ? CARRY_CUBE_OPACITY : CUBE_OPACITY;
    }
  }

  function syncCubes(list) {
    const seen = new Set();
    for (const c of list) {
      seen.add(c.id);
      let g = cubeGroups[c.id];
      if (!g) g = createCube(c.id, c.size);

      g.userData.targetPos.set(c.position[0], c.position[1], c.position[2]);
      g.userData.targetQuat.copy(quatFromRows(c.rotation));

      // Carried = riding the forks (out of camera view); the pose is
      // re-locked to the robot every frame in tick() instead.
      setCubeCarried(g, !!c.carried);

      const label = g.userData.label;
      const cubeNum = parseInt(c.id.replace('cube_', ''), 10);
      if (c.carried && label) {
        updateLabel(label, `Cube ${cubeNum} | on the forks`);
        label.sprite.visible = true;
      } else if (label && c.face_idx >= 0) {
        const faceName = faceNames[c.face_idx] || `face_${c.face_idx}`;
        const faceType = faceTypes[c.face_idx] || 'unknown';
        const rot = c.face_rotation || 0;
        updateLabel(label, `Cube ${cubeNum} | ${faceName} (${faceType}, ${rot}\u00b0)`);
        label.sprite.visible = true;
      }
    }
    reconcileSeen(cubeGroups, seen, removeCube);
    return seen.size;
  }

  // -----------------------------------------------------------------------
  // Faces (seen faces as globes)
  // -----------------------------------------------------------------------
  function createFace(id) {
    const group = new THREE.Group();

    const geo = new THREE.SphereGeometry(FACE_GLOBE_RADIUS, 16, 12);
    const mat = new THREE.MeshLambertMaterial({
      color: 0xffa000,
      transparent: true,
      opacity: 0.6,
    });
    const mesh = new THREE.Mesh(geo, mat);
    group.add(mesh);

    const wire = new THREE.LineSegments(
      new THREE.EdgesGeometry(geo),
      new THREE.LineBasicMaterial({ color: 0xffcc00 })
    );
    group.add(wire);

    const label = createLabel(group, id.replace('face_', 'Face '), '#ffa000', FACE_GLOBE_RADIUS + 10);

    group.userData = { targetPos: new THREE.Vector3(), label };
    scene.add(group);
    faceGroups[id] = group;
    return group;
  }

  function removeFace(id) {
    const g = faceGroups[id];
    if (g) {
      const label = g.userData.label;
      if (label) {
        label.texture.dispose();
        label.material.dispose();
      }
      scene.remove(g);
      delete faceGroups[id];
    }
  }

  function syncFaces(list) {
    const seen = new Set();
    for (const f of list) {
      seen.add(f.id);
      let g = faceGroups[f.id];
      if (!g) g = createFace(f.id);
      g.userData.targetPos.set(f.position[0], f.position[1], f.position[2]);
      const label = g.userData.label;
      if (label) {
        updateLabel(label, f.label || f.id.replace('face_', 'Face '));
      }
    }
    reconcileSeen(faceGroups, seen, removeFace);
    return seen.size;
  }

  // -----------------------------------------------------------------------
  // Picking — resolve a raycast hit to the id of the cube under it
  // -----------------------------------------------------------------------
  function pickCubeId(raycaster) {
    const meshes = [];
    for (const g of Object.values(cubeGroups)) {
      g.traverse((child) => {
        if (child.isMesh) meshes.push(child);
      });
    }
    const hits = raycaster.intersectObjects(meshes);
    if (hits.length === 0) return null;

    // Walk up from the hit mesh until a cube group owns it.
    let parent = hits[0].object.parent;
    while (parent && !Object.values(cubeGroups).includes(parent)) {
      parent = parent.parent;
    }
    if (!parent) return null;
    return Object.keys(cubeGroups).find((k) => cubeGroups[k] === parent) || null;
  }

  // -----------------------------------------------------------------------
  // Charger marker (COZMO-65) — one static landmark
  // -----------------------------------------------------------------------
  function createCharger(width, height) {
    const group = new THREE.Group();

    // Marker-sized vertical tablet. The group carries the fused marker
    // orientation — the tablet's local z is the marker normal, so the
    // rendered yaw shows the dock facing (COZMO-67).
    const geo = new THREE.BoxGeometry(width, height, CHARGER_THICK_MM);
    const mat = new THREE.MeshLambertMaterial({
      color: CHARGER_COLOR,
      transparent: true,
      opacity: 0.6,
    });
    group.add(new THREE.Mesh(geo, mat));
    group.add(
      new THREE.LineSegments(
        new THREE.EdgesGeometry(geo),
        new THREE.LineBasicMaterial({ color: CHARGER_COLOR })
      )
    );

    const label = createLabel(group, 'Charger', '#00ff40', height / 2 + 12);

    group.userData = { targetPos: new THREE.Vector3(), targetQuat: new THREE.Quaternion(), label };
    scene.add(group);
    chargerGroup = group;
    return group;
  }

  function removeCharger() {
    if (!chargerGroup) return;
    disposeLabel(chargerGroup.userData.label);
    scene.remove(chargerGroup);
    chargerGroup = null;
  }

  function syncCharger(charger) {
    if (charger) {
      if (!chargerGroup) createCharger(charger.width, charger.height);
      chargerGroup.userData.targetPos.set(
        charger.position[0], charger.position[1], charger.position[2]
      );
      // Marker orientation: the tablet's local z is the marker normal, so
      // the group rotation shows the dock facing (world yaw, COZMO-67).
      if (charger.rotation) {
        chargerGroup.userData.targetQuat.copy(quatFromRows(charger.rotation));
      }
      updateLabel(
        chargerGroup.userData.label,
        `Charger | ${Math.round((charger.confidence ?? 1) * 100)}%`
      );
      return 1;
    }
    removeCharger();
    return 0;
  }

  // -----------------------------------------------------------------------
  // ArUco markers — static printed landmarks keyed by ID
  // -----------------------------------------------------------------------
  function loadArucoTexture(markerId, onReady) {
    if (arucoTextureCache[markerId]) {
      onReady(arucoTextureCache[markerId]);
      return;
    }
    fetch(`/aruco-texture?id=${markerId}`)
      .then((r) => {
        if (!r.ok) throw new Error(`texture ${markerId}: HTTP ${r.status}`);
        return r.blob();
      })
      .then((blob) => {
        const texture = new THREE.TextureLoader().load(URL.createObjectURL(blob));
        texture.colorSpace = THREE.SRGBColorSpace;
        arucoTextureCache[markerId] = texture;
        onReady(texture);
      })
      .catch((e) => console.warn('ArUco texture load failed', e));
  }

  function createArucoMarker(markerId, sizeMm) {
    const group = new THREE.Group();

    // Thin textured slab: the texture faces out along the group's local
    // z — the marker normal from PnP — so the pose shows the sticker's
    // exact orientation, same convention as the charger tablet.
    const geo = new THREE.BoxGeometry(sizeMm, sizeMm, ARUCO_THICK_MM);
    const faceMat = new THREE.MeshLambertMaterial({ color: 0xffffff });
    const sideMat = new THREE.MeshLambertMaterial({ color: 0x333333 });
    const mesh = new THREE.Mesh(geo, [sideMat, sideMat, sideMat, sideMat, faceMat, faceMat]);
    group.add(mesh);
    group.add(
      new THREE.LineSegments(
        new THREE.EdgesGeometry(geo),
        new THREE.LineBasicMaterial({ color: 0xff00ff })
      )
    );

    loadArucoTexture(markerId, (texture) => {
      faceMat.map = texture;
      faceMat.needsUpdate = true;
    });

    const label = createLabel(group, `ArUco ${markerId} | ${sizeMm}mm`, ARUCO_LABEL_COLOR, sizeMm / 2 + 12);

    group.userData = {
      targetPos: new THREE.Vector3(),
      targetQuat: new THREE.Quaternion(),
      label,
      sizeMm,
    };
    scene.add(group);
    arucoGroups[markerId] = group;
    return group;
  }

  function removeArucoMarker(markerId) {
    const g = arucoGroups[markerId];
    if (!g) return;
    disposeLabel(g.userData.label);
    scene.remove(g);
    delete arucoGroups[markerId];
  }

  function syncAruco(list) {
    const seen = new Set();
    for (const m of list) {
      seen.add(m.id);
      const size = m.size_mm || 50;
      let g = arucoGroups[m.id];
      if (!g) g = createArucoMarker(m.id, size);
      g.userData.targetPos.set(m.position[0], m.position[1], m.position[2]);
      if (m.rotation) {
        g.userData.targetQuat.copy(quatFromRows(m.rotation));
      }
      updateLabel(
        g.userData.label,
        `ArUco ${m.id} | ${size}mm | ${Math.round((m.confidence ?? 1) * 100)}%`
      );
    }
    reconcileSeen(arucoGroups, seen, (k) => removeArucoMarker(Number(k)), Number);
    return seen.size;
  }

  // -----------------------------------------------------------------------
  // Interface
  // -----------------------------------------------------------------------
  function sync(kind, list) {
    switch (kind) {
      case 'cubes': return syncCubes(list || []);
      case 'faces': return syncFaces(list || []);
      case 'charger': return syncCharger(list || null);
      case 'arucos': return syncAruco(list || []);
      default:
        throw new Error(`scene_entities: unknown entity kind "${kind}"`);
    }
  }

  function tick(robotPose) {
    for (const g of Object.values(cubeGroups)) {
      if (g.userData.carried) continue;  // locked to the robot, no lerp
      _tmpPos.copy(g.userData.targetPos);
      g.position.lerp(_tmpPos, LERP);
      _tmpQuat.copy(g.userData.targetQuat);
      g.quaternion.slerp(_tmpQuat, LERP);
    }

    for (const g of Object.values(faceGroups)) {
      _tmpPos.copy(g.userData.targetPos);
      g.position.lerp(_tmpPos, LERP);
    }

    if (chargerGroup) {
      _tmpPos.copy(chargerGroup.userData.targetPos);
      chargerGroup.position.lerp(_tmpPos, LERP);
      _tmpQuat.copy(chargerGroup.userData.targetQuat);
      chargerGroup.quaternion.slerp(_tmpQuat, LERP);
    }

    for (const g of Object.values(arucoGroups)) {
      _tmpPos.copy(g.userData.targetPos);
      g.position.lerp(_tmpPos, LERP);
      _tmpQuat.copy(g.userData.targetQuat);
      g.quaternion.slerp(_tmpQuat, LERP);
    }

    if (!robotPose) return;

    // A carried cube rides the forks: lock it to the robot's rendered
    // pose so it follows exactly (no lerp of its own — it can never
    // drift off the forks), at the fixed forks-up height (the lift
    // height feedback reads low while carrying, so never use it here).
    const h = robotPose.heading || 0;
    for (const g of Object.values(cubeGroups)) {
      if (!g.userData.carried) continue;
      g.position.set(
        robotPose.position.x + Math.sin(h) * CARRY_FWD_MM,
        robotPose.position.y + CARRY_H_MM,
        robotPose.position.z + Math.cos(h) * CARRY_FWD_MM
      );
      g.rotation.set(0, h, 0);
    }
  }

  return { sync, tick, pickCubeId };
}
