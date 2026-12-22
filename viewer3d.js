import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFExporter } from 'three/addons/exporters/GLTFExporter.js';
import { OBJExporter } from 'three/addons/exporters/OBJExporter.js';
import { STLExporter } from 'three/addons/exporters/STLExporter.js';
import { USDZExporter } from 'three/addons/exporters/USDZExporter.js';

// MediaPipe 33-landmark indices
const LM = {
  NOSE: 0,
  L_EYE: 2,
  R_EYE: 5,
  L_EAR: 7,
  R_EAR: 8,
  L_SHOULDER: 11,
  R_SHOULDER: 12,
  L_ELBOW: 13,
  R_ELBOW: 14,
  L_WRIST: 15,
  R_WRIST: 16,
  L_PINKY: 17,
  R_PINKY: 18,
  L_INDEX: 19,
  R_INDEX: 20,
  L_HIP: 23,
  R_HIP: 24,
  L_KNEE: 25,
  R_KNEE: 26,
  L_ANKLE: 27,
  R_ANKLE: 28,
  L_HEEL: 29,
  R_HEEL: 30,
  L_FOOT: 31,
  R_FOOT: 32,
};

function v3(lm) {
  // MediaPipe world landmarks: +X image-right, +Y down, +Z away from camera.
  // Rotate 180 deg around X -> (x, -y, -z): +Y up, +Z toward camera, right-handed.
  return new THREE.Vector3(lm.x, -lm.y, -lm.z);
}

function mid(a, b) {
  return new THREE.Vector3().addVectors(a, b).multiplyScalar(0.5);
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function dist(a, b) {
  return a && b ? a.distanceTo(b) : 0;
}

/**
 * Generates a clean standing A-pose in MediaPipe world-landmark space,
 * optionally matching limb proportions measured from a detected pose.
 */
export function buildNeutralAPose(srcLandmarks = null) {
  let shoulderW = 0.38;
  let hipW = 0.24;
  let torsoH = 0.50;
  let upperArm = 0.29;
  let forearm = 0.26;
  let thigh = 0.43;
  let shin = 0.42;

  if (srcLandmarks && srcLandmarks.length >= 33) {
    const p = srcLandmarks.map(v3);
    const sw = dist(p[LM.L_SHOULDER], p[LM.R_SHOULDER]);
    const hw = dist(p[LM.L_HIP], p[LM.R_HIP]);
    const th = dist(mid(p[LM.L_SHOULDER], p[LM.R_SHOULDER]), mid(p[LM.L_HIP], p[LM.R_HIP]));
    const ua = (dist(p[LM.L_SHOULDER], p[LM.L_ELBOW]) + dist(p[LM.R_SHOULDER], p[LM.R_ELBOW])) / 2;
    const fa = (dist(p[LM.L_ELBOW], p[LM.L_WRIST]) + dist(p[LM.R_ELBOW], p[LM.R_WRIST])) / 2;
    const lg1 = (dist(p[LM.L_HIP], p[LM.L_KNEE]) + dist(p[LM.R_HIP], p[LM.R_KNEE])) / 2;
    const lg2 = (dist(p[LM.L_KNEE], p[LM.L_ANKLE]) + dist(p[LM.R_KNEE], p[LM.R_ANKLE])) / 2;

    if (sw > 0.20 && sw < 0.60) shoulderW = sw;
    if (hw > 0.14 && hw < 0.45) hipW = hw;
    if (th > 0.34 && th < 0.70) torsoH = th;
    if (ua > 0.18 && ua < 0.42) upperArm = ua;
    if (fa > 0.16 && fa < 0.38) forearm = fa;
    if (lg1 > 0.28 && lg1 < 0.58) thigh = lg1;
    if (lg2 > 0.28 && lg2 < 0.56) shin = lg2;
  }

  const lms = Array.from({ length: 33 }, () => ({ x: 0, y: 0, z: 0, visibility: 0.95 }));
  const set = (idx, x, yUp, zFwd, vis = 0.95) => {
    // Store back in MediaPipe world convention (+Y down, +Z away)
    lms[idx] = { x, y: -yUp, z: -zFwd, visibility: vis };
  };

  const shY = torsoH;
  const hipY = 0;
  const headY = shY + 0.20;
  set(LM.NOSE, 0, headY - 0.01, 0.09);
  set(LM.L_EYE, 0.032, headY + 0.02, 0.075);
  set(LM.R_EYE, -0.032, headY + 0.02, 0.075);
  set(LM.L_EAR, 0.075, headY + 0.01, 0.0);
  set(LM.R_EAR, -0.075, headY + 0.01, 0.0);

  const shX = shoulderW / 2;
  const hpX = hipW / 2;
  set(LM.L_SHOULDER, shX, shY, 0);
  set(LM.R_SHOULDER, -shX, shY, 0);

  // Relaxed A-pose arms (~20 degrees outward)
  const armAngle = 0.32;
  const lElbX = shX + Math.sin(armAngle) * upperArm;
  const lElbY = shY - Math.cos(armAngle) * upperArm;
  set(LM.L_ELBOW, lElbX, lElbY, -0.02);
  set(LM.R_ELBOW, -lElbX, lElbY, -0.02);

  const lWriX = lElbX + Math.sin(armAngle * 0.85) * forearm;
  const lWriY = lElbY - Math.cos(armAngle * 0.85) * forearm;
  set(LM.L_WRIST, lWriX, lWriY, 0.03);
  set(LM.R_WRIST, -lWriX, lWriY, 0.03);

  set(LM.L_INDEX, lWriX + 0.02, lWriY - 0.09, 0.04);
  set(LM.R_INDEX, -lWriX - 0.02, lWriY - 0.09, 0.04);
  set(LM.L_PINKY, lWriX - 0.01, lWriY - 0.08, 0.02);
  set(LM.R_PINKY, -lWriX + 0.01, lWriY - 0.08, 0.02);

  set(LM.L_HIP, hpX, hipY, 0);
  set(LM.R_HIP, -hpX, hipY, 0);

  const kneeY = hipY - thigh;
  const ankleY = kneeY - shin;
  set(LM.L_KNEE, hpX * 1.05, kneeY, 0.01);
  set(LM.R_KNEE, -hpX * 1.05, kneeY, 0.01);
  set(LM.L_ANKLE, hpX * 1.02, ankleY, -0.01);
  set(LM.R_ANKLE, -hpX * 1.02, ankleY, -0.01);
  set(LM.L_HEEL, hpX * 1.02, ankleY - 0.06, -0.05);
  set(LM.R_HEEL, -hpX * 1.02, ankleY - 0.06, -0.05);
  set(LM.L_FOOT, hpX * 1.06, ankleY - 0.06, 0.12);
  set(LM.R_FOOT, -hpX * 1.06, ankleY - 0.06, 0.12);

  return lms;
}

/**
 * Generates sample 3D poses for the built-in prototype demo people.
 */
export function buildSamplePeople() {
  // Person 01: Front / slight turn, headless
  const p1 = buildNeutralAPose();
  const rotateY = (lms, rad) => {
    const c = Math.cos(rad), s = Math.sin(rad);
    return lms.map(lm => ({
      ...lm,
      x: lm.x * c + lm.z * s,
      z: -lm.x * s + lm.z * c,
    }));
  };
  // Slight contrapposto / walking turn
  p1[LM.L_ELBOW].z = -0.09;
  p1[LM.L_WRIST].z = -0.16;
  p1[LM.L_WRIST].y += 0.06;
  p1[LM.R_ELBOW].z = 0.07;
  p1[LM.R_WRIST].z = 0.10;
  p1[LM.L_KNEE].z = -0.07;
  p1[LM.L_ANKLE].z = -0.05;
  p1[LM.R_KNEE].z = 0.06;
  p1[LM.R_ANKLE].z = 0.10;
  for (let i = 0; i <= 10; i++) p1[i].visibility = 0.0;

  // Person 02: Side profile stride, head visible
  const p2Base = buildNeutralAPose();
  p2Base[LM.L_ELBOW].z = -0.14;
  p2Base[LM.L_WRIST].z = -0.26;
  p2Base[LM.L_WRIST].y -= 0.08;
  p2Base[LM.R_ELBOW].z = 0.12;
  p2Base[LM.R_WRIST].z = 0.18;
  p2Base[LM.L_KNEE].z = -0.14;
  p2Base[LM.L_ANKLE].z = -0.18;
  p2Base[LM.R_KNEE].z = 0.11;
  p2Base[LM.R_ANKLE].z = 0.22;
  const p2 = rotateY(p2Base, 0.72);

  // Person 03: Rear / seated partial view
  const p3Base = buildNeutralAPose();
  p3Base[LM.L_KNEE].z = -0.36;
  p3Base[LM.L_KNEE].y = 0.04;
  p3Base[LM.R_KNEE].z = -0.36;
  p3Base[LM.R_KNEE].y = 0.04;
  p3Base[LM.L_ANKLE].z = -0.34;
  p3Base[LM.L_ANKLE].y = 0.44;
  p3Base[LM.R_ANKLE].z = -0.34;
  p3Base[LM.R_ANKLE].y = 0.44;
  p3Base[LM.L_ELBOW].z = -0.12;
  p3Base[LM.L_WRIST].z = -0.26;
  p3Base[LM.R_ELBOW].z = -0.12;
  p3Base[LM.R_WRIST].z = -0.26;
  const p3 = rotateY(p3Base, 2.55);

  return [
    {
      id: 'sample-1',
      name: 'Person 01',
      time: '00:12–00:18',
      coverage: '78%',
      coveragePct: 78,
      head: 'Not in clip',
      pose: 'Front / slight turn',
      quality: 'Moderate',
      notes: 'Full torso and legs visible · arms partly occluded',
      headless: true,
      isSample: true,
      framesDetected: 18,
      worldLandmarks: rotateY(p1, 0.22),
    },
    {
      id: 'sample-2',
      name: 'Person 02',
      time: '00:13–00:17',
      coverage: '91%',
      coveragePct: 91,
      head: 'Visible',
      pose: 'Side profile',
      quality: 'High',
      notes: 'Full body visible · head and hands in frame',
      headless: false,
      isSample: true,
      framesDetected: 14,
      worldLandmarks: p2,
    },
    {
      id: 'sample-3',
      name: 'Person 03',
      time: '00:15–00:18',
      coverage: '54%',
      coveragePct: 54,
      head: 'Partially visible',
      pose: 'Rear / seated',
      quality: 'Low',
      notes: 'Lower legs occluded · limited rear view',
      headless: false,
      isSample: true,
      framesDetected: 9,
      worldLandmarks: p3,
    },
  ];
}

function orientBetween(mesh, a, b) {
  const dir = new THREE.Vector3().subVectors(b, a);
  const len = dir.length();
  mesh.position.copy(a).addScaledVector(dir, 0.5);
  if (len > 1e-5) {
    mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize());
  }
  return len;
}

/**
 * Builds a clean, sculpted anatomical 3D mannequin from MediaPipe 3D landmarks.
 * When `headless === true`, no head geometry is created at all (ends cleanly at the neck).
 */
function buildMannequinGroup(worldLandmarks, headless, materials) {
  const group = new THREE.Group();
  group.name = headless ? 'FormtraceHeadlessBody' : 'FormtraceBody';

  const pts = worldLandmarks.map(v3);
  const vis = (idx) => (worldLandmarks[idx]?.visibility ?? 0.9);

  const lSh = pts[LM.L_SHOULDER];
  const rSh = pts[LM.R_SHOULDER];
  const lHip = pts[LM.L_HIP];
  const rHip = pts[LM.R_HIP];

  const shMid = mid(lSh, rSh);
  const hipMid = mid(lHip, rHip);

  const torsoVec = new THREE.Vector3().subVectors(shMid, hipMid);
  const torsoLen = clamp(torsoVec.length(), 0.34, 0.72);
  const up = torsoVec.clone().normalize();
  if (up.lengthSq() < 1e-4) up.set(0, 1, 0);

  const right = new THREE.Vector3().subVectors(lSh, rSh);
  const shoulderW = clamp(right.length(), 0.24, 0.56);
  if (right.lengthSq() < 1e-4) right.set(1, 0, 0);
  right.normalize();

  const forward = new THREE.Vector3().crossVectors(right, up).normalize();
  if (forward.lengthSq() < 1e-4) forward.set(0, 0, 1);
  // Re-orthogonalize right
  const orthoRight = new THREE.Vector3().crossVectors(up, forward).normalize();
  const torsoBasis = new THREE.Matrix4().makeBasis(orthoRight, up, forward);
  const torsoQuat = new THREE.Quaternion().setFromRotationMatrix(torsoBasis);

  const hipW = clamp(dist(lHip, rHip), 0.16, 0.42);
  const scaleRef = clamp(torsoLen / 0.50, 0.75, 1.30);

  const addMesh = (geo, mat, cast = true) => {
    const m = new THREE.Mesh(geo, mat);
    m.castShadow = cast;
    m.receiveShadow = true;
    group.add(m);
    return m;
  };

  // --- 1. Seamless Sculpted Torso (Pelvis -> Waist -> Ribcage -> Shoulders) ---
  // Normalized profile: y in [-0.14..1.05] of torsoLen, radius normalized to half shoulder width
  const hipRatio = clamp((hipW * 0.62) / (shoulderW * 0.50), 0.64, 0.96);
  const waistRatio = hipRatio * 0.78;
  const profile = [
    [0.00, -0.14],
    [hipRatio * 0.52, -0.12],
    [hipRatio * 0.90, -0.05],
    [hipRatio * 0.98, 0.06],
    [hipRatio * 0.92, 0.18],
    [waistRatio * 0.96, 0.34],
    [waistRatio * 0.94, 0.46],
    [0.86, 0.66],
    [0.97, 0.84],
    [0.98, 0.94],
    [0.78, 1.01],
    [0.34, 1.05],
    [0.00, 1.05],
  ].map(([r, y]) => new THREE.Vector2(r * shoulderW * 0.50, y * torsoLen));

  const torsoGeo = new THREE.LatheGeometry(profile, 32);
  torsoGeo.scale(1, 1, 0.60);
  torsoGeo.computeVertexNormals();
  const torso = addMesh(torsoGeo, materials.skin);
  torso.name = 'Torso';
  torso.position.copy(hipMid);
  torso.quaternion.copy(torsoQuat);

  // --- 2. Neck & Strict Headless Policy ---
  const neckLen = 0.095 * scaleRef;
  const neckBase = shMid.clone().addScaledVector(up, torsoLen * 0.02);
  const neckTop = neckBase.clone().addScaledVector(up, neckLen);

  const neck = addMesh(
    new THREE.CylinderGeometry(0.052 * scaleRef, 0.062 * scaleRef, neckLen, 22),
    materials.skin
  );
  neck.name = 'Neck';
  orientBetween(neck, neckBase, neckTop);

  if (headless) {
    // Intentional recessed neck termination cap — zero head geometry in scene or export
    const capRim = addMesh(
      new THREE.CylinderGeometry(0.0525 * scaleRef, 0.0525 * scaleRef, 0.008 * scaleRef, 24),
      materials.neckCap,
      false
    );
    capRim.name = 'NeckTerminationCap';
    capRim.position.copy(neckTop);
    capRim.quaternion.copy(torsoQuat);

    const innerCap = addMesh(
      new THREE.CylinderGeometry(0.038 * scaleRef, 0.038 * scaleRef, 0.009 * scaleRef, 20),
      materials.neckInner,
      false
    );
    innerCap.name = 'NeckTerminationCore';
    innerCap.position.copy(neckTop).addScaledVector(up, 0.001);
    innerCap.quaternion.copy(torsoQuat);
  } else {
    // Head confirmed in source video -> build sculpted head oriented toward detected face landmarks
    const headGroup = new THREE.Group();
    headGroup.name = 'Head';

    let headCenter = neckTop.clone().addScaledVector(up, 0.105 * scaleRef);
    const hasEars = vis(LM.L_EAR) > 0.35 && vis(LM.R_EAR) > 0.35;
    if (hasEars) {
      const earMid = mid(pts[LM.L_EAR], pts[LM.R_EAR]);
      const d = earMid.distanceTo(neckTop);
      if (d > 0.04 && d < 0.25) {
        headCenter = earMid.clone().addScaledVector(up, 0.02 * scaleRef);
      }
    }

    // Estimate head orientation if nose + ears are visible
    let headQuat = torsoQuat.clone();
    if (hasEars && vis(LM.NOSE) > 0.35) {
      const hRight = new THREE.Vector3().subVectors(pts[LM.L_EAR], pts[LM.R_EAR]);
      const hFwd = new THREE.Vector3().subVectors(pts[LM.NOSE], mid(pts[LM.L_EAR], pts[LM.R_EAR]));
      if (hRight.lengthSq() > 1e-4 && hFwd.lengthSq() > 1e-4) {
        hRight.normalize();
        hFwd.normalize();
        const hUp = new THREE.Vector3().crossVectors(hFwd, hRight).normalize();
        const hOrthoFwd = new THREE.Vector3().crossVectors(hRight, hUp).normalize();
        if (hUp.dot(up) > 0.2) {
          headQuat.setFromRotationMatrix(new THREE.Matrix4().makeBasis(hRight, hUp, hOrthoFwd));
        }
      }
    }

    headGroup.position.copy(headCenter);
    headGroup.quaternion.copy(headQuat);

    const cranium = new THREE.Mesh(new THREE.SphereGeometry(1, 24, 20), materials.skin);
    cranium.name = 'Cranium';
    cranium.scale.set(0.078 * scaleRef, 0.104 * scaleRef, 0.092 * scaleRef);
    cranium.castShadow = true;
    cranium.receiveShadow = true;
    headGroup.add(cranium);

    const jaw = new THREE.Mesh(new THREE.SphereGeometry(1, 18, 14), materials.skin);
    jaw.name = 'Jaw';
    jaw.scale.set(0.056 * scaleRef, 0.062 * scaleRef, 0.068 * scaleRef);
    jaw.position.set(0, -0.055 * scaleRef, 0.022 * scaleRef);
    jaw.castShadow = true;
    jaw.receiveShadow = true;
    headGroup.add(jaw);

    group.add(headGroup);
  }

  // --- 3. Sculpted Limbs & Joint Helper ---
  const addJoint = (pt, radius, name) => {
    const j = addMesh(new THREE.SphereGeometry(radius, 18, 14), materials.skin);
    j.name = name;
    j.position.copy(pt);
    return j;
  };

  const addLimb = (a, b, rA, rB, name) => {
    const segLen = dist(a, b);
    if (segLen < 0.03 || segLen > 0.95) return;
    // CylinderGeometry has radiusTop (+Y -> b) and radiusBottom (-Y -> a)
    const seg = addMesh(new THREE.CylinderGeometry(rB, rA, segLen, 20), materials.skin);
    seg.name = name;
    orientBetween(seg, a, b);
  };

  // Shoulders & Arms
  const armJoints = [
    ['Left', LM.L_SHOULDER, LM.L_ELBOW, LM.L_WRIST, LM.L_INDEX, LM.L_PINKY],
    ['Right', LM.R_SHOULDER, LM.R_ELBOW, LM.R_WRIST, LM.R_INDEX, LM.R_PINKY],
  ];
  for (const [side, iSh, iEl, iWr, iIdx, iPnk] of armJoints) {
    const sh = pts[iSh], el = pts[iEl], wr = pts[iWr];
    addJoint(sh, 0.056 * scaleRef, `${side}Shoulder`);
    if (vis(iEl) > 0.15) {
      addLimb(sh, el, 0.049 * scaleRef, 0.039 * scaleRef, `${side}UpperArm`);
      addJoint(el, 0.038 * scaleRef, `${side}Elbow`);
      if (vis(iWr) > 0.15) {
        addLimb(el, wr, 0.037 * scaleRef, 0.026 * scaleRef, `${side}Forearm`);
        addJoint(wr, 0.025 * scaleRef, `${side}Wrist`);
        // Hand paddle
        const handTip = (vis(iIdx) > 0.15 && vis(iPnk) > 0.15)
          ? mid(pts[iIdx], pts[iPnk])
          : wr.clone().add(new THREE.Vector3().subVectors(wr, el).normalize().multiplyScalar(0.10 * scaleRef));
        if (dist(wr, handTip) > 0.03 && dist(wr, handTip) < 0.22) {
          addLimb(wr, handTip, 0.024 * scaleRef, 0.017 * scaleRef, `${side}Hand`);
          addJoint(handTip, 0.016 * scaleRef, `${side}Fingertips`);
        }
      }
    }
  }

  // Hips & Legs
  const legJoints = [
    ['Left', LM.L_HIP, LM.L_KNEE, LM.L_ANKLE, LM.L_HEEL, LM.L_FOOT],
    ['Right', LM.R_HIP, LM.R_KNEE, LM.R_ANKLE, LM.R_HEEL, LM.R_FOOT],
  ];
  for (const [side, iHp, iKn, iAn, iHl, iFt] of legJoints) {
    const hp = pts[iHp], kn = pts[iKn], an = pts[iAn];
    addJoint(hp, 0.068 * scaleRef, `${side}Hip`);
    if (vis(iKn) > 0.15) {
      addLimb(hp, kn, 0.072 * scaleRef, 0.049 * scaleRef, `${side}Thigh`);
      addJoint(kn, 0.047 * scaleRef, `${side}Knee`);
      if (vis(iAn) > 0.15) {
        addLimb(kn, an, 0.048 * scaleRef, 0.033 * scaleRef, `${side}Shin`);
        addJoint(an, 0.033 * scaleRef, `${side}Ankle`);
        // Foot block
        const heel = vis(iHl) > 0.15 ? pts[iHl] : an.clone().addScaledVector(up, -0.055 * scaleRef).addScaledVector(forward, -0.03 * scaleRef);
        const toe = vis(iFt) > 0.15 ? pts[iFt] : heel.clone().addScaledVector(forward, 0.17 * scaleRef);
        if (dist(heel, toe) > 0.05 && dist(heel, toe) < 0.35) {
          addLimb(heel, toe, 0.034 * scaleRef, 0.024 * scaleRef, `${side}Foot`);
          addJoint(heel, 0.032 * scaleRef, `${side}Heel`);
          addJoint(toe, 0.022 * scaleRef, `${side}Toe`);
        }
      }
    }
  }

  // Normalize position: center X/Z on pelvis, rest lowest vertex cleanly on y = 0
  group.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(group);
  const center = new THREE.Vector3();
  const size = new THREE.Vector3();
  box.getCenter(center);
  box.getSize(size);
  group.position.set(-center.x, -box.min.y, -center.z);
  group.updateMatrixWorld(true);

  return { group, size };
}

export class BodyViewer3D {
  constructor(container) {
    this.container = container;
    this.bodyGroup = null;
    this.currentSize = new THREE.Vector3(0.55, 1.72, 0.35);
    this.camTargetAnim = null;
    this.disposed = false;

    // Scene
    this.scene = new THREE.Scene();

    // Camera
    const w = container.clientWidth || 640;
    const h = container.clientHeight || 424;
    this.camera = new THREE.PerspectiveCamera(36, w / h, 0.05, 30);
    this.camera.position.set(0, 1.05, 3.05);

    // Renderer
    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: true,
      preserveDrawingBuffer: true,
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(w, h);
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.08;
    this.renderer.domElement.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;display:block;z-index:1;';
    container.appendChild(this.renderer.domElement);

    // Controls
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.07;
    this.controls.minDistance = 1.15;
    this.controls.maxDistance = 6.5;
    this.controls.maxPolarAngle = Math.PI * 0.52;
    this.controls.target.set(0, 0.88, 0);
    this.controls.update();
    this.controls.addEventListener('start', () => { this.camTargetAnim = null; });

    // Studio Lighting (warm terracotta key + sage editorial rim)
    const hemi = new THREE.HemisphereLight(0xedf4e6, 0x222922, 0.85);
    this.scene.add(hemi);

    const keyLight = new THREE.DirectionalLight(0xffe6cf, 1.95);
    keyLight.position.set(2.4, 4.2, 2.8);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.set(1024, 1024);
    keyLight.shadow.camera.near = 0.5;
    keyLight.shadow.camera.far = 12;
    const d = 1.6;
    keyLight.shadow.camera.left = -d;
    keyLight.shadow.camera.right = d;
    keyLight.shadow.camera.top = d * 1.4;
    keyLight.shadow.camera.bottom = -d;
    keyLight.shadow.bias = -0.0005;
    this.scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0xc2f279, 0.72);
    rimLight.position.set(-2.6, 2.6, -2.2);
    this.scene.add(rimLight);

    const fillLight = new THREE.DirectionalLight(0xb8c8b6, 0.45);
    fillLight.position.set(-2.2, 1.1, 1.8);
    this.scene.add(fillLight);

    // Studio floor grid + soft shadow catcher
    const grid = new THREE.GridHelper(3.4, 16, 0x4b5c43, 0x262e25);
    grid.material.opacity = 0.48;
    grid.material.transparent = true;
    this.scene.add(grid);

    const ringGeo = new THREE.RingGeometry(0.42, 0.445, 48);
    const ringMat = new THREE.MeshBasicMaterial({
      color: 0xc2f279,
      opacity: 0.22,
      transparent: true,
      side: THREE.DoubleSide,
    });
    const ring = new THREE.Mesh(ringGeo, ringMat);
    ring.rotation.x = -Math.PI / 2;
    ring.position.y = 0.002;
    this.scene.add(ring);

    const shadowPlane = new THREE.Mesh(
      new THREE.PlaneGeometry(5, 5),
      new THREE.ShadowMaterial({ opacity: 0.38 })
    );
    shadowPlane.rotation.x = -Math.PI / 2;
    shadowPlane.receiveShadow = true;
    this.scene.add(shadowPlane);

    // Shared sculptural clay materials
    this.materials = {
      skin: new THREE.MeshStandardMaterial({
        color: 0xc8916b,
        roughness: 0.56,
        metalness: 0.05,
      }),
      neckCap: new THREE.MeshStandardMaterial({
        color: 0x875840,
        roughness: 0.72,
        metalness: 0.04,
      }),
      neckInner: new THREE.MeshStandardMaterial({
        color: 0xb57f5d,
        roughness: 0.65,
        metalness: 0.04,
      }),
    };

    // Resize handling
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(container);

    // Render loop
    const tick = () => {
      if (this.disposed) return;
      requestAnimationFrame(tick);
      if (this.camTargetAnim) {
        const a = this.camTargetAnim;
        this.camera.position.lerp(a.pos, 0.14);
        this.controls.target.lerp(a.target, 0.14);
        if (
          this.camera.position.distanceTo(a.pos) < 0.01 &&
          this.controls.target.distanceTo(a.target) < 0.01
        ) {
          this.camera.position.copy(a.pos);
          this.controls.target.copy(a.target);
          this.camTargetAnim = null;
        }
      }
      this.controls.update();
      this.renderer.render(this.scene, this.camera);
    };
    tick();
  }

  resize() {
    const w = this.container.clientWidth;
    const h = this.container.clientHeight;
    if (!w || !h) return;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  setPerson(worldLandmarks, headless, poseMode = 'detected') {
    if (this.bodyGroup) {
      this.scene.remove(this.bodyGroup);
      this.bodyGroup.traverse((obj) => {
        if (obj.geometry) obj.geometry.dispose();
      });
      this.bodyGroup = null;
    }

    const activeLandmarks = poseMode === 'apose'
      ? buildNeutralAPose(worldLandmarks)
      : worldLandmarks;

    const { group, size } = buildMannequinGroup(activeLandmarks, headless, this.materials);
    this.bodyGroup = group;
    this.currentSize = size;
    this.scene.add(group);

    this.frameCamera('front', false);
    return {
      width: size.x,
      height: size.y,
      depth: size.z,
    };
  }

  frameCamera(view = 'front', animate = true) {
    const h = clamp(this.currentSize.y || 1.65, 0.9, 2.3);
    const cy = h * 0.50;
    const d = Math.max(2.35, h * 1.72);
    const target = new THREE.Vector3(0, cy, 0);
    const pos = new THREE.Vector3(0, cy + 0.14, d);

    if (view === 'side') pos.set(d, cy + 0.10, 0);
    else if (view === 'back') pos.set(0, cy + 0.14, -d);
    else if (view === 'reset') pos.set(d * 0.28, cy + 0.18, d * 0.96);

    if (animate) {
      this.camTargetAnim = { pos, target };
    } else {
      this.camTargetAnim = null;
      this.camera.position.copy(pos);
      this.controls.target.copy(target);
      this.controls.update();
    }
  }

  async exportModel(format, filenameBase = 'formtrace-body') {
    if (!this.bodyGroup) throw new Error('No 3D model loaded');
    this.bodyGroup.updateMatrixWorld(true);

    const fmt = String(format || 'GLB').toUpperCase();
    let blob;
    let ext = fmt.toLowerCase();

    if (fmt === 'GLB') {
      const exporter = new GLTFExporter();
      const buffer = await new Promise((resolve, reject) => {
        exporter.parse(this.bodyGroup, resolve, reject, { binary: true });
      });
      blob = new Blob([buffer], { type: 'model/gltf-binary' });
    } else if (fmt === 'OBJ') {
      const exporter = new OBJExporter();
      const objText = exporter.parse(this.bodyGroup);
      blob = new Blob([objText], { type: 'text/plain;charset=utf-8' });
    } else if (fmt === 'STL') {
      const exporter = new STLExporter();
      const bin = exporter.parse(this.bodyGroup, { binary: true });
      blob = new Blob([bin], { type: 'application/octet-stream' });
    } else if (fmt === 'USDZ') {
      const exporter = new USDZExporter();
      const arr = exporter.parseAsync
        ? await exporter.parseAsync(this.bodyGroup)
        : await exporter.parse(this.bodyGroup);
      blob = new Blob([arr], { type: 'model/vnd.usdz+zip' });
    } else {
      throw new Error(`Unsupported export format: ${fmt}`);
    }

    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${filenameBase}.${ext}`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
    return { filename: `${filenameBase}.${ext}`, bytes: blob.size };
  }

  dispose() {
    this.disposed = true;
    this.resizeObserver.disconnect();
    this.controls.dispose();
    this.renderer.dispose();
  }
}
