import * as THREE from 'three';
import type {Head, Pt} from './head';
import {NEUTRAL_VISEME, type VisemeState} from './lipsync';

export interface MouthRig {
  update: (target: VisemeState, dt: number, elapsed: number, intensity: number, speaking: boolean) => void;
  reset: () => void;
  dispose: () => void;
}

const UPPER_INNER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308];
const LOWER_INNER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308];

function clamp01(v: number) {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function smoothstep(edge0: number, edge1: number, x: number) {
  const t = clamp01((x - edge0) / (edge1 - edge0 || 1));
  return t * t * (3 - 2 * t);
}

function createOralCavityTexture(): THREE.CanvasTexture {
  const w = 256;
  const h = 160;
  const cv = document.createElement('canvas');
  cv.width = w;
  cv.height = h;
  const ctx = cv.getContext('2d');
  if (ctx) {
    ctx.clearRect(0, 0, w, h);

    // Outer soft feathered maroon/lip-shadow oval so cavity blends with real skin tones
    ctx.save();
    ctx.translate(w / 2, h / 2);
    ctx.scale(1, h / w);

    const outer = ctx.createRadialGradient(0, -4, w * 0.12, 0, 0, w * 0.48);
    outer.addColorStop(0, 'rgba(26, 7, 10, 1)');
    outer.addColorStop(0.55, 'rgba(42, 11, 16, 0.98)');
    outer.addColorStop(0.82, 'rgba(92, 34, 40, 0.92)');
    outer.addColorStop(1, 'rgba(92, 34, 40, 0)');
    ctx.fillStyle = outer;
    ctx.beginPath();
    ctx.arc(0, 0, w * 0.48, 0, Math.PI * 2);
    ctx.fill();

    // Inner deep shadow
    const inner = ctx.createRadialGradient(0, 8, w * 0.04, 0, 4, w * 0.36);
    inner.addColorStop(0, 'rgba(14, 3, 5, 0.95)');
    inner.addColorStop(1, 'rgba(30, 8, 12, 0)');
    ctx.fillStyle = inner;
    ctx.beginPath();
    ctx.arc(0, 4, w * 0.36, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  const tex = new THREE.CanvasTexture(cv);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createTongueTexture(): THREE.CanvasTexture {
  const w = 160;
  const h = 96;
  const cv = document.createElement('canvas');
  cv.width = w;
  cv.height = h;
  const ctx = cv.getContext('2d');
  if (ctx) {
    ctx.clearRect(0, 0, w, h);
    const grad = ctx.createRadialGradient(w / 2, h * 0.62, 6, w / 2, h * 0.62, w * 0.45);
    grad.addColorStop(0, 'rgba(186, 86, 92, 0.96)');
    grad.addColorStop(0.65, 'rgba(148, 58, 66, 0.92)');
    grad.addColorStop(1, 'rgba(110, 38, 46, 0)');
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.ellipse(w / 2, h * 0.66, w * 0.42, h * 0.42, 0, Math.PI, Math.PI * 2);
    ctx.lineTo(w * 0.92, h);
    ctx.lineTo(w * 0.08, h);
    ctx.closePath();
    ctx.fill();
  }
  const tex = new THREE.CanvasTexture(cv);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

export function createMouthRig(
  group: THREE.Group,
  frontMesh: THREE.Mesh,
  h: Head,
  pts: Pt[],
  aspect: number,
): MouthRig {
  const geo = frontMesh.geometry;
  const posAttr = geo.getAttribute('position') as THREE.BufferAttribute;
  const posArr = posAttr.array as Float32Array;
  const basePos = Float32Array.from(posArr);

  // Convert normalized MediaPipe landmark to 3D world space of the head mesh
  const toWorld = (p: Pt) => ({
    x: (p.x - 0.5) * aspect,
    y: -(p.y - 0.5),
  });

  const leftCorner = toWorld(pts[61] ?? pts[78]);
  const rightCorner = toWorld(pts[291] ?? pts[308]);
  const upperLip = toWorld(pts[13] ?? pts[0]);
  const lowerLip = toWorld(pts[14] ?? pts[17]);
  const noseBase = toWorld(pts[2] ?? pts[1]);
  const chin = toWorld(pts[152] ?? pts[17]);

  const mouthCenterX = (leftCorner.x + rightCorner.x) * 0.5;
  const mouthCenterY = (upperLip.y + lowerLip.y) * 0.5;
  const mouthWidth = Math.max(0.02, Math.hypot(rightCorner.x - leftCorner.x, rightCorner.y - leftCorner.y));
  const faceLowerHeight = Math.max(mouthWidth * 0.55, Math.abs(upperLip.y - chin.y));

  // Sample exact face z depth near mouth center and corners so inner cavity sits cleanly on the mesh
  const sampleZ = (wx: number, wy: number) => {
    const gx = Math.min(h.W - 1, Math.max(0, Math.round((wx / aspect + 0.5) * h.G)));
    const gy = Math.min(h.H - 1, Math.max(0, Math.round((-wy + 0.5) * h.Hg)));
    return h.zFront[gy * h.W + gx];
  };

  const zCenter = sampleZ(mouthCenterX, mouthCenterY);
  const zLeft = sampleZ(leftCorner.x, leftCorner.y);
  const zRight = sampleZ(rightCorner.x, rightCorner.y);
  const mouthTilt = Math.atan2(rightCorner.y - leftCorner.y, rightCorner.x - leftCorner.x);
  const mouthYaw = Math.atan2(zLeft - zRight, mouthWidth);

  // Measure upper & lower inner lip polyline y-centers to align mouth split gently
  const upperPts = UPPER_INNER.map((i) => toWorld(pts[i] ?? pts[13]));
  const lowerPts = LOWER_INNER.map((i) => toWorld(pts[i] ?? pts[14]));
  const avgY = (arr: Array<{y: number}>) => arr.reduce((s, p) => s + p.y, 0) / arr.length;
  const restOpenGap = Math.max(0, avgY(upperPts) - avgY(lowerPts));

  // Precompute ONLY vertices inside the mouth/jaw influence zone (fast per-frame update)
  const influenceX = mouthWidth * 1.15;
  const influenceUp = Math.max(mouthWidth * 0.34, Math.abs(noseBase.y - mouthCenterY) * 0.92);
  const influenceDown = Math.max(faceLowerHeight * 1.18, mouthWidth * 0.95);

  const affectedIdx: number[] = [];
  const wUpper: number[] = [];
  const wLower: number[] = [];
  const wCorner: number[] = [];
  const wJaw: number[] = [];
  const relXArr: number[] = [];

  for (let i = 0; i < posAttr.count; i++) {
    const x = basePos[i * 3];
    const y = basePos[i * 3 + 1];
    const dx = x - mouthCenterX;
    const dy = y - mouthCenterY;

    if (Math.abs(dx) > influenceX || dy > influenceUp || dy < -influenceDown) continue;

    // Horizontal Gaussian falloff around mouth width
    const nx = dx / (mouthWidth * 0.62);
    const hx = Math.exp(-nx * nx * 1.15);

    // Wide jaw horizontal falloff
    const jxNorm = dx / (mouthWidth * 0.88);
    const jx = Math.exp(-(jxNorm * jxNorm));

    // Upper lip raises slightly near lip line and locks firmly below the nose base
    const isUpper = dy >= 0;
    const upperDist = isUpper ? dy / influenceUp : 1;
    const upperWeight = isUpper ? hx * (1 - smoothstep(0.08, 0.95, upperDist)) : 0;

    // Lower lip drops strongest right under the mouth slit, smoothly pulling chin/jaw along
    const lowerDist = !isUpper ? -dy / influenceDown : 0;
    const lipLineFade = !isUpper ? Math.exp(-((lowerDist * 2.2) ** 2)) : 0;
    const lowerWeight = !isUpper ? hx * (0.35 + 0.65 * lipLineFade) * (1 - smoothstep(0.62, 1.0, lowerDist)) : 0;
    const jawWeight = !isUpper ? jx * smoothstep(0.06, 0.35, lowerDist) * (1 - smoothstep(0.7, 1.0, lowerDist)) : 0;

    // Corner pull weight (peaked around mouth corners)
    const cDist = Math.abs(Math.abs(dx) - mouthWidth * 0.45) / (mouthWidth * 0.42);
    const vyNorm = dy / (mouthWidth * 0.28);
    const vy = Math.exp(-(vyNorm * vyNorm));
    const cornerWeight = Math.exp(-cDist * cDist * 1.6) * vy;

    if (upperWeight < 0.008 && lowerWeight < 0.008 && jawWeight < 0.008 && cornerWeight < 0.008) {
      continue;
    }

    affectedIdx.push(i);
    wUpper.push(upperWeight);
    wLower.push(lowerWeight);
    wCorner.push(cornerWeight);
    wJaw.push(jawWeight);
    relXArr.push(dx);
  }

  // Create articulated 3D inner oral cavity + tongue (no teeth)
  const mouthInner = new THREE.Group();
  mouthInner.name = 'mouth-inner';
  mouthInner.position.set(mouthCenterX, mouthCenterY, zCenter + mouthWidth * 0.025);
  mouthInner.rotation.set(0, -mouthYaw * 0.45, mouthTilt);
  mouthInner.visible = false;

  const cavityTex = createOralCavityTexture();
  const tongueTex = createTongueTexture();

  const cavityGeo = new THREE.PlaneGeometry(mouthWidth * 0.96, mouthWidth * 0.56, 8, 4);
  // Subtle convex curve matching the front of the face
  const cPos = cavityGeo.getAttribute('position') as THREE.BufferAttribute;
  for (let i = 0; i < cPos.count; i++) {
    const px = cPos.getX(i) / (mouthWidth * 0.48);
    cPos.setZ(i, -px * px * mouthWidth * 0.06);
  }
  cavityGeo.computeVertexNormals();

  const cavityMat = new THREE.MeshBasicMaterial({
    map: cavityTex,
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    polygonOffset: true,
    polygonOffsetFactor: -2,
    polygonOffsetUnits: -2,
  });
  const cavityMesh = new THREE.Mesh(cavityGeo, cavityMat);
  cavityMesh.renderOrder = 2;
  mouthInner.add(cavityMesh);

  const tongueGeo = new THREE.PlaneGeometry(mouthWidth * 0.48, mouthWidth * 0.22, 4, 1);
  const tongueMat = new THREE.MeshBasicMaterial({
    map: tongueTex,
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    opacity: 0,
    polygonOffset: true,
    polygonOffsetFactor: -3,
    polygonOffsetUnits: -3,
  });
  const tongueMesh = new THREE.Mesh(tongueGeo, tongueMat);
  tongueMesh.position.set(0, -mouthWidth * 0.11, mouthWidth * 0.005);
  tongueMesh.renderOrder = 3;
  mouthInner.add(tongueMesh);

  group.add(mouthInner);

  // Smooth current state (mutated in-place, zero GC)
  const cur: VisemeState = {...NEUTRAL_VISEME};
  const baseGroupRotX = group.rotation.x;
  const baseGroupRotY = group.rotation.y;
  const baseGroupRotZ = group.rotation.z;
  const baseGroupPosY = group.position.y;

  function applyCurrent(intensity: number) {
    const k = Math.max(0.2, Math.min(1.6, intensity));
    const jawDrop = cur.jawOpen * mouthWidth * 0.3 * k;
    const upperRaise = cur.upperLipRaise * mouthWidth * 0.055 * k;
    const cornerSpread = cur.mouthWide * mouthWidth * 0.08 * k;
    const puckerZ = cur.mouthRound * mouthWidth * 0.09 * k;
    const lipPressClose = cur.lipPress * mouthWidth * 0.028 * k;

    for (let n = 0; n < affectedIdx.length; n++) {
      const i = affectedIdx[n];
      const bx = basePos[i * 3];
      const by = basePos[i * 3 + 1];
      const bz = basePos[i * 3 + 2];
      const dx = relXArr[n];
      const sign = dx >= 0 ? 1 : -1;

      const u = wUpper[n];
      const l = wLower[n];
      const c = wCorner[n];
      const j = wJaw[n];

      const outX = bx + sign * cornerSpread * c + sign * (-cur.mouthRound * mouthWidth * 0.045 * k) * (u + l * 0.65);
      const outY = by + upperRaise * u - lipPressClose * u - jawDrop * (l * 0.85 + j * 0.48) + lipPressClose * l * 0.55;
      const outZ = bz + puckerZ * (u * 0.8 + l * 0.9) - jawDrop * 0.14 * (l * 0.4 + j * 0.85);

      posArr[i * 3] = outX;
      posArr[i * 3 + 1] = outY;
      posArr[i * 3 + 2] = outZ;
    }
    posAttr.needsUpdate = true;

    // Update 3D inner oral cavity visibility & proportions
    const effectiveOpen = Math.max(0, cur.jawOpen * k - cur.lipPress * 0.45);
    if (effectiveOpen < 0.04 && restOpenGap < 0.002) {
      mouthInner.visible = false;
      return;
    }

    const scaleX = Math.max(0.42, 0.88 + cur.mouthWide * 0.18 * k - cur.mouthRound * 0.34 * k);
    const scaleY = Math.max(0.01, effectiveOpen * 0.86 + (restOpenGap / mouthWidth) * 0.35);

    mouthInner.visible = scaleY > 0.03;
    mouthInner.position.set(
      mouthCenterX,
      mouthCenterY + upperRaise * 0.35 - jawDrop * 0.38,
      zCenter + mouthWidth * 0.02 + puckerZ * 0.42,
    );
    mouthInner.scale.set(scaleX, scaleY, 1);

    // Reveal subtle tongue tip on alveolar/open sounds
    const tongueVis = clamp01(cur.tongueTip * 0.85 * Math.min(1, effectiveOpen * 2.4));
    tongueMat.opacity = tongueVis * 0.86;
    tongueMesh.visible = tongueVis > 0.02;
    tongueMesh.position.y = mouthWidth * (-0.12 + cur.tongueTip * 0.08);
  }

  return {
    update(target, dt, elapsed, intensity, speaking) {
      const lambda = speaking ? 18 : 11;
      cur.jawOpen = THREE.MathUtils.damp(cur.jawOpen, target.jawOpen, lambda, dt);
      cur.mouthWide = THREE.MathUtils.damp(cur.mouthWide, target.mouthWide, lambda, dt);
      cur.mouthRound = THREE.MathUtils.damp(cur.mouthRound, target.mouthRound, lambda, dt);
      cur.lipPress = THREE.MathUtils.damp(cur.lipPress, target.lipPress, lambda, dt);
      cur.upperLipRaise = THREE.MathUtils.damp(cur.upperLipRaise, target.upperLipRaise, lambda, dt);
      cur.tongueTip = THREE.MathUtils.damp(cur.tongueTip, target.tongueTip, lambda, dt);

      applyCurrent(intensity);

      // Gentle lifelike head micro-motion while speaking
      const targetRotX = speaking
        ? baseGroupRotX + Math.sin(elapsed * 4.2) * 0.018 * (0.4 + cur.jawOpen * 0.8) + cur.jawOpen * 0.012
        : baseGroupRotX;
      const targetRotY = speaking ? baseGroupRotY + Math.sin(elapsed * 2.3) * 0.022 : baseGroupRotY;
      const targetRotZ = speaking ? baseGroupRotZ + Math.sin(elapsed * 1.7 + 0.8) * 0.014 : baseGroupRotZ;
      const targetPosY = speaking ? baseGroupPosY + Math.sin(elapsed * 3.1) * 0.004 : baseGroupPosY;

      group.rotation.x = THREE.MathUtils.damp(group.rotation.x, targetRotX, 6, dt);
      group.rotation.y = THREE.MathUtils.damp(group.rotation.y, targetRotY, 5, dt);
      group.rotation.z = THREE.MathUtils.damp(group.rotation.z, targetRotZ, 5, dt);
      group.position.y = THREE.MathUtils.damp(group.position.y, targetPosY, 6, dt);
    },
    reset() {
      cur.jawOpen = 0;
      cur.mouthWide = 0;
      cur.mouthRound = 0;
      cur.lipPress = 0;
      cur.upperLipRaise = 0;
      cur.tongueTip = 0;
      posArr.set(basePos);
      posAttr.needsUpdate = true;
      mouthInner.visible = false;
      group.rotation.set(baseGroupRotX, baseGroupRotY, baseGroupRotZ);
      group.position.y = baseGroupPosY;
    },
    dispose() {
      cavityGeo.dispose();
      cavityMat.dispose();
      cavityTex.dispose();
      tongueGeo.dispose();
      tongueMat.dispose();
      tongueTex.dispose();
    },
  };
}
