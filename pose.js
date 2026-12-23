const VISION_CDN = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18';
const MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task';

const HEAD_INDICES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
const BODY_INDICES = [
  11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
  23, 24, 25, 26, 27, 28, 29, 30, 31, 32,
];

let landmarkerPromise = null;
let activeDelegate = 'GPU';

export function formatTime(sec) {
  const s = Math.max(0, Math.round(sec || 0));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')}`;
}

function parseTimestamp(token) {
  const clean = token.trim();
  if (!clean) return NaN;
  if (clean.includes(':')) {
    const parts = clean.split(':').map(Number);
    if (parts.some(Number.isNaN)) return NaN;
    if (parts.length === 2) return parts[0] * 60 + parts[1];
    if (parts.length === 3) return parts[0] * 3600 + parts[1] * 60 + parts[2];
    return NaN;
  }
  const n = Number(clean);
  return Number.isFinite(n) ? n : NaN;
}

export function parseClipRange(rangeStr, videoDuration) {
  const dur = Number.isFinite(videoDuration) && videoDuration > 0 ? videoDuration : 10;
  const fallback = { start: 0, end: Math.min(dur, 10) };
  if (!rangeStr || !rangeStr.trim()) return fallback;

  const parts = rangeStr.split(/[–—-]|to/i).map((p) => p.trim()).filter(Boolean);
  if (parts.length < 2) return fallback;

  let start = parseTimestamp(parts[0]);
  let end = parseTimestamp(parts[1]);
  if (Number.isNaN(start) || Number.isNaN(end)) return fallback;

  start = Math.max(0, Math.min(start, Math.max(0, dur - 0.25)));
  end = Math.max(start + 0.25, Math.min(end, dur));
  return { start, end };
}

export async function loadVideoMetadata(file) {
  const url = URL.createObjectURL(file);
  const video = document.createElement('video');
  video.muted = true;
  video.playsInline = true;
  video.preload = 'metadata';
  video.src = url;

  try {
    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error('Timed out reading video metadata')), 8000);
      video.onloadedmetadata = () => { clearTimeout(timer); resolve(); };
      video.onerror = () => { clearTimeout(timer); reject(new Error('Could not decode video file')); };
    });
    return {
      duration: Number.isFinite(video.duration) ? video.duration : 0,
      width: video.videoWidth || 0,
      height: video.videoHeight || 0,
    };
  } finally {
    video.removeAttribute('src');
    video.load();
    URL.revokeObjectURL(url);
  }
}

async function getLandmarker(onStatus) {
  if (landmarkerPromise) return landmarkerPromise;

  landmarkerPromise = (async () => {
    onStatus?.('Loading MediaPipe pose model…');
    const visionModule = await import(`${VISION_CDN}/vision_bundle.mjs`);
    const { FilesetResolver, PoseLandmarker } = visionModule;
    const wasmFileset = await FilesetResolver.forVisionTasks(`${VISION_CDN}/wasm`);

    const makeOptions = (delegate) => ({
      baseOptions: {
        modelAssetPath: MODEL_URL,
        delegate,
      },
      runningMode: 'IMAGE',
      numPoses: 4,
      minPoseDetectionConfidence: 0.42,
      minPosePresenceConfidence: 0.42,
      minTrackingConfidence: 0.42,
    });

    try {
      activeDelegate = 'GPU';
      return await PoseLandmarker.createFromOptions(wasmFileset, makeOptions('GPU'));
    } catch (gpuErr) {
      console.warn('MediaPipe GPU delegate unavailable, falling back to CPU:', gpuErr);
      activeDelegate = 'CPU';
      onStatus?.('Using CPU pose inference…');
      return await PoseLandmarker.createFromOptions(wasmFileset, makeOptions('CPU'));
    }
  })().catch((err) => {
    landmarkerPromise = null;
    throw err;
  });

  return landmarkerPromise;
}

function isInFrame(lm, margin = 0.015) {
  return lm && lm.x >= margin && lm.x <= 1 - margin && lm.y >= margin && lm.y <= 1 - margin;
}

function summarizePoseObservation(lm2d, lm3d) {
  // Compute 2D torso centroid & bounding box from visible body landmarks
  let minX = 1, minY = 1, maxX = 0, maxY = 0;
  let sumX = 0, sumY = 0, cnt = 0;
  let visibleBody = 0;
  let bodyVisSum = 0;

  for (const idx of BODY_INDICES) {
    const p = lm2d[idx];
    const vis = p?.visibility ?? 0;
    bodyVisSum += vis;
    if (isInFrame(p, 0.01) && vis >= 0.45) {
      visibleBody++;
      minX = Math.min(minX, p.x);
      maxX = Math.max(maxX, p.x);
      minY = Math.min(minY, p.y);
      maxY = Math.max(maxY, p.y);
      sumX += p.x;
      sumY += p.y;
      cnt++;
    }
  }

  // Fallback to torso anchor (shoulders + hips) if needed
  const torsoAnchors = [11, 12, 23, 24].map((i) => lm2d[i]).filter(Boolean);
  const cx = torsoAnchors.length
    ? torsoAnchors.reduce((a, b) => a + b.x, 0) / torsoAnchors.length
    : (cnt ? sumX / cnt : 0.5);
  const cy = torsoAnchors.length
    ? torsoAnchors.reduce((a, b) => a + b.y, 0) / torsoAnchors.length
    : (cnt ? sumY / cnt : 0.5);

  // Strict head visibility check: head landmarks (0..10) must be INSIDE frame AND confident
  let confirmedHeadCount = 0;
  let headVisMax = 0;
  for (const idx of HEAD_INDICES) {
    const p = lm2d[idx];
    const vis = p?.visibility ?? 0;
    if (isInFrame(p, 0.015) && vis >= 0.55) {
      confirmedHeadCount++;
      headVisMax = Math.max(headVisMax, vis);
      minX = Math.min(minX, p.x);
      maxX = Math.max(maxX, p.x);
      minY = Math.min(minY, p.y);
      maxY = Math.max(maxY, p.y);
    }
  }

  const headConfirmed = confirmedHeadCount >= 2;
  const meanBodyVis = bodyVisSum / BODY_INDICES.length;
  const torsoVis =
    ((lm2d[11]?.visibility ?? 0) +
      (lm2d[12]?.visibility ?? 0) +
      (lm2d[23]?.visibility ?? 0) +
      (lm2d[24]?.visibility ?? 0)) / 4;

  // Score for selecting the cleanest/best pose frame from the clip
  const frameScore = visibleBody * 0.6 + meanBodyVis * 8 + torsoVis * 6 + (headConfirmed ? 1.5 : 0);

  return {
    cx,
    cy,
    bbox: {
      minX: Math.max(0, minX - 0.04),
      minY: Math.max(0, minY - 0.04),
      maxX: Math.min(1, maxX + 0.04),
      maxY: Math.min(1, maxY + 0.04),
    },
    visibleBody,
    meanBodyVis,
    headConfirmed,
    confirmedHeadCount,
    headVisMax,
    frameScore,
    lm2d,
    lm3d,
  };
}

function classifyOrientation(lm3d) {
  if (!lm3d || lm3d.length < 25) return 'Front / slight turn';
  const dx = lm3d[11].x - lm3d[12].x;
  const dz = lm3d[11].z - lm3d[12].z;
  const absX = Math.abs(dx);
  const absZ = Math.abs(dz);

  // Check seated posture (knees close to hip vertical level)
  const hipY = (lm3d[23].y + lm3d[24].y) / 2;
  const kneeY = (lm3d[25].y + lm3d[26].y) / 2;
  const seated = Math.abs(kneeY - hipY) < 0.22 && ((lm3d[25].visibility ?? 0) > 0.4 || (lm3d[26].visibility ?? 0) > 0.4);

  let facing;
  if (absX < absZ * 0.85) {
    facing = 'Side profile';
  } else if (dx < 0) {
    facing = 'Rear view';
  } else if (absZ > absX * 0.38) {
    facing = 'Front / slight turn';
  } else {
    facing = 'Front facing';
  }

  return seated ? `${facing} · seated` : facing;
}

function buildVisibilityNotes(observedSet, headless) {
  const has = (indices) => indices.filter((i) => observedSet.has(i)).length;
  const torso = has([11, 12, 23, 24]);
  const arms = has([13, 14, 15, 16]);
  const legs = has([25, 26, 27, 28]);

  const parts = [];
  if (torso >= 3 && legs >= 3) parts.push('Full torso and legs visible');
  else if (torso >= 3 && legs >= 1) parts.push('Torso visible · lower legs partly occluded');
  else if (torso >= 3) parts.push('Upper body visible · lower body out of frame');
  else parts.push('Partial body visible');

  if (arms >= 3) parts.push('arms in frame');
  else if (arms >= 1) parts.push('arms partly occluded');
  else parts.push('arms occluded');

  if (headless) parts.push('head never appears in clip');
  return parts.join(' · ');
}

function cropThumbnail(sourceCanvas, bbox) {
  try {
    const sw = sourceCanvas.width;
    const sh = sourceCanvas.height;
    const x = Math.max(0, Math.floor(bbox.minX * sw));
    const y = Math.max(0, Math.floor(bbox.minY * sh));
    const w = Math.max(16, Math.min(sw - x, Math.ceil((bbox.maxX - bbox.minX) * sw)));
    const h = Math.max(16, Math.min(sh - y, Math.ceil((bbox.maxY - bbox.minY) * sh)));

    const thumb = document.createElement('canvas');
    thumb.width = 64;
    thumb.height = 64;
    const ctx = thumb.getContext('2d');
    ctx.fillStyle = '#171b17';
    ctx.fillRect(0, 0, 64, 64);

    // Center-fit crop while keeping aspect ratio
    const scale = Math.min(64 / w, 64 / h);
    const dw = w * scale;
    const dh = h * scale;
    ctx.drawImage(sourceCanvas, x, y, w, h, (64 - dw) / 2, (64 - dh) / 2, dw, dh);
    return thumb.toDataURL('image/jpeg', 0.72);
  } catch (_) {
    return null;
  }
}

async function seekVideo(video, targetTime) {
  const clamped = Math.max(0, Math.min(targetTime, Math.max(0, (video.duration || 0) - 0.05)));
  if (Math.abs(video.currentTime - clamped) < 0.015 && video.readyState >= 2) {
    return;
  }
  await new Promise((resolve) => {
    let settled = false;
    const done = () => {
      if (settled) return;
      settled = true;
      video.removeEventListener('seeked', done);
      clearTimeout(timer);
      resolve();
    };
    const timer = setTimeout(done, 2500);
    video.addEventListener('seeked', done, { once: true });
    video.currentTime = clamped;
  });
}

/**
 * Analyzes an uploaded video file entirely client-side with MediaPipe Pose Landmarker.
 * Returns a list of tracked people with real timestamps, visibility stats, head policy,
 * best detected 3D world landmarks, and thumbnails.
 */
export async function analyzeVideoFile(file, clipRangeStr = '', onProgress = null) {
  const landmarker = await getLandmarker((msg) => onProgress?.({ stage: 'model', percent: 5, message: msg }));

  const url = URL.createObjectURL(file);
  const video = document.createElement('video');
  video.muted = true;
  video.playsInline = true;
  video.preload = 'auto';
  video.src = url;

  try {
    onProgress?.({ stage: 'load', percent: 10, message: 'Decoding video stream…' });
    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error('Timed out loading video')), 12000);
      video.onloadeddata = () => { clearTimeout(timer); resolve(); };
      video.onerror = () => { clearTimeout(timer); reject(new Error('Unsupported or unreadable video format')); };
    });

    const duration = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 6;
    const { start, end } = parseClipRange(clipRangeStr, duration);
    const span = Math.max(0.25, end - start);

    // Sample ~3 FPS, bounded to 6..28 frames so browser scanning stays fast (~1–4s)
    const sampleCount = Math.max(6, Math.min(28, Math.round(span * 3)));
    const timestamps = [];
    for (let i = 0; i < sampleCount; i++) {
      const t = sampleCount === 1 ? start : start + (span * i) / (sampleCount - 1);
      timestamps.push(t);
    }

    // Offscreen canvas scaled to <= 640px wide for crisp, fast inference
    const vw = video.videoWidth || 640;
    const vh = video.videoHeight || 360;
    const scale = Math.min(1, 640 / Math.max(vw, vh));
    const cw = Math.max(160, Math.round(vw * scale));
    const ch = Math.max(120, Math.round(vh * scale));
    const canvas = document.createElement('canvas');
    canvas.width = cw;
    canvas.height = ch;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });

    const tracks = [];

    for (let i = 0; i < timestamps.length; i++) {
      const t = timestamps[i];
      await seekVideo(video, t);
      ctx.drawImage(video, 0, 0, cw, ch);

      const result = landmarker.detect(canvas);
      const poses2d = result.landmarks || [];
      const poses3d = result.worldLandmarks || [];

      const observations = [];
      for (let k = 0; k < poses2d.length; k++) {
        if (!poses3d[k] || poses3d[k].length < 33) continue;
        const obs = summarizePoseObservation(poses2d[k], poses3d[k]);
        if (obs.visibleBody >= 4) {
          observations.push(obs);
        }
      }

      // Greedy centroid matching to existing tracks
      const usedTrackIdx = new Set();
      for (const obs of observations) {
        let bestIdx = -1;
        let bestDist = 0.28;
        for (let ti = 0; ti < tracks.length; ti++) {
          if (usedTrackIdx.has(ti)) continue;
          const tr = tracks[ti];
          // Don't match tracks that vanished long ago
          if (i - tr.lastFrameIdx > 6) continue;
          const d = Math.hypot(tr.lastCx - obs.cx, tr.lastCy - obs.cy);
          if (d < bestDist) {
            bestDist = d;
            bestIdx = ti;
          }
        }

        if (bestIdx >= 0) {
          usedTrackIdx.add(bestIdx);
          const tr = tracks[bestIdx];
          tr.lastCx = obs.cx;
          tr.lastCy = obs.cy;
          tr.lastFrameIdx = i;
          tr.endTime = t;
          tr.frames.push({ time: t, obs });
          if (obs.frameScore > tr.bestScore) {
            tr.bestScore = obs.frameScore;
            tr.bestObs = obs;
            tr.bestTime = t;
            tr.thumbnail = cropThumbnail(canvas, obs.bbox);
          }
        } else {
          const newTrack = {
            startTime: t,
            endTime: t,
            lastCx: obs.cx,
            lastCy: obs.cy,
            lastFrameIdx: i,
            frames: [{ time: t, obs }],
            bestScore: obs.frameScore,
            bestObs: obs,
            bestTime: t,
            thumbnail: cropThumbnail(canvas, obs.bbox),
          };
          tracks.push(newTrack);
          usedTrackIdx.add(tracks.length - 1);
        }
      }

      const pct = 15 + Math.round(((i + 1) / timestamps.length) * 80);
      onProgress?.({
        stage: 'scan',
        percent: pct,
        message: `Scanning frame ${i + 1} / ${timestamps.length} (${formatTime(t)})…`,
      });
      // Yield to browser paint loop so progress UI updates smoothly
      await new Promise((r) => setTimeout(r, 0));
    }

    // Filter out tiny 1-frame flickers if we have multi-frame tracks
    const multiFrameTracks = tracks.filter((tr) => tr.frames.length >= 2);
    const chosenTracks = (multiFrameTracks.length ? multiFrameTracks : tracks)
      .sort((a, b) => b.frames.length - a.frames.length || b.bestScore - a.bestScore)
      .slice(0, 6);

    const people = chosenTracks.map((tr, idx) => {
      const observedBody = new Set();
      let visSum = 0;
      let confirmedHeadFrames = 0;
      let maxHeadCount = 0;

      for (const { obs } of tr.frames) {
        visSum += obs.meanBodyVis;
        if (obs.headConfirmed) confirmedHeadFrames++;
        maxHeadCount = Math.max(maxHeadCount, obs.confirmedHeadCount);
        for (const bi of BODY_INDICES) {
          const lm = obs.lm2d[bi];
          if (isInFrame(lm, 0.01) && (lm?.visibility ?? 0) >= 0.45) {
            observedBody.add(bi);
          }
        }
      }

      const frameCount = tr.frames.length;
      const meanVis = visSum / frameCount;
      const coveragePct = Math.round((observedBody.size / BODY_INDICES.length) * 100);
      const headRatio = confirmedHeadFrames / frameCount;

      // Core Formtrace policy: if head never clearly appeared inside frame, keep it headless
      const headless = confirmedHeadFrames === 0;
      const headLabel = headless
        ? 'Not in clip'
        : headRatio >= 0.45 && maxHeadCount >= 5
          ? 'Visible'
          : 'Partially visible';

      const quality =
        coveragePct >= 72 && meanVis >= 0.65 && frameCount >= 3
          ? 'High'
          : coveragePct >= 45 && meanVis >= 0.48
            ? 'Moderate'
            : 'Low';

      const orientation = classifyOrientation(tr.bestObs.lm3d);
      const notes = buildVisibilityNotes(observedBody, headless);

      // Copy best frame's 3D world landmarks with per-landmark visibility attached
      const worldLandmarks = tr.bestObs.lm3d.map((lm, li) => ({
        x: lm.x,
        y: lm.y,
        z: lm.z,
        visibility: tr.bestObs.lm2d[li]?.visibility ?? lm.visibility ?? 0.5,
      }));

      return {
        id: `person-${idx + 1}`,
        name: `Person ${String(idx + 1).padStart(2, '0')}`,
        time: `${formatTime(tr.startTime)}–${formatTime(tr.endTime)}`,
        bestTime: formatTime(tr.bestTime),
        coverage: `${coveragePct}%`,
        coveragePct,
        head: headLabel,
        pose: orientation,
        quality,
        notes,
        headless,
        isSample: false,
        framesDetected: frameCount,
        totalSampled: timestamps.length,
        thumbnail: tr.thumbnail,
        worldLandmarks,
      };
    });

    onProgress?.({ stage: 'done', percent: 100, message: 'Analysis complete' });
    return {
      people,
      meta: {
        duration,
        clipStart: start,
        clipEnd: end,
        framesSampled: timestamps.length,
        delegate: activeDelegate,
      },
    };
  } finally {
    video.removeAttribute('src');
    video.load();
    URL.revokeObjectURL(url);
  }
}
