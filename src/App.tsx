import {useCallback, useEffect, useRef, useState} from 'react';
import * as THREE from 'three';
import {OrbitControls} from 'three/examples/jsm/controls/OrbitControls.js';
import {GLTFExporter} from 'three/examples/jsm/exporters/GLTFExporter.js';
import {FaceLandmarker, FilesetResolver, ImageSegmenter} from '@mediapipe/tasks-vision';
import Delaunator from 'delaunator';
import {computeHead, backPixels, HAIR, SKIN, FACE} from './head';
import {
  buildSpeechTimeline,
  findWordIndexByChar,
  isPersianVoice,
  NEUTRAL_VISEME,
  sampleTimeline,
  sortVoicesForPersian,
  type SpeechTimeline,
} from './lipsync';
import {createMouthRig, type MouthRig} from './mouthRig';
import ChatPanel from './ChatPanel';
import {
  DEFAULT_NEURAL_VOICE_ID,
  isNeuralVoiceCached,
  PERSIAN_NEURAL_VOICES,
  synthesizePersianSpeech,
  type TtsProgress,
} from './persianTts';
import {Upload, Download, Box, Loader2, Play, Square, Volume2, VolumeX, Sparkles, MessageSquare} from 'lucide-react';

type SpeechMode = 'neural' | 'browser' | 'silent';

const DEFAULT_PERSIAN_TEXT =
  'سلام! من آواتار سه‌بعدی شما هستم و می‌توانم همزمان با صحبت کردن، مطابق با کلمات فارسی لب بزنم.';

const WASM = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/wasm';
const MODEL =
  'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

let filesetPromise: ReturnType<typeof FilesetResolver.forVisionTasks> | null = null;
const getVisionFileset = () =>
  (filesetPromise ??= FilesetResolver.forVisionTasks(WASM).catch((err) => {
    filesetPromise = null;
    throw err;
  }));

let landmarkerPromise: Promise<FaceLandmarker> | null = null;
const getLandmarker = () =>
  (landmarkerPromise ??= getVisionFileset()
    .then((fs) =>
      FaceLandmarker.createFromOptions(fs, {
        baseOptions: {modelAssetPath: MODEL},
        runningMode: 'IMAGE',
        numFaces: 2,
      }),
    )
    .catch((err) => {
      landmarkerPromise = null;
      throw err;
    }));

const SEG_MODEL =
  'https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite';
let segmenterPromise: Promise<ImageSegmenter> | null = null;
const getSegmenter = () =>
  (segmenterPromise ??= getVisionFileset()
    .then((fs) =>
      ImageSegmenter.createFromOptions(fs, {
        baseOptions: {modelAssetPath: SEG_MODEL},
        runningMode: 'IMAGE',
        outputCategoryMask: true,
        outputConfidenceMasks: false,
      }),
    )
    .catch((err) => {
      segmenterPromise = null;
      throw err;
    }));

function disposeObject3D(root: THREE.Object3D) {
  root.traverse((obj) => {
    if (obj instanceof THREE.Mesh) {
      obj.geometry.dispose();
      const materials = Array.isArray(obj.material) ? obj.material : [obj.material];
      for (const material of materials) {
        if ('map' in material && material.map instanceof THREE.Texture) {
          material.map.dispose();
        }
        material.dispose();
      }
    }
  });
}

// بافت جلوی سر: عکس با شفافیت فقط روی ناحیه‌ی سر. همزمان میانگین رنگ مو را برمی‌گرداند.
function headTexture(img: HTMLImageElement, mask: Uint8Array, mw: number, mh: number, h: ReturnType<typeof computeHead>) {
  const imgWidth = img.naturalWidth || img.width;
  const imgHeight = img.naturalHeight || img.height;
  const k = Math.min(1, 1024 / Math.max(imgWidth, imgHeight));
  const cw = Math.max(1, Math.round(imgWidth * k)), ch = Math.max(1, Math.round(imgHeight * k));
  const cv = document.createElement('canvas');
  cv.width = cw; cv.height = ch;
  const ctx = cv.getContext('2d');
  if (!ctx) throw new Error('ساخت بافت تصویر با خطا مواجه شد.');
  ctx.drawImage(img, 0, 0, cw, ch);
  const data = ctx.getImageData(0, 0, cw, ch);
  let r = 0, g = 0, b = 0, n = 0, sr = 0, sg = 0, sb = 0, sn = 0;
  for (let y = 0; y < ch; y++)
    for (let x = 0; x < cw; x++) {
      const c = mask[Math.floor((y * mh) / ch) * mw + Math.floor((x * mw) / cw)];
      const ci = Math.min(h.Hg - 1, Math.floor((y / ch) * h.Hg)) * h.G + Math.min(h.G - 1, Math.floor((x / cw) * h.G));
      const i = (y * cw + x) * 4;
      const on = h.allC[ci] || h.hullC[ci] || h.addC[ci] || (h.anyC[ci] && (c === HAIR || c === SKIN || c === FACE));
      data.data[i + 3] = on ? 255 : 0;
      if (on && c === FACE) { sr += data.data[i]; sg += data.data[i + 1]; sb += data.data[i + 2]; sn++; }
      if (on && c === HAIR) { r += data.data[i]; g += data.data[i + 1]; b += data.data[i + 2]; n++; }
    }
  // پدینگ رنگ در پیکسل‌های شفاف تا حاشیه‌ی خاکستری پس‌زمینه روی لبه‌ها دیده نشود
  const pr = n ? r / n : 58, pg = n ? g / n : 47, pb = n ? b / n : 42;
  // پیکسل‌های نزدیک لبه‌ی بیرونی (آلوده به رنگ پس‌زمینه) را به رنگ مو نزدیک می‌کنیم
  const al = (x: number, y: number) => (x < 0 || y < 0 || x >= cw || y >= ch ? 255 : data.data[(y * cw + x) * 4 + 3]);
  const near: number[] = [];
  for (let y = 0; y < ch; y++)
    for (let x = 0; x < cw; x++)
      if (al(x, y) && (!al(x - 4, y) || !al(x + 4, y) || !al(x, y - 4) || !al(x, y + 4) || !al(x - 3, y - 3) || !al(x + 3, y - 3) || !al(x - 3, y + 3) || !al(x + 3, y + 3))) {
        const ci = Math.min(h.Hg - 1, Math.floor((y / ch) * h.Hg)) * h.G + Math.min(h.G - 1, Math.floor((x / cw) * h.G));
        if (!h.hullC[ci]) near.push((y * cw + x) * 4);
      }
  for (const i of near) {
    data.data[i] = data.data[i] * 0.3 + pr * 0.7;
    data.data[i + 1] = data.data[i + 1] * 0.3 + pg * 0.7;
    data.data[i + 2] = data.data[i + 2] * 0.3 + pb * 0.7;
  }
  for (let i = 0; i < data.data.length; i += 4) if (!data.data[i + 3]) { data.data[i] = pr; data.data[i + 1] = pg; data.data[i + 2] = pb; }
  const bc = document.createElement('canvas');
  bc.width = cw; bc.height = ch;
  const backCtx = bc.getContext('2d');
  if (!backCtx) throw new Error('ساخت بافت پشت سر با خطا مواجه شد.');
  const back = backPixels(data.data, cw, ch, (x, y) => mask[Math.floor((y * mh) / ch) * mw + Math.floor((x * mw) / cw)], h);
  backCtx.putImageData(new ImageData(back, cw, ch), 0, 0);
  const backTex = new THREE.CanvasTexture(bc);
  backTex.colorSpace = THREE.SRGBColorSpace;
  ctx.putImageData(data, 0, 0);
  const tex = new THREE.CanvasTexture(cv);
  tex.colorSpace = THREE.SRGBColorSpace;
  const color = n ? new THREE.Color(`rgb(${Math.round(r / n)},${Math.round(g / n)},${Math.round(b / n)})`) : new THREE.Color(0x3a2f2a);
  const skin = sn ? new THREE.Color(`rgb(${Math.round(sr / sn)},${Math.round(sg / sn)},${Math.round(sb / sn)})`) : color.clone();
  return {tex, backTex, color, skin};
}

function surface(h: ReturnType<typeof computeHead>, aspect: number, z: Float32Array, cells: Uint8Array, mat: THREE.Material, tint?: (y: number) => THREE.Color) {
  const {G, Hg, W, H} = h;
  const pos = new Float32Array(W * H * 3), uv = new Float32Array(W * H * 2);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      pos.set([(x / G - 0.5) * aspect, -(y / Hg - 0.5), z[i]], i * 3);
      uv.set([x / G, 1 - y / Hg], i * 2);
    }
  const geo = new THREE.BufferGeometry();
  if (tint) {
    const col = new Float32Array(W * H * 3);
    for (let y = 0; y < H; y++) { const c = tint(y); for (let x = 0; x < W; x++) col.set([c.r, c.g, c.b], (y * W + x) * 3); }
    geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
  }
  const idx: number[] = [];
  for (let y = 0; y < Hg; y++)
    for (let x = 0; x < G; x++)
      if (cells[y * G + x]) { const a = y * W + x; idx.push(a, a + W, a + 1, a + 1, a + W, a + W + 1); }
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  geo.setIndex(idx);
  geo.computeVertexNormals();
  return new THREE.Mesh(geo, mat);
}

const loadImage = (src: string) =>
  new Promise<HTMLImageElement>((res, rej) => {
    const img = new Image();
    img.onload = () => res(img);
    img.onerror = () => rej(new Error('عکس باز نشد'));
    img.src = src;
  });

export default function App() {
  const box = useRef<HTMLDivElement>(null);
  const three = useRef<{
    scene: THREE.Scene;
    renderer: THREE.WebGLRenderer;
    camera: THREE.PerspectiveCamera;
    controls: OrbitControls;
    mesh?: THREE.Object3D;
    mouthRig?: MouthRig;
  } | null>(null);
  const speechRef = useRef<{
    active: boolean;
    timeline: SpeechTimeline | null;
    elapsed: number;
    useAudio: boolean;
    mode: SpeechMode;
    intensity: number;
    lastWordIndex: number;
    bufferSource: AudioBufferSourceNode | null;
    bufferStartTime: number;
    audioDuration: number;
    analyser: AnalyserNode | null;
    energyBuf: Float32Array<ArrayBuffer> | null;
  }>({
    active: false,
    timeline: null,
    elapsed: 0,
    useAudio: true,
    mode: 'neural',
    intensity: 1,
    lastWordIndex: -1,
    bufferSource: null,
    bufferStartTime: 0,
    audioDuration: 0,
    analyser: null,
    energyBuf: null,
  });
  const audioCtxRef = useRef<AudioContext | null>(null);
  const ttsJobRef = useRef(0);
  const cachedAudioRef = useRef<{key: string; blob: Blob; duration: number} | null>(null);
  const utteranceRef = useRef<SpeechSynthesisUtterance | null>(null);
  const speechTimerRef = useRef<number | null>(null);
  const keepaliveRef = useRef<number | null>(null);
  const endResolversRef = useRef<(() => void)[]>([]);

  const [status, setStatus] = useState('');
  const [error, setError] = useState('');
  const [ready, setReady] = useState(false);
  const [busy, setBusy] = useState(false);

  const [speechText, setSpeechText] = useState(DEFAULT_PERSIAN_TEXT);
  const [speechMode, setSpeechMode] = useState<SpeechMode>('neural');
  const [neuralVoiceId, setNeuralVoiceId] = useState(DEFAULT_NEURAL_VOICE_ID);
  const [neuralCached, setNeuralCached] = useState(false);
  const [ttsProgress, setTtsProgress] = useState<TtsProgress | null>(null);
  const [ttsBusy, setTtsBusy] = useState(false);

  const [voices, setVoices] = useState<SpeechSynthesisVoice[]>([]);
  const [selectedVoiceURI, setSelectedVoiceURI] = useState('');
  const [rate, setRate] = useState(0.95);
  const [lipIntensity, setLipIntensity] = useState(1.0);
  const [speaking, setSpeaking] = useState(false);
  const [speechWords, setSpeechWords] = useState<string[]>([]);
  const [activeWordIndex, setActiveWordIndex] = useState(-1);
  const [speechNotice, setSpeechNotice] = useState('');
  const [tab, setTab] = useState<'talk' | 'chat'>('talk');

  const supportsSpeech = typeof window !== 'undefined' && 'speechSynthesis' in window;
  const hasPersianVoice = voices.some((v) => isPersianVoice(v));

  useEffect(() => {
    speechRef.current.intensity = lipIntensity;
  }, [lipIntensity]);

  useEffect(() => {
    let alive = true;
    void isNeuralVoiceCached(neuralVoiceId).then((cached) => {
      if (alive) setNeuralCached(cached);
    });
    return () => {
      alive = false;
    };
  }, [neuralVoiceId]);

  // Load browser speech synthesis voices (optional fallback mode)
  useEffect(() => {
    if (!supportsSpeech) return;
    const synth = window.speechSynthesis;
    const loadVoices = () => {
      const sorted = sortVoicesForPersian(synth.getVoices());
      setVoices(sorted);
      setSelectedVoiceURI((prev) => {
        if (prev && sorted.some((v) => v.voiceURI === prev)) return prev;
        const bestFa = sorted.find((v) => isPersianVoice(v));
        return bestFa?.voiceURI ?? '';
      });
    };
    loadVoices();
    synth.addEventListener('voiceschanged', loadVoices);
    return () => {
      synth.removeEventListener('voiceschanged', loadVoices);
      synth.cancel();
    };
  }, [supportsSpeech]);

  const stopSpeaking = () => {
    ttsJobRef.current += 1;
    if (speechTimerRef.current !== null) {
      window.clearTimeout(speechTimerRef.current);
      speechTimerRef.current = null;
    }
    if (keepaliveRef.current !== null) {
      window.clearInterval(keepaliveRef.current);
      keepaliveRef.current = null;
    }
    utteranceRef.current = null;

    const s = speechRef.current;
    s.active = false;
    s.timeline = null;
    s.elapsed = 0;
    s.lastWordIndex = -1;
    s.audioDuration = 0;
    s.bufferStartTime = 0;
    if (s.bufferSource) {
      s.bufferSource.onended = null;
      try {
        s.bufferSource.stop();
      } catch {
        // Ignore if already stopped
      }
      try {
        s.bufferSource.disconnect();
      } catch {
        // Ignore
      }
      s.bufferSource = null;
    }
    s.analyser = null;
    if (supportsSpeech && (window.speechSynthesis.speaking || window.speechSynthesis.pending)) {
      window.speechSynthesis.cancel();
    }
    setTtsBusy(false);
    setTtsProgress(null);
    setSpeaking(false);
    setActiveWordIndex(-1);
    // هر کسی منتظر پایان گفتار بود (مثلاً چت) آزاد شود
    endResolversRef.current.splice(0).forEach((r) => r());
  };

  useEffect(() => {
    return () => {
      stopSpeaking();
      const ctx = audioCtxRef.current;
      audioCtxRef.current = null;
      if (ctx) {
        void ctx.close().catch(() => {});
      }
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    const el = box.current!;
    const width = el.clientWidth || 1;
    const height = el.clientHeight || 1;
    const renderer = new THREE.WebGLRenderer({antialias: true, preserveDrawingBuffer: true, alpha: true});
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    el.appendChild(renderer.domElement);
    const scene = new THREE.Scene();
    scene.add(new THREE.AmbientLight(0xffffff, 1.6));
    const sun = new THREE.DirectionalLight(0xffffff, 1.5);
    sun.position.set(1, 2, 4);
    scene.add(sun);
    const camera = new THREE.PerspectiveCamera(30, width / height, 0.01, 100);
    camera.position.set(0, 0, 3);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.enablePan = false;
    controls.minAzimuthAngle = -Infinity;
    controls.maxAzimuthAngle = Infinity;
    three.current = {scene, renderer, camera, controls};

    const resize = () => {
      const nextWidth = el.clientWidth;
      const nextHeight = el.clientHeight;
      if (!nextWidth || !nextHeight) return;
      camera.aspect = nextWidth / nextHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(nextWidth, nextHeight);
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    };
    const resizeObserver = new ResizeObserver(resize);
    resizeObserver.observe(el);

    const clock = new THREE.Clock();
    let raf = 0;
    const modulatedTarget = {...NEUTRAL_VISEME};
    const loop = () => {
      const dt = Math.min(clock.getDelta(), 0.05);
      const elapsedTotal = clock.elapsedTime;
      const s = speechRef.current;
      const rig = three.current?.mouthRig;

      if (s.active && s.timeline) {
        let sampleTime: number;
        let energyBoost = 1;

        if (s.mode === 'neural' && s.bufferSource && s.audioDuration > 0 && audioCtxRef.current) {
          const curTime = Math.max(0, audioCtxRef.current.currentTime - s.bufferStartTime);
          sampleTime = (curTime / s.audioDuration) * s.timeline.totalDuration;
          if (s.analyser && s.energyBuf) {
            s.analyser.getFloatTimeDomainData(s.energyBuf);
            let sumSq = 0;
            for (let i = 0; i < s.energyBuf.length; i++) {
              const v = s.energyBuf[i];
              sumSq += v * v;
            }
            const rms = Math.sqrt(sumSq / s.energyBuf.length);
            const env = Math.max(0, Math.min(1, (rms - 0.01) * 7.2));
            energyBoost = 0.12 + 0.98 * env;
          }
        } else {
          s.elapsed += dt;
          sampleTime = s.elapsed;
        }

        const sample = sampleTimeline(s.timeline, sampleTime);
        if (sample.wordIndex !== s.lastWordIndex) {
          s.lastWordIndex = sample.wordIndex;
          setActiveWordIndex(sample.wordIndex);
        }

        if (s.mode === 'neural' && s.analyser) {
          modulatedTarget.jawOpen = Math.max(0, Math.min(1, sample.target.jawOpen * energyBoost + (energyBoost - 0.25) * 0.28));
          modulatedTarget.mouthWide = sample.target.mouthWide * (0.4 + 0.6 * energyBoost);
          modulatedTarget.mouthRound = sample.target.mouthRound * (0.45 + 0.55 * energyBoost);
          modulatedTarget.lipPress = energyBoost < 0.24 ? Math.max(sample.target.lipPress, 0.22) : sample.target.lipPress;
          modulatedTarget.upperLipRaise = sample.target.upperLipRaise * energyBoost;
          modulatedTarget.tongueTip = sample.target.tongueTip * energyBoost;
          rig?.update(modulatedTarget, dt, elapsedTotal, s.intensity, energyBoost > 0.16);
        } else {
          rig?.update(sample.target, dt, elapsedTotal, s.intensity, true);
        }

        // In silent preview mode, stop automatically at the end of the timeline
        if (!s.useAudio && s.elapsed >= s.timeline.totalDuration + 0.15) {
          s.active = false;
          s.timeline = null;
          s.lastWordIndex = -1;
          setSpeaking(false);
          setActiveWordIndex(-1);
          endResolversRef.current.splice(0).forEach((r) => r());
        }
      } else {
        rig?.update(NEUTRAL_VISEME, dt, elapsedTotal, s.intensity, false);
      }

      controls.update();
      renderer.render(scene, camera);
      raf = requestAnimationFrame(loop);
    };
    loop();
    return () => {
      cancelAnimationFrame(raf);
      resizeObserver.disconnect();
      controls.dispose();
      const current = three.current;
      current?.mouthRig?.dispose();
      if (current?.mesh) {
        scene.remove(current.mesh);
        disposeObject3D(current.mesh);
      }
      three.current = null;
      renderer.dispose();
      if (el.contains(renderer.domElement)) {
        el.removeChild(renderer.domElement);
      }
    };
  }, []);

  async function onFile(file?: File) {
    if (!file) return;
    stopSpeaking();
    setError('');
    setSpeechNotice('');
    setReady(false);
    setBusy(true);
    const url = URL.createObjectURL(file);
    try {
      setStatus('در حال بارگذاری مدل تشخیص چهره...');
      const [img, lm] = await Promise.all([loadImage(url), getLandmarker()]);
      setStatus('در حال تحلیل چهره...');
      const res = lm.detect(img);
      if (res.faceLandmarks.length === 0) throw new Error('چهره‌ای پیدا نشد. یک عکس واضح و روبه‌رو انتخاب کن.');
      if (res.faceLandmarks.length > 1) throw new Error('بیشتر از یک چهره پیدا شد. عکسی با یک نفر انتخاب کن.');
      setStatus('در حال تشخیص مو...');
      const seg = (await getSegmenter()).segment(img);
      let mask: Uint8Array;
      let mw: number;
      let mh: number;
      try {
        const cm = seg.categoryMask;
        if (!cm) throw new Error('ماسک تشخیص مو دریافت نشد.');
        mask = cm.getAsUint8Array().slice();
        mw = cm.width;
        mh = cm.height;
      } finally {
        seg.close();
      }

      setStatus('در حال ساخت مدل سه‌بعدی...');
      const pts = res.faceLandmarks[0];
      const imgWidth = img.naturalWidth || img.width;
      const imgHeight = img.naturalHeight || img.height;
      const aspect = imgWidth / imgHeight;
      const flat = new Float64Array(pts.length * 2);
      pts.forEach((p, i) => flat.set([p.x, p.y], i * 2));
      const h = computeHead(mask, mw, mh, pts, new Delaunator(flat).triangles, aspect);
      const {tex, backTex} = headTexture(img, mask, mw, mh, h);
      const group = new THREE.Group();
      group.name = 'avatar';
      const front = surface(h, aspect, h.zFront, h.anyC, new THREE.MeshBasicMaterial({map: tex, alphaTest: 0.5, side: THREE.DoubleSide}));
      front.name = 'head-front';
      const back = surface(h, aspect, h.zBack, h.anyC, new THREE.MeshBasicMaterial({map: backTex, side: THREE.DoubleSide}));
      back.name = 'head-back';
      const under = surface(h, aspect, h.zUnder, h.anyC, new THREE.MeshBasicMaterial({map: backTex, side: THREE.DoubleSide}));
      under.name = 'head-under';
      group.add(under, front, back);
      const mouthRig = createMouthRig(group, front, h, pts, aspect);
      const bb = new THREE.Box3();
      for (let y = 0; y < h.H; y++)
        for (let x = 0; x < h.W; x++)
          if (h.region[y * h.W + x]) bb.expandByPoint(new THREE.Vector3((x / h.G - 0.5) * aspect, -(y / h.Hg - 0.5), 0));

      const t = three.current;
      if (!t) {
        mouthRig.dispose();
        disposeObject3D(group);
        return;
      }
      t.mouthRig?.dispose();
      if (t.mesh) {
        t.scene.remove(t.mesh);
        disposeObject3D(t.mesh);
      }
      t.scene.add(group);
      t.mesh = group;
      t.mouthRig = mouthRig;
      const ctr = bb.getCenter(new THREE.Vector3()), size = bb.getSize(new THREE.Vector3());
      const d = (Math.max(size.x, size.y) / (2 * Math.tan(THREE.MathUtils.degToRad(15)))) * 1.3;
      t.camera.position.set(ctr.x, ctr.y, d);
      t.controls.target.set(ctr.x, ctr.y, 0);
      t.controls.update();
      setReady(true);
      setStatus('');
    } catch (e) {
      setError(e instanceof Error ? e.message : 'خطایی رخ داد');
      setStatus('');
    } finally {
      URL.revokeObjectURL(url);
      setBusy(false);
      // عکس فقط داخل مرورگر پردازش می‌شود و جایی ارسال نمی‌شود
    }
  }

  const startSpeaking = async (overrideMode?: SpeechMode, textOverride?: string) => {
    const mode = overrideMode ?? speechMode;
    if (overrideMode) setSpeechMode(overrideMode);

    const cleanText = (textOverride ?? speechText).trim();
    if (!cleanText) {
      setSpeechNotice('لطفاً ابتدا یک متن فارسی وارد کنید.');
      return;
    }

    const hadBrowserSpeech = supportsSpeech && (window.speechSynthesis.speaking || window.speechSynthesis.pending);
    stopSpeaking();
    setSpeechNotice('');

    const jobId = ttsJobRef.current;
    const timeline = buildSpeechTimeline(cleanText, mode === 'neural' ? 1 : rate);
    setSpeechWords(timeline.words.map((w) => w.text));
    setActiveWordIndex(0);

    // Mode 1: Free client-side Persian Neural Voice (Piper ONNX + WASM, zero token / zero API key)
    if (mode === 'neural') {
      // Unlock AudioContext SYNCHRONOUSLY inside the user click handler BEFORE any async await
      // so iframes and mobile browsers allow audio playback even after first-time model download.
      const AudioCtx = window.AudioContext || (window as unknown as {webkitAudioContext?: typeof AudioContext}).webkitAudioContext;
      if (!AudioCtx) {
        setSpeechNotice('مرورگر شما از پخش صوتی Web Audio پشتیبانی نمی‌کند.');
        return;
      }
      if (!audioCtxRef.current || audioCtxRef.current.state === 'closed') {
        audioCtxRef.current = new AudioCtx();
      }
      const ctx = audioCtxRef.current;
      if (ctx.state === 'suspended') {
        void ctx.resume().catch(() => {});
      }

      const rateKey = rate.toFixed(2);
      const cacheKey = `${neuralVoiceId}::${rateKey}::${cleanText}`;
      setTtsBusy(true);
      try {
        let wavBlob: Blob;
        let duration: number;

        if (cachedAudioRef.current?.key === cacheKey) {
          wavBlob = cachedAudioRef.current.blob;
          duration = cachedAudioRef.current.duration;
        } else {
          const result = await synthesizePersianSpeech(
            cleanText,
            neuralVoiceId,
            (p) => {
              if (ttsJobRef.current === jobId) {
                setTtsProgress(p);
              }
            },
            rate,
          );
          if (ttsJobRef.current !== jobId) return;
          wavBlob = result.blob;
          duration = result.duration;
          cachedAudioRef.current = {key: cacheKey, blob: wavBlob, duration};
          setNeuralCached(true);
        }

        if (ttsJobRef.current !== jobId) return;

        if (ctx.state === 'suspended') {
          await ctx.resume();
        }
        const wavBytes = await wavBlob.arrayBuffer();
        const audioBuffer = await ctx.decodeAudioData(wavBytes.slice(0));
        if (ttsJobRef.current !== jobId) return;

        const source = ctx.createBufferSource();
        source.buffer = audioBuffer;
        const analyser = ctx.createAnalyser();
        analyser.fftSize = 512;
        analyser.smoothingTimeConstant = 0.42;
        source.connect(analyser);
        analyser.connect(ctx.destination);
        const energyBuf = new Float32Array(new ArrayBuffer(analyser.fftSize * 4));

        source.onended = () => {
          if (ttsJobRef.current !== jobId) return;
          stopSpeaking();
        };

        const startAt = ctx.currentTime;
        speechRef.current = {
          ...speechRef.current,
          active: true,
          timeline,
          elapsed: 0,
          useAudio: true,
          mode: 'neural',
          intensity: lipIntensity,
          lastWordIndex: 0,
          bufferSource: source,
          bufferStartTime: startAt,
          audioDuration: audioBuffer.duration || duration,
          analyser,
          energyBuf,
        };

        setTtsBusy(false);
        setTtsProgress(null);
        setSpeaking(true);
        source.start(0);
      } catch (err) {
        if (ttsJobRef.current !== jobId) return;
        setTtsBusy(false);
        setTtsProgress(null);
        const msg = err instanceof Error ? err.message : 'تولید صدای فارسی ناموفق بود.';
        setSpeechNotice(`${msg} می‌توانید دوباره تلاش کنید یا به «بی‌صدا» بروید.`);
      }
      return;
    }

    // Mode 2: Silent visual lip-sync
    if (mode === 'silent' || !supportsSpeech) {
      speechRef.current = {
        ...speechRef.current,
        active: true,
        timeline,
        elapsed: 0,
        useAudio: false,
        mode: 'silent',
        intensity: lipIntensity,
        lastWordIndex: 0,
        bufferSource: null,
        bufferStartTime: 0,
        audioDuration: 0,
        analyser: null,
      };
      setSpeaking(true);
      if (mode === 'browser' && !supportsSpeech) {
        setSpeechNotice('مرورگر شما از صدای سیستم پشتیبانی نمی‌کند؛ حالت «صدای فارسی» را انتخاب کنید.');
      }
      return;
    }

    // Mode 3: System/Browser Web Speech API (requires fa-IR voice installed in OS/browser)
    const chosenVoice = voices.find((v) => v.voiceURI === selectedVoiceURI) ?? voices.find((v) => isPersianVoice(v)) ?? null;
    const synth = window.speechSynthesis;
    const utterance = new SpeechSynthesisUtterance(cleanText);
    utterance.lang = chosenVoice?.lang || 'fa-IR';
    if (chosenVoice) utterance.voice = chosenVoice;
    utterance.rate = rate;
    utterance.pitch = 1.0;
    // Retain a strong ref so Chromium's GC does not drop onend/onboundary mid-utterance
    utteranceRef.current = utterance;

    if (!chosenVoice || !isPersianVoice(chosenVoice)) {
      setSpeechNotice(
        'صدای فارسی در این مرورگر/سیستم نصب نیست. برای پخش واقعی صدای فارسی، از «صدای فارسی» استفاده کنید.',
      );
    }

    let started = false;
    utterance.onstart = () => {
      if (ttsJobRef.current !== jobId) return;
      started = true;
      speechRef.current.elapsed = 0;
    };
    utterance.onboundary = (event) => {
      if (ttsJobRef.current !== jobId) return;
      if (event.name === 'word' || typeof event.charIndex === 'number') {
        const idx = findWordIndexByChar(timeline, event.charIndex);
        const w = timeline.words[idx];
        if (w) {
          speechRef.current.elapsed = w.start;
          speechRef.current.lastWordIndex = idx;
          setActiveWordIndex(idx);
        }
      }
    };
    utterance.onend = () => {
      if (ttsJobRef.current !== jobId) return;
      stopSpeaking();
    };
    utterance.onerror = (event) => {
      if (ttsJobRef.current !== jobId) return;
      if (event.error === 'canceled' || event.error === 'interrupted') return;
      speechRef.current.useAudio = false;
      if (!started) {
        setSpeechNotice('صدای سیستم روی این مرورگر در دسترس نیست. روی «صدای فارسی» بزنید تا با صدای واقعی پخش شود.');
      }
    };

    speechRef.current = {
      ...speechRef.current,
      active: true,
      timeline,
      elapsed: 0,
      useAudio: true,
      mode: 'browser',
      intensity: lipIntensity,
      lastWordIndex: 0,
      bufferSource: null,
      bufferStartTime: 0,
      audioDuration: 0,
      analyser: null,
    };
    setSpeaking(true);

    const queueSpeak = () => {
      if (ttsJobRef.current !== jobId) return;
      try {
        synth.resume();
      } catch {
        // Ignore
      }
      synth.speak(utterance);
      // Keep Chromium's speech queue alive on longer sentences
      keepaliveRef.current = window.setInterval(() => {
        if (ttsJobRef.current !== jobId || !synth.speaking) {
          if (keepaliveRef.current !== null) {
            window.clearInterval(keepaliveRef.current);
            keepaliveRef.current = null;
          }
          return;
        }
        try {
          synth.resume();
        } catch {
          // Ignore
        }
      }, 8000);
    };

    // Chrome/Edge silently drops speak() if called on the same tick as cancel()
    if (hadBrowserSpeech) {
      speechTimerRef.current = window.setTimeout(queueSpeak, 60);
    } else {
      queueSpeak();
    }
  };

  const save = (blob: Blob, name: string) => {
    const href = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = href;
    a.download = name;
    a.click();
    window.setTimeout(() => URL.revokeObjectURL(href), 1000);
  };
  // برای چت: متن را بخوان و وقتی تمام شد (یا قطع شد) برگرد
  const speakText = async (text: string) => {
    await startSpeaking(undefined, text);
    if (!speechRef.current.active) return;
    await new Promise<void>((res) => endResolversRef.current.push(res));
  };
  const speakTextRef = useRef(speakText);
  speakTextRef.current = speakText;
  const speakStable = useCallback((t: string) => speakTextRef.current(t), []);

  const downloadPng = () => {
    const t = three.current;
    if (!t) return;
    t.renderer.render(t.scene, t.camera);
    t.renderer.domElement.toBlob((b) => b && save(b, 'avatar.png'));
  };
  const downloadGlb = async () => {
    const t = three.current;
    const mesh = t?.mesh;
    if (!t || !mesh) return;
    const wasSpeaking = speechRef.current.active;
    if (wasSpeaking) stopSpeaking();
    t.mouthRig?.reset();
    try {
      const buf = (await new GLTFExporter().parseAsync(mesh, {binary: true})) as ArrayBuffer;
      save(new Blob([buf], {type: 'model/gltf-binary'}), 'avatar.glb');
    } catch (e) {
      setError(e instanceof Error ? e.message : 'خروجی GLB با خطا مواجه شد');
    }
  };

  return (
    <div className="h-dvh w-full overflow-hidden bg-neutral-950 text-neutral-100 flex flex-col">
      {/* Compact single-row header */}
      <header className="shrink-0 h-14 px-3 sm:px-4 border-b border-neutral-800/90 bg-neutral-950 flex items-center justify-between gap-2">
        <div className="min-w-0 flex flex-col justify-center">
          <h1 className="text-sm sm:text-base font-bold truncate leading-tight">آواتار سه‌بعدی سخنگوی فارسی</h1>
          <p className="hidden md:block text-[11px] text-neutral-400 truncate leading-tight mt-0.5">
            بدون توکن و API key · پردازش و ذخیره کاملاً محلی در مرورگر (عکس ارسال نمی‌شود)
          </p>
        </div>

        <div className="shrink-0 flex items-center gap-1.5 sm:gap-2">
          {ready && (
            <>
              <button
                type="button"
                onClick={downloadPng}
                className="flex items-center gap-1 bg-neutral-900 hover:bg-neutral-800 border border-neutral-800 px-2.5 sm:px-3 py-1.5 rounded-lg text-xs text-neutral-200 cursor-pointer transition-colors whitespace-nowrap"
                title="دانلود تصویر PNG"
              >
                <Download size={14} />
                <span className="hidden sm:inline">PNG</span>
              </button>
              <button
                type="button"
                onClick={downloadGlb}
                className="flex items-center gap-1 bg-neutral-900 hover:bg-neutral-800 border border-neutral-800 px-2.5 sm:px-3 py-1.5 rounded-lg text-xs text-neutral-200 cursor-pointer transition-colors whitespace-nowrap"
                title="دانلود مدل سه‌بعدی GLB"
              >
                <Box size={14} />
                <span className="hidden sm:inline">GLB</span>
              </button>
            </>
          )}
          <label className="flex items-center gap-1.5 bg-indigo-600 hover:bg-indigo-500 px-3 sm:px-3.5 py-1.5 rounded-lg cursor-pointer text-xs font-medium transition-colors whitespace-nowrap">
            {busy ? <Loader2 className="animate-spin" size={14} /> : <Upload size={14} />}
            <span>انتخاب عکس</span>
            <input
              type="file"
              accept="image/*"
              hidden
              disabled={busy}
              onChange={(e) => {
                const file = e.target.files?.[0];
                e.currentTarget.value = '';
                void onFile(file);
              }}
            />
          </label>
        </div>
      </header>

      {/* Main single-screen workspace */}
      <main className="flex-1 min-h-0 overflow-hidden p-2.5 sm:p-3 flex flex-col lg:flex-row gap-2.5 sm:gap-3">
        {/* 3D Avatar Viewport */}
        <div className="relative flex-1 min-h-0 min-w-0 rounded-2xl bg-neutral-900 border border-neutral-800 overflow-hidden">
          <div ref={box} className="w-full h-full" />

          {!ready && (
            <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center p-4 text-center gap-2.5">
              {busy ? (
                <Loader2 className="animate-spin text-indigo-400" size={28} />
              ) : (
                <Upload className="text-neutral-600" size={28} />
              )}
              <p className="text-sm font-medium text-neutral-300 max-w-sm leading-relaxed">
                {status || 'یک عکس چهره‌ی روبه‌رو انتخاب کنید تا آواتار سه‌بعدی سخنگو ساخته شود'}
              </p>
              {!busy && !error && (
                <p className="text-xs text-neutral-500 max-w-sm">
                  همه‌چیز داخل مرورگر پردازش می‌شود و عکس شما هیچ‌جا ذخیره یا ارسال نمی‌شود.
                </p>
              )}
              {error && (
                <p className="text-xs text-red-300 bg-red-950/60 border border-red-500/30 rounded-xl px-3 py-2 max-w-md">
                  {error}
                </p>
              )}
            </div>
          )}

          {ready && error && (
            <div className="absolute top-2.5 right-2.5 left-2.5 flex justify-center pointer-events-none">
              <p className="text-xs text-red-300 bg-red-950/85 border border-red-500/30 rounded-xl px-3 py-1.5 max-w-md">
                {error}
              </p>
            </div>
          )}

          {ready && (
            <span className="pointer-events-none absolute bottom-2.5 right-3 text-[11px] text-neutral-400">
              با موس یا انگشت بچرخانید
            </span>
          )}
        </div>

        {/* Talking & lip-sync panel (side on desktop, compact bottom deck on mobile) */}
        {/* پنل همیشه سرپا می‌ماند (تا با عوض‌کردن عکس، فایل‌ها و گفتگو از بین نروند) و تا آماده‌شدن آواتار پنهان است */}
        {(
          <section className={`shrink-0 lg:w-[350px] xl:w-[380px] bg-neutral-900 border border-neutral-800 rounded-2xl p-3 flex flex-col gap-2.5 overflow-hidden ${ready ? '' : 'hidden'}`}>
            <div className="shrink-0 grid grid-cols-2 gap-0.5 bg-neutral-950 border border-neutral-800 rounded-xl p-0.5 text-xs">
              <button
                type="button"
                onClick={() => {
                  if (tab !== 'talk') stopSpeaking();
                  setTab('talk');
                }}
                className={`flex items-center justify-center gap-1.5 py-1.5 rounded-lg cursor-pointer transition-colors ${tab === 'talk' ? 'bg-indigo-600 text-white font-medium' : 'text-neutral-400 hover:text-neutral-200'}`}
              >
                <Sparkles size={12} /> صحبت آزاد
              </button>
              <button
                type="button"
                onClick={() => {
                  if (tab !== 'chat') stopSpeaking();
                  setTab('chat');
                }}
                className={`flex items-center justify-center gap-1.5 py-1.5 rounded-lg cursor-pointer transition-colors ${tab === 'chat' ? 'bg-indigo-600 text-white font-medium' : 'text-neutral-400 hover:text-neutral-200'}`}
              >
                <MessageSquare size={12} /> چت با فایل
              </button>
            </div>
            {tab === 'talk' && (
              <>
            {/* Title & Mode Switcher */}
            <div className="flex items-center justify-between gap-2 shrink-0">
              <h2 className="text-xs sm:text-sm font-semibold text-neutral-100 whitespace-nowrap">گفتگو و لب‌زنی</h2>
              <div className="grid grid-cols-3 bg-neutral-950 border border-neutral-800 rounded-lg p-0.5 gap-0.5 text-[11px]">
                <button
                  type="button"
                  onClick={() => {
                    stopSpeaking();
                    setSpeechNotice('');
                    setSpeechMode('neural');
                  }}
                  className={`flex items-center justify-center gap-1 px-2 py-1 rounded-md cursor-pointer transition-colors whitespace-nowrap ${
                    speechMode === 'neural'
                      ? 'bg-indigo-600 text-white font-medium'
                      : 'text-neutral-400 hover:text-neutral-200'
                  }`}
                >
                  <Sparkles size={11} /> صدای فارسی
                </button>
                <button
                  type="button"
                  onClick={() => {
                    stopSpeaking();
                    setSpeechNotice('');
                    setSpeechMode('browser');
                  }}
                  className={`flex items-center justify-center gap-1 px-2 py-1 rounded-md cursor-pointer transition-colors whitespace-nowrap ${
                    speechMode === 'browser'
                      ? 'bg-neutral-800 text-neutral-100 font-medium'
                      : 'text-neutral-400 hover:text-neutral-200'
                  }`}
                >
                  <Volume2 size={11} /> سیستم
                </button>
                <button
                  type="button"
                  onClick={() => {
                    stopSpeaking();
                    setSpeechNotice('');
                    setSpeechMode('silent');
                  }}
                  className={`flex items-center justify-center gap-1 px-2 py-1 rounded-md cursor-pointer transition-colors whitespace-nowrap ${
                    speechMode === 'silent'
                      ? 'bg-neutral-800 text-neutral-100 font-medium'
                      : 'text-neutral-400 hover:text-neutral-200'
                  }`}
                >
                  <VolumeX size={11} /> بی‌صدا
                </button>
              </div>
            </div>

            {/* Text input / live word-highlighted transcript swap in the SAME fixed space */}
            {speaking && speechWords.length > 0 ? (
              <div
                dir="rtl"
                className="h-16 lg:flex-1 lg:min-h-[96px] rounded-xl bg-neutral-950 border border-indigo-500/40 px-3 py-2 text-xs sm:text-sm leading-6 text-neutral-400 overflow-hidden"
              >
                {speechWords.map((word, idx) => (
                  <span
                    key={`${idx}-${word}`}
                    className={
                      idx === activeWordIndex
                        ? 'text-indigo-200 bg-indigo-500/20 rounded px-1 py-0.5 font-medium'
                        : ''
                    }
                  >
                    {word}{' '}
                  </span>
                ))}
              </div>
            ) : (
              <textarea
                dir="rtl"
                value={speechText}
                onChange={(e) => setSpeechText(e.target.value)}
                placeholder="متن فارسی را اینجا بنویسید..."
                className="h-16 lg:flex-1 lg:min-h-[96px] w-full rounded-xl bg-neutral-950 border border-neutral-800 focus:border-indigo-500 focus:outline-none px-3 py-2 text-xs sm:text-sm leading-6 text-neutral-100 placeholder:text-neutral-500 resize-none"
              />
            )}

            {/* Voice selector */}
            {speechMode === 'neural' && (
              <div className="shrink-0 flex flex-col gap-1 text-[11px] text-neutral-400">
                <div className="flex items-center justify-between gap-2">
                  <span>گوینده‌ی فارسی (رایگان و بدون توکن)</span>
                  <span className="text-[10px] text-neutral-500 whitespace-nowrap">
                    {neuralCached ? 'ذخیره‌شده' : 'بار اول ~۶۰MB'}
                  </span>
                </div>
                <select
                  value={neuralVoiceId}
                  disabled={ttsBusy}
                  onChange={(e) => {
                    stopSpeaking();
                    setNeuralVoiceId(e.target.value);
                  }}
                  className="w-full rounded-lg bg-neutral-950 border border-neutral-800 focus:border-indigo-500 focus:outline-none px-2.5 py-1.5 text-xs text-neutral-200 disabled:opacity-60"
                >
                  {PERSIAN_NEURAL_VOICES.map((v) => (
                    <option key={v.id} value={v.id}>
                      {v.label} — {v.detail}
                    </option>
                  ))}
                </select>
              </div>
            )}

            {speechMode === 'browser' && supportsSpeech && voices.length > 0 && (
              <label className="shrink-0 flex flex-col gap-1 text-[11px] text-neutral-400">
                <span>صدای سیستم</span>
                <select
                  value={selectedVoiceURI}
                  onChange={(e) => setSelectedVoiceURI(e.target.value)}
                  className="w-full rounded-lg bg-neutral-950 border border-neutral-800 focus:border-indigo-500 focus:outline-none px-2.5 py-1.5 text-xs text-neutral-200"
                >
                  <option value="">انتخاب خودکار (fa-IR)</option>
                  {voices.map((v) => (
                    <option key={v.voiceURI} value={v.voiceURI}>
                      {v.name} ({v.lang})
                    </option>
                  ))}
                </select>
              </label>
            )}

            {/* Compact side-by-side sliders */}
            <div className="shrink-0 grid grid-cols-2 gap-2.5 text-[11px]">
              <label className="flex flex-col gap-1 text-neutral-400">
                <span className="flex items-center justify-between">
                  <span>سرعت</span>
                  <span className="tabular-nums text-neutral-200">{rate.toFixed(2)}×</span>
                </span>
                <input
                  type="range"
                  min={0.65}
                  max={1.35}
                  step={0.05}
                  value={rate}
                  onChange={(e) => setRate(Number(e.target.value))}
                  className="accent-indigo-500 cursor-pointer"
                />
              </label>

              <label className="flex flex-col gap-1 text-neutral-400">
                <span className="flex items-center justify-between">
                  <span>شدت لب</span>
                  <span className="tabular-nums text-neutral-200">{Math.round(lipIntensity * 100)}٪</span>
                </span>
                <input
                  type="range"
                  min={0.5}
                  max={1.5}
                  step={0.05}
                  value={lipIntensity}
                  onChange={(e) => setLipIntensity(Number(e.target.value))}
                  className="accent-indigo-500 cursor-pointer"
                />
              </label>
            </div>

            {/* Inline progress */}
            {ttsProgress && (
              <div className="shrink-0 flex flex-col gap-1">
                <div className="flex items-center justify-between gap-2 text-[11px] text-indigo-300">
                  <span className="truncate">{ttsProgress.message}</span>
                  <span className="tabular-nums shrink-0">{ttsProgress.percent}٪</span>
                </div>
                <div className="w-full h-1.5 rounded-full bg-neutral-950 overflow-hidden border border-neutral-800">
                  <div
                    className="h-full bg-indigo-500 transition-all duration-200"
                    style={{width: `${Math.max(4, ttsProgress.percent)}%`}}
                  />
                </div>
              </div>
            )}

            {/* Compact system-voice fallback prompt */}
            {speechMode === 'browser' && !hasPersianVoice && supportsSpeech && (
              <div className="shrink-0 rounded-lg bg-amber-950/35 border border-amber-500/30 px-2.5 py-2 flex items-center justify-between gap-2 text-[11px] text-amber-200">
                <span className="leading-4">صدای فارسی سیستم نصب نیست.</span>
                <button
                  type="button"
                  onClick={() => void startSpeaking('neural')}
                  className="shrink-0 flex items-center gap-1 bg-indigo-600 hover:bg-indigo-500 text-white px-2.5 py-1 rounded-md text-[11px] font-medium cursor-pointer transition-colors whitespace-nowrap"
                >
                  <Sparkles size={11} /> صدای فارسی
                </button>
              </div>
            )}

            {speechNotice && (
              <p className="shrink-0 text-[11px] text-amber-300 leading-4 truncate" title={speechNotice}>
                {speechNotice}
              </p>
            )}

            {/* Primary action button */}
            <button
              type="button"
              onClick={speaking || ttsBusy ? stopSpeaking : () => void startSpeaking()}
              className={`shrink-0 w-full flex items-center justify-center gap-2 py-2.5 px-4 rounded-xl text-sm font-medium cursor-pointer transition-colors whitespace-nowrap ${
                speaking || ttsBusy
                  ? 'bg-neutral-800 hover:bg-neutral-700 text-neutral-100'
                  : 'bg-indigo-600 hover:bg-indigo-500 text-white'
              }`}
            >
              {ttsBusy ? (
                <>
                  <Loader2 className="animate-spin" size={16} /> لغو آماده‌سازی صدا
                </>
              ) : speaking ? (
                <>
                  <Square size={16} /> توقف
                </>
              ) : (
                <>
                  <Play size={16} /> صحبت کن و لب بزن
                </>
              )}
            </button>
              </>
            )}

            <div className={tab === 'chat' ? 'flex-1 min-h-0 h-[56dvh] lg:h-auto flex flex-col' : 'hidden'}>
              <ChatPanel
                speak={speakStable}
                stopSpeaking={stopSpeaking}
                speaking={speaking || ttsBusy}
                ttsProgress={ttsProgress}
                notice={speechNotice}
              />
            </div>
          </section>
        )}
      </main>
    </div>
  );
}
