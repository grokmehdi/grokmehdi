// Free, zero-API-key, zero-token client-side Persian neural TTS using Piper (VITS ONNX) + WebAssembly.
// Voice models are CC0 / open-source from rhasspy/piper-voices and cached locally in the browser.

export interface PersianNeuralVoice {
  id: string;
  label: string;
  detail: string;
  onnxPath: string;
  sizeMB: number;
}

export const PERSIAN_NEURAL_VOICES: PersianNeuralVoice[] = [
  {
    id: 'fa_IR-amir-medium',
    label: 'امیر',
    detail: 'طبیعی و روان (پیشنهادی)',
    onnxPath: 'fa/fa_IR/amir/medium/fa_IR-amir-medium.onnx',
    sizeMB: 60,
  },
  {
    id: 'fa_IR-ganji-medium',
    label: 'گنجی',
    detail: 'رسا و گرم',
    onnxPath: 'fa/fa_IR/ganji/medium/fa_IR-ganji-medium.onnx',
    sizeMB: 61,
  },
  {
    id: 'fa_IR-ganji_adabi-medium',
    label: 'گنجی (ادبی)',
    detail: 'مناسب متن‌های رسمی',
    onnxPath: 'fa/fa_IR/ganji_adabi/medium/fa_IR-ganji_adabi-medium.onnx',
    sizeMB: 61,
  },
  {
    id: 'fa_IR-gyro-medium',
    label: 'ژیرو',
    detail: 'واضح و استاندارد',
    onnxPath: 'fa/fa_IR/gyro/medium/fa_IR-gyro-medium.onnx',
    sizeMB: 60,
  },
  {
    id: 'fa_IR-reza_ibrahim-medium',
    label: 'رضا ابراهیم',
    detail: 'فارسی و انگلیسی',
    onnxPath: 'fa/fa_IR/reza_ibrahim/medium/fa_IR-reza_ibrahim-medium.onnx',
    sizeMB: 60,
  },
];

export const DEFAULT_NEURAL_VOICE_ID = PERSIAN_NEURAL_VOICES[0].id;

export interface TtsProgress {
  phase: 'downloading' | 'initializing' | 'synthesizing';
  percent: number;
  message: string;
}

export interface SynthesizedSpeech {
  blob: Blob;
  duration: number;
  sampleRate: number;
  voiceId: string;
}

interface PiperModelConfig {
  audio: {
    sample_rate: number;
  };
  espeak: {
    voice: string;
  };
  inference: {
    noise_scale: number;
    length_scale: number;
    noise_w: number;
  };
  speaker_id_map?: Record<string, number>;
}

interface PiperPhonemizeModule {
  callMain: (args: string[]) => number | void;
}

interface PiperPhonemizeOptions {
  print?: (text: string) => void;
  printErr?: (text: string) => void;
  locateFile?: (path: string) => string;
}

type CreatePiperPhonemize = (opts: PiperPhonemizeOptions) => Promise<PiperPhonemizeModule>;

declare global {
  interface Window {
    createPiperPhonemize?: CreatePiperPhonemize;
  }
}

const HF_BASE = 'https://huggingface.co/rhasspy/piper-voices/resolve/main';
const ONNX_WASM_BASE = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.18.0/dist/';
const PIPER_WASM_BASE = 'https://cdn.jsdelivr.net/npm/@diffusionstudio/piper-wasm@1.0.0/build/piper_phonemize';
const CACHE_NAME = 'persian-piper-tts-v1';
const MAX_CHUNK_LENGTH = 320;

let phonemizeLoaderPromise: Promise<CreatePiperPhonemize> | null = null;
let ortModulePromise: Promise<typeof import('onnxruntime-web/wasm')> | null = null;

interface LoadedVoiceSession {
  voiceId: string;
  config: PiperModelConfig;
  session: import('onnxruntime-web/wasm').InferenceSession;
  ort: typeof import('onnxruntime-web/wasm');
}

const sessionCache = new Map<string, LoadedVoiceSession>();
const loadingSessions = new Map<string, Promise<LoadedVoiceSession>>();
const memoryBlobCache = new Map<string, Blob>();

function findVoice(voiceId: string): PersianNeuralVoice {
  return PERSIAN_NEURAL_VOICES.find((v) => v.id === voiceId) ?? PERSIAN_NEURAL_VOICES[0];
}

function loadPiperPhonemizeFactory(): Promise<CreatePiperPhonemize> {
  if (typeof window !== 'undefined' && typeof window.createPiperPhonemize === 'function') {
    return Promise.resolve(window.createPiperPhonemize);
  }
  if (phonemizeLoaderPromise) return phonemizeLoaderPromise;

  phonemizeLoaderPromise = new Promise<CreatePiperPhonemize>((resolve, reject) => {
    const existing = document.querySelector<HTMLScriptElement>('script[data-piper-phonemize="true"]');
    if (existing) {
      existing.addEventListener('load', () => {
        if (typeof window.createPiperPhonemize === 'function') {
          resolve(window.createPiperPhonemize);
        } else {
          phonemizeLoaderPromise = null;
          reject(new Error('موتور واج‌نگاری فارسی بارگذاری نشد.'));
        }
      });
      existing.addEventListener('error', () => {
        phonemizeLoaderPromise = null;
        reject(new Error('دانلود موتور واج‌نگاری فارسی ناموفق بود.'));
      });
      return;
    }

    const script = document.createElement('script');
    script.src = `${PIPER_WASM_BASE}.js`;
    script.async = true;
    script.dataset.piperPhonemize = 'true';
    script.onload = () => {
      if (typeof window.createPiperPhonemize === 'function') {
        resolve(window.createPiperPhonemize);
      } else {
        phonemizeLoaderPromise = null;
        reject(new Error('موتور واج‌نگاری فارسی آماده نشد.'));
      }
    };
    script.onerror = () => {
      script.remove();
      phonemizeLoaderPromise = null;
      reject(new Error('دانلود موتور واج‌نگاری فارسی ناموفق بود. اتصال اینترنت را بررسی کنید.'));
    };
    document.head.appendChild(script);
  });

  return phonemizeLoaderPromise;
}

function loadOrtModule(): Promise<typeof import('onnxruntime-web/wasm')> {
  if (ortModulePromise) return ortModulePromise;
  ortModulePromise = import('onnxruntime-web/wasm')
    .then((mod) => {
      const ort = (mod as unknown as {default?: typeof import('onnxruntime-web/wasm')}).default ?? mod;
      if (ort.env?.wasm) {
        ort.env.wasm.wasmPaths = ONNX_WASM_BASE;
        // Disable pthread workers when SharedArrayBuffer is unavailable (e.g. iframes without COOP/COEP)
        const isolated = typeof self !== 'undefined' && Boolean(self.crossOriginIsolated);
        ort.env.wasm.numThreads = isolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
        ort.env.wasm.simd = true;
        ort.env.wasm.proxy = false;
      }
      return ort;
    })
    .catch((err) => {
      ortModulePromise = null;
      throw err;
    });
  return ortModulePromise;
}

async function readCachedBlob(url: string): Promise<Blob | null> {
  const mem = memoryBlobCache.get(url);
  if (mem) return mem;

  if (typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(CACHE_NAME);
      const hit = await cache.match(url);
      if (hit && hit.ok) {
        const blob = await hit.blob();
        if (blob.size > 0) {
          memoryBlobCache.set(url, blob);
          return blob;
        }
      }
    } catch {
      // Cache API may be unavailable inside restricted iframes / private mode
    }
  }
  return null;
}

async function writeCachedBlob(url: string, blob: Blob, contentType?: string): Promise<void> {
  memoryBlobCache.set(url, blob);
  if (typeof caches === 'undefined') return;
  try {
    const cache = await caches.open(CACHE_NAME);
    const headers = new Headers();
    if (contentType) headers.set('Content-Type', contentType);
    headers.set('Content-Length', String(blob.size));
    await cache.put(url, new Response(blob, {headers}));
  } catch {
    // Ignore storage quota or iframe restrictions gracefully
  }
}

export async function isNeuralVoiceCached(voiceId: string): Promise<boolean> {
  const voice = findVoice(voiceId);
  if (sessionCache.has(voice.id)) return true;
  const onnxUrl = `${HF_BASE}/${voice.onnxPath}`;
  if (memoryBlobCache.has(onnxUrl)) return true;
  if (typeof caches === 'undefined') return false;
  try {
    const cache = await caches.open(CACHE_NAME);
    const hit = await cache.match(onnxUrl);
    return Boolean(hit && hit.ok);
  } catch {
    return false;
  }
}

async function fetchBlobWithProgress(
  url: string,
  expectedBytes: number,
  onPercent?: (percent: number) => void,
): Promise<Blob> {
  const cached = await readCachedBlob(url);
  if (cached) {
    onPercent?.(100);
    return cached;
  }

  const res = await fetch(url, {mode: 'cors'});
  if (!res.ok) {
    throw new Error(`دانلود فایل مدل ناموفق بود (کد ${res.status}).`);
  }

  const contentType = res.headers.get('Content-Type') ?? 'application/octet-stream';
  const headerLen = Number(res.headers.get('Content-Length') ?? 0);
  const total = headerLen > 0 ? headerLen : expectedBytes;

  if (!res.body || !onPercent) {
    const blob = await res.blob();
    if (blob.size === 0) throw new Error('فایل مدل دریافت‌شده خالی است.');
    await writeCachedBlob(url, blob, contentType);
    onPercent?.(100);
    return blob;
  }

  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  let lastReported = -1;

  while (true) {
    const {done, value} = await reader.read();
    if (done) break;
    if (value) {
      chunks.push(value);
      loaded += value.byteLength;
      if (total > 0) {
        const pct = Math.min(99, Math.round((loaded / total) * 100));
        if (pct !== lastReported) {
          lastReported = pct;
          onPercent(pct);
        }
      }
    }
  }

  const blob = new Blob(chunks as BlobPart[], {type: contentType});
  if (blob.size === 0) throw new Error('فایل مدل دریافت‌شده خالی است.');
  await writeCachedBlob(url, blob, contentType);
  onPercent(100);
  return blob;
}

async function ensureVoiceSession(
  voiceId: string,
  onProgress?: (progress: TtsProgress) => void,
): Promise<LoadedVoiceSession> {
  const voice = findVoice(voiceId);
  const existing = sessionCache.get(voice.id);
  if (existing) return existing;

  const inflight = loadingSessions.get(voice.id);
  if (inflight) return inflight;

  const promise = (async () => {
    const onnxUrl = `${HF_BASE}/${voice.onnxPath}`;
    const jsonUrl = `${onnxUrl}.json`;

    const cached = await isNeuralVoiceCached(voice.id);
    if (!cached) {
      onProgress?.({
        phase: 'downloading',
        percent: 0,
        message: `در حال دانلود صدای فارسی «${voice.label}» (حدود ${voice.sizeMB} مگابایت، فقط یک‌بار)...`,
      });
    } else {
      onProgress?.({
        phase: 'initializing',
        percent: 15,
        message: `در حال آماده‌سازی صدای فارسی «${voice.label}» از حافظه مرورگر...`,
      });
    }

    const [ort, , configBlob, modelBlob] = await Promise.all([
      loadOrtModule(),
      loadPiperPhonemizeFactory(),
      fetchBlobWithProgress(jsonUrl, 8000),
      fetchBlobWithProgress(onnxUrl, voice.sizeMB * 1024 * 1024, (pct) => {
        if (!cached) {
          onProgress?.({
            phase: 'downloading',
            percent: Math.round(pct * 0.85),
            message: `در حال دانلود صدای فارسی «${voice.label}»... ${pct}٪`,
          });
        }
      }),
    ]);

    onProgress?.({
      phase: 'initializing',
      percent: 90,
      message: 'در حال راه‌اندازی موتور صوتی فارسی در مرورگر...',
    });

    const config = JSON.parse(await configBlob.text()) as PiperModelConfig;
    const modelBuffer = await modelBlob.arrayBuffer();
    const session = await ort.InferenceSession.create(modelBuffer, {
      executionProviders: ['wasm'],
    });

    const loaded: LoadedVoiceSession = {
      voiceId: voice.id,
      config,
      session,
      ort,
    };
    sessionCache.set(voice.id, loaded);
    return loaded;
  })();

  loadingSessions.set(voice.id, promise);
  try {
    return await promise;
  } finally {
    loadingSessions.delete(voice.id);
  }
}

function normalizeTextForPiper(text: string): string {
  return text
    .replace(/\u200c+/g, '\u200c')
    .replace(/ي/g, 'ی')
    .replace(/ك/g, 'ک')
    .replace(/\s+/g, ' ')
    .trim();
}

function splitIntoChunks(text: string, maxLength = MAX_CHUNK_LENGTH): string[] {
  const trimmed = normalizeTextForPiper(text);
  if (!trimmed) return [];
  if (trimmed.length <= maxLength) return [trimmed];

  const sentences = trimmed.match(/[^.!?؟…\n]+[.!?؟…]*\s*/g) ?? [trimmed];
  const chunks: string[] = [];
  let current = '';

  const flush = () => {
    const c = current.trim();
    if (c) chunks.push(c);
    current = '';
  };

  for (const sentence of sentences) {
    if ((current + sentence).length > maxLength) flush();
    if (sentence.length > maxLength) {
      let piece = '';
      for (const word of sentence.split(/\s+/)) {
        if ((piece + ' ' + word).trim().length > maxLength) {
          const p = piece.trim();
          if (p) chunks.push(p);
          piece = word;
        } else {
          piece = piece ? `${piece} ${word}` : word;
        }
      }
      current = piece;
    } else {
      current += sentence;
    }
  }
  flush();
  return chunks;
}

async function phonemizeChunk(text: string, espeakVoice: string): Promise<number[]> {
  const createPiperPhonemize = await loadPiperPhonemizeFactory();
  const payload = JSON.stringify([{text: text.trim()}]);

  return new Promise<number[]>((resolve, reject) => {
    let settled = false;
    const errors: string[] = [];

    const finishOk = (ids: number[]) => {
      if (settled) return;
      settled = true;
      resolve(ids);
    };
    const finishErr = (err: Error) => {
      if (settled) return;
      settled = true;
      reject(err);
    };

    createPiperPhonemize({
      print: (line: string) => {
        if (settled) return;
        const trimmed = line.trim();
        if (!trimmed) return;
        try {
          const parsed = JSON.parse(trimmed) as {phoneme_ids?: number[]};
          if (Array.isArray(parsed.phoneme_ids) && parsed.phoneme_ids.length > 0) {
            finishOk(parsed.phoneme_ids);
          }
        } catch {
          // Ignore non-JSON informational stdout lines
        }
      },
      printErr: (msg: string) => {
        if (msg && !/warning|info/i.test(msg)) {
          errors.push(msg);
        }
      },
      locateFile: (file: string) => {
        if (file.endsWith('.wasm')) return `${PIPER_WASM_BASE}.wasm`;
        if (file.endsWith('.data')) return `${PIPER_WASM_BASE}.data`;
        return file;
      },
    })
      .then((mod) => {
        mod.callMain([
          '-l',
          espeakVoice || 'fa',
          '--input',
          payload,
          '--espeak_data',
          '/espeak-ng-data',
        ]);
        if (!settled) {
          finishErr(new Error(errors.join(' ') || 'تبدیل متن فارسی به واج با خطا مواجه شد.'));
        }
      })
      .catch((err) => {
        finishErr(err instanceof Error ? err : new Error('اجرای واج‌نگار فارسی ناموفق بود.'));
      });
  });
}

function pcm2wav(samples: Float32Array, sampleRate: number): Blob {
  const numChannels = 1;
  const headerLength = 44;
  const buffer = new ArrayBuffer(samples.length * 2 + headerLength);
  const view = new DataView(buffer);

  const writeStr = (offset: number, str: string) => {
    for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
  };

  writeStr(0, 'RIFF');
  view.setUint32(4, buffer.byteLength - 8, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true); // PCM chunk size
  view.setUint16(20, 1, true); // PCM format
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * numChannels * 2, true);
  view.setUint16(32, numChannels * 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, 'data');
  view.setUint32(40, samples.length * 2, true);

  let offset = headerLength;
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    offset += 2;
  }

  return new Blob([buffer], {type: 'audio/wav'});
}

export async function synthesizePersianSpeech(
  text: string,
  voiceId: string,
  onProgress?: (progress: TtsProgress) => void,
  rate = 1,
): Promise<SynthesizedSpeech> {
  const chunks = splitIntoChunks(text);
  if (chunks.length === 0) {
    throw new Error('متن فارسی خالی است.');
  }

  const loaded = await ensureVoiceSession(voiceId, onProgress);
  const sampleRate = loaded.config.audio?.sample_rate || 22050;
  const espeakVoice = loaded.config.espeak?.voice || 'fa';
  const noiseScale = loaded.config.inference?.noise_scale ?? 0.5;
  const baseLengthScale = loaded.config.inference?.length_scale ?? 1.0;
  const safeRate = Math.min(1.5, Math.max(0.6, rate || 1));
  const lengthScale = baseLengthScale / safeRate;
  const noiseW = loaded.config.inference?.noise_w ?? 0.333;
  const hasSpeakers = Boolean(loaded.config.speaker_id_map && Object.keys(loaded.config.speaker_id_map).length > 0);

  const pcms: Float32Array[] = [];
  const pauseSamples = Math.round(sampleRate * 0.14);

  for (let i = 0; i < chunks.length; i++) {
    onProgress?.({
      phase: 'synthesizing',
      percent: Math.round((i / chunks.length) * 100),
      message:
        chunks.length > 1
          ? `در حال ساخت صدای فارسی (بخش ${i + 1} از ${chunks.length})...`
          : 'در حال ساخت صدای فارسی...',
    });

    const phonemeIds = await phonemizeChunk(chunks[i], espeakVoice);
    const idBigInts = BigInt64Array.from(phonemeIds.map((id) => BigInt(id)));

    const feeds: Record<string, import('onnxruntime-web/wasm').Tensor> = {
      input: new loaded.ort.Tensor('int64', idBigInts, [1, idBigInts.length]),
      input_lengths: new loaded.ort.Tensor('int64', BigInt64Array.from([BigInt(idBigInts.length)]), [1]),
      scales: new loaded.ort.Tensor('float32', Float32Array.from([noiseScale, lengthScale, noiseW]), [3]),
    };
    if (hasSpeakers) {
      feeds.sid = new loaded.ort.Tensor('int64', BigInt64Array.from([0n]), [1]);
    }

    const result = await loaded.session.run(feeds);
    const output = result.output?.data as Float32Array | undefined;
    if (!output || output.length === 0) {
      throw new Error('خروجی صوتی مدل خالی بود.');
    }
    pcms.push(new Float32Array(output));
    if (i < chunks.length - 1) {
      pcms.push(new Float32Array(pauseSamples));
    }
  }

  const totalSamples = pcms.reduce((sum, arr) => sum + arr.length, 0);
  const merged = new Float32Array(totalSamples);
  let cursor = 0;
  for (const arr of pcms) {
    merged.set(arr, cursor);
    cursor += arr.length;
  }

  onProgress?.({
    phase: 'synthesizing',
    percent: 100,
    message: 'آماده پخش',
  });

  return {
    blob: pcm2wav(merged, sampleRate),
    duration: totalSamples / sampleRate,
    sampleRate,
    voiceId: loaded.voiceId,
  };
}
