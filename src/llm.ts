// مدل زبانی رایگان و محلی (WebLLM + WebGPU): بدون API key، بدون توکن؛ مدل یک‌بار دانلود و در مرورگر ذخیره می‌شود
import type {ChatCompletionMessageParam, MLCEngineInterface} from '@mlc-ai/web-llm';
import {buildContext, toFaDigits, type Hit} from './rag';

export interface LlmOption {
  id: string;
  label: string;
  vramMB: number;
}

export interface GpuInfo {
  ok: boolean;
  f16: boolean;
}

// به ترتیب اولویت: مدل‌های چندزبانه که فارسی را قابل‌قبول می‌فهمند
const PREFERRED: [string, string][] = [
  ['Qwen3-1.7B', 'سبک و سریع'],
  ['Qwen3-4B', 'کیفیت بهتر فارسی'],
  ['Qwen3.5-2B', 'متوازن'],
  ['gemma-4-E2B-it', 'گوگل (متن‌باز و محلی)'],
  ['Qwen3-8B', 'سنگین؛ بهترین کیفیت'],
  ['Llama-3.2-3B-Instruct', 'عمومی'],
];

export async function detectGpu(): Promise<GpuInfo> {
  try {
    const gpu = (navigator as unknown as {gpu?: {requestAdapter(): Promise<{features: Set<string>} | null>}}).gpu;
    if (!gpu) return {ok: false, f16: false};
    const adapter = await gpu.requestAdapter();
    if (!adapter) return {ok: false, f16: false};
    return {ok: true, f16: adapter.features.has('shader-f16')};
  } catch {
    return {ok: false, f16: false};
  }
}

// کتابخانه‌ی مدل زبانی سنگین است؛ فقط وقتی لازم شد بارگذاری می‌شود
const lib = () => import('@mlc-ai/web-llm');

export async function listOptions(f16: boolean): Promise<LlmOption[]> {
  const webllm = await lib();
  const quant = f16 ? 'q4f16_1' : 'q4f32_1';
  const all = webllm.prebuiltAppConfig.model_list;
  const out: LlmOption[] = [];
  for (const [base, note] of PREFERRED) {
    const m = all.find((x) => x.model_id.startsWith(base + '-') && x.model_id.includes(quant) && x.model_id.endsWith('MLC'));
    if (m) out.push({id: m.model_id, label: `${base} — ${note}`, vramMB: Math.round(m.vram_required_MB ?? 0)});
  }
  return out;
}

export const vramLabel = (mb: number) => `~${toFaDigits((mb / 1024).toFixed(1))} گیگابایت حافظه‌ی گرافیکی`;

let engine: MLCEngineInterface | null = null;
let worker: Worker | null = null;
let loadedId = '';

export const loadedModel = () => loadedId;

export async function loadModel(id: string, onProgress: (text: string, fraction: number) => void): Promise<void> {
  if (engine && loadedId === id) return;
  await unloadModel();
  const webllm = await lib();
  worker = new Worker(new URL('./llmWorker.ts', import.meta.url), {type: 'module'});
  try {
    engine = await webllm.CreateWebWorkerMLCEngine(worker, id, {
      initProgressCallback: (r) => onProgress(r.text, r.progress),
    });
    loadedId = id;
  } catch (e) {
    worker.terminate();
    worker = null;
    engine = null;
    throw e;
  }
}

export async function unloadModel() {
  try {
    await engine?.unload();
  } catch {
    // ignore
  }
  worker?.terminate();
  worker = null;
  engine = null;
  loadedId = '';
}

export function interruptGeneration() {
  void engine?.interruptGenerate();
}

const SYSTEM_PROMPT = [
  'تو یک دستیار صوتی فارسی‌زبان هستی که فقط بر اساس «متن منبع» به سؤال کاربر پاسخ می‌دهی.',
  'قوانین:',
  '۱) فقط از اطلاعات داخل متن منبع استفاده کن و چیزی از خودت اضافه نکن.',
  '۲) اگر پاسخ در متن منبع نیست، فقط بگو: «این موضوع در فایل‌های شما پیدا نشد.»',
  '۳) پاسخ را روان، کوتاه و به فارسی بنویس (حداکثر چهار جمله)، چون با صدا خوانده می‌شود.',
  '۴) از فهرست، جدول، ستاره، علامت‌های markdown و شماره‌گذاری استفاده نکن.',
  '۵) اگر کاربر به زبان دیگری پرسید، به همان زبان پاسخ بده.',
].join('\n');

export interface Turn {
  q: string;
  a: string;
}

export function buildMessages(question: string, hits: Hit[], history: Turn[]): ChatCompletionMessageParam[] {
  const msgs: ChatCompletionMessageParam[] = [{role: 'system', content: SYSTEM_PROMPT}];
  for (const t of history.slice(-2)) {
    msgs.push({role: 'user', content: t.q}, {role: 'assistant', content: t.a});
  }
  msgs.push({role: 'user', content: `متن منبع:\n${buildContext(hits)}\n\nسؤال: ${question}`});
  return msgs;
}

/** حذف بلوک‌های <think> هنگام استریم (برای مدل‌های Qwen3) */
export class ThinkFilter {
  private buf = '';
  private inThink = false;
  push(s: string): string {
    this.buf += s;
    let out = '';
    for (;;) {
      if (this.inThink) {
        const end = this.buf.indexOf('</think>');
        if (end < 0) {
          this.buf = this.buf.slice(Math.max(0, this.buf.length - 8));
          return out;
        }
        this.buf = this.buf.slice(end + 8);
        this.inThink = false;
      } else {
        const st = this.buf.indexOf('<think>');
        if (st >= 0) {
          out += this.buf.slice(0, st);
          this.buf = this.buf.slice(st + 7);
          this.inThink = true;
          continue;
        }
        const keep = Math.min(this.buf.length, 7); // شاید tag نیمه‌کاره باشد
        out += this.buf.slice(0, this.buf.length - keep);
        this.buf = this.buf.slice(this.buf.length - keep);
        return out;
      }
    }
  }
  flush(): string {
    const r = this.inThink ? '' : this.buf;
    this.buf = '';
    return r;
  }
}

/** پاسخ را به‌صورت استریم تولید می‌کند و متن کامل را برمی‌گرداند */
export async function generate(messages: ChatCompletionMessageParam[], onToken: (delta: string) => void): Promise<string> {
  if (!engine) throw new Error('مدل هنوز بارگذاری نشده است.');
  const isQwen3 = /^Qwen3/i.test(loadedId);
  const stream = await engine.chat.completions.create({
    messages,
    stream: true,
    temperature: 0.3,
    top_p: 0.9,
    max_tokens: 400,
    ...(isQwen3 ? {extra_body: {enable_thinking: false}} : {}),
  });
  const filter = new ThinkFilter();
  let full = '';
  for await (const chunk of stream) {
    const delta = chunk.choices[0]?.delta?.content ?? '';
    if (!delta) continue;
    const clean = filter.push(delta);
    if (clean) {
      full += clean;
      onToken(clean);
    }
  }
  const rest = filter.flush();
  if (rest) {
    full += rest;
    onToken(rest);
  }
  return full.trim();
}
