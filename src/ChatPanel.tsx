import {useEffect, useRef, useState} from 'react';
import {Cpu, FileText, Loader2, Plus, Send, Square, Trash2, Volume2, VolumeX, X} from 'lucide-react';
import {ACCEPT, readFile} from './docs';
import {
  buildIndex,
  chunkDoc,
  extractiveAnswer,
  isRelevant,
  search,
  splitForSpeech,
  tokenize,
  toFaDigits,
  uniqueSources,
  type Chunk,
  type Index,
} from './rag';
import {
  buildMessages,
  detectGpu,
  generate,
  interruptGeneration,
  listOptions,
  loadModel,
  loadedModel,
  unloadModel,
  vramLabel,
  type GpuInfo,
  type LlmOption,
  type Turn,
} from './llm';
import type {TtsProgress} from './persianTts';

interface Msg {
  id: number;
  role: 'user' | 'bot';
  text: string;
  sources?: string[];
  pending?: boolean;
}
interface DocInfo {
  name: string;
  chunks: number;
  chars: number;
}

const NOT_FOUND = 'این موضوع در فایل‌های شما پیدا نشد.';

interface Props {
  /** متن را با صدا و لب‌زنی می‌خواند و وقتی تمام شد (یا قطع شد) resolve می‌شود */
  speak: (text: string) => Promise<void>;
  stopSpeaking: () => void;
  speaking: boolean;
  ttsProgress: TtsProgress | null;
  notice: string;
}

export default function ChatPanel({speak, stopSpeaking, speaking, ttsProgress, notice}: Props) {
  const [docs, setDocs] = useState<DocInfo[]>([]);
  const [docMsg, setDocMsg] = useState('');
  const [loadingDocs, setLoadingDocs] = useState(false);
  const [messages, setMessages] = useState<Msg[]>([]);
  const [input, setInput] = useState('');
  const [thinking, setThinking] = useState(false);
  const [speakOn, setSpeakOn] = useState(true);
  const [queueActive, setQueueActive] = useState(false);

  const [gpu, setGpu] = useState<GpuInfo | null>(null);
  const [options, setOptions] = useState<LlmOption[]>([]);
  const [modelId, setModelId] = useState('');
  const [llmState, setLlmState] = useState<'idle' | 'loading' | 'ready' | 'error'>('idle');
  const [llmProg, setLlmProg] = useState({text: '', frac: 0});
  const [llmError, setLlmError] = useState('');
  const [mode, setMode] = useState<'llm' | 'fast'>('fast');
  const [showAi, setShowAi] = useState(false);

  const chunksRef = useRef<Chunk[]>([]);
  const indexRef = useRef<Index | null>(null);
  const historyRef = useRef<Turn[]>([]);
  const idRef = useRef(0);
  const scrollRef = useRef<HTMLDivElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const speakOnRef = useRef(true);
  speakOnRef.current = speakOn;

  // صف گفتار: جمله‌ها یکی‌یکی خوانده می‌شوند و آواتار همزمان لب می‌زند
  const sq = useRef({gen: 0, q: [] as string[], running: false});
  const enqueue = (text: string, gen: number) => {
    const s = sq.current;
    if (!speakOnRef.current || gen !== s.gen) return;
    s.q.push(...splitForSpeech(text));
    if (s.running || !s.q.length) return;
    s.running = true;
    setQueueActive(true);
    void (async () => {
      try {
        while (s.q.length && gen === s.gen) await speak(s.q.shift()!);
      } finally {
        if (gen === s.gen) {
          s.running = false;
          setQueueActive(false);
        }
      }
    })();
  };
  const cancelSpeech = () => {
    const s = sq.current;
    s.gen++;
    s.q = [];
    s.running = false;
    setQueueActive(false);
    stopSpeaking();
  };

  useEffect(() => {
    void detectGpu().then((g) => {
      setGpu(g);
    });
    return () => {
      cancelSpeech();
      interruptGeneration();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // لیست مدل‌ها فقط وقتی کاربر تنظیمات را باز کرد خوانده می‌شود (کتابخانه‌ی سنگین است)
  useEffect(() => {
    if (!showAi || !gpu?.ok || options.length) return;
    void listOptions(gpu.f16).then((opts) => {
      setOptions(opts);
      setModelId((prev) => prev || opts[0]?.id || '');
    });
  }, [showAi, gpu, options.length]);

  useEffect(() => {
    scrollRef.current?.scrollTo({top: scrollRef.current.scrollHeight});
  }, [messages]);

  const rebuild = () => {
    indexRef.current = chunksRef.current.length ? buildIndex(chunksRef.current) : null;
  };

  const addFiles = async (files: FileList | File[]) => {
    const list = Array.from(files);
    if (!list.length) return;
    setLoadingDocs(true);
    const errs: string[] = [];
    for (const f of list) {
      if (chunksRef.current.some((c) => c.doc === f.name)) continue;
      try {
        const doc = await readFile(f);
        const start = chunksRef.current.length ? chunksRef.current[chunksRef.current.length - 1].id + 1 : 0;
        const cs = chunkDoc(doc, start);
        chunksRef.current.push(...cs);
        setDocs((p) => [...p, {name: f.name, chunks: cs.length, chars: doc.pages.reduce((a, pg) => a + pg.text.length, 0)}]);
      } catch (e) {
        errs.push(e instanceof Error ? e.message : `خواندن «${f.name}» ناموفق بود.`);
      }
    }
    rebuild();
    setDocMsg(errs.join(' '));
    setLoadingDocs(false);
  };

  const removeDoc = (name: string) => {
    chunksRef.current = chunksRef.current.filter((c) => c.doc !== name);
    rebuild();
    setDocs((p) => p.filter((d) => d.name !== name));
  };

  const loadLlm = async () => {
    if (!modelId) return;
    setLlmState('loading');
    setLlmError('');
    setLlmProg({text: 'در حال آماده‌سازی…', frac: 0});
    try {
      await loadModel(modelId, (text, frac) => setLlmProg({text, frac}));
      setLlmState('ready');
      setMode('llm');
    } catch (e) {
      setLlmState('error');
      setLlmError(
        e instanceof Error && e.message
          ? `${e.message} — اگر حافظه‌ی گرافیکی کم است، مدل سبک‌تر را انتخاب کنید.`
          : 'بارگذاری مدل ناموفق بود؛ مدل سبک‌تر را امتحان کنید.',
      );
    }
  };

  const dropLlm = async () => {
    interruptGeneration();
    await unloadModel();
    setLlmState('idle');
    setMode('fast');
  };

  const stopAll = () => {
    cancelSpeech();
    interruptGeneration();
  };

  const ask = async (raw: string) => {
    const q = raw.trim();
    if (!q || thinking) return;
    cancelSpeech();
    const gen = sq.current.gen;
    const base = ++idRef.current * 2;
    const botId = base + 1;
    setInput('');
    setMessages((m) => [...m, {id: base, role: 'user', text: q}, {id: botId, role: 'bot', text: '', pending: true}]);
    const setBot = (patch: Partial<Msg>) => setMessages((m) => m.map((x) => (x.id === botId ? {...x, ...patch} : x)));

    if (!indexRef.current) {
      setBot({text: 'ابتدا یک فایل (PDF، Word یا متنی) اضافه کنید تا از روی آن پاسخ بدهم.', pending: false});
      return;
    }
    setThinking(true);
    try {
      const prev = historyRef.current[historyRef.current.length - 1];
      const query = tokenize(q).length < 3 && prev ? `${prev.q} ${q}` : q; // پرسش‌های کوتاهِ دنباله‌دار
      const hits = search(indexRef.current, query, 4);
      let answer = '';
      let sources: string[] | undefined;
      if (!isRelevant(hits)) {
        answer = NOT_FOUND;
        setBot({text: answer, pending: false});
        enqueue(answer, gen);
      } else {
        sources = uniqueSources(hits);
        const useLlm = mode === 'llm' && llmState === 'ready' && !!loadedModel();
        let done = false;
        if (useLlm) {
          let pend = '';
          let shown = '';
          const flush = (final: boolean) => {
            for (;;) {
              const m = pend.match(/^[\s\S]{8,}?(?:[.!?؟۔]+(?=\s)|\n)/);
              if (!m) break;
              enqueue(m[0], gen);
              pend = pend.slice(m[0].length);
            }
            if (final && pend.trim()) {
              enqueue(pend, gen);
              pend = '';
            }
          };
          try {
            answer = await generate(buildMessages(q, hits, historyRef.current), (d) => {
              shown += d;
              pend += d;
              setBot({text: shown});
              flush(false);
            });
            flush(true);
            done = answer.length > 0;
          } catch (e) {
            if (shown.trim()) {
              answer = shown.trim();
              flush(true);
              done = true;
            } else {
              setLlmError(e instanceof Error ? e.message : 'تولید پاسخ با خطا مواجه شد؛ پاسخ سریع نمایش داده می‌شود.');
            }
          }
        }
        if (!done) {
          answer = extractiveAnswer(q, hits);
          enqueue(answer, gen);
        }
        setBot({text: answer, sources, pending: false});
      }
      historyRef.current = [...historyRef.current, {q, a: answer}].slice(-4);
    } finally {
      setThinking(false);
      setBot({pending: false});
    }
  };

  const busyOrSpeaking = thinking || speaking || queueActive;
  const hasDocs = docs.length > 0;
  const gpuMsg =
    gpu && !gpu.ok
      ? 'مرورگر شما WebGPU ندارد؛ برای پاسخ هوشمند از Chrome یا Edge نسخه‌ی جدید روی کامپیوتر استفاده کنید. «پاسخ سریع» همچنان کار می‌کند.'
      : '';

  return (
    <div
      className="flex-1 min-h-0 flex flex-col gap-2 text-neutral-100"
      onDragOver={(e) => e.preventDefault()}
      onDrop={(e) => {
        e.preventDefault();
        void addFiles(e.dataTransfer.files);
      }}
    >
      {/* فایل‌ها */}
      <div className="shrink-0 flex flex-col gap-1.5">
        <div className="flex items-center justify-between gap-2">
          <span className="text-[11px] text-neutral-400">منبع پاسخ‌ها (PDF، Word، متن)</span>
          <button
            type="button"
            onClick={() => fileRef.current?.click()}
            disabled={loadingDocs}
            className="flex items-center gap-1 bg-indigo-600 hover:bg-indigo-500 disabled:opacity-60 text-white px-2.5 py-1 rounded-lg text-[11px] font-medium cursor-pointer transition-colors whitespace-nowrap"
          >
            {loadingDocs ? <Loader2 className="animate-spin" size={12} /> : <Plus size={12} />} افزودن فایل
          </button>
          <input
            ref={fileRef}
            type="file"
            multiple
            hidden
            accept={ACCEPT}
            onChange={(e) => {
              const fl = e.target.files;
              if (fl) void addFiles(fl);
              e.currentTarget.value = '';
            }}
          />
        </div>
        {hasDocs && (
          <div className="flex flex-wrap gap-1 max-h-14 overflow-y-auto">
            {docs.map((d) => (
              <span
                key={d.name}
                title={`${toFaDigits(d.chunks)} بخش · ${toFaDigits(d.chars)} نویسه`}
                className="flex items-center gap-1 max-w-full bg-neutral-950 border border-neutral-800 rounded-md px-1.5 py-0.5 text-[11px] text-neutral-300"
              >
                <FileText size={11} className="shrink-0 text-indigo-300" />
                <span className="truncate max-w-[150px]">{d.name}</span>
                <button type="button" onClick={() => removeDoc(d.name)} className="shrink-0 text-neutral-500 hover:text-red-300 cursor-pointer" title="حذف فایل">
                  <X size={11} />
                </button>
              </span>
            ))}
          </div>
        )}
        {docMsg && <p className="text-[11px] text-amber-300 leading-4">{docMsg}</p>}
      </div>

      {/* گفتگو */}
      <div ref={scrollRef} className="flex-1 min-h-[120px] overflow-y-auto rounded-xl bg-neutral-950 border border-neutral-800 p-2 flex flex-col gap-2">
        {!messages.length && (
          <p className="m-auto text-center text-[11px] leading-5 text-neutral-500 px-3">
            {hasDocs
              ? 'سؤالتان را بنویسید؛ آواتار از روی فایل‌ها پاسخ می‌دهد و همزمان لب می‌زند.'
              : 'یک یا چند فایل اضافه کنید (یا بکشید و رها کنید)، بعد سؤال بپرسید. پردازش فایل‌ها فقط داخل مرورگر شما انجام می‌شود.'}
          </p>
        )}
        {messages.map((m) => (
          <div key={m.id} className={`max-w-[92%] rounded-xl px-2.5 py-1.5 text-xs leading-6 ${m.role === 'user' ? 'self-start bg-indigo-600/90 text-white' : 'self-end bg-neutral-900 border border-neutral-800 text-neutral-100'}`}>
            {m.pending && !m.text ? (
              <span className="flex items-center gap-1.5 text-neutral-400">
                <Loader2 className="animate-spin" size={12} /> در حال یافتن پاسخ…
              </span>
            ) : (
              <>
                <p className="whitespace-pre-wrap">{m.text}</p>
                {m.sources && m.sources.length > 0 && !m.pending && (
                  <p className="mt-1 text-[10px] leading-4 text-neutral-500">منبع: {m.sources.join(' · ')}</p>
                )}
              </>
            )}
          </div>
        ))}
      </div>

      {/* پیشرفت دانلود صدا */}
      {ttsProgress && (
        <div className="shrink-0 flex flex-col gap-1">
          <div className="flex items-center justify-between gap-2 text-[11px] text-indigo-300">
            <span className="truncate">{ttsProgress.message}</span>
            <span className="tabular-nums shrink-0">{toFaDigits(ttsProgress.percent)}٪</span>
          </div>
          <div className="w-full h-1.5 rounded-full bg-neutral-950 overflow-hidden border border-neutral-800">
            <div className="h-full bg-indigo-500 transition-all duration-200" style={{width: `${Math.max(4, ttsProgress.percent)}%`}} />
          </div>
        </div>
      )}
      {notice && <p className="shrink-0 text-[11px] text-amber-300 leading-4">{notice}</p>}

      {/* تنظیمات هوش مصنوعی محلی */}
      <div className="shrink-0 rounded-xl bg-neutral-950 border border-neutral-800">
        <button type="button" onClick={() => setShowAi((s) => !s)} className="w-full flex items-center justify-between gap-2 px-2.5 py-1.5 text-[11px] text-neutral-300 cursor-pointer">
          <span className="flex items-center gap-1.5">
            <Cpu size={12} className="text-indigo-300" />
            {llmState === 'ready' ? (mode === 'llm' ? 'پاسخ هوشمند (مدل محلی فعال)' : 'پاسخ سریع (بدون مدل)') : 'پاسخ هوشمند با مدل محلی رایگان'}
          </span>
          <span className="text-neutral-500">{showAi ? 'بستن' : 'تنظیم'}</span>
        </button>
        {showAi && (
          <div className="px-2.5 pb-2 flex flex-col gap-1.5 text-[11px] text-neutral-400">
            <p className="leading-5">
              مدل روی کارت گرافیک خودتان اجرا می‌شود؛ بدون API key و بدون توکن. بار اول دانلود می‌شود و در مرورگر می‌ماند. بدون مدل هم پاسخ سریعِ استخراجی از متن فایل داده می‌شود.
            </p>
            {gpuMsg && <p className="text-amber-300 leading-5">{gpuMsg}</p>}
            {gpu?.ok && (
              <>
                <select
                  value={modelId}
                  disabled={llmState === 'loading'}
                  onChange={(e) => setModelId(e.target.value)}
                  className="w-full rounded-lg bg-neutral-900 border border-neutral-800 focus:border-indigo-500 focus:outline-none px-2 py-1.5 text-xs text-neutral-200 disabled:opacity-60"
                >
                  {options.map((o) => (
                    <option key={o.id} value={o.id}>
                      {o.label} · {vramLabel(o.vramMB)}
                    </option>
                  ))}
                </select>
                {llmState === 'loading' && (
                  <div className="flex flex-col gap-1">
                    <div className="flex items-center justify-between gap-2 text-indigo-300">
                      <span className="truncate" dir="ltr">{llmProg.text}</span>
                      <span className="tabular-nums shrink-0">{toFaDigits(Math.round(llmProg.frac * 100))}٪</span>
                    </div>
                    <div className="w-full h-1.5 rounded-full bg-neutral-900 overflow-hidden border border-neutral-800">
                      <div className="h-full bg-indigo-500 transition-all" style={{width: `${Math.max(3, llmProg.frac * 100)}%`}} />
                    </div>
                  </div>
                )}
                {llmError && <p className="text-red-300 leading-5">{llmError}</p>}
                <div className="flex items-center gap-2">
                  {llmState !== 'ready' ? (
                    <button
                      type="button"
                      onClick={() => void loadLlm()}
                      disabled={llmState === 'loading' || !modelId}
                      className="flex-1 flex items-center justify-center gap-1 bg-indigo-600 hover:bg-indigo-500 disabled:opacity-60 text-white py-1.5 rounded-lg text-xs font-medium cursor-pointer transition-colors"
                    >
                      {llmState === 'loading' ? <Loader2 className="animate-spin" size={12} /> : <Cpu size={12} />} بارگذاری مدل
                    </button>
                  ) : (
                    <>
                      <div className="flex-1 grid grid-cols-2 gap-0.5 bg-neutral-900 border border-neutral-800 rounded-lg p-0.5">
                        {(['llm', 'fast'] as const).map((k) => (
                          <button
                            key={k}
                            type="button"
                            onClick={() => setMode(k)}
                            className={`py-1 rounded-md text-[11px] cursor-pointer transition-colors ${mode === k ? 'bg-indigo-600 text-white font-medium' : 'text-neutral-400 hover:text-neutral-200'}`}
                          >
                            {k === 'llm' ? 'هوشمند' : 'سریع'}
                          </button>
                        ))}
                      </div>
                      <button type="button" onClick={() => void dropLlm()} title="خارج کردن مدل از حافظه" className="p-1.5 rounded-lg bg-neutral-900 border border-neutral-800 text-neutral-400 hover:text-red-300 cursor-pointer">
                        <Trash2 size={13} />
                      </button>
                    </>
                  )}
                </div>
              </>
            )}
          </div>
        )}
      </div>

      {/* ورودی */}
      <form
        className="shrink-0 flex items-end gap-1.5"
        onSubmit={(e) => {
          e.preventDefault();
          void ask(input);
        }}
      >
        <button
          type="button"
          onClick={() => {
            if (speakOn) cancelSpeech();
            setSpeakOn((v) => !v);
          }}
          title={speakOn ? 'صدای آواتار روشن است' : 'صدای آواتار خاموش است'}
          className="shrink-0 p-2 rounded-lg bg-neutral-950 border border-neutral-800 text-neutral-300 hover:text-white cursor-pointer"
        >
          {speakOn ? <Volume2 size={15} /> : <VolumeX size={15} />}
        </button>
        <textarea
          dir="rtl"
          rows={1}
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
              e.preventDefault();
              void ask(input);
            }
          }}
          placeholder={hasDocs ? 'سؤال خود را بنویسید…' : 'ابتدا فایل اضافه کنید…'}
          className="flex-1 min-w-0 max-h-24 rounded-xl bg-neutral-950 border border-neutral-800 focus:border-indigo-500 focus:outline-none px-3 py-2 text-xs leading-5 text-neutral-100 placeholder:text-neutral-500 resize-none"
        />
        {busyOrSpeaking ? (
          <button type="button" onClick={stopAll} title="توقف" className="shrink-0 p-2.5 rounded-xl bg-neutral-800 hover:bg-neutral-700 text-neutral-100 cursor-pointer">
            <Square size={15} />
          </button>
        ) : (
          <button type="submit" disabled={!input.trim()} title="ارسال" className="shrink-0 p-2.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-white cursor-pointer">
            <Send size={15} className="rotate-180" />
          </button>
        )}
      </form>
    </div>
  );
}
