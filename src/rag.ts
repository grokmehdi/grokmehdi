// منطق خالص (بدون DOM) برای چت با فایل: نرمال‌سازی فارسی، تکه‌کردن، جستجوی BM25، پاسخ استخراجی

export interface DocText {
  name: string;
  pages: {page?: number; text: string}[];
}
export interface Chunk {
  id: number;
  doc: string;
  page?: number;
  text: string;
}
export interface Hit {
  chunk: Chunk;
  score: number;
  coverage: number; // نسبت کلمات سؤال که در این تکه هست (۰ تا ۱)
}

const FA_DIGITS = '۰۱۲۳۴۵۶۷۸۹';
export const toFaDigits = (n: number | string) => String(n).replace(/\d/g, (d) => FA_DIGITS[+d]);

/** پاک‌سازی متن برای نمایش (بدون تغییر حروف) */
export function cleanText(s: string): string {
  return s
    .normalize('NFKC')
    .replace(/[\u0000-\u0008\u000b\u000c\u000e-\u001f\u200e\u200f\u202a-\u202e\ufeff]/g, '')
    .replace(/[ \t\u00a0]+/g, ' ')
    .replace(/ ?\n ?/g, '\n')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
}

/** نرمال‌سازی برای تطبیق: یکسان‌سازی حروف عربی/فارسی، حذف اعراب و نیم‌فاصله، ارقام لاتین */
export function normalizeFa(s: string): string {
  return s
    .normalize('NFKC')
    .replace(/[\u064B-\u065F\u0670\u0640]/g, '')
    .replace(/ي/g, 'ی')
    .replace(/ك/g, 'ک')
    .replace(/[ۀة]/g, 'ه')
    .replace(/[أإآ]/g, 'ا')
    .replace(/ؤ/g, 'و')
    .replace(/[۰-۹]/g, (d) => String(d.charCodeAt(0) - 0x06f0))
    .replace(/[٠-٩]/g, (d) => String(d.charCodeAt(0) - 0x0660))
    .replace(/\u200c/g, '')
    .toLowerCase();
}

const STOP = new Set(
  (
    'و در به از که این آن با برای را است بود شد می نمی هم یا اما تا بر هر چه چی چرا کجا کی کدام چگونه چطور آیا ها های یک دو من تو ما شما او ای هست نیست باید شود شده کرد کند کنند دارد دارند بین پس نیز همه بعد قبل مورد درباره راجع بگو بگویید توضیح بده بدهید لطفا ولی اگر نیز تر ترین خود'
  )
    .split(' ')
    .map(normalizeFa),
);

const SUFFIXES = ['هایی', 'های', 'ترین', 'ها', 'ات', 'ان', 'ین', 'ای', 'ام', 'اش', 'یم', 'ید', 'ند', 'مان', 'تان', 'شان', 'تر', 'ی', 'ه'];

function stem(t: string): string {
  if (/^[a-z0-9]+$/.test(t)) return t.length > 3 && t.endsWith('s') ? t.slice(0, -1) : t;
  if (t.length <= 3) return t;
  for (const suf of SUFFIXES) if (t.length - suf.length >= 3 && t.endsWith(suf)) return t.slice(0, -suf.length);
  return t;
}

export function tokenize(s: string, dropStop = true): string[] {
  const out: string[] = [];
  for (const raw of normalizeFa(s).split(/[^\p{L}\p{N}]+/u)) {
    if (!raw) continue;
    if (dropStop && STOP.has(raw)) continue;
    out.push(stem(raw));
  }
  return out;
}

/** آیا متن PDF به‌صورت وارونه (ترتیب بصری) استخراج شده؟ */
export function looksReversed(text: string): boolean {
  const words = ['و', 'در', 'به', 'از', 'که', 'این', 'را', 'با', 'است', 'برای', 'آن', 'یک', 'های', 'شد'];
  const fwd = new Set(words);
  const rev = new Set(words.filter((w) => w.length > 1).map((w) => [...w].reverse().join('')));
  let f = 0, r = 0;
  for (const tok of normalizeFa(text).split(/[^\p{L}]+/u)) {
    if (fwd.has(tok)) f++;
    if (rev.has(tok)) r++;
  }
  return r >= 4 && r >= f * 1.5;
}

/** هر خط را کاراکتر‌به‌کاراکتر برمی‌گرداند (ارقام سالم می‌مانند) */
export function reverseLines(text: string): string {
  return text
    .split('\n')
    .map((line) => [...line].reverse().join('').replace(/\d+/g, (m) => [...m].reverse().join('')))
    .join('\n');
}

export function splitSentences(text: string): string[] {
  return text
    .split(/(?<=[.!?؟!۔…])\s+|\n+/u)
    .map((s) => s.trim())
    .filter(Boolean);
}

/** تکه‌کردن سند: جمله‌ها را تا حدود size کاراکتر کنار هم می‌گذارد و یک جمله هم‌پوشانی دارد */
export function chunkDoc(doc: DocText, startId = 0, size = 650): Chunk[] {
  const chunks: Chunk[] = [];
  let id = startId;
  for (const pg of doc.pages) {
    let sents: string[] = [];
    for (const s of splitSentences(pg.text)) {
      if (s.length <= size) sents.push(s);
      else for (let i = 0; i < s.length; i += size) sents.push(s.slice(i, i + size)); // جمله‌ی خیلی بلند
    }
    let cur: string[] = [], len = 0;
    const flush = () => {
      if (!cur.length) return;
      chunks.push({id: id++, doc: doc.name, page: pg.page, text: cur.join(' ')});
    };
    for (const s of sents) {
      if (len + s.length > size && cur.length) {
        flush();
        const last = cur[cur.length - 1];
        cur = last.length < 160 ? [last] : [];
        len = cur.reduce((a, b) => a + b.length, 0);
      }
      cur.push(s);
      len += s.length + 1;
    }
    flush();
  }
  return chunks;
}

export interface Index {
  chunks: Chunk[];
  tf: Map<string, number>[];
  df: Map<string, number>;
  len: number[];
  avg: number;
}

export function buildIndex(chunks: Chunk[]): Index {
  const tf: Map<string, number>[] = [], df = new Map<string, number>(), len: number[] = [];
  for (const c of chunks) {
    const m = new Map<string, number>();
    const toks = tokenize(c.text);
    for (const t of toks) m.set(t, (m.get(t) ?? 0) + 1);
    for (const t of m.keys()) df.set(t, (df.get(t) ?? 0) + 1);
    tf.push(m);
    len.push(toks.length || 1);
  }
  return {chunks, tf, df, len, avg: len.reduce((a, b) => a + b, 0) / Math.max(1, len.length)};
}

export function search(index: Index, query: string, k = 4): Hit[] {
  let q = tokenize(query);
  if (!q.length) q = tokenize(query, false);
  q = [...new Set(q)];
  if (!q.length || !index.chunks.length) return [];
  const N = index.chunks.length, k1 = 1.4, b = 0.75;
  // کلماتی که اصلاً در هیچ‌کدام از فایل‌ها نیستند (کلمات پرسشی/محاوره‌ای) در پوشش حساب نمی‌شوند
  const known = q.filter((t) => index.df.has(t)).length;
  if (!known) return [];
  const hits: Hit[] = [];
  for (let i = 0; i < N; i++) {
    let score = 0, matched = 0;
    for (const t of q) {
      const f = index.tf[i].get(t);
      if (!f) continue;
      matched++;
      const df = index.df.get(t) ?? 0;
      const idf = Math.log(1 + (N - df + 0.5) / (df + 0.5));
      score += (idf * f * (k1 + 1)) / (f + k1 * (1 - b + (b * index.len[i]) / index.avg));
    }
    if (score > 0) hits.push({chunk: index.chunks[i], score, coverage: matched / known});
  }
  hits.sort((a, b2) => b2.score - a.score);
  return hits.slice(0, k);
}

/** آیا بهترین نتیجه واقعاً به سؤال مربوط است؟ */
export function isRelevant(hits: Hit[]): boolean {
  return hits.length > 0 && hits[0].coverage >= 0.34 && hits[0].score >= 0.5;
}

export function sourceLabel(c: Chunk): string {
  return c.page ? `${c.doc}، صفحه ${toFaDigits(c.page)}` : c.doc;
}

export function uniqueSources(hits: Hit[], max = 3): string[] {
  return [...new Set(hits.map((h) => sourceLabel(h.chunk)))].slice(0, max);
}

/** پاسخ بدون مدل: مرتبط‌ترین جمله‌ها از بهترین تکه‌ها */
export function extractiveAnswer(query: string, hits: Hit[], maxChars = 420): string {
  const q = new Set(tokenize(query));
  const cands: {s: string; score: number; order: number}[] = [];
  let order = 0;
  const seen = new Set<string>();
  for (const h of hits.slice(0, 3)) {
    for (const s of splitSentences(h.chunk.text)) {
      const key = normalizeFa(s);
      if (seen.has(key)) continue; // تکه‌ها هم‌پوشانی دارند
      seen.add(key);
      const toks = tokenize(s);
      let sc = 0;
      for (const t of new Set(toks)) if (q.has(t)) sc++;
      cands.push({s, score: sc + h.score * 0.05, order: order++});
    }
  }
  const best = Math.max(0, ...cands.map((c) => c.score));
  const picked = cands.filter((c) => c.score >= Math.max(1, best * 0.6)).sort((a, b) => b.score - a.score);
  const chosen: typeof cands = [];
  let total = 0;
  for (const c of picked) {
    if (total + c.s.length > maxChars && chosen.length) break;
    chosen.push(c);
    total += c.s.length + 1;
    if (chosen.length >= 3) break;
  }
  if (!chosen.length && cands.length) chosen.push(...cands.slice(0, 2));
  return chosen.sort((a, b) => a.order - b.order).map((c) => c.s).join(' ');
}

/** متن منبع برای مدل زبانی */
export function buildContext(hits: Hit[], maxChars = 2600): string {
  let out = '', n = 1;
  for (const h of hits) {
    const block = `[${toFaDigits(n)}] (${sourceLabel(h.chunk)})\n${h.chunk.text}\n\n`;
    if (out.length + block.length > maxChars && n > 1) break;
    out += block;
    n++;
  }
  return out.trim();
}

/** حذف نشانه‌های markdown و ارجاع‌ها تا متن برای خواندن مناسب شود */
export function cleanForSpeech(text: string): string {
  return text
    .replace(/<think>[\s\S]*?<\/think>/g, '')
    .replace(/\[(\d+|[۰-۹]+)\]/g, '')
    .replace(/https?:\/\/\S+/g, '')
    .replace(/!?\[([^\]]*)\]\([^)]*\)/g, '$1')
    .replace(/[*_`#>~|]+/g, '')
    .replace(/^\s*[-•]\s+/gm, '')
    .replace(/\s+/g, ' ')
    .trim();
}

/** تقسیم متن به تکه‌های کوتاه برای گفتار پشت‌سرهم */
export function splitForSpeech(text: string, max = 200): string[] {
  const parts: string[] = [];
  let cur = '';
  const push = () => {
    if (cur.trim()) parts.push(cur.trim());
    cur = '';
  };
  for (const s of splitSentences(cleanForSpeech(text))) {
    if (s.length > max) {
      push();
      let rest = s;
      while (rest.length > max) {
        let cut = Math.max(rest.lastIndexOf('،', max), rest.lastIndexOf(',', max), rest.lastIndexOf(' ', max));
        if (cut < max * 0.4) cut = max;
        parts.push(rest.slice(0, cut + 1).trim());
        rest = rest.slice(cut + 1);
      }
      cur = rest;
    } else if ((cur + ' ' + s).length > max) {
      push();
      cur = s;
    } else cur = cur ? cur + ' ' + s : s;
  }
  push();
  return parts.filter((p) => /[\p{L}\p{N}]/u.test(p));
}
