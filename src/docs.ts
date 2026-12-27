// خواندن فایل‌ها (PDF، Word، متنی) داخل مرورگر؛ هیچ‌چیزی به جایی ارسال نمی‌شود
import {cleanText, looksReversed, reverseLines, type DocText} from './rag';

export const ACCEPT = '.pdf,.docx,.txt,.md,.csv,.json,.log,.srt';
export const MAX_BYTES = 40 * 1024 * 1024;
const MAX_PDF_PAGES = 500;

function decodeText(buf: ArrayBuffer): string {
  try {
    return new TextDecoder('utf-8', {fatal: true}).decode(buf);
  } catch {
    // بسیاری از فایل‌های متنی فارسی قدیمی با ویندوز-۱۲۵۶ ذخیره شده‌اند
    return new TextDecoder('windows-1256').decode(buf);
  }
}

async function readPdf(buf: ArrayBuffer): Promise<{page: number; text: string}[]> {
  const pdfjs = await import('pdfjs-dist/legacy/build/pdf.mjs');
  if (typeof window !== 'undefined') {
    const worker = await import('pdfjs-dist/legacy/build/pdf.worker.min.mjs?url');
    pdfjs.GlobalWorkerOptions.workerSrc = worker.default;
  }
  const task = pdfjs.getDocument({data: new Uint8Array(buf), useSystemFonts: true});
  const pdf = await task.promise;
  const pages: {page: number; text: string}[] = [];
  const n = Math.min(pdf.numPages, MAX_PDF_PAGES);
  for (let p = 1; p <= n; p++) {
    const tc = await (await pdf.getPage(p)).getTextContent();
    let t = '';
    for (const it of tc.items) if ('str' in it) t += it.str + (it.hasEOL ? '\n' : '');
    pages.push({page: p, text: t});
  }
  await task.destroy();
  return pages;
}

/** متن فایل را برمی‌گرداند (data = محتوای خام فایل) */
export async function extractText(name: string, data: ArrayBuffer): Promise<DocText> {
  const ext = name.split('.').pop()?.toLowerCase() ?? '';
  if (data.byteLength > MAX_BYTES) throw new Error(`«${name}» بزرگ‌تر از ۴۰ مگابایت است.`);
  let pages: {page?: number; text: string}[];
  if (ext === 'pdf') {
    pages = await readPdf(data);
    if (!pages.some((p) => p.text.replace(/\s/g, '').length > 20))
      throw new Error(`«${name}» متن قابل‌خواندن ندارد (احتمالاً اسکن‌شده است). فایل متنی یا PDF قابل‌انتخاب‌شدن متن بدهید.`);
    if (looksReversed(pages.map((p) => p.text).join('\n'))) pages = pages.map((p) => ({...p, text: reverseLines(p.text)}));
  } else if (ext === 'docx') {
    // در مرورگر arrayBuffer، در Node (تست) buffer
    const opts = typeof Buffer !== 'undefined' ? {buffer: Buffer.from(data)} : {arrayBuffer: data};
    const mammoth = (await import('mammoth')).default;
    const r = await mammoth.extractRawText(opts as {arrayBuffer: ArrayBuffer});
    pages = [{text: r.value}];
  } else if (ext === 'doc') {
    throw new Error(`«${name}» فرمت قدیمی .doc است؛ لطفاً در Word آن را با «Save As» به .docx تبدیل کنید.`);
  } else if (['txt', 'md', 'csv', 'json', 'log', 'srt'].includes(ext)) {
    pages = [{text: decodeText(data)}];
  } else {
    throw new Error(`فرمت «${name}» پشتیبانی نمی‌شود (PDF، DOCX، TXT، MD، CSV).`);
  }
  pages = pages.map((p) => ({...p, text: cleanText(p.text)})).filter((p) => p.text.length > 0);
  if (!pages.length) throw new Error(`«${name}» خالی است.`);
  return {name, pages};
}

export async function readFile(file: File): Promise<DocText> {
  return extractText(file.name, await file.arrayBuffer());
}
