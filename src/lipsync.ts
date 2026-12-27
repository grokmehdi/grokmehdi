// Persian phoneme-to-viseme lip-sync engine & free browser Web Speech helper (no API key)

export type VisemeId = 'SIL' | 'AA' | 'EE' | 'OO' | 'MBP' | 'FV' | 'SZ' | 'TD' | 'KG';

export interface VisemeState {
  jawOpen: number;
  mouthWide: number; // -1 (puckered/narrow) to +1 (stretched/wide)
  mouthRound: number; // 0 to 1
  lipPress: number; // 0 to 1 (bilabial closure for ب/پ/م)
  upperLipRaise: number; // 0 to 1 (shows upper teeth slightly)
  tongueTip: number; // 0 to 1 (subtle tongue lift for ت/د/ن/ل/ر)
}

export const NEUTRAL_VISEME: VisemeState = {
  jawOpen: 0,
  mouthWide: 0,
  mouthRound: 0,
  lipPress: 0,
  upperLipRaise: 0,
  tongueTip: 0,
};

const VISEME_PRESETS: Record<VisemeId, VisemeState> = {
  SIL: NEUTRAL_VISEME,
  AA: {jawOpen: 0.94, mouthWide: 0.14, mouthRound: 0.1, lipPress: 0, upperLipRaise: 0.42, tongueTip: 0.08},
  EE: {jawOpen: 0.32, mouthWide: 0.85, mouthRound: 0, lipPress: 0, upperLipRaise: 0.36, tongueTip: 0.25},
  OO: {jawOpen: 0.42, mouthWide: -0.58, mouthRound: 0.95, lipPress: 0, upperLipRaise: 0.1, tongueTip: 0},
  MBP: {jawOpen: 0.0, mouthWide: -0.14, mouthRound: 0.14, lipPress: 0.98, upperLipRaise: 0, tongueTip: 0},
  FV: {jawOpen: 0.16, mouthWide: 0.22, mouthRound: 0.04, lipPress: 0.56, upperLipRaise: 0.26, tongueTip: 0},
  SZ: {jawOpen: 0.24, mouthWide: 0.48, mouthRound: 0.02, lipPress: 0, upperLipRaise: 0.32, tongueTip: 0.38},
  TD: {jawOpen: 0.38, mouthWide: 0.2, mouthRound: 0.04, lipPress: 0, upperLipRaise: 0.24, tongueTip: 0.78},
  KG: {jawOpen: 0.5, mouthWide: 0.04, mouthRound: 0.18, lipPress: 0, upperLipRaise: 0.18, tongueTip: 0.12},
};

export interface VisemeEvent {
  viseme: VisemeId;
  start: number;
  end: number;
  wordIndex: number;
  emphasis: number;
}

export interface WordTiming {
  text: string;
  charStart: number;
  charEnd: number;
  start: number;
  end: number;
}

export interface SpeechTimeline {
  words: WordTiming[];
  events: VisemeEvent[];
  totalDuration: number;
}

export interface TimelineSample {
  target: VisemeState;
  viseme: VisemeId;
  wordIndex: number;
  emphasis: number;
  progress: number;
}

function normalizePersianChar(ch: string): string {
  switch (ch) {
    case 'ي':
    case 'ى':
    case 'ئ':
      return 'ی';
    case 'ك':
      return 'ک';
    case 'أ':
    case 'إ':
    case 'ٱ':
      return 'ا';
    case 'ة':
    case 'ۀ':
      return 'ه';
    case 'ؤ':
      return 'و';
    default:
      return ch;
  }
}

function charToViseme(raw: string): {id: VisemeId; weight: number; isVowel: boolean; emphasis: number} | null {
  const ch = normalizePersianChar(raw);

  // Persian diacritics (short vowels)
  if (ch === '\u064e' || ch === '\u064b') return {id: 'AA', weight: 0.9, isVowel: true, emphasis: 0.65}; // fatha / tanvin
  if (ch === '\u0650' || ch === '\u064d') return {id: 'EE', weight: 0.85, isVowel: true, emphasis: 0.55}; // kasra
  if (ch === '\u064f' || ch === '\u064c') return {id: 'OO', weight: 0.9, isVowel: true, emphasis: 0.6}; // damma
  if (ch === '\u0651' || ch === '\u0652' || ch === '\u200c' || ch === '\u0640') return null; // shadda/sukun/ZWNJ/tatweel

  switch (ch) {
    case 'آ':
    case 'ا':
    case 'ء':
      return {id: 'AA', weight: ch === 'آ' ? 1.45 : 1.15, isVowel: true, emphasis: 0.9};
    case 'ی':
      return {id: 'EE', weight: 1.15, isVowel: true, emphasis: 0.72};
    case 'و':
      return {id: 'OO', weight: 1.2, isVowel: true, emphasis: 0.78};
    case 'ب':
    case 'پ':
    case 'م':
      return {id: 'MBP', weight: 0.85, isVowel: false, emphasis: 0.45};
    case 'ف':
      return {id: 'FV', weight: 0.9, isVowel: false, emphasis: 0.35};
    case 'س':
    case 'ص':
    case 'ث':
    case 'ز':
    case 'ذ':
    case 'ض':
    case 'ظ':
    case 'ش':
    case 'ژ':
    case 'ج':
    case 'چ':
      return {id: 'SZ', weight: 0.92, isVowel: false, emphasis: 0.42};
    case 'ت':
    case 'ط':
    case 'د':
    case 'ن':
    case 'ل':
    case 'ر':
      return {id: 'TD', weight: 0.82, isVowel: false, emphasis: 0.4};
    case 'ک':
    case 'گ':
    case 'ق':
    case 'غ':
    case 'خ':
    case 'ح':
    case 'ع':
    case 'ه':
      return {id: 'KG', weight: 0.95, isVowel: false, emphasis: 0.5};
    default: {
      // Fallback for Latin words or digits mixed inside Persian sentences
      const lower = ch.toLowerCase();
      if ('a'.includes(lower)) return {id: 'AA', weight: 1.1, isVowel: true, emphasis: 0.85};
      if ('ei'.includes(lower)) return {id: 'EE', weight: 1.0, isVowel: true, emphasis: 0.65};
      if ('ou'.includes(lower)) return {id: 'OO', weight: 1.05, isVowel: true, emphasis: 0.72};
      if ('bpm'.includes(lower)) return {id: 'MBP', weight: 0.85, isVowel: false, emphasis: 0.45};
      if ('fv'.includes(lower)) return {id: 'FV', weight: 0.85, isVowel: false, emphasis: 0.35};
      if ('szcjx'.includes(lower)) return {id: 'SZ', weight: 0.9, isVowel: false, emphasis: 0.4};
      if ('tdnlr'.includes(lower)) return {id: 'TD', weight: 0.8, isVowel: false, emphasis: 0.38};
      if ('kgqhw'.includes(lower)) return {id: 'KG', weight: 0.9, isVowel: false, emphasis: 0.48};
      if (/\d/.test(lower)) return {id: 'AA', weight: 0.9, isVowel: true, emphasis: 0.5};
      return null;
    }
  }
}

function punctuationPause(token: string): number {
  if (/[.!?؟…\n]/.test(token)) return 0.36;
  if (/[,،;؛:]/.test(token)) return 0.2;
  return 0.055;
}

export function buildSpeechTimeline(text: string, rate = 1): SpeechTimeline {
  const safeRate = Math.min(1.6, Math.max(0.55, rate || 1));
  const baseUnit = 0.072 / safeRate;
  const words: WordTiming[] = [];
  const events: VisemeEvent[] = [];

  const regex = /\S+/g;
  let match: RegExpExecArray | null;
  let cursor = 0.04;

  while ((match = regex.exec(text)) !== null) {
    const rawWord = match[0];
    const charStart = match.index;
    const charEnd = charStart + rawWord.length;
    const wordIndex = words.length;
    const wordStart = cursor;

    const chars = Array.from(rawWord);
    const seq: Array<{id: VisemeId; weight: number; isVowel: boolean; emphasis: number}> = [];

    for (let i = 0; i < chars.length; i++) {
      const token = charToViseme(chars[i]);
      if (!token) continue;
      seq.push(token);

      // Persian omits most short vowels (َ ِ ُ), so insert natural brief vowel transitions between consonants.
      if (!token.isVowel && i < chars.length - 1) {
        const nextToken = charToViseme(chars[i + 1]);
        if (nextToken && !nextToken.isVowel) {
          const filler: VisemeId = (i + wordIndex) % 3 === 0 ? 'EE' : 'AA';
          seq.push({id: filler, weight: 0.58, isVowel: true, emphasis: 0.55});
        }
      }
    }

    // Ensure short single-consonant words still show a brief natural mouth opening.
    if (seq.length === 0) {
      seq.push({id: 'SIL', weight: 0.8, isVowel: false, emphasis: 0});
    } else if (!seq.some((s) => s.isVowel)) {
      seq.push({id: 'AA', weight: 0.55, isVowel: true, emphasis: 0.45});
    }

    for (const s of seq) {
      const dur = Math.max(0.036, s.weight * baseUnit);
      events.push({
        viseme: s.id,
        start: cursor,
        end: cursor + dur,
        wordIndex,
        emphasis: s.emphasis,
      });
      cursor += dur;
    }

    const pause = punctuationPause(rawWord) / safeRate;
    words.push({
      text: rawWord,
      charStart,
      charEnd,
      start: wordStart,
      end: cursor,
    });

    if (pause > 0.02) {
      events.push({
        viseme: 'SIL',
        start: cursor,
        end: cursor + pause,
        wordIndex,
        emphasis: 0,
      });
      cursor += pause;
    }
  }

  return {
    words,
    events,
    totalDuration: cursor,
  };
}

export function findWordIndexByChar(timeline: SpeechTimeline, charIndex: number): number {
  const words = timeline.words;
  for (let i = 0; i < words.length; i++) {
    if (charIndex >= words[i].charStart && charIndex <= words[i].charEnd) {
      return i;
    }
    if (charIndex < words[i].charStart) {
      return i;
    }
  }
  return Math.max(0, words.length - 1);
}

export function sampleTimeline(timeline: SpeechTimeline, elapsed: number): TimelineSample {
  if (!timeline.events.length || elapsed <= 0 || elapsed >= timeline.totalDuration) {
    return {
      target: NEUTRAL_VISEME,
      viseme: 'SIL',
      wordIndex: -1,
      emphasis: 0,
      progress: elapsed >= timeline.totalDuration ? 1 : 0,
    };
  }

  // Binary search active event
  let lo = 0;
  let hi = timeline.events.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (timeline.events[mid].end <= elapsed) lo = mid + 1;
    else hi = mid;
  }

  const ev = timeline.events[lo];
  const preset = VISEME_PRESETS[ev.viseme];
  return {
    target: preset,
    viseme: ev.viseme,
    wordIndex: ev.wordIndex,
    emphasis: ev.emphasis,
    progress: timeline.totalDuration > 0 ? Math.min(1, elapsed / timeline.totalDuration) : 1,
  };
}

export function sortVoicesForPersian(voices: SpeechSynthesisVoice[]): SpeechSynthesisVoice[] {
  return [...voices].sort((a, b) => {
    const aFa = /^fa\b/i.test(a.lang) ? 0 : /persian|farsi|فارسی/i.test(a.name) ? 1 : 2;
    const bFa = /^fa\b/i.test(b.lang) ? 0 : /persian|farsi|فارسی/i.test(b.name) ? 1 : 2;
    if (aFa !== bFa) return aFa - bFa;
    if (a.lang === 'fa-IR' && b.lang !== 'fa-IR') return -1;
    if (b.lang === 'fa-IR' && a.lang !== 'fa-IR') return 1;
    return a.name.localeCompare(b.name);
  });
}

export function isPersianVoice(voice: SpeechSynthesisVoice | null | undefined): boolean {
  if (!voice) return false;
  return /^fa\b/i.test(voice.lang) || /persian|farsi|فارسی/i.test(voice.name);
}
