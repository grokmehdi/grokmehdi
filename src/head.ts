// محاسبه‌ی هندسه‌ی سر (بدون وابستگی به DOM تا قابل تست باشد)
export const HAIR = 1, SKIN = 2, FACE = 3;

export function distance(inside: Uint8Array, W: number, H: number) {
  const d = new Float32Array(W * H);
  const g = (x: number, y: number) => (x < 0 || y < 0 || x >= W || y >= H ? 0 : d[y * W + x]);
  for (let i = 0; i < d.length; i++) d[i] = inside[i] ? 1e9 : 0;
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++)
      if (d[y * W + x]) d[y * W + x] = Math.min(d[y * W + x], g(x - 1, y) + 1, g(x, y - 1) + 1, g(x - 1, y - 1) + 1.414, g(x + 1, y - 1) + 1.414);
  for (let y = H - 1; y >= 0; y--)
    for (let x = W - 1; x >= 0; x--)
      if (d[y * W + x]) d[y * W + x] = Math.min(d[y * W + x], g(x + 1, y) + 1, g(x, y + 1) + 1, g(x + 1, y + 1) + 1.414, g(x - 1, y + 1) + 1.414);
  return d;
}

const smooth = (t: number) => { t = Math.min(1, Math.max(0, t)); return t * t * (3 - 2 * t); };

export type Pt = {x: number; y: number; z: number};

export function computeHead(mask: Uint8Array, mw: number, mh: number, pts: Pt[], tris: ArrayLike<number>, aspect: number) {
  const G = 200, Hg = Math.max(1, Math.round(G / aspect)), W = G + 1, H = Hg + 1, N = W * H;
  const cell = aspect / G;
  const nb = [-1, 1, -W, W];

  const cls = new Uint8Array(N);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) cls[y * W + x] = mask[Math.round((y / Hg) * (mh - 1)) * mw + Math.round((x / G) * (mw - 1))];

  // ۱) عمق صورت از مش لندمارک‌ها
  const hull = new Uint8Array(N), zf = new Float32Array(N);
  for (let t = 0; t < tris.length; t += 3) {
    const a = pts[tris[t]], b = pts[tris[t + 1]], c = pts[tris[t + 2]];
    const ax = a.x * G, ay = a.y * Hg, bx = b.x * G, by = b.y * Hg, cx = c.x * G, cy = c.y * Hg;
    const den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy);
    if (Math.abs(den) < 1e-9) continue;
    for (let y = Math.max(0, Math.floor(Math.min(ay, by, cy))); y <= Math.min(Hg, Math.ceil(Math.max(ay, by, cy))); y++)
      for (let x = Math.max(0, Math.floor(Math.min(ax, bx, cx))); x <= Math.min(G, Math.ceil(Math.max(ax, bx, cx))); x++) {
        const l1 = ((by - cy) * (x - cx) + (cx - bx) * (y - cy)) / den;
        const l2 = ((cy - ay) * (x - cx) + (ax - cx) * (y - cy)) / den;
        const l3 = 1 - l1 - l2;
        if (l1 >= -0.02 && l2 >= -0.02 && l3 >= -0.02) {
          hull[y * W + x] = 1;
          zf[y * W + x] = -(l1 * a.z + l2 * b.z + l3 * c.z) * aspect;
        }
      }
  }

  let xMin = G, xMax = 0, yMin = Hg, yMax = 0;
  for (let i = 0; i < N; i++)
    if (hull[i]) { const x = i % W, y = (i / W) | 0; xMin = Math.min(xMin, x); xMax = Math.max(xMax, x); yMin = Math.min(yMin, y); yMax = Math.max(yMax, y); }
  const R = Math.min(70, Math.max(20, Math.round(0.5 * (xMax - xMin) * 0.95))), B = Math.round(R * 0.65);
  const thrRow = yMin + 0.62 * (yMax - yMin);

  // عمق میانی سر = میانگین عمق لبه‌ی صورت (محل گوش‌ها)
  let zs = 0, zn = 0, start = -1;
  for (let i = 0; i < N; i++)
    if (hull[i]) {
      if (start < 0) start = i;
      if (nb.some((o) => !hull[i + o])) { zs += zf[i]; zn++; }
    }
  const zmid = zn ? zs / zn : 0;
  let sx = 0, sy = 0;
  for (const p of pts) { sx += p.x; sy += p.y; }
  const seed = Math.round((sy / pts.length) * Hg) * W + Math.round((sx / pts.length) * G);

  // ۲) ناحیه‌ی سر: مو + صورت + پوست نزدیک صورت (گوش/گردن)، فقط بخش متصل به صورت
  const dh = distance(hull.map((v) => (v ? 0 : 1)) as Uint8Array, W, H);
  const cand = (i: number) => hull[i] || cls[i] === HAIR || cls[i] === FACE || (cls[i] === SKIN && dh[i] <= 12);
  const region = new Uint8Array(N);
  const startIdx = hull[seed] ? seed : start;
  const stack = startIdx >= 0 ? [startIdx] : [];
  if (startIdx >= 0) region[startIdx] = 1;
  while (stack.length) {
    const i = stack.pop()!, x = i % W;
    for (const o of nb) {
      const j = i + o;
      if (j < 0 || j >= N || region[j] || (o === -1 && x === 0) || (o === 1 && x === W - 1) || !cand(j)) continue;
      region[j] = 1;
      stack.push(j);
    }
  }

  // پرکردن شکاف‌های کوچک (بین مو و پیشانی و ...) با closing و پر کردن حفره‌ها
  const region0 = Uint8Array.from(region);
  const dr = distance(region.map((v) => (v ? 0 : 1)) as Uint8Array, W, H);
  const dil = Uint8Array.from(dr, (v) => (v <= 4 ? 1 : 0));
  const er = distance(dil, W, H);
  for (let i = 0; i < N; i++) if (!region[i] && dil[i] && er[i] > 4) region[i] = 1;
  const outside = new Uint8Array(N), st: number[] = [];
  for (let i = 0; i < N; i++) {
    const x = i % W, y = (i / W) | 0;
    if ((x === 0 || y === 0 || x === W - 1 || y === H - 1) && !region[i]) { outside[i] = 1; st.push(i); }
  }
  while (st.length) {
    const i = st.pop()!, x = i % W;
    for (const o of nb) {
      const j = i + o;
      if (j < 0 || j >= N || outside[j] || region[j] || (o === -1 && x === 0) || (o === 1 && x === W - 1)) continue;
      outside[j] = 1; st.push(j);
    }
  }
  for (let i = 0; i < N; i++) if (!outside[i]) region[i] = 1;

  let hairBelow = 0;
  for (let i = 0; i < N; i++) if (region[i] && cls[i] === HAIR && ((i / W) | 0) > thrRow) hairBelow++;
  const longHair = hairBelow > 0.08 * (xMax - xMin) * (yMax - yMin);

  // ۳) امتداد عمق صورت به بیرون (نزدیک‌ترین مقدار + هموارسازی)
  const ze = Float32Array.from(zf), filled = Uint8Array.from(hull), queue: number[] = [];
  for (let i = 0; i < N; i++) if (hull[i]) queue.push(i);
  for (let q = 0; q < queue.length; q++) {
    const i = queue[q], x = i % W;
    for (const o of nb) {
      const j = i + o;
      if (j < 0 || j >= N || filled[j] || !region[j] || (o === -1 && x === 0) || (o === 1 && x === W - 1)) continue;
      filled[j] = 1; ze[j] = ze[i]; queue.push(j);
    }
  }
  for (let it = 0; it < 8; it++)
    for (let i = 0; i < N; i++)
      if (region[i] && !hull[i]) {
        let s = 0, n = 0;
        for (const o of nb) { const j = i + o; if (j >= 0 && j < N && region[j]) { s += ze[j]; n++; } }
        if (n) ze[i] = s / n;
      }

  // ۴) جمجمه‌ی بیضوی + پرده‌ی نازک برای موی آویزان
  const ds = distance(region, W, H);
  const xc = (xMin + xMax) / 2, ea = Math.max(1, 0.5 * (xMax - xMin) * 1.15);
  let top = Hg;
  for (let i = 0; i < N; i++) if (region[i] && Math.abs((i % W) - xc) < 0.5 * ea) top = Math.min(top, (i / W) | 0);
  const eb = Math.max(0.5 * (yMax - top), ea * 0.8), yc = top + eb, ec = 1.1 * ea;
  const dIn = distance(hull, W, H);
  let zi = 0, zn2 = 0;
  for (let i = 0; i < N; i++) if (hull[i] && dIn[i] > 6) { zi += zf[i]; zn2++; }
  const zc = (zn2 ? zi / zn2 : zmid) - 0.95 * ec * cell;
  const edge = (d: number, r: number) => { const t = 1 - Math.min(d, r) / r; return Math.sqrt(1 - t * t); };
  const zFront = new Float32Array(N), zBack = new Float32Array(N), amp = new Float32Array(N), blobF = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    if (!region[i]) { zFront[i] = zBack[i] = blobF[i] = zc; continue; }
    const x = i % W, y = (i / W) | 0;
    const q = ((x - xc) / ea) ** 2 + ((y - yc) / eb) ** 2;
    const headAmp = q < 1 ? ec * Math.sqrt(1 - q) * edge(ds[i], 6) : 0;
    amp[i] = Math.max(headAmp, 0.35 * ec * edge(ds[i], 12));
    const blob = zc + amp[i] * cell, back = zc - amp[i] * cell;
    blobF[i] = blob;
    let f = hull[i] ? zf[i] : ze[i] + (blob - ze[i]) * smooth(dh[i] / B);
    if (cls[i] === HAIR) f += 0.02 * smooth(ds[i] / 10); // کمی حجم برای مو
    zFront[i] = Math.max(f, back + 0.002);
    zBack[i] = back;
  }
  // لبه‌ی تصویر: جلو و پشت به هم می‌رسند تا شکافی باقی نماند
  for (let i = 0; i < N; i++) {
    const x = i % W, y = (i / W) | 0;
    if (x === 0 || y === 0 || x === W - 1 || y === H - 1) zFront[i] = zBack[i] = zc;
  }
  for (let it = 0; it < 2; it++) {
    const c = Float32Array.from(zFront);
    for (let i = 0; i < N; i++)
      if (region[i] && ds[i] > 1.5) {
        let s = c[i], n = 1;
        for (const o of nb) { s += c[i + o]; n++; }
        zFront[i] = s / n;
      }
  }

  // زیرلایه‌ی بسته (سطح جلوی سر زیر عکس): هرجا عکس شفاف شد، این لایه دیده می‌شود و شکافی نمی‌ماند
  const zUnder = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const x = i % W, y = (i / W) | 0;
    if (!region[i] || x === 0 || y === 0 || x === W - 1 || y === H - 1) { zUnder[i] = zc; continue; }
    zUnder[i] = Math.max(Math.min(blobF[i], zFront[i] - 0.003), zBack[i] + 0.0005);
  }

  // سلول‌ها
  const addC = new Uint8Array(G * Hg), anyC = new Uint8Array(G * Hg), allC = new Uint8Array(G * Hg), hullC = new Uint8Array(G * Hg);
  for (let y = 0; y < Hg; y++)
    for (let x = 0; x < G; x++) {
      const a = y * W + x, k = [a, a + 1, a + W, a + W + 1];
      anyC[y * G + x] = k.some((i) => region[i]) ? 1 : 0;
      allC[y * G + x] = k.every((i) => region[i]) ? 1 : 0;
      addC[y * G + x] = k.some((i) => region[i] && !region0[i]) ? 1 : 0;
      hullC[y * G + x] = k.every((i) => hull[i]) ? 1 : 0;
    }
  return {zUnder, yMin, yMax, thrRow, longHair, ds, R, amp, ec, G, Hg, W, H, cell, cls, region, zFront, zBack, zmid, anyC, allC, hullC, addC};
}

export type Head = ReturnType<typeof computeHead>;

const hh = (a: number, b: number) => {
  let h = (Math.imul(a | 0, 374761393) + Math.imul(b | 0, 668265263)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967295;
};

// بافت پشت سر: رشته‌های مو با رنگ‌های واقعی موی عکس + سایه‌ی حجمی؛ پایین گردن (برای موی کوتاه) رنگ پوست
export function backPixels(src: ArrayLike<number>, cw: number, ch: number, classAt: (x: number, y: number) => number, h: Head) {
  const hp: number[] = [];
  let sr = 0, sg = 0, sb = 0, sn = 0;
  for (let y = 0; y < ch; y++)
    for (let x = 0; x < cw; x++) {
      const ci = Math.min(h.Hg - 1, Math.floor((y / ch) * h.Hg)) * h.G + Math.min(h.G - 1, Math.floor((x / cw) * h.G));
      if (!h.anyC[ci]) continue;
      const c = classAt(x, y), i = (y * cw + x) * 4;
      if (c === HAIR && (x + y * 3) % 4 === 0) hp.push(src[i], src[i + 1], src[i + 2]);
      else if (c === FACE) { sr += src[i]; sg += src[i + 1]; sb += src[i + 2]; sn++; }
    }
  // حذف نمونه‌های پرت (خیلی روشن یا مایل به قرمز/پوست) تا رشته‌ها تمیز بمانند
  const lum = (k: number) => 0.3 * hp[k] + 0.59 * hp[k + 1] + 0.11 * hp[k + 2];
  const ls: number[] = [];
  for (let k = 0; k < hp.length; k += 3) ls.push(lum(k));
  ls.sort((a, b) => a - b);
  const cut = ls.length ? ls[Math.floor(ls.length * 0.92)] : 255;
  const hf: number[] = [];
  for (let k = 0; k < hp.length; k += 3)
    if (lum(k) <= cut && !(hp[k] - hp[k + 2] > 45 && hp[k] > hp[k + 1] * 1.35)) hf.push(hp[k], hp[k + 1], hp[k + 2]);
  const n = hf.length / 3;
  const skin = sn ? [sr / sn, sg / sn, sb / sn] : [150, 120, 100];
  const out = new Uint8ClampedArray(cw * ch * 4);
  const thrPx = (h.thrRow / h.Hg) * ch;
  for (let y = 0; y < ch; y++)
    for (let x = 0; x < cw; x++) {
      const i = (y * cw + x) * 4;
      out[i + 3] = 255;
      const ci = Math.min(h.Hg - 1, Math.floor((y / ch) * h.Hg)) * h.G + Math.min(h.G - 1, Math.floor((x / cw) * h.G));
      const vi = Math.min(h.H - 1, Math.round((y / ch) * h.Hg)) * h.W + Math.min(h.W - 1, Math.round((x / cw) * h.G));
      let r = 40, g = 30, b = 26;
      if (h.longHair || y < thrPx) {
        const xs = x + Math.sin(y / 22 + hh(Math.floor(x / 14), 9) * 6.28) * 3; // تموج رشته‌ها
        const s = Math.floor(xs / 2.5), L = 18 + hh(s, 2) * 34, m = Math.floor((y + hh(s, 1) * 80) / L);
        if (n >= 30) { const k = Math.min(n - 1, Math.floor(hh(s, m + 7) * n)) * 3; r = hf[k]; g = hf[k + 1]; b = hf[k + 2]; }
        const br = 0.85 + 0.3 * hh(s, m + 3);
        r *= br; g *= br; b *= br;
      } else {
        const br = 0.92 + 0.16 * hh(x >> 1, y >> 1);
        r = skin[0] * br; g = skin[1] * br; b = skin[2] * br;
      }
      const shade = h.anyC[ci] ? 0.4 + 0.6 * Math.sqrt(Math.min(1, h.amp[vi] / h.ec)) : 1; // حجم گنبدی
      out[i] = r * shade; out[i + 1] = g * shade; out[i + 2] = b * shade;
    }
  return out;
}
