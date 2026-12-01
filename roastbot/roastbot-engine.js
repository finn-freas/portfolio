"use strict";

const P2 = [];
for (let i = 0; i <= 80; i++) P2.push(Math.pow(2, i));

function rshr(v, s) {
  if (s <= 0) return v * P2[-s];
  return Math.floor((v + P2[s - 1]) / P2[s]);
}
function sat16(v) { return v < -32768 ? -32768 : v > 32767 ? 32767 : v; }
function floorShr(v, s) { return Math.floor(v / P2[s]); }
function pyRound(x) {
  const f = Math.floor(x), d = x - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
}
function bitLength(n) {
  let b = 0;
  while (n >= 1) { n = Math.floor(n / 2); b++; }
  return b;
}
function isPySpace(c) {
  return (c >= 9 && c <= 13) || (c >= 28 && c <= 32) || c === 0x85 || c === 0xa0 || c === 0x1680 ||
    (c >= 0x2000 && c <= 0x200a) || c === 0x2028 || c === 0x2029 || c === 0x202f || c === 0x205f || c === 0x3000;
}
function pyStrip(s) {
  let a = 0, b = s.length;
  while (a < b && isPySpace(s.charCodeAt(a))) a++;
  while (b > a && isPySpace(s.charCodeAt(b - 1))) b--;
  return s.slice(a, b);
}
function pyRstrip(s) {
  let b = s.length;
  while (b > 0 && isPySpace(s.charCodeAt(b - 1))) b--;
  return s.slice(0, b);
}
function pySum(xs) {
  if (!xs.length) return 0;
  let f = 0 + xs[0], c = 0;
  for (let i = 1; i < xs.length; i++) {
    const x = xs[i], t = f + x;
    if (Math.abs(f) >= Math.abs(x)) c += (f - t) + x;
    else c += (x - t) + f;
    f = t;
  }
  if (c && Number.isFinite(c)) f += c;
  return f;
}
function npPairwise(a, lo, n) {
  if (n < 8) {
    let res = -0;
    for (let i = 0; i < n; i++) res += a[lo + i];
    return res;
  }
  if (n <= 128) {
    const r = [];
    for (let j = 0; j < 8; j++) r.push(a[lo + j]);
    let i = 8;
    for (; i < n - (n % 8); i += 8) for (let j = 0; j < 8; j++) r[j] += a[lo + i + j];
    let res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; i++) res += a[lo + i];
    return res;
  }
  let n2 = Math.floor(n / 2);
  n2 -= n2 % 8;
  return npPairwise(a, lo, n2) + npPairwise(a, lo + n2, n - n2);
}
function npMean(a) { return npPairwise(a, 0, a.length) / a.length; }

function loadModel(meta, buf) {
  const view = (name) => {
    const e = meta.index[name];
    const T = { int8: Int8Array, uint8: Uint8Array, int16: Int16Array, int32: Int32Array }[e.dtype];
    return new T(buf, e.offset, e.nbytes / T.BYTES_PER_ELEMENT);
  };
  const c = meta.cfg;
  if (!meta.kv8 || meta.consts.G !== 32) throw new Error("unsupported model format");
  const names = [];
  let total = c.vocab * c.dim;
  for (let l = 0; l < c.n_layers; l++) {
    for (const k of ["wq", "wk", "wv", "wo", "w1", "w3", "w2"]) {
      const shape = meta.index[`L${l}.${k}.q4`].shape;
      names.push([l, k, shape[0], shape[1]]);
      total += shape[0] * shape[1];
    }
  }
  const xoff = Math.ceil(total * 2 / 16) * 16, outOff = xoff + 2048;
  const kern = makeKernel(outOff + c.vocab * 8);
  const wall = kern ? new Int16Array(kern.memory.buffer, 0, total) : new Int16Array(total);
  let off = 0;
  const place = (rows, cols, fill) => {
    const w = wall.subarray(off, off + rows * cols);
    fill(w);
    const M = { rows, cols, w, woff: off * 2 };
    off += rows * cols;
    return M;
  };
  const layers = [];
  for (const [l, k, rows, cols] of names) {
    if (!layers[l]) layers[l] = {};
    const name = `L${l}.${k}`, e = meta.index[name + ".q4"];
    const src = new Uint8Array(buf, e.offset, e.nbytes), g8 = view(name + ".g8"), ng = cols / 32;
    const M = place(rows, cols, (w) => {
      for (let i = 0; i < rows * cols; i++) {
        const b = src[i >> 1];
        const v = (i & 1) ? (b >> 4) : (b & 15);
        w[i] = (v >= 8 ? v - 16 : v) * g8[Math.floor(i / cols) * ng + ((i % cols) >> 5)];
      }
    });
    M.m = view(name + ".m");
    M.s = view(name + ".s");
    layers[l][k] = M;
  }
  const p = { cfg: c, fmt: meta.fmt, eps: meta.eps, f_fin: meta.f_fin, kv8: meta.kv8, K: meta.consts, layers,
              log2_lut: meta.log2_lut, chat: meta.chat, picker: meta.picker, words: meta.words };
  for (const k of ["table", "emb_m", "cls_m", "gfin", "rsqrt", "exp2", "sigmoid", "gumbel", "emb_s", "cls_s",
                   "rope_cos", "rope_sin", "w_base", "emoji_bias", "emoji_mask", "common"]) p[k] = view(k);
  p.cls = place(c.vocab, c.dim, (w) => w.set(p.table));
  p.cls.m = p.cls_m;
  p.cls.s = p.cls_s;
  p.kern = kern ? { mv: kern.mv, xoff, outOff, x16: new Int16Array(kern.memory.buffer, xoff, 1024),
                    acc: new Float64Array(kern.memory.buffer, outOff, c.vocab) } : null;
  c.head_size = c.dim / c.n_heads;
  c.kv_dim = c.n_kv_heads * c.head_size;
  return p;
}

function kernelBytes() {
  const leb = (n) => { const o = []; do { let b = n & 127; n >>>= 7; if (n) b |= 128; o.push(b); } while (n); return o; };
  const sec = (id, b) => [id, ...leb(b.length), ...b];
  const ld = (l, off) => [0x20, l, 0xfd, 0x00, 0x00, off];
  const dot = (off) => [...ld(7, off), ...ld(8, off), 0xfd, 0xba, 0x01];
  const lane = (i) => [0x20, 9, 0xfd, 0x1b, i, 0x6a];
  const add = [0xfd, 0xae, 0x01];
  const body = [3, 4, 0x7f, 1, 0x7b, 1, 0x7c,
    0x41, 0, 0x21, 5, 0x20, 0, 0x21, 7, 0x02, 0x40, 0x03, 0x40,
    0x20, 5, 0x20, 2, 0x4f, 0x0d, 1, 0x44, 0, 0, 0, 0, 0, 0, 0, 0, 0x21, 10,
    0x20, 1, 0x21, 8, 0x41, 0, 0x21, 6, 0x02, 0x40, 0x03, 0x40,
    0x20, 6, 0x20, 3, 0x4f, 0x0d, 1,
    ...dot(0), ...dot(16), ...add, ...dot(32), ...add, ...dot(48), ...add,
    0x22, 9, 0xfd, 0x1b, 0, ...lane(1), ...lane(2), ...lane(3), 0xb7, 0x20, 10, 0xa0, 0x21, 10,
    0x20, 7, 0x41, 0xc0, 0x00, 0x6a, 0x21, 7, 0x20, 8, 0x41, 0xc0, 0x00, 0x6a, 0x21, 8,
    0x20, 6, 0x41, 0x20, 0x6a, 0x21, 6, 0x0c, 0, 0x0b, 0x0b,
    0x20, 4, 0x20, 5, 0x41, 3, 0x74, 0x6a, 0x20, 10, 0x39, 3, 0,
    0x20, 5, 0x41, 1, 0x6a, 0x21, 5, 0x0c, 0, 0x0b, 0x0b, 0x0b];
  return new Uint8Array([0, 0x61, 0x73, 0x6d, 1, 0, 0, 0,
    ...sec(1, [1, 0x60, 5, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0]),
    ...sec(2, [1, 1, 0x65, 1, 0x6d, 2, 0, 1]),
    ...sec(3, [1, 0]),
    ...sec(7, [1, 2, 0x6d, 0x76, 0, 0]),
    ...sec(10, [1, ...leb(body.length), ...body])]);
}

function makeKernel(bytes) {
  try {
    const code = kernelBytes();
    if (typeof WebAssembly !== "object" || !WebAssembly.validate(code)) return null;
    const memory = new WebAssembly.Memory({ initial: Math.ceil(bytes / 65536) });
    const inst = new WebAssembly.Instance(new WebAssembly.Module(code), { e: { m: memory } });
    return { memory, mv: inst.exports.mv };
  } catch (e) {
    return null;
  }
}

function matvec(K, M, x, out) {
  const { rows, cols, w, m, s } = M;
  if (K) {
    K.x16.set(x);
    K.mv(M.woff, K.xoff, rows, cols, K.outOff);
    const acc = K.acc;
    for (let r = 0; r < rows; r++) out[r] = sat16(floorShr(acc[r] * m[r] + P2[s[r] - 1], s[r]));
    return out;
  }
  for (let r = 0; r < rows; r++) {
    let acc = 0;
    const base = r * cols;
    for (let g = 0; g < cols; g += 32) {
      let sub = 0;
      const o = base + g;
      for (let j = 0; j < 32; j++) sub = (sub + w[o + j] * x[g + j]) | 0;
      acc += sub;
    }
    out[r] = sat16(floorShr(acc * m[r] + P2[s[r] - 1], s[r]));
  }
  return out;
}

class IntModel {
  constructor(p) {
    this.p = p;
    const c = p.cfg;
    this.kc = new Int32Array(c.n_layers * c.seq_len * c.kv_dim);
    this.vc = new Int32Array(c.n_layers * c.seq_len * c.kv_dim);
    this.x = new Int32Array(c.dim);
    this.u = new Int32Array(c.dim);
    this.q = new Int32Array(c.dim);
    this.k = new Int32Array(c.kv_dim);
    this.v = new Int32Array(c.kv_dim);
    this.att = new Int32Array(c.dim);
    this.o = new Int32Array(c.dim);
    this.h1 = new Int32Array(c.hidden);
    this.h3 = new Int32Array(c.hidden);
    this.hb = new Int32Array(c.hidden);
    this.logits = new Float64Array(c.vocab);
    this.tt = new Float64Array(c.seq_len);
    this.e = new Float64Array(c.seq_len);
    this.oacc = new Float64Array(c.head_size);
  }
  reset() { this.kc.fill(0); this.vc.fill(0); }

  rmsnorm(x, out) {
    const p = this.p, K = p.K;
    let ss = p.eps;
    for (let i = 0; i < x.length; i++) ss += x[i] * x[i];
    let sh = Math.max(0, bitLength(ss) - K.RSQ_BITS);
    sh += sh & 1;
    const t = p.rsqrt[floorShr(ss, sh) - (1 << (K.RSQ_BITS - 2))];
    const s = K.RSQ_K - 15 + sh / 2;
    for (let i = 0; i < x.length; i++) out[i] = sat16(rshr(x[i] * t, s));
    return out;
  }

  rope(v, pos) {
    const p = this.p, n = p.cfg.head_size / 2, F = p.K.F_ROPE;
    const cos = p.rope_cos, sin = p.rope_sin, off = pos * n;
    for (let i = 0; i < v.length / 2; i++) {
      const c = cos[off + (i % n)], s = sin[off + (i % n)];
      const a = v[2 * i], b = v[2 * i + 1];
      v[2 * i] = sat16(rshr(a * c - b * s, F));
      v[2 * i + 1] = sat16(rshr(a * s + b * c, F));
    }
  }

  forward(tok, pos, base = 0) {
    const p = this.p, c = p.cfg, f = p.fmt, K = p.K;
    if (pos >= c.seq_len) throw new Error("that message is too long for the model's memory, try /reset");
    const hs = c.head_size, rep = c.n_heads / c.n_kv_heads, kvd = c.kv_dim, D = c.dim;
    const tShift = f.q + f.k - K.F_T, hShift = 2 * f.h - f.hb;
    const x = this.x, u = this.u, q = this.q, k = this.k, v = this.v, att = this.att, o = this.o;
    const KN = p.kern, kc = this.kc, vc = this.vc, tt = this.tt, e = this.e, oacc = this.oacc, exp2 = p.exp2;
    const em = p.emb_m[tok], es = p.emb_s[tok];
    for (let i = 0; i < D; i++) x[i] = sat16(rshr(p.table[tok * D + i] * em, es));
    for (let l = 0; l < c.n_layers; l++) {
      const L = p.layers[l];
      this.rmsnorm(x, u);
      matvec(KN, L.wq, u, q); this.rope(q, pos);
      matvec(KN, L.wk, u, k); this.rope(k, pos);
      matvec(KN, L.wv, u, v);
      let sk = 0, sv = 0;
      if (p.kv8) {
        sk = p.kv8[l][0]; sv = p.kv8[l][1];
        for (let i = 0; i < kvd; i++) {
          k[i] = Math.min(127, Math.max(-128, rshr(k[i], sk)));
          v[i] = Math.min(127, Math.max(-128, rshr(v[i], sv)));
        }
      }
      const lb = l * c.seq_len * kvd;
      for (let i = 0; i < kvd; i++) { kc[lb + pos * kvd + i] = k[i]; vc[lb + pos * kvd + i] = v[i]; }
      const shift = tShift - sk;
      for (let h = 0; h < c.n_heads; h++) {
        const kvOff = Math.floor(h / rep) * hs, qOff = h * hs;
        let tmax = -Infinity;
        for (let j = base; j <= pos; j++) {
          let dot = 0;
          const ko = lb + j * kvd + kvOff;
          for (let i = 0; i < hs; i++) dot = (dot + kc[ko + i] * q[qOff + i]) | 0;
          let t = rshr(dot, shift);
          if (t < -(1 << 17)) t = -(1 << 17); else if (t > (1 << 17) - 1) t = (1 << 17) - 1;
          tt[j] = t;
          if (t > tmax) tmax = t;
        }
        let total = 0;
        for (let j = base; j <= pos; j++) {
          const d = tmax - tt[j], ip = d >> 8, fp = d & 255;
          const ev = ip >= 16 ? 0 : (exp2[fp] >> Math.min(ip, 15));
          e[j] = ev; total += ev;
        }
        oacc.fill(0);
        for (let j = base; j <= pos; j++) {
          const ev = e[j];
          if (!ev) continue;
          const vo = lb + j * kvd + kvOff;
          for (let i = 0; i < hs; i++) oacc[i] += ev * vc[vo + i];
        }
        const half = Math.floor(total / 2);
        for (let i = 0; i < hs; i++) {
          const out = oacc[i];
          const qq = Math.floor((Math.abs(out) * P2[sv] + half) / total);
          att[qOff + i] = out < 0 ? -qq : qq;
        }
      }
      for (let i = 0; i < D; i++) att[i] = sat16(att[i]);
      matvec(KN, L.wo, att, o);
      for (let i = 0; i < D; i++) x[i] = sat16(x[i] + o[i]);
      this.rmsnorm(x, u);
      matvec(KN, L.w1, u, this.h1); matvec(KN, L.w3, u, this.h3);
      const SIG_N = K.SIG_N, SIG_STEP = K.SIG_STEP, F_SIG = K.F_SIG;
      for (let i = 0; i < c.hidden; i++) {
        const h1 = this.h1[i];
        let idx = floorShr(h1, SIG_STEP) + SIG_N / 2;
        idx = idx < 0 ? 0 : idx > SIG_N - 1 ? SIG_N - 1 : idx;
        const s = sat16(rshr(h1 * p.sigmoid[idx], F_SIG));
        this.hb[i] = sat16(rshr(s * this.h3[i], hShift));
      }
      matvec(KN, L.w2, this.hb, o);
      for (let i = 0; i < D; i++) x[i] = sat16(x[i] + o[i]);
    }
    this.rmsnorm(x, u);
    const ugs = K.F_U + p.f_fin - f.ug;
    for (let i = 0; i < D; i++) u[i] = sat16(rshr(u[i] * p.gfin[i], ugs));
    return matvec(KN, p.cls, u, this.logits);
  }
}

class XorShift {
  constructor(seed) { this.x = (seed >>> 0) || 0x9E3779B9; }
  next() {
    let x = this.x;
    x = (x ^ (x << 13)) >>> 0;
    x = (x ^ (x >>> 17)) >>> 0;
    x = (x ^ (x << 5)) >>> 0;
    this.x = x;
    return x;
  }
}

function makeRng(seed) {
  let x = seed >>> 0;
  x = (x ^ (x >>> 16)) >>> 0;
  x = Math.imul(x, 0x85EBCA6B) >>> 0;
  x = (x ^ (x >>> 13)) >>> 0;
  x = Math.imul(x, 0xC2B2AE35) >>> 0;
  x = (x ^ (x >>> 16)) >>> 0;
  return new XorShift(x);
}

function classMass(p, lg, mask) {
  const K = p.K, f = p.fmt.logit, n = lg.length;
  let mx = -Infinity;
  for (let i = 0; i < n; i++) if (lg[i] > mx) mx = lg[i];
  let em = 0, total = 0;
  const lim = 15 + K.MASS_BITS;
  for (let i = 0; i < n; i++) {
    const d = floorShr((mx - lg[i]) * K.LOG2E_Q8, f);
    const ip = d >> 8, fp = d & 255;
    const e = ip > lim ? 0 : floorShr(p.exp2[fp] * P2[K.MASS_BITS], Math.min(ip, lim));
    total += e;
    if (mask[i]) em += e;
  }
  return [em, total];
}

function pick(p, lgIn, invT, cutQ, rng, mask, gainQ, bias) {
  const K = p.K, n = lgIn.length;
  const [em, total] = classMass(p, lgIn, mask);
  const u = rng.next() >>> 16;
  const left = (BigInt(u) * BigInt(total)) << BigInt(K.GAIN_BITS);
  const right = (BigInt(em) * BigInt(gainQ)) << 16n;
  const keepMask = left < right;
  const lg = new Float64Array(n);
  for (let i = 0; i < n; i++) lg[i] = lgIn[i] + (keepMask && bias ? bias[i] : 0);
  let kmax = -Infinity;
  for (let i = 0; i < n; i++) {
    const keep = keepMask ? mask[i] : !mask[i];
    if (keep && lg[i] > kmax) kmax = lg[i];
  }
  let best = -1, bz = -Infinity;
  const sh = 32 - K.G_BITS;
  for (let i = 0; i < n; i++) {
    const draw = rng.next() >>> sh;
    const keep = keepMask ? mask[i] : !mask[i];
    if (!keep || lg[i] < kmax - cutQ) continue;
    const z = floorShr(lg[i] * invT, K.INV_T_BITS) + p.gumbel[draw];
    if (z > bz) { bz = z; best = i; }
  }
  return best < 0 ? 0 : best;
}

function log2q8(p, total) {
  let q = 0;
  while (total >= 512) { total = Math.floor(total / 2); q++; }
  return (q + 8 - 31) * 256 + p.log2_lut[total & 255];
}

function tokenScore(p, lg, tok, total, wq) {
  let mx = -Infinity;
  for (let i = 0; i < lg.length; i++) if (lg[i] > mx) mx = lg[i];
  const d = floorShr((mx - lg[tok]) * p.K.LOG2E_Q8, p.fmt.logit);
  return -d - log2q8(p, total) + wq[tok];
}

const WC = "[\\p{L}\\p{N}_]", B0 = "(?<!" + WC + ")", B1 = "(?!" + WC + ")";
const SP = "[\\t-\\r\\x1c-\\x20\\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000]";
const fold = (s) => s.replace(/[İı]/g, "i");
const MOM = new RegExp(B0 + "(your|ur|yo|you're|you’re) (mom|mama|momma|moms)" + B1, "u");
const AGGRO = new RegExp(B0 + "(fuck|f\\*ck|fk|stfu|shut (up|it)|hate|stupid|dumb|trash|suck|ugly|annoying|bitch|loser|idiot|" +
  "cringe|mid|lame|weak|garbage|go away|stop talking|screw|unplug|fry|beat you|not funny|" +
  "(just|only|a|little|lil|dumb|stupid) (a )?bot|toaster|calculator|ratio|my mom|my mama|my moms|" +
  "ur mom|your mom|yo mama)" + B1, "iu");
const BLOCK = new RegExp("n[i1!]gg|f[a@]gg?[o0]t|" + B0 + "f[a@]g" + B1 + "|retard|tr[a@]nn|ch[i1]nk|" + B0 + "sp[i1]c" + B1 +
  "|k[i1]ke|dyke|g[o0][o0]k|wetback|beaner|kill (yo)?ur ?self|suicid|" + B0 + "kys" + B1 + "|" + B0 + "unalive|" + B0 +
  "(gay|lesbian|homo|queer|trans|black|white|asian|chinese|mexican|indian|arab|jew|muslim|christian|african|latin|" +
  "immigrant|autis|down syndrome|disabled|rape)" + WC + "*", "iu");
const ROAST = new RegExp(B0 + "(fuck" + WC + "*|shit" + WC + "*|ass" + B1 + "|" + WC + "+ass" + B1 + "|asshole|bitch" + WC +
  "*|damn" + WC + "*|goddamn|hell|idiot" + WC + "*|dumb" + WC + "*|stupid|loser|trash|garbage|pathetic|ugly|fat" + WC +
  "*|lazy|clown|cringe|bozo|weak|crybaby|cry|crying|nerd|moron|suck" + WC + "*|lame|broke|brain ?cells?|no brain|" +
  "look(s|ing)? like|smell" + WC + "*|mid|embarrass" + WC + "*|disaster|joke|l+mao|cooked|ratio|skill issue|" +
  "nobody (cares|asked)|clueless|useless|worthless|dork|creep" + WC + "*|cope|seethe|bum|wannabe|toddler|baby|nap)" + B1,
  "iu");
const P_NEG = new RegExp(B0 + "(not|never|no|n't|dont|didnt|cant|wont|havent|hasnt|isnt|arent|wasnt|aint|nothing)" + B1, "iu");
const P_FIRST = B0 + "(i|i'm|im|me|my|mine|myself)" + B1;
const P_YOU = B0 + "(you|your|you're|youre|ur|u|yourself)" + B1;
const P_FIRST1 = new RegExp(P_FIRST, "iu"), P_FIRSTG = new RegExp(P_FIRST, "giu");
const P_YOU1 = new RegExp(P_YOU, "iu"), P_YOUG = new RegExp(P_YOU, "giu");
const P_TOO = new RegExp(B0 + "(fuck you|hate you)" + SP + "+(too|more)" + B1, "iu");
const P_EMOJI = /[\u{1F300}-\u{1FAFF}]/u, P_EMOJIG = /[\u{1F300}-\u{1FAFF}]/gu;
const P_IDIOT = new RegExp(B0 + "(you'?re|you are|ur|u r|youre)" + SP + "+(a |an |just a |such a |literally a |a complete |a total )?" +
  "(fucking |complete |total |stupid |pathetic |dumb |fuckin'? )*(idiot|moron)" + B1, "iu");
const LETTERS = /[a-z'’]+/g, P_WORDS = /[a-z0-9']+/g, P_BEFORE = /[a-z']+/g, P_ALNUM = /[A-Za-z0-9]/, P_DIGITS = /\p{Nd}+/gu;

const findAll = (re, s) => s.match(re) || [];
const curly = (s) => s.split("’").join("'");
const hasMomText = (s) => MOM.test(s.toLowerCase());
const isAggro = (s) => AGGRO.test(fold(curly(s)));

function words(t) { return findAll(P_WORDS, curly(t.toLowerCase())); }

class Picker {
  constructor(p) {
    this.W = p.picker;
    this.stop = new Set(p.words.STOP);
    this.fill = new Set(p.words.FILL);
    this.dangle = new Set(p.words.DANGLE);
  }
  cw(t) {
    const out = new Set();
    for (const w of words(t)) if (w.length >= 3 && !this.stop.has(w)) out.add(w.slice(0, 5));
    return out;
  }
  key5(t) { return words(t).filter((w) => !this.fill.has(w)).slice(0, 5).join(" "); }
  emojiOk(text) {
    if (!P_EMOJI.test(text)) return false;
    for (const msg of text.split(" / ")) {
      const m = P_EMOJI.exec(msg);
      if (!m) continue;
      if (P_ALNUM.test(msg.slice(m.index))) return false;
      const head = msg.slice(0, m.index);
      const before = findAll(P_BEFORE, curly(head.toLowerCase()));
      const tail = pyRstrip(head);
      if (before.length < 4 || this.dangle.has(before[before.length - 1]) || tail.endsWith(",") || tail.endsWith(":") ||
          tail.endsWith("-") || tail.endsWith("(")) return false;
    }
    return true;
  }
  textFeats(ctx, text) {
    const msg = ctx[ctx.length - 1][1];
    const allctx = ctx.map((x) => x[1]).join(" ");
    const rw = words(text), mw = words(msg);
    const cr = this.cw(text), cm = this.cw(msg);
    let ov = 0;
    for (const w of cr) if (cm.has(w)) ov++;
    const bigR = new Set(), bigM = new Set();
    for (let i = 0; i + 1 < rw.length; i++) bigR.add(rw[i] + " " + rw[i + 1]);
    for (let i = 0; i + 1 < mw.length; i++) bigM.add(mw[i] + " " + mw[i + 1]);
    let bothBig = 0;
    for (const b of bigR) if (bigM.has(b)) bothBig++;
    const mwSet = new Set(mw);
    let inCount = 0;
    for (const w of rw) if (mwSet.has(w)) inCount++;
    const inMsg = inCount / Math.max(1, rw.length);
    const numsC = new Set(findAll(P_DIGITS, allctx));
    const numNew = findAll(P_DIGITS, text).some((d) => !numsC.has(d));
    const negFlip = P_NEG.test(fold(msg)) && !P_NEG.test(fold(text)) && ov > 0;
    const aggro = isAggro(msg);
    const mom = hasMomText(text);
    const tm = P_TOO.exec(fold(text));
    let tooWrong = false;
    if (tm) tooWrong = !msg.toLowerCase().includes(text.slice(tm.index, tm.index + tm[1].length).toLowerCase());
    const st = pyStrip(text);
    const ft = fold(text);
    return {
      ov_cw: ov, ov_cw_frac: ov / Math.max(1, cr.size), ov_big: bothBig / Math.max(1, bigR.size),
      in_msg: inMsg, echo_q: st.endsWith("?") && inMsg >= 0.6 ? 1 : 0,
      qmark: st.endsWith("?") ? 1 : 0, num_new: numNew ? 1 : 0,
      neg_flip: negFlip ? 1 : 0, mom_unprompted: mom && !aggro ? 1 : 0, mom: mom ? 1 : 0,
      too_wrong: tooWrong ? 1 : 0,
      first_p: findAll(P_FIRSTG, ft).length, you_p: findAll(P_YOUG, ft).length,
      self_only: P_FIRST1.test(ft) && !P_YOU1.test(ft) ? 1 : 0,
      roast: ROAST.test(ft) ? 1 : 0, n_words: rw.length, n_parts: text.split(" / ").length,
      emoji: findAll(P_EMOJIG, text).length, multi_ctx: ctx.length > 1 ? 1 : 0,
    };
  }
  modelFeats(a, e) {
    const n = a.length;
    const mean = pySum(a) / n;
    const std = n > 1 ? Math.sqrt(pySum(a.map((x) => (x - mean) * (x - mean))) / Math.max(1, n - 1)) : 0.0;
    const d = a.map((x, i) => x - e[i]);
    const mn = (xs) => { let m = xs[0]; for (const x of xs) if (x < m) m = x; return m; };
    return { len: n, lp_mean: mean, lp_min: mn(a), lp_std: std, lp_first: a[0], lp_last: a[n - 1],
             lp_sum: pySum(a), e_mean: pySum(e) / n, e_min: mn(e), pmi_mean: pySum(d) / n, pmi_min: mn(d),
             pmi_first: d[0] };
  }
  score(ctx, text, a, e, C, emoji) {
    const W = this.W;
    const f = Object.assign(this.modelFeats(a, e), this.textFeats(ctx, text));
    const terms = W.names.map((k, i) => W.w[i] * (f[k] - W.mu[i]) / W.sd[i]);
    const pen = C.IDIOT_PEN;
    return W.b + pySum(terms) - (pen && P_IDIOT.test(fold(curly(text))) ? pen : 0.0) +
      (this.emojiOk(text) ? C.EMOJI_BONUS * emoji / 0.5 : 0.0);
  }
}

class Person {
  constructor(p, tok) {
    this.p = p; this.tok = tok; this.C = p.chat;
    this.m = new IntModel(p);
    this.picker = new Picker(p);
    this.EMOJI = p.emoji_mask;
    this.wBase = Float64Array.from(p.w_base);
    this.wq = Float64Array.from(p.w_base);
    this.bias = Float64Array.from(p.emoji_bias);
    this.reset();
  }
  reset() {
    this.v2ctx = [];
    this.said = []; this.botMsgs = 0; this.botEmoji = 0; this.botMass = [];
    this.m.reset(); this.base = 0; this.hist = []; this.pos = 0; this.last = null;
  }
  emojiGain(emoji) {
    const C = this.C, e2 = 2 * Math.max(0, emoji), scale = e2 * e2;
    if (!C.emoji_rate || scale === 0) return C.emoji_corr * scale;
    const quota = C.EMOJI_QUOTA * emoji / 0.5;
    const target = Math.min(0.9, Math.max(C.emoji_rate * scale, 1.25 * quota));
    let need = (target * (this.botMsgs + C.EMOJI_HORIZON) - this.botEmoji) / C.EMOJI_HORIZON;
    if (need <= 0) return C.EMOJI_GAIN_MIN;
    need = Math.min(need, 0.9);
    const prior = C.emoji_cold || -Math.log(1 - target) / (C.emoji_corr * scale);
    const m = this.botMass.slice(-C.EMOJI_RECENT);
    for (let i = 0; i < Math.max(0, C.EMOJI_PRIOR - this.botMass.length); i++) m.push(prior);
    let lo = C.LOG_GAIN_MIN, hi = C.LOG_GAIN_MAX;
    const v = new Float64Array(m.length);
    for (let it = 0; it < 30; it++) {
      const mid = (lo + hi) / 2, g = -Math.exp(mid);
      for (let i = 0; i < m.length; i++) v[i] = 1 - Math.exp(g * m[i]);
      if (npMean(v) < need) lo = mid; else hi = mid;
    }
    return Math.exp((lo + hi) / 2);
  }
  repeatTable() {
    const C = this.C, w = Float64Array.from(this.wBase), pen = C.REPEAT, q = C.LOG2E_256;
    if (pen) {
      const recent = this.said.slice(-C.REPEAT_N).reverse();
      recent.forEach((toks, age) => {
        const f = (C.REPEAT_N - age) / C.REPEAT_N;
        for (const t of new Set(toks)) {
          if (this.p.common[t] || t <= 3) continue;
          w[t] = Math.min(w[t], this.wBase[t] - pyRound(q * f * (this.EMOJI[t] ? C.REPEAT_EMOJI : pen)));
        }
      });
    }
    for (let i = 0; i < w.length; i++) w[i] = Math.min(32767, Math.max(-32768, w[i]));
    this.wq = w;
  }
  feed(ids) {
    for (const t of ids) { this.last = this.m.forward(t, this.pos, this.base); this.hist.push(t); this.pos++; }
  }
  settings(invT, cutQ, gainQ, rng) { this.invT = invT; this.cutQ = cutQ; this.gainQ = gainQ; this.rng = rng; }
  rewind(pos) { this.pos = pos; if (this.hist.length > pos) this.hist.length = pos; }
  skip(toks) { for (const t of toks) this.hist.push(t); this.pos += toks.length; }
  window(base) { this.base = base; }
  scoreAfter(t, nxt) {
    this.feed([t]);
    const [em, total] = classMass(this.p, this.last, this.EMOJI);
    return [nxt, em, total, tokenScore(this.p, this.last, nxt, total, this.wq)];
  }
  step(t) {
    this.feed([t]);
    const [em, total] = classMass(this.p, this.last, this.EMOJI);
    const g = this.EMOJI[t] ? (1 << this.p.K.GAIN_BITS) : this.gainQ;
    const nxt = pick(this.p, this.last, this.invT, this.cutQ, this.rng, this.EMOJI, g, this.bias);
    return [nxt, em, total, tokenScore(this.p, this.last, nxt, total, this.wq)];
  }
  bestReset() { this.best = null; this.cand = 0; this.acc = [0, 0]; }
  score(s) { this.acc[0] += s; this.acc[1] += 1; }
  candEnd(keep) {
    const [s, n] = this.acc;
    if (keep && n && (this.best === null || s * this.best[1] > this.best[0] * n)) this.best = [s, n, this.cand];
    this.cand++;
    this.acc = [0, 0];
    return this.best ? this.best[2] : 0;
  }
  makeRoom(need) {
    const C = this.C;
    if (this.pos + need <= C.NULL_BASE) return false;
    const h = this.hist;
    const cut = [];
    for (let i = 0; i < h.length; i++) if ((h[i] === C.YOU || h[i] === C.HIM) && h.length - i <= C.KEEP) cut.push(i);
    const keep = cut.length ? h.slice(cut[0]) : [];
    this.m.reset(); this.hist = []; this.pos = 0;
    this.feed([C.BOS, ...keep]);
    return true;
  }
}

function loops(p, toks) {
  const C = p.chat, w = toks.filter((t) => t !== C.HIM && !p.emoji_mask[t]);
  const tri = new Set();
  let n = 0;
  for (let i = 0; i + 2 < w.length; i++) { tri.add(w[i] + "," + w[i + 1] + "," + w[i + 2]); n++; }
  if (tri.size < n) return true;
  for (let i = 0; i + 2 < w.length; i++) if (w[i] === w[i + 1] && w[i + 1] === w[i + 2]) return true;
  return false;
}

function blocked(tok, toks) { return BLOCK.test(fold(tok.decode(toks))); }
function hasMom(tok, toks) { return hasMomText(tok.decode(toks)); }
function momBad(person, tok, toks, text) {
  return hasMom(tok, toks) && (!isAggro(text) || person.said.slice(-person.C.MOM_GAP).some((r) => hasMom(tok, r)));
}

function joinMsgs(tok, msgs) { return msgs.filter((m) => m.length).map((m) => pyStrip(tok.decode(m))).join(" / "); }

function replyBest(person, tok, text, temp, cut, rng, emoji, nBest, budget) {
  const p = person.p, C = p.chat, E = person.EMOJI, P = person.picker;
  temp = temp == null ? C.TEMP : temp;
  cut = cut == null ? C.CUT : cut;
  emoji = emoji == null ? C.EMOJI_LEVEL : emoji;
  budget = budget == null ? C.BUDGET : budget;
  nBest = nBest == null ? C.N_BEST : nBest;
  const ids = [...(person.pos === 0 ? [C.BOS] : []), C.YOU, ...tok.encode(text), C.HIM];
  person.overflow = person.makeRoom(ids.length + C.MAX_REPLY);
  person.repeatTable();
  person.lastGain = person.emojiGain(emoji);
  person.settings(Math.max(1, pyRound(256 / temp)), pyRound(cut * P2[p.fmt.logit]),
                  pyRound(person.lastGain * P2[p.K.GAIN_BITS]), rng);
  person.feed(ids.slice(0, -1));
  const p0 = person.pos;
  person.bestReset();
  const cands = [], moms = [], means = new Map(), sums = new Map(), lps = new Map(), eps = new Map();
  let used = 0, last = -1, win = 0;
  person.v2ctx.push([0, text]);
  const noMom = !isAggro(text) || person.said.slice(-C.MOM_GAP).some((r) => hasMom(tok, r));
  const starts = C.MOM_START;
  const force = noMom || !starts || !starts.length ? [] : tok.encode(starts[person.botMsgs % starts.length]);
  for (let k = 0; k < nBest + C.BEST_EXTRA; k++) {
    const lim = means.size || !k ? budget : budget + C.BEST_EXTRA_BUDGET;
    if ((k >= nBest && means.size) || (k && used > lim - C.BEST_RESERVE)) break;
    person.rewind(p0);
    const queue = k === 0 ? force.slice() : [];
    let [nxt, em, total, sc] = queue.length ? person.scoreAfter(C.HIM, queue.shift()) : person.step(C.HIM);
    const fed = [], msgs = [], mass = [], scored = [], tsc = [];
    let cur = [], n = 0, prev = C.HIM, curMass = 0, ok = true;
    while (n < C.MAX_REPLY) {
      if (!E[prev]) curMass += em / Math.max(total, 1);
      person.score(sc);
      scored.push(nxt);
      tsc.push(sc);
      n++;
      if (used + n > lim) { ok = false; break; }
      if (nxt === C.YOU || nxt === C.BOS || nxt === C.PAD) break;
      prev = nxt;
      fed.push(nxt);
      if (noMom && hasMom(tok, fed.slice(-4))) { ok = false; break; }
      let following = null;
      if (n < C.MAX_REPLY) following = queue.length ? person.scoreAfter(nxt, queue.shift()) : person.step(nxt);
      else person.feed([nxt]);
      if (nxt === C.HIM) { msgs.push(cur); mass.push(curMass); cur = []; curMass = 0; }
      else cur.push(nxt);
      if (n < C.MAX_REPLY) [nxt, em, total, sc] = following;
    }
    msgs.push(cur); mass.push(curMass);
    used += n;
    last = k;
    let good = ok && !loops(p, fed) && !momBad(person, tok, fed, text) && !blocked(tok, fed);
    if (good && person.acc[1] && hasMom(tok, fed)) moms.push([person.acc[0] / person.acc[1], k]);
    if (k === 0 && force.length) good = false;
    if (good && person.acc[1]) {
      means.set(k, person.acc[0] / person.acc[1]);
      let w = 0;
      for (const t of scored) w += person.wq[t];
      sums.set(k, [person.acc[0] - w, scored]);
      lps.set(k, tsc.map((x, i) => x - person.wq[scored[i]]));
    }
    win = person.candEnd(good);
    cands.push([fed, msgs, mass, ok]);
  }
  const top = [...means.keys()];
  const moved = top.length > 1;
  person.lastScores = null;
  if (moved) {
    person.window(C.NULL_BASE);
    person.rewind(C.NULL_BASE);
    person.feed([C.BOS, C.YOU]);
    for (const c of top) {
      const toks = sums.get(c)[1];
      person.rewind(C.NULL_BASE + 2);
      const prevs = [C.HIM, ...toks], e = [];
      for (let i = 0; i < toks.length; i++) e.push(person.scoreAfter(prevs[i], toks[i])[3] - person.wq[toks[i]]);
      eps.set(c, e);
    }
    person.window(0);
    const vtext = new Map();
    for (const c of means.keys()) vtext.set(c, joinMsgs(tok, cands[c][1]));
    const mw = new Set(findAll(LETTERS, text.toLowerCase()));
    let okC = top.filter((c) => findAll(LETTERS, vtext.get(c).toLowerCase())
      .filter((w) => w.length >= 3 && !mw.has(w)).length >= 2);
    if (!okC.length) okC = top.slice();
    if (C.NO_REPEAT) {
      const bot = person.v2ctx.slice(0, -1).filter((x) => x[0] === 1).map((x) => x[1]);
      const recent = new Set(bot.slice(-C.NO_REPEAT).map((t) => P.key5(t)));
      const kept = okC.filter((c) => !recent.has(P.key5(vtext.get(c))));
      if (kept.length) okC = kept;
    }
    const equota = Math.min(0.9, C.EMOJI_QUOTA * emoji / 0.5);
    const clean = okC.filter((c) => !P_EMOJI.test(vtext.get(c)) || P.emojiOk(vtext.get(c)));
    if (clean.length) okC = clean;
    const eok = okC.filter((c) => P.emojiOk(vtext.get(c)));
    if (eok.length && person.botEmoji < equota * (person.botMsgs + 1)) okC = eok;
    const ae = (c) => {
      const s = sums.get(c)[1], l = lps.get(c), e = eps.get(c);
      let keep = [];
      if (p.picker.emoji_excluded) for (let i = 0; i < s.length; i++) if (!E[s[i]]) keep.push(i);
      if (!keep.length) keep = s.map((_, i) => i);
      return [keep.map((i) => l[i] * C.Q2N), keep.map((i) => e[i] * C.Q2N)];
    };
    const scores = new Map();
    for (const c of okC) {
      const [a, e] = ae(c);
      scores.set(c, P.score(person.v2ctx, vtext.get(c), a, e, C, emoji));
    }
    win = okC[0];
    for (const c of okC) if (scores.get(c) > scores.get(win)) win = c;
    person.lastScores = [...scores.entries()];
  }
  if (moms.length && means.has(win)) {
    let bm = moms[0];
    for (const mm of moms) if (mm[0] > bm[0] || (mm[0] === bm[0] && mm[1] > bm[1])) bm = mm;
    if (bm[0] >= means.get(win) - C.MOM_SLACK) win = bm[1];
  }
  if (win !== last) { person.rewind(p0); person.feed([C.HIM, ...cands[win][0]]); }
  else if (moved) { person.rewind(p0); person.skip([C.HIM, ...cands[win][0]]); }
  const [, msgsW, massW] = cands[win];
  person.said.push(msgsW.flat());
  msgsW.forEach((m, i) => { if (m.length) person.botMass.push(massW[i]); });
  const kept = msgsW.filter((m) => m.length);
  person.botMsgs += kept.length;
  person.botEmoji += kept.filter((m) => m.some((t) => E[t])).length;
  person.lastCands = cands.map((c) => [joinMsgs(tok, c[1]), c[3]]);
  person.v2ctx.push([1, joinMsgs(tok, kept)]);
  return { texts: kept.map((m) => pyStrip(tok.decode(m))), used, win };
}

if (typeof module !== "undefined") {
  module.exports = { loadModel, IntModel, XorShift, makeRng, classMass, pick, tokenScore, Person, replyBest, pyRound,
                     pyStrip, pySum, npMean };
}
