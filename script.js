"use strict";
/* =====================================================================
   PETAL SYNTH: script.js
   DSP overview (how numbers become sound, in the order the code runs)
   ---------------------------------------------------------------------
   0. Own math:   sin, cos, exp, log, pow written from Taylor/atanh series
                  (no Math object), so every sample is traceable.
   1. Condition:  centre the data (subtract mean), scale peak to +-1,
                  taper both ends (Tukey/Hann ramp) so the loop has no click.
   2. Analyse:    zero-crossing rate or FFT peak -> base pitch f0 (110..880 Hz)
                  mean absolute difference -> wobble depth.
   3. Oscillator: the data is a wavetable. A phase accumulator steps through
                  it f*N/SR table steps per sample; 4-point Hermite
                  interpolation reads between values.
   4. Voice:      per instrument: raw table, 2-operator FM, Karplus-Strong
                  string, or additive harmonics.
   5. Shape:      amplitude envelope + resonant biquad low-pass whose cutoff
                  follows the data's smoothed loudness.
   6. Space:      Schroeder reverb (4 damped combs + 2 allpasses).
   7. Output:     tanh soft limiter, then 16-bit PCM WAV encoding.
   Display DSP:   Hann-windowed radix-2 FFT for the spectrum plots.
   SR = 44100 samples per second everywhere.
   ===================================================================== */

/* ---------- from-scratch math (no Math object) ---------- */
/* Constants. LN2 and LN10 are used by plog() and for dB conversion (10*log10). */
const PI = 3.141592653589793, LN2 = 0.6931471805599453, LN10 = 2.302585092994046;
/* Basic helpers replace Math.floor/round/abs/min/max. */
function pfloor(x){ const t = x - (x % 1); return t > x ? t - 1 : t; }
function pround(x){ return pfloor(x + 0.5); }
function pabs(x){ return x < 0 ? -x : x; }
function pmin(a, b){ return a < b ? a : b; }
function pmax(a, b){ return a > b ? a : b; }
/* sin(x): reduce x into -pi..pi, fold into -pi/2..pi/2, then a Taylor series in Horner form.
   Used by oscillators, FM, vibrato, biquad coefficients and the FFT twiddle factors. */
function psin(x){                                  // range reduction + Taylor series (Horner form)
  x -= pround(x / (2 * PI)) * 2 * PI;
  if (x > PI / 2) x = PI - x; else if (x < -PI / 2) x = -PI - x;
  const q = x * x;
  return x * (1 - q/6 * (1 - q/20 * (1 - q/42 * (1 - q/72 * (1 - q/110 * (1 - q/156 * (1 - q/210)))))));
}
function pcos(x){ return psin(x + PI / 2); }
/* exp(x) = 2^n * e^r with |r| <= ln2/2, so the Taylor series converges fast.
   Used by envelopes (e^(-t/tau)), tanh and pow(). */
function pexp(x){                                  // e^x = 2^n * e^r, Taylor series for e^r
  const n = pround(x / LN2), r = x - n * LN2;
  let t = 1, sum = 1;
  for (let i = 1; i < 14; i++){ t *= r / i; sum += t; }
  let k = n < 0 ? -n : n; if (k > 1000) k = 1000;
  for (let i = 0; i < k; i++) sum = n < 0 ? sum / 2 : sum * 2;
  return sum;
}
/* ln(x) = 2*atanh((m-1)/(m+1)) + e*ln2 after splitting x = m * 2^e. Used for dB and octave maths. */
function plog(x){                                  // x = m * 2^e, ln(m) by the atanh series
  if (!(x > 0)) return -1e30;
  let e = 0;
  while (x >= 1.5){ x /= 2; e++; }
  while (x < 0.75){ x *= 2; e--; }
  const s = (x - 1) / (x + 1), s2 = s * s;
  let t = s, sum = 0;
  for (let i = 1; i < 30; i += 2){ sum += t / i; t *= s2; }
  return 2 * sum + e * LN2;
}
/* a^b = exp(b*ln a). Used for semitone ratios 2^(st/12) and the cutoff curve env^0.7. */
function ppow(a, b){ return a > 0 ? pexp(b * plog(a)) : 0; }
const SR = 44100;
const $ = id => document.getElementById(id);

/* ---------- 1. Raw data conditioning ---------- */
/* STAGE 0: raw data in. Splits on spaces, commas, tabs, semicolons; keeps only numeric tokens. */
function parseNumbers(text){
  const out = [], re = /^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$/;
  const tok = text.split(/[\s,;|\t]+/);
  for (let i = 0; i < tok.length; i++) if (re.test(tok[i])) out.push(parseFloat(tok[i]));
  return out;
}
/* STAGE 1: conditioning.
   x[i] = (r[i] - mean) / max|r - mean|    -> centred, peak = +-1
   First and last 5% are multiplied by w = 0.5*(1 - cos(pi*i/L)) so the table wraps smoothly
   when it is read in a loop (no discontinuity = no click at the seam). */
function condition(raw){
  const N = raw.length, x = new Float64Array(N);
  let sum = 0;
  for (let i = 0; i < N; i++) sum += raw[i];
  const mu = sum / N;                         // arithmetic mean
  let peak = 0;
  for (let i = 0; i < N; i++){ x[i] = raw[i] - mu; const a = x[i] < 0 ? -x[i] : x[i]; if (a > peak) peak = a; }
  if (peak === 0) return null;
  for (let i = 0; i < N; i++) x[i] /= peak;   // peak -> [-1, 1]
  const L = pmax(1, pfloor(0.05 * N)); // Tukey / cosine taper, 5% each end
  for (let i = 0; i < L; i++){
    const w = 0.5 * (1 - pcos(PI * i / L));
    x[i] *= w; x[N - 1 - i] *= w;
  }
  return {x, mu, N};
}
/* STAGE 2: analysis.
   zcr  = sign changes / (N-1)            -> pitch (zero-crossing mode): f0 = 110 * 2^(3*min(1, 12*zcr))
   FFT  = strongest bin k*                -> pitch (FFT mode): octave position folded into 110..880 Hz
   mad  = mean |x[i]-x[i-1]|              -> wobble depth: mod = min(6, 0.4 + 40*mad)
   Returns {zcr, mad, f0, mod, k}. */
function analyse(x, mode){
  const N = x.length; let zc = 0, ad = 0;
  for (let i = 1; i < N; i++){
    if ((x[i-1] < 0 && x[i] >= 0) || (x[i-1] >= 0 && x[i] < 0)) zc++;
    const d = x[i] - x[i-1]; ad += d < 0 ? -d : d;
  }
  const zcr = zc / (N - 1), mad = ad / N;
  const fp = fftPeak(x), oc = plog(fp.k) / LN2;
  const f0 = mode === "fft" ? 110 * ppow(2, oc - 3 * pfloor(oc / 3))   // peak bin folded into 110 .. 880 Hz
                             : 110 * ppow(2, 3 * pmin(1, zcr * 12));
  const mod = pmin(6, 0.4 + mad * 40);
  return {zcr, mad, f0, mod, k: fp.k};
}

/* ---------- FFT (radix-2 Cooley-Tukey, from scratch) ---------- */
/* Radix-2 Cooley-Tukey FFT, in place. Step 1: bit-reversal reorder. Step 2: butterflies with
   twiddle factors W = e^(-2*pi*i*k/len). Cost O(M log M). Used for pitch detection and spectrum plots. */
function fft(re, im){
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++){            // bit-reversal permutation
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j){ let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
  }
  for (let len = 2; len <= n; len <<= 1){          // butterflies
    const ang = -2 * PI / len, h = len >> 1;
    for (let i = 0; i < n; i += len){
      for (let k = 0; k < h; k++){
        const wr = pcos(ang * k), wi = psin(ang * k);
        const a = i + k, b = a + h;
        const tr = re[b] * wr - im[b] * wi, ti = re[b] * wi + im[b] * wr;
        re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
      }
    }
  }
}
/* Pitch detection by FFT: resample the table to M points (power of 2, max 8192), apply a Hann window
   w[i] = 0.5*(1 - cos(2*pi*i/M)) to reduce spectral leakage, FFT, then pick the bin with most power. */
function fftPeak(x){                               // dominant harmonic of the data table
  const N = x.length; let M = 16;
  while (M * 2 <= pmin(N, 8192)) M *= 2;
  const re = new Float64Array(M), im = new Float64Array(M);
  for (let i = 0; i < M; i++) re[i] = x[pfloor(i * N / M)] * 0.5 * (1 - pcos(2 * PI * i / M)); // Hann
  fft(re, im);
  let best = 1, bm = -1;
  for (let k = 1; k < M / 2; k++){ const m = re[k] * re[k] + im[k] * im[k]; if (m > bm){ bm = m; best = k; } }
  return {k: best};
}

/* ---------- 2. Synthesis ---------- */
// 4-point Hermite (Catmull-Rom) interpolation on a circular table
/* Wavetable read with 4-point Hermite (Catmull-Rom) interpolation on a circular table.
   p is a fractional position; the neighbours y[-1..2] give a smooth cubic between samples,
   much less aliasing than linear interpolation. */
function herm(x, N, p){
  let i = pfloor(p); const f = p - i;
  i = ((i % N) + N) % N;
  const ym = x[(i + N - 1) % N], y0 = x[i], y1 = x[(i + 1) % N], y2 = x[(i + 2) % N];
  const c1 = 0.5 * (y1 - ym);
  const c2 = ym - 2.5 * y0 + 2 * y1 - 0.5 * y2;
  const c3 = 0.5 * (y2 - ym) + 1.5 * (y0 - y1);
  return ((c3 * f + c2) * f + c1) * f + y0;
}
/* tanh(v) = (e^(2v) - 1)/(e^(2v) + 1). Soft limiter: linear for small signals, flattens near +-1. */
function tanhS(v){ if (v > 15) return 1; if (v < -15) return -1; const e = pexp(2 * v); return (e - 1) / (e + 1); }

/* ---------- instrument presets ---------- */
/* Instrument presets. Key parameters:
   retrig/beat  notes retrigger every `beat` s, pitch picked by the data (pentatonic)
   att/tau      attack time and exponential decay time of the amplitude envelope
   ratio/idx    FM modulator:carrier ratio and modulation index (idxTau = index decay)
   ks/kdec      Karplus-Strong string on/off and per-pass loop gain
   parts        additive harmonic strengths [h1, h2, ...]
   mix          blend between raw data table (0) and the synthesized tone (1)
   fc/fr/q0/q1  filter cutoff = fc + fr*env^0.7, resonance Q = q0 + q1*env
   vib/breath   vibrato depth, breath-noise amount */
const BASE = {mix:0, att:0.05, tau:0, fc:250, fr:5200, q0:0.8, q1:6, fmd:1, gain:1, beat:0.5, vib:0, breath:0,
  idx:0, idxTau:0, ratio:0, ks:0, kdec:0.996, retrig:0, bright:0, parts:null};
function mk(o){ const r = {}; for (const k in BASE) r[k] = BASE[k]; for (const k in o) r[k] = o[k]; return r; }
const INST = {
  data:   mk({}),
  bell:   mk({retrig:1, beat:0.6, ratio:3.5, idx:3, idxTau:0.9, mix:1, att:0.003, tau:1.4, fc:900, fr:6000, q0:0.7, q1:1.5, fmd:0.3, bright:1}),
  pluck:  mk({retrig:1, beat:0.45, ks:1, kdec:0.9965, att:0.002, fc:1500, fr:5000, q0:0.7, q1:1, fmd:0, gain:1.2}),
  epiano: mk({retrig:1, beat:0.5, ratio:1, idx:1.8, idxTau:0.6, mix:1, att:0.004, tau:1.1, fc:700, fr:4000, q0:0.7, q1:1, fmd:0.2, bright:1}),
  organ:  mk({parts:[1,0.8,0.6,0.5,0.3,0.25,0.15,0.1], mix:1, att:0.03, vib:0.003, fc:1200, fr:3500, q0:0.7, q1:1, fmd:0.1, gain:0.9}),
  flute:  mk({parts:[1,0.35,0.12,0.05], mix:1, att:0.08, breath:0.12, vib:0.007, fc:900, fr:2500, q0:0.7, q1:1.5, fmd:0.3}),
  pad:    mk({parts:[1,0.5,0.35,0.25,0.15], mix:0.85, att:0.9, vib:0.003, fc:300, fr:3000, q0:0.8, q1:3})
};

/* STAGES 3-7 in one loop: builds the audio one sample at a time.
   x = conditioned table, A = analysis result, seconds = dry length, wetPct = reverb %,
   Output length = dry + 2.5 s reverb tail. */
function synth(x, A, seconds, wetPct, instName){
  const P = INST[instName] || INST.data, TP = 2 * PI;
  const N = x.length, dryN = pfloor(seconds * SR), total = dryN + pfloor(2.5 * SR);
  const out = new Float32Array(total), wet = wetPct / 100;
  // Schroeder reverb: 4 parallel damped combs + 2 series allpasses (circular buffers)
  const cd = [1557, 1617, 1491, 1422], cb = cd.map(d => new Float32Array(d));
  const ci = [0,0,0,0], cs = [0,0,0,0], fb = 0.84, damp = 0.25;
  const ad = [225, 556], ab = ad.map(d => new Float32Array(d)), ai = [0, 0];
  let x1 = 0, x2 = 0, y1 = 0, y2 = 0, envS = 0, phase = 0, mph = 0;
  let seed = 12345;                                   // linear congruential noise generator
  const noise = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 2147483648 - 1; };
  const ks = new Float32Array(2048); let ki = 0, kD = 1;   // Karplus-Strong delay line
  const noteN = P.retrig ? pfloor(P.beat * SR) : dryN + 1, scale = [0, 2, 4, 7, 9];
  let noteIdx = -1, ns = 0, fn = A.f0;
  // Slow LFO rate (Hz) from zero-crossing rate: busier data wobbles faster (0.3..0.9 Hz).
  const lfo = 0.3 + 0.6 * pmin(1, A.zcr * 12);
  // ---- main loop: one iteration = one audio sample (1/44100 s) ----
  for (let n = 0; n < total; n++){
    let dry = 0;
    if (n < dryN){
      // Note scheduler: new note when n crosses a beat boundary. The data value at the playhead picks the pentatonic degree.
      const nn = pfloor(n / noteN);
      if (nn !== noteIdx){                              // new note: pentatonic degree chosen by the data
        noteIdx = nn; ns = nn * noteN;
        if (P.retrig){
          let deg = pfloor((herm(x, N, (n / dryN) * N) + 1) * 2.5); if (deg < 0) deg = 0; if (deg > 4) deg = 4;
          fn = A.f0 * ppow(2, scale[deg] / 12);
        }
        if (P.ks){                                      // excite the string with the flower data + noise
          kD = pround(SR / fn); if (kD > 2047) kD = 2047; ki = 0;
          for (let i = 0; i < kD; i++) ks[i] = 0.65 * herm(x, N, i / kD * N) + 0.35 * noise();
        }
      }
      // Amplitude envelope: linear attack min(1, age/att) times exponential decay e^(-age/tau).
      const age = (n - ns) / SR;
      const nenv = pmin(1, age / P.att) * (P.tau > 0 ? pexp(-age / P.tau) : 1);
      // m = data read by a slow pointer (the LFO); it modulates FM index, pitch and table position.
      const m = herm(x, N, mph); mph += lfo * N / SR; if (mph >= N) mph -= N;
      // Playhead reads the data once across the whole clip; its smoothed |value| (envS) is the loudness follower.
      const e = herm(x, N, (n / dryN) * N);
      envS += 0.0004 * (pabs(e) - envS);
      // Instantaneous frequency: base note + data wobble + optional vibrato (5.2 Hz).
      let freq = fn * (1 + 0.03 * A.mod * m * P.fmd);
      if (P.vib) freq *= 1 + P.vib * psin(TP * 5.2 * n / SR);
      // Phase accumulator: advance through the table by f*N/SR steps per sample (wraps at N).
      phase += freq * N / SR; while (phase >= N) phase -= N;
      const cyc = phase / N;
      let s;
      if (P.ks){
        const o = ks[ki], nx = ks[(ki + 1) % kD];
        ks[ki] = 0.5 * (o + nx) * P.kdec; ki = (ki + 1) % kD;   // averaging low-pass in the loop
        s = o * 1.5;
      } else {
        // Voice: wavetable read with the data wobbling the read position; then FM / additive / breath variants below.
        const tab = herm(x, N, phase + A.mod * 0.02 * N * m);
        let tone = tab;
        if (P.ratio){
          const id = P.idx * (1 + 0.5 * m) * (P.idxTau > 0 ? pexp(-age / P.idxTau) : 1);
          tone = psin(TP * cyc + id * psin(TP * P.ratio * cyc));     // two-operator FM
        } else if (P.parts){
          let sum = 0, nm = 0;
          for (let h = 0; h < P.parts.length; h++){ sum += P.parts[h] * psin(TP * (h + 1) * cyc); nm += P.parts[h]; }
          tone = sum / nm * 1.6;                                      // additive synthesis
        }
        s = P.mix > 0 ? (1 - P.mix) * tab + P.mix * tone : tab;
        if (P.breath) s += P.breath * noise() * (0.4 + envS);
      }
      s *= nenv;
      let fc = (P.fc + P.fr * ppow(envS, 0.7)) * (P.bright ? 0.35 + 0.65 * nenv : 1); if (fc > 0.45 * SR) fc = 0.45 * SR;
      // Biquad low-pass (RBJ cookbook): coefficients recomputed per sample so cutoff/Q follow the data.
      const Q = P.q0 + P.q1 * envS, w0 = TP * fc / SR, cw = pcos(w0), al = psin(w0) / (2 * Q);
      const a0 = 1 + al, b0 = (1 - cw) / 2 / a0, b1 = (1 - cw) / a0, b2 = b0, a1 = -2 * cw / a0, a2 = (1 - al) / a0;
      // Difference equation: y[n] = b0*x[n] + b1*x[n-1] + b2*x[n-2] - a1*y[n-1] - a2*y[n-2]
      const y = b0 * s + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
      x2 = x1; x1 = s; y2 = y1; y1 = y;
      const gIn = pmin(1, n / (0.05 * SR)), gOut = pmin(1, (dryN - n) / (0.15 * SR));
      // Fade in 0.05 s / out 0.15 s, then instrument gain.
      dry = y * gIn * gOut * 0.8 * P.gain;
    }
    // Schroeder reverb: sum 4 parallel damped combs, then run through 2 series allpasses.
    let c = 0;
    for (let k = 0; k < 4; k++){
      const o = cb[k][ci[k]];
      cs[k] = o * (1 - damp) + cs[k] * damp;
      cb[k][ci[k]] = dry + cs[k] * fb;
      if (++ci[k] >= cd[k]) ci[k] = 0;
      c += o;
    }
    let r = c * 0.25;
    for (let k = 0; k < 2; k++){
      const bo = ab[k][ai[k]];
      ab[k][ai[k]] = r + bo * 0.5; r = bo - r;
      if (++ai[k] >= ad[k]) ai[k] = 0;
    }
    // Mix dry + reverb, then soft-limit with tanh.
    out[n] = tanhS(0.9 * (dry * (1 - 0.5 * wet) + r * wet * 1.6));
  }
  return out;
}

/* ---------- 3. WAV encoder ---------- */
/* STAGE 7b: 16-bit PCM mono WAV. 44-byte RIFF header, then s16 = round(clamp(s)*32767) little-endian. */
function encodeWav(f){
  const n = f.length, buf = new ArrayBuffer(44 + n * 2), v = new DataView(buf);
  const str = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  str(0, "RIFF"); v.setUint32(4, 36 + n * 2, true); str(8, "WAVE"); str(12, "fmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, SR, true); v.setUint32(28, SR * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  str(36, "data"); v.setUint32(40, n * 2, true);
  for (let i = 0; i < n; i++){
    let s = f[i]; if (s > 1) s = 1; if (s < -1) s = -1;
    v.setInt16(44 + i * 2, s < 0 ? pround(s * 32768) : pround(s * 32767), true);
  }
  return buf;
}

/* ---------- waveform on canvas, raw pixel math ---------- */
/* Waveform plot: per pixel column draw min..max of the samples in that column. */
function drawWave(f){
  const cv = $("cv"), ctx = cv.getContext("2d"), W = cv.width, H = cv.height;
  const img = ctx.createImageData(W, H), d = img.data;
  const dark = matchMedia("(prefers-color-scheme: dark)").matches && document.documentElement.dataset.theme !== "light";
  const col = dark ? [227,236,230] : [22,37,29], mid = H >> 1, per = f.length / W;
  const put = (x, y, a) => { const k = (y * W + x) * 4; d[k] = col[0]; d[k+1] = col[1]; d[k+2] = col[2]; d[k+3] = a; };
  for (let x = 0; x < W; x++) put(x, mid, 70);
  for (let x = 0; x < W; x++){
    let lo = 1, hi = -1;
    for (let i = pfloor(x * per), e = pfloor((x + 1) * per); i < e; i++){ if (f[i] < lo) lo = f[i]; if (f[i] > hi) hi = f[i]; }
    let y0 = pround(mid - hi * (mid - 4)), y1 = pround(mid - lo * (mid - 4));
    if (y1 < y0 + 1) y1 = y0 + 1;
    for (let y = y0; y <= y1; y++) put(x, y, 255);
  }
  ctx.putImageData(img, 0, 0);
}

/* ---------- output spectrum via FFT ---------- */
/* Static spectrum plot: Hann-windowed FFT of the middle of the clip, shown in dB (10*log10 power). */
function drawSpec(f){
  const cv = $("sp"), ctx = cv.getContext("2d"), W = cv.width, H = cv.height;
  let M = 1024; while (M * 2 <= pmin(f.length, 16384)) M *= 2;
  const s0 = pmax(0, pfloor(f.length / 2 - M / 2));
  const re = new Float64Array(M), im = new Float64Array(M);
  for (let i = 0; i < M; i++) re[i] = f[s0 + i] * 0.5 * (1 - pcos(2 * PI * i / M));
  fft(re, im);
  const fmax = 12000, nb = pfloor(fmax * M / SR), db = new Float64Array(nb);
  let top = -1e9;
  for (let k = 1; k < nb; k++){ db[k] = 10 * plog(re[k] * re[k] + im[k] * im[k] + 1e-12) / LN10; if (db[k] > top) top = db[k]; }
  const dark = matchMedia("(prefers-color-scheme: dark)").matches && document.documentElement.dataset.theme !== "light";
  const col = dark ? [240,106,155] : [176,36,91];
  const img = ctx.createImageData(W, H), d = img.data;
  for (let x = 0; x < W; x++){
    let m = -1e9;
    for (let k = pfloor(x * nb / W), e = pmax(k + 1, pfloor((x + 1) * nb / W)); k < e && k < nb; k++) if (db[k] > m) m = db[k];
    let y = pround((top - m) / 90 * (H - 6)); if (y < 0) y = 0; if (y > H - 1) y = H - 1;
    for (let yy = y; yy < H; yy++){ const p = (yy * W + x) * 4; d[p] = col[0]; d[p+1] = col[1]; d[p+2] = col[2]; d[p+3] = yy - y < 3 ? 255 : 55; }
  }
  ctx.putImageData(img, 0, 0);
}



/* ---------- app: router + UI ---------- */
const ROUTES = ["home", "plants", "data", "sound", "listen", "guide"], TITLES = {home: "Home", plants: "Plants", data: "Your data", sound: "Sound", listen: "Listen", guide: "Guide"};
function route(focus){
  let r = location.hash.slice(1); if (ROUTES.indexOf(r) < 0) r = "home";
  ROUTES.forEach(id => { $("v-" + id).hidden = id !== r; });
  document.querySelectorAll("[data-r]").forEach(a => { if (a.dataset.r === r) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current"); });
  document.title = "Petal Synth · " + TITLES[r];
  $("views").scrollTop = 0;
  if (focus){ const h = $("v-" + r).querySelector("h1"); if (h) h.focus({preventScroll: true}); }
}
window.addEventListener("hashchange", () => route(true));
const goto = r => { location.hash = "#" + r; };

const ICONS = {"wave": "<path d=\"M2 12c2-7 4-7 6 0s4 7 6 0 4-7 6 0\"/>", "bell": "<path d=\"M6 16v-5a6 6 0 0112 0v5l2 2H4z\"/><path d=\"M10 21a2 2 0 004 0\"/>", "string": "<path d=\"M3 8h18\"/><path d=\"M3 12h18\"/><path d=\"M3 16h18\"/><circle cx=\"9\" cy=\"12\" r=\"2\" fill=\"currentColor\"/>", "keys": "<rect x=\"3\" y=\"6\" width=\"18\" height=\"12\" rx=\"2\"/><path d=\"M8 18v-5\"/><path d=\"M12 18v-5\"/><path d=\"M16 18v-5\"/>", "organ": "<path d=\"M5 20V9\"/><path d=\"M9 20V5\"/><path d=\"M13 20V7\"/><path d=\"M17 20V11\"/><path d=\"M3 20h18\"/>", "wind": "<path d=\"M3 9h11a3 3 0 10-3-3\"/><path d=\"M3 14h15a3 3 0 11-3 3\"/><path d=\"M3 19h6\"/>", "cloud": "<path d=\"M7 18a4 4 0 010-8 5.5 5.5 0 0110.6-1A4.5 4.5 0 0117 18z\"/>"};
const ico = n => '<svg class="ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' + ICONS[n] + "</svg>";
const INSTR = [["data","wave","Flower wave","Your data as the waveform"],["bell","bell","Bell","Glassy FM notes"],["pluck","string","Plucked string","Karplus–Strong"],["epiano","keys","E-piano","Warm FM keys"],["organ","organ","Organ","Stacked harmonics"],["flute","wind","Flute","Breathy vibrato"],["pad","cloud","Slow pad","Soft swelling chord"]];
const store = {get(k, d){ try{ const v = localStorage.getItem("petal:" + k); return v === null ? d : v; }catch(e){ return d; } }, set(k, v){ try{ localStorage.setItem("petal:" + k, v); }catch(e){} }};
const saved = store.get("inst", "data");
INSTR.forEach(([id, ic, nm, ds]) => {
  const l = document.createElement("label"), i = document.createElement("input"), c = document.createElement("span");
  i.type = "radio"; i.name = "inst"; i.value = id; i.className = "vh"; i.checked = id === saved;
  c.className = "ic"; c.innerHTML = "<i></i><b></b><span></span>";
  c.children[0].innerHTML = ico(ic); c.children[1].textContent = nm; c.children[2].textContent = ds;
  i.onchange = () => store.set("inst", id);
  l.append(i, c); $("insts").append(l);
});
const val = n => document.querySelector('input[name="' + n + '"]:checked').value;
[["dur", " s"], ["wet", "%"]].forEach(([id, u]) => {
  const el = $(id), out = $(id + "v"), sv = store.get(id, null);
  if (sv !== null) el.value = sv;
  const upd = () => { out.textContent = el.value + u; store.set(id, el.value); };
  el.oninput = upd; upd();
});
document.querySelectorAll(".slide button").forEach(b => b.onclick = () => { const el = $(b.dataset.t); el.value = +el.value + +b.dataset.d; el.dispatchEvent(new Event("input")); });
function countNums(){ const n = parseNumbers($("inp").value).length, c = $("count"); c.textContent = n ? n.toLocaleString() + " numbers detected" : "No numbers yet"; c.className = "chip" + (n >= 16 ? " ok" : ""); }
$("inp").oninput = () => { $("err").textContent = ""; countNums(); };
$("file").onchange = e => { const f = e.target.files[0]; if (!f) return; const r = new FileReader(); r.onload = () => { $("inp").value = r.result; $("err").textContent = ""; countNums(); }; r.readAsText(f); };
$("pick").onkeydown = e => { if (e.key === "Enter" || e.key === " "){ e.preventDefault(); $("file").click(); } };
function roseData(){ const o = []; for (let i = 0; i < 1500; i++){ const t = i / 1500 * 6 * PI; o.push((pcos(5 / 3 * t) * pcos(t) * 40 + 120 + 0.3 * psin(37 * t)).toFixed(4)); } return "petal_x\n" + o.join("\n"); }
$("demo").onclick = () => { $("inp").value = roseData(); countNums(); };
$("clear").onclick = () => { $("inp").value = ""; $("err").textContent = ""; countNums(); $("inp").focus(); };
$("quick").onclick = () => { $("inp").value = roseData(); countNums(); render(); };
$("inp").onkeydown = e => { if ((e.ctrlKey || e.metaKey) && e.key === "Enter") render(); };

/* ---------- spectrogram: short-time FFT, hand-written ---------- */
/* FFT variant with a precomputed twiddle table (cos/sin lookup) so it is fast enough to run every animation frame. */
function fftT(re, im, C, S){                          // radix-2 FFT with a precomputed twiddle table
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++){
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j){ let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
  }
  for (let len = 2; len <= n; len <<= 1){
    const h = len >> 1, st = n / len;
    for (let i = 0; i < n; i += len)
      for (let k = 0; k < h; k++){
        const wr = C[k * st], wi = S[k * st], a = i + k, b = a + h;
        const tr = re[b] * wr - im[b] * wi, ti = re[b] * wi + im[b] * wr;
        re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
      }
  }
}
/* ---------- live spectrum analyzer: one hand-written FFT per animation frame ---------- */
/* Live analyser: 2048-point Hann-windowed FFT per frame, grouped into 96 log-spaced bands (40 Hz..12 kHz),
   with a +3 dB/octave tilt so highs are visible. */
const VM = 2048, VB = 96, VD = 26, F0 = 40, F1 = 12000;
const vwin = new Float64Array(VM), vC = new Float64Array(VM / 2), vS = new Float64Array(VM / 2), vre = new Float64Array(VM), vim = new Float64Array(VM);
for (let i = 0; i < VM; i++) vwin[i] = 0.5 * (1 - pcos(2 * PI * i / VM));
for (let k = 0; k < VM / 2; k++){ vC[k] = pcos(-2 * PI * k / VM); vS[k] = psin(-2 * PI * k / VM); }
const vedge = [], vtilt = new Float32Array(VB);
for (let i = 0; i <= VB; i++) vedge.push(F0 * ppow(F1 / F0, i / VB));       // log-spaced bands
for (let b = 0; b < VB; b++) vtilt[b] = 3 * 0.5 * (plog(vedge[b]) + plog(vedge[b + 1]) - 2 * plog(1000)) / LN2;   // +3 dB per octave so highs show up
let vhist = [], vsm = new Float32Array(VB), vpk = new Float32Array(VB), vpeak = -200, vcol = null, vmode = "wave";
/* Spectrum at one moment: window 2048 samples around `sec`, FFT, take the max power in each band, convert to dB. */
function bandsDb(f, sec){                                   // dB per band at a moment in the sound
  const s0 = pfloor(sec * SR) - VM / 2, out = new Float32Array(VB);
  for (let i = 0; i < VM; i++){ const j = s0 + i; vre[i] = (j >= 0 && j < f.length) ? f[j] * vwin[i] : 0; vim[i] = 0; }
  fftT(vre, vim, vC, vS);
  for (let b = 0; b < VB; b++){
    const lo = pfloor(vedge[b] * VM / SR), hi = pmax(lo + 1, pfloor(vedge[b + 1] * VM / SR));
    let m = 0; for (let k = lo; k < hi; k++){ const p = vre[k] * vre[k] + vim[k] * vim[k]; if (p > m) m = p; }
    out[b] = 10 * plog(m + 1e-10) / LN10 + vtilt[b];
  }
  return out;
}
function vizDraw(){
  const cv = $("sp"), ctx = cv.getContext("2d"), W = cv.width, H = cv.height, bw = W / VB, base = H - 30, span = base - 12;
  if (!vcol){ const cs = getComputedStyle(document.documentElement), g = n => cs.getPropertyValue(n).trim(); vcol = {acc: g("--acc") || "#b0245b", brand: g("--brand") || "#1f5a43", mute: g("--mute") || "#56665c", line: g("--line") || "#d9d5c9"}; }
  ctx.clearRect(0, 0, W, H);
  ctx.lineWidth = 1; ctx.strokeStyle = vcol.line; ctx.fillStyle = vcol.mute; ctx.font = "24px sans-serif"; ctx.textAlign = "center";
  for (let q = 1; q <= 3; q++){ const y = base - span * q / 4; ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke(); }
  [[100, "100 Hz"], [1000, "1 kHz"], [10000, "10 kHz"]].forEach(t => { const x = plog(t[0] / F0) / plog(F1 / F0) * W; ctx.beginPath(); ctx.moveTo(x, 8); ctx.lineTo(x, base); ctx.stroke(); ctx.fillText(t[1], x, H - 6); });
  const D = vmode === "wave" ? VD : 1, g = ctx.createLinearGradient(0, 0, W, 0), xs = [], ys = [];
  g.addColorStop(0, vcol.brand); g.addColorStop(1, vcol.acc); ctx.fillStyle = g;
  for (let i = 0; i < VB; i++){
    const row = vhist[pmax(0, vhist.length - 1 - pfloor(i / VB * (D - 1)))] || vsm;   // older frames sit further right: a wave travelling left to right
    const lv = row[i], h = lv * span + 2;
    xs.push(i * bw + bw / 2); ys.push(base - h);
  }
  ctx.globalAlpha = 1; ctx.strokeStyle = g; ctx.lineWidth = 3.5; ctx.lineJoin = "round"; ctx.lineCap = "round"; ctx.shadowColor = vcol.acc; ctx.shadowBlur = 10;
  ctx.beginPath(); ctx.moveTo(xs[0], ys[0]);
  for (let i = 1; i < VB; i++){ const mx = (xs[i - 1] + xs[i]) / 2, my = (ys[i - 1] + ys[i]) / 2; ctx.quadraticCurveTo(xs[i - 1], ys[i - 1], mx, my); }
  ctx.lineTo(xs[VB - 1], ys[VB - 1]); ctx.stroke(); ctx.shadowBlur = 0;
}
function vizFrame(){
  if (!cur) return;
  const db = bandsDb(cur.samples, aud.currentTime);
  let mx = -200; for (let b = 0; b < VB; b++) if (db[b] > mx) mx = db[b];
  vpeak = pmax(vpeak - 0.12, mx);
  for (let b = 0; b < VB; b++){
    let lv = (db[b] - (vpeak - 55)) / 55; lv = lv < 0 ? 0 : lv > 1 ? 1 : lv;
    vsm[b] += (lv - vsm[b]) * (lv > vsm[b] ? 0.6 : 0.14);
    vpk[b] = pmax(vsm[b], vpk[b] - 0.012);
  }
  vhist.push(Float32Array.from(vsm)); if (vhist.length > VD + 4) vhist.shift();
  vizDraw();
}
function vizStatic(f){                                      // resting picture: average spectrum of the whole sound
  const n = 24, avg = new Float32Array(VB), dur = f.length / SR; vcol = null;
  for (let p = 0; p < n; p++){ const d = bandsDb(f, (p + 0.5) / n * dur); for (let b = 0; b < VB; b++) avg[b] += d[b] / n; }
  let mx = -200; for (let b = 0; b < VB; b++) if (avg[b] > mx) mx = avg[b];
  vpeak = mx;
  for (let b = 0; b < VB; b++){ const lv = (avg[b] - (mx - 55)) / 55; vsm[b] = lv < 0 ? 0 : lv > 1 ? 1 : lv; vpk[b] = vsm[b]; }
  vhist = []; for (let i = 0; i < VD + 4; i++) vhist.push(Float32Array.from(vsm));
  vizDraw();
}
/* Pitch-source name + icon, shown on the compare buttons and in the info line
   (replaces the old "Previous" / "Latest" wording). */
const PM_NAME = {zcr: "Zero-crossings", fft: "FFT peak"};
const PM_ICO = {zcr: '<svg class="ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2 12h20" stroke-dasharray="2 2" opacity=".55"/><path d="M3 15c3 0 3-6 6-6s3 6 6 6 3-6 6-6"/></svg>', fft: '<svg class="ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 20v-8M9 20V6M13 20v-6M17 20V9M21 20v-4"/></svg>'};
const abLabel = e => PM_ICO[e.pm] + e.label + " · " + PM_NAME[e.pm];
/* Plain-language text for people who cannot see the plots (and anyone who prefers a sentence). */
const PM_BY = {zcr: "counting zero-crossings", fft: "the FFT peak"};
const PM_HELP = {zcr: "Counts how often your data crosses its own average. Busier, jumpier data gives a higher note.", fft: "Finds the strongest repeating pattern in your data and uses it as the note."};
const NOTE_N = ["C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B"];
function noteName(f){ const m = pround(69 + 12 * plog(f / 440) / LN2); return NOTE_N[((m % 12) + 12) % 12] + (pfloor(m / 12) - 1); }

/* Background rendering (Web Worker). synth() + encodeWav() are the slow part. They touch no page elements,
   so the worker is built from the very same functions (toString) and runs them off the main thread.
   The page stays responsive and the spinner keeps turning. If workers are blocked, it falls back to the
   old main-thread path, so behaviour and output are identical either way. */
let rWorker = null, rWorkerFail = false;
function workerSrc(){
  const fns = [pfloor, pround, pabs, pmin, pmax, psin, pcos, pexp, plog, ppow, herm, tanhS, synth, encodeWav];
  return '"use strict";\nconst PI=' + PI + ',LN2=' + LN2 + ',LN10=' + LN10 + ',SR=' + SR + ';\nconst INST=' + JSON.stringify(INST) + ';\n' +
    fns.map(f => f.toString()).join("\n") +
    '\nonmessage=e=>{try{const d=e.data,s=synth(d.x,d.A,d.seconds,d.wet,d.inst),w=encodeWav(s);postMessage({ok:1,samples:s,wav:w},[s.buffer,w]);}catch(err){postMessage({ok:0,msg:String(err)});}};';
}
function offThread(x, A, seconds, wet, inst){
  return new Promise(resolve => {
    const local = () => { const samples = synth(x, A, seconds, wet, inst); resolve({samples, wav: encodeWav(samples)}); };
    if (rWorkerFail || typeof Worker === "undefined" || typeof Blob === "undefined") return local();
    try {
      if (!rWorker) rWorker = new Worker(URL.createObjectURL(new Blob([workerSrc()], {type: "text/javascript"})));
      const w = rWorker;
      w.onmessage = e => { if (e.data.ok) resolve({samples: e.data.samples, wav: e.data.wav}); else { rWorkerFail = true; local(); } };
      w.onerror = () => { rWorkerFail = true; try { w.terminate(); } catch (err) {} rWorker = null; local(); };
      w.postMessage({x, A, seconds, wet, inst});
    } catch (err) { rWorkerFail = true; local(); }
  });
}
const hist = []; let cur = null, rafId = 0;
function toB64(buf){ const u = new Uint8Array(buf); let s = ""; for (let i = 0; i < u.length; i += 8192) s += String.fromCharCode.apply(null, u.subarray(i, i + 8192)); return btoa(s); }
function show(e){
  cur = e; $("sum").textContent = e.sum; drawWave(e.samples); vizStatic(e.samples);
  const a = $("aud"); let tried = false;
  a.onerror = () => { if (!tried){ tried = true; a.src = "data:audio/wav;base64," + toB64(e.wav); } else $("dlmsg").textContent = "The built-in player is blocked in this view. Try another browser."; };
  a.src = e.url; $("info").textContent = e.label + " · " + PM_NAME[e.pm] + " · " + (e.wav.byteLength / 1024).toFixed(0) + " KB · 16-bit mono";
  $("aPrev").setAttribute("aria-pressed", hist.length > 1 && e === hist[0]); $("aCur").setAttribute("aria-pressed", e === hist[hist.length - 1]);
}
function tile(k, v, tip){ const w = document.createElement("div"), t = document.createElement("dt"), d = document.createElement("dd"); w.className = "tile"; w.title = tip; t.textContent = k; d.textContent = v; if (tip){ const s = document.createElement("small"); s.textContent = tip; d.appendChild(s); } w.append(t, d); return w; }
/* Render button: parse -> condition -> analyse -> synth -> encode WAV -> draw plots -> show player. */
async function render(){
  const err = $("err"), btn = $("go"); err.textContent = "";
  const raw = parseNumbers($("inp").value);
  if (raw.length < 16){ err.textContent = "I need at least 16 numbers. Paste more data or try the rose curve."; goto("data"); return; }
  const c = condition(raw);
  if (!c){ err.textContent = "Every value is identical, so there is nothing to hear. Add some variation."; goto("data"); return; }
  btn.disabled = true; btn.classList.add("busy"); $("golab").textContent = "Rendering…"; $("status").textContent = "Building your sound sample by sample…";
  await new Promise(r => setTimeout(r, 50));
  const A = analyse(c.x, val("pm")), inst = val("inst");
  const {samples, wav} = await offThread(c.x, A, +$("dur").value, +$("wet").value, inst);
  const url = URL.createObjectURL(new Blob([wav], {type: "audio/wav"}));
  const name = INSTR.filter(r => r[0] === inst)[0][2];
  const pmNow = val("pm"), wobble = A.mod < 1.5 ? "gentle" : A.mod < 3.5 ? "moderate" : "strong";
  const sum = name + ", " + (+$("dur").value) + " seconds, made from " + c.N.toLocaleString() + " numbers. Base note about " + noteName(A.f0) + " (" + A.f0.toFixed(0) + " Hz), chosen by " + PM_BY[pmNow] + ". Movement is " + wobble + ". Room reverb " + (+$("wet").value) + "%.";
  hist.push({samples, wav, url, label: name, pm: pmNow, sum}); if (hist.length > 2){ const o = hist.shift(); URL.revokeObjectURL(o.url); }
  $("empty").hidden = true; $("res").hidden = false; $("dlmsg").textContent = "";
  const T = $("tiles"); T.textContent = "";
  [["Numbers", c.N.toLocaleString(), "How many values were read"], ["Pitch", A.f0.toFixed(0) + " Hz", "Base note chosen from your data"], ["Zero-crossings", A.zcr.toFixed(3), "How often the data swings across its average"], ["Roughness", A.mad.toFixed(4), "Average step between neighbouring values"], ["Mod depth", A.mod.toFixed(2), "How strongly the data bends the pitch"], ["Strongest cycle", A.k + "×", "Dominant repeat found by the FFT"]].forEach(r => T.append(tile(r[0], r[1], r[2])));
  $("ab").hidden = hist.length < 2;
  if (hist.length > 1){ $("aPrev").innerHTML = abLabel(hist[0]); $("aCur").innerHTML = abLabel(hist[1]); }
  document.querySelectorAll('[data-r="listen"]').forEach(a => a.classList.add("has"));
  btn.disabled = false; btn.classList.remove("busy"); $("golab").textContent = "Render sound"; $("status").textContent = "";
  goto("listen"); route(true); show(hist[hist.length - 1]);
}
$("go").onclick = render;
$("aPrev").onclick = () => { if (hist.length > 1){ show(hist[0]); $("aud").play().catch(() => {}); } };
$("aCur").onclick = () => { show(hist[hist.length - 1]); $("aud").play().catch(() => {}); };
const aud = $("aud"); let rafLive = 0;
function loop(){ vizFrame(); if (!aud.paused) rafLive = requestAnimationFrame(loop); }
aud.onplay = () => { cancelAnimationFrame(rafLive); loop(); };
aud.onended = () => { if (cur) vizStatic(cur.samples); };
aud.onseeked = () => vizFrame();

/* ---------- real plant catalog ---------- */
const PD = {"cats":["Rainforest trees","Shrubs & trees","Grasses & rushes","Meadow herbs","Mosses & liverworts","Lichens","Iris flowers","Tree growth"],"ds":[{"what":"Number of trees with a trunk at least 10 cm across, counted in each of 50 one-hectare plots of tropical forest on Barro Colorado Island, Panama.","unit":"trees per plot","src":"Condit et al. (2002), Science 295:666–669, via the vegan R package (BCI)."},{"what":"Estimated percent cover of this species at each of 24 sites in lichen pastures under dry Scots pine forest.","unit":"% cover per site","src":"Väre, Ohtonen & Oksanen (1995), Journal of Vegetation Science 6:523–530, via the vegan R package (varespec). Names expanded from the dataset’s 8-letter codes."},{"what":"Cover class (Braun-Blanquet 9-grade scale) of this species in each of 20 small plots in Dutch dune meadows, sampled in 1982.","unit":"cover class per plot","src":"Batterink & Wijffels (1983), used in Jongman, ter Braak & van Tongeren, via the vegan R package (dune). Names expanded from the dataset’s 8-letter codes."},{"what":"Measurements from 50 flowers of this species, in centimetres.","unit":"cm per flower","src":"Anderson (1935) and Fisher (1936), R datasets package (iris)."},{"what":"Height in feet of 14 loblolly pine seedlings, each measured at ages 3, 5, 10, 15, 20 and 25 years, listed seedling by seedling.","unit":"feet","src":"R datasets package (Loblolly)."},{"what":"Trunk circumference in millimetres of 5 orange trees, each measured 7 times over about 4 years, listed tree by tree.","unit":"mm","src":"R datasets package (Orange)."}],"pl":[["False coffee",0,0,[14,36,39,39,22,16,38,41,33,42,17,38,39,31,31,27,42,35,42,21,17,58,26,24,35,31,51,58,54,61,30,60,53,49,37,32,65,80,43,41,22,25,15,15,10,22,27,15,11,7],"Dominant · 1,717 trees","","Faramea occidentalis"],["Cedro macho",0,0,[18,27,28,35,15,31,27,36,65,46,41,46,35,33,33,25,36,23,44,33,23,42,23,38,26,15,20,43,47,33,33,50,37,31,30,28,33,59,79,97,19,15,36,26,26,16,16,19,26,18],"Dominant · 1,681 trees","","Trichilia tuberculata"],["Alseis tree",0,0,[25,26,18,23,16,14,18,14,16,14,14,19,8,17,15,25,31,7,13,10,12,22,5,14,20,7,17,16,15,36,11,21,24,42,93,8,19,25,38,65,13,13,8,13,10,29,17,12,6,9],"Dominant · 983 trees","","Alseis blackiana"],["Mapora palm",0,0,[22,21,14,23,17,19,20,20,18,20,17,19,17,22,11,15,31,24,24,19,11,24,22,24,14,6,11,10,16,12,7,5,10,9,4,24,15,11,4,2,11,19,11,10,8,36,28,15,4,12],"Dominant · 788 trees","","Oenocarpus mapora"],["Poulsenia tree",0,0,[24,16,28,15,25,15,8,13,5,24,22,8,0,13,16,32,2,0,4,15,44,5,1,6,4,22,9,1,2,8,24,2,4,1,0,14,6,1,1,2,11,26,55,55,57,0,4,23,39,43],"Dominant · 755 trees","","Poulsenia armata"],["Quararibea tree",0,0,[11,12,15,14,9,3,21,7,4,18,25,11,1,10,8,25,9,0,2,15,12,11,6,12,22,20,20,24,14,13,25,21,22,17,11,11,14,20,20,22,11,19,12,23,32,3,7,21,25,14],"Dominant · 724 trees","","Quararibea asterolepis"],["Hirtella tree · triandra",0,0,[21,14,5,4,6,6,7,14,8,7,12,6,11,13,4,4,4,12,24,12,17,6,10,15,26,24,8,9,7,3,14,8,9,4,1,24,7,3,3,7,31,18,23,18,26,22,33,41,43,27],"Dominant · 681 trees","","Hirtella triandra"],["Membrillo",0,0,[10,5,0,1,3,1,8,4,4,4,2,3,10,4,4,10,7,3,6,4,6,9,3,4,14,8,3,8,6,23,2,8,6,25,247,1,1,11,22,63,6,4,1,17,2,11,11,4,15,10],"Dominant · 644 trees","","Gustavia superba"],["Ucuuba",0,0,[17,12,11,16,31,19,8,19,16,17,6,6,0,17,16,24,5,0,12,15,15,7,9,12,12,20,12,18,9,8,20,18,16,7,11,14,14,11,7,11,12,12,14,10,13,0,11,7,6,14],"Dominant · 617 trees","","Virola sebifera"],["Incense tree · tenuifolium",0,0,[11,8,3,9,3,2,6,7,4,6,4,5,4,5,4,2,2,1,5,9,7,4,3,7,7,6,4,2,6,9,9,3,8,8,1,3,8,10,10,7,6,12,6,8,11,18,27,26,22,23],"Dominant · 381 trees","","Protium tenuifolium"],["Tetragastris tree",0,0,[5,7,10,10,7,17,8,9,5,6,10,10,6,5,3,6,13,11,9,4,4,9,11,15,7,6,11,13,8,5,5,4,1,2,1,5,9,1,2,1,7,7,6,4,9,20,25,8,4,8],"Dominant · 379 trees","","Tetragastris panamensis"],["American muskwood",0,0,[2,6,2,5,3,4,4,0,1,5,5,3,4,3,0,7,2,2,2,5,7,4,6,8,6,6,12,8,3,2,9,11,27,16,3,10,24,12,9,6,18,8,16,8,11,4,10,13,20,14],"Dominant · 376 trees","","Guarea guidonia"],["Cordia tree · lasiocalyx",0,0,[8,6,6,11,7,6,6,3,0,4,5,3,4,7,3,10,3,3,4,4,11,5,10,4,4,8,9,4,5,0,6,7,11,5,4,10,13,8,8,3,12,12,12,20,8,17,13,14,7,11],"Dominant · 364 trees","","Cordia lasiocalyx"],["Walking palm",0,0,[15,22,31,9,55,44,23,22,17,12,5,8,0,6,7,1,0,0,3,6,5,0,1,5,5,3,0,0,0,0,8,0,0,0,0,1,0,2,0,0,0,3,7,5,9,0,0,0,2,4],"Dominant · 346 trees","","Socratea exorrhiza"],["Cativo",0,0,[13,12,12,5,3,26,18,5,1,2,26,21,7,3,0,18,25,5,5,0,14,17,1,4,1,11,11,4,14,9,3,1,5,14,7,0,1,5,6,1,0,1,1,1,0,3,1,2,0,0],"Dominant · 345 trees","","Prioria copaifera"],["Cordia tree · bicolor",0,0,[12,14,35,23,13,7,5,10,7,13,10,2,0,11,21,11,7,2,8,17,5,4,2,3,3,1,3,4,3,5,0,3,3,0,3,9,2,3,1,2,6,9,2,3,1,7,3,3,2,2],"Dominant · 325 trees","","Cordia bicolor"],["Milkwood",0,0,[9,5,6,10,16,11,9,8,12,10,4,6,12,22,8,11,3,10,9,13,4,10,5,9,6,4,12,5,2,21,1,4,2,5,2,1,0,4,3,2,1,2,0,1,2,2,1,8,2,7],"Dominant · 322 trees","","Tabernaemontana arborea"],["Laurel tree · pendula",0,0,[4,5,7,5,8,6,5,9,11,14,1,2,0,3,9,4,2,0,2,1,2,0,0,16,5,3,1,3,11,4,2,5,2,5,1,1,2,5,9,5,7,4,10,21,42,0,1,1,11,17],"Dominant · 294 trees","","Beilschmiedia pendula"],["Paradise tree",0,0,[14,6,16,8,7,7,13,14,12,17,7,9,2,4,6,8,2,2,6,8,4,5,1,3,10,5,16,7,3,8,5,5,2,2,0,9,6,3,1,4,1,4,0,0,3,3,4,0,4,3],"Dominant · 289 trees","","Simarouba amara"],["Heisteria tree · concinna",0,0,[4,5,4,6,4,8,2,5,1,5,5,12,4,0,3,2,13,8,7,1,1,9,5,7,3,4,1,4,5,0,6,6,5,4,2,4,6,15,12,3,6,4,10,6,18,15,6,3,8,11],"Dominant · 288 trees","","Heisteria concinna"],["Drypetes tree",0,0,[2,1,2,0,0,0,0,0,0,0,3,2,0,0,0,2,3,1,1,0,7,4,0,0,2,8,7,2,4,3,15,6,2,1,1,39,13,12,2,0,21,14,17,8,7,33,12,11,5,12],"Common · 285 trees","","Drypetes standleyi"],["Trumpet tree · insignis",0,0,[12,5,7,17,21,4,0,7,2,16,3,2,1,11,24,2,3,0,8,11,2,1,2,3,10,1,3,3,5,14,3,4,6,2,2,6,10,6,4,2,7,2,2,0,5,1,2,0,0,0],"Common · 264 trees","","Cecropia insignis"],["Randia tree",0,0,[3,2,1,4,2,9,14,4,4,1,7,2,15,3,2,3,5,10,2,3,1,11,1,4,4,3,10,5,6,4,7,20,16,11,5,2,2,8,5,7,3,1,2,1,1,4,2,4,0,2],"Common · 248 trees","","Randia armata"],["Guatteria tree",0,0,[6,16,6,3,9,7,8,6,2,2,3,2,0,7,16,5,3,0,3,7,10,5,2,5,2,13,3,3,5,1,10,11,3,1,0,8,5,3,1,4,5,7,5,6,1,1,0,2,7,4],"Common · 244 trees","","Guatteria dumetorum"],["Tambor",0,0,[6,10,9,2,3,7,4,8,5,12,7,2,3,12,23,6,4,3,7,10,8,6,4,2,5,0,3,3,3,3,0,3,6,2,3,3,2,1,1,1,3,3,2,0,1,7,13,1,3,1],"Common · 236 trees","","Jacaranda copaia"],["Monkey comb · glabra",0,0,[13,12,6,3,4,10,5,4,5,5,2,4,1,5,8,5,1,1,13,6,2,7,3,6,6,4,2,6,5,5,5,4,8,3,5,3,4,1,3,7,2,5,2,7,1,0,8,2,4,3],"Common · 236 trees","","Apeiba glabra"],["Hasseltia tree",0,0,[5,9,4,11,9,2,7,6,3,4,5,0,1,4,20,7,1,2,3,6,3,5,6,5,3,7,1,3,1,10,2,7,4,1,7,1,3,2,2,3,1,4,6,6,1,0,1,2,7,16],"Common · 229 trees","","Hasseltia floribunda"],["Swartzia tree · simplex var grandiflora",0,0,[3,3,0,1,1,9,9,5,5,0,10,13,2,3,1,5,6,9,6,2,2,6,2,4,2,5,6,8,6,3,0,4,13,14,4,0,8,10,5,1,0,3,8,3,1,0,0,4,2,1],"Common · 218 trees","","Swartzia simplex var grandiflora"],["Sapote tree · reticulata",0,0,[5,7,3,6,5,4,4,4,3,0,5,4,5,5,4,3,5,17,10,1,1,2,6,4,9,3,2,2,2,3,3,4,3,3,4,3,2,4,4,5,3,4,4,2,2,4,7,5,2,1],"Common · 203 trees","","Pouteria reticulata"],["Astrocaryum tree",0,0,[0,2,1,5,6,2,2,0,2,1,3,1,12,5,0,5,1,6,2,0,3,8,17,7,13,4,5,4,1,1,3,4,10,3,3,2,2,1,1,3,3,13,1,6,1,6,5,7,4,4],"Common · 201 trees","","Astrocaryum standleyanum"],["Maya nut",0,0,[5,2,4,3,2,2,6,4,3,6,5,4,2,4,3,4,5,0,4,0,2,8,2,4,5,3,5,4,2,5,2,8,3,5,1,3,4,8,5,5,6,4,2,2,2,5,1,6,4,4],"Common · 188 trees","","Brosimum alicastrum"],["Laurel tree · whitei",0,0,[1,0,2,3,16,3,0,1,1,3,3,0,0,1,1,2,0,0,1,5,12,0,0,2,1,15,1,0,0,0,29,4,2,0,0,11,8,0,0,0,2,7,7,5,13,0,1,4,8,9],"Common · 184 trees","","Ocotea whitei"],["Stopper tree · oerstediana",0,0,[3,2,5,1,5,2,2,3,3,3,6,1,11,1,4,7,3,4,6,2,2,2,2,2,6,1,3,5,1,5,3,2,5,7,6,0,4,10,4,3,7,8,4,3,2,0,2,1,1,2],"Common · 177 trees","","Eugenia oerstediana"],["Maquira tree",0,0,[4,3,7,7,10,4,3,4,7,3,6,3,2,0,4,4,2,0,1,2,5,2,2,5,4,7,3,2,2,2,4,3,3,3,1,5,0,3,1,0,2,4,4,5,7,0,1,4,5,2],"Common · 167 trees","","Maquira guianensis costaricana"],["Baboonwood",0,0,[4,3,2,2,6,1,1,1,1,2,4,2,0,1,4,5,0,2,1,4,10,1,1,1,4,12,1,1,1,3,6,4,3,1,0,5,4,0,2,1,7,5,8,1,7,0,1,5,16,7],"Common · 164 trees","","Virola surinamensis"],["Unonopsis tree",0,0,[1,5,12,3,4,3,3,2,5,9,4,0,0,3,11,1,0,0,4,10,6,1,1,3,3,4,0,0,5,1,3,4,5,1,0,9,8,2,0,0,4,5,5,3,4,0,0,0,2,4],"Common · 163 trees","","Unonopsis pittieri"],["Alchornea tree · costaricensis",0,0,[2,1,2,18,3,2,0,2,2,2,10,3,1,4,2,2,2,0,1,2,2,4,1,0,2,3,3,2,1,6,4,6,3,5,8,3,4,2,3,3,11,0,3,4,0,0,1,3,6,2],"Common · 156 trees","","Alchornea costaricensis"],["Prickly ash · ekmanii",0,0,[3,4,8,13,3,1,2,4,13,7,1,0,5,12,5,2,1,0,3,4,7,1,0,0,4,1,4,0,2,1,0,4,3,0,0,2,5,2,1,0,3,4,1,2,2,1,2,5,1,0],"Common · 149 trees","","Zanthoxylum ekmanii"],["Long John tree",0,0,[0,0,0,0,0,1,0,0,0,1,1,3,13,7,0,2,3,6,1,0,2,1,11,1,3,2,3,0,0,0,1,13,11,11,1,0,3,6,4,5,1,0,1,6,5,1,3,6,4,4],"Common · 147 trees","","Triplaris cumingiana"],["Monkey pepper",0,0,[1,0,0,0,0,0,0,0,0,4,1,0,1,0,3,1,2,1,1,1,15,0,0,0,0,15,8,0,0,0,23,4,8,1,0,20,1,1,0,0,9,14,2,1,0,3,1,1,0,0],"Common · 143 trees","","Xylopia macrantha"],["Lonchocarpus tree",0,0,[7,7,3,9,2,1,4,2,2,4,2,3,4,3,2,2,5,3,1,1,2,1,4,2,2,2,0,0,3,7,3,1,1,1,2,4,2,0,1,3,1,1,2,0,1,2,3,1,0,2],"Common · 121 trees","","Lonchocarpus heptaphyllus"],["Swartzia tree · simplex continentalis",0,0,[1,4,2,2,1,5,7,0,0,0,5,13,2,3,0,5,4,2,4,0,1,4,4,3,1,2,4,1,4,0,1,3,4,2,1,3,3,2,3,3,0,1,0,2,1,0,1,2,1,1],"Common · 118 trees","","Swartzia simplex continentalis"],["Incense tree · costaricense",0,0,[5,4,1,3,7,1,0,0,4,4,2,0,0,3,4,1,1,0,0,7,2,0,0,0,6,4,2,3,1,4,3,2,1,5,1,3,4,1,3,2,0,3,1,3,1,0,1,1,2,5],"Common · 111 trees","","Protium costaricense"],["Sandbox tree",0,0,[0,0,0,0,0,2,1,1,0,0,0,2,1,0,0,3,0,0,0,0,0,2,5,0,0,4,2,2,5,1,3,7,2,5,0,2,3,2,2,3,2,3,1,6,7,5,7,7,1,2],"Common · 101 trees","","Hura crepitans"],["Casearia tree · arborea",0,0,[1,1,3,2,4,1,2,3,9,7,2,1,0,4,6,1,0,0,4,6,0,0,1,1,3,1,0,2,0,0,1,0,0,8,3,5,1,2,2,4,1,1,0,1,0,2,1,2,0,1],"Common · 100 trees","","Casearia arborea"],["Guapira tree",0,0,[3,1,0,1,1,7,3,1,1,1,1,3,2,0,1,2,1,0,3,1,3,3,1,7,2,2,4,2,2,2,2,0,4,2,1,2,1,5,3,4,1,1,1,0,2,2,2,4,1,0],"Common · 99 trees","","Guapira myrtiflora"],["Tachigali tree",0,0,[6,1,3,3,0,1,2,0,3,1,4,2,3,0,5,2,1,3,2,3,1,1,1,3,3,4,2,8,2,1,5,1,1,0,1,1,1,1,2,0,3,1,2,0,2,1,1,0,2,2],"Common · 98 trees","","Tachigali versicolor"],["Inga tree · semialata",0,0,[0,0,2,4,0,0,0,4,1,1,2,1,0,1,8,6,0,1,0,9,1,2,0,2,1,2,1,2,1,1,1,1,0,0,1,3,2,3,4,7,3,7,0,1,3,1,1,4,3,0],"Common · 98 trees","","Inga semialata"],["Croton tree",0,0,[2,2,0,11,6,0,0,4,2,0,1,2,12,11,1,3,0,4,1,0,1,0,2,0,1,1,0,0,1,2,0,0,0,0,1,0,2,2,0,1,6,3,0,0,1,0,3,6,2,1],"Common · 98 trees","","Croton billbergianus"],["Guacimo",0,0,[1,0,0,0,1,1,2,0,1,0,4,1,4,1,0,4,1,5,4,0,4,2,6,0,2,1,3,3,1,5,2,3,4,3,6,2,2,2,2,1,2,2,1,1,0,0,1,1,1,0],"Common · 93 trees","","Luehea seemannii"],["Garcinia tree",0,0,[0,1,1,3,2,1,2,2,1,0,1,3,3,1,0,1,0,2,3,0,1,3,2,1,3,2,2,4,1,1,0,3,0,4,2,0,1,2,6,6,0,0,2,4,0,8,3,0,0,4],"Common · 92 trees","","Garcinia intermedia"],["Adelia tree",0,0,[0,0,0,3,1,0,0,0,5,0,0,1,1,0,2,2,0,1,0,0,0,1,0,2,0,0,1,0,1,14,5,7,3,3,6,1,2,6,9,7,0,0,0,4,0,0,2,1,0,1],"Common · 92 trees","","Adelia triloba"],["Angelica tree",0,0,[0,3,6,0,5,2,1,6,1,3,2,2,5,2,5,3,2,2,3,1,3,0,1,3,10,0,0,0,2,3,0,0,1,2,0,0,1,1,0,1,1,0,1,0,2,0,0,0,1,1],"Common · 88 trees","","Dendropanax arboreus"],["Cassipourea tree",0,0,[2,0,1,1,3,4,4,0,2,1,0,2,9,3,0,1,0,6,2,3,1,2,6,1,2,2,0,3,3,3,0,1,0,1,0,0,2,2,0,0,2,2,2,0,3,1,2,0,0,2],"Common · 87 trees","","Cassipourea guianensis"],["Guettarda tree",0,0,[1,5,1,2,1,0,0,4,1,3,1,0,2,0,4,0,1,2,1,4,0,0,0,3,3,0,0,1,0,6,1,2,0,3,7,2,0,2,2,3,1,2,1,2,0,1,4,3,1,2],"Common · 85 trees","","Guettarda foliacea"],["Caimito",0,0,[4,1,2,2,6,2,3,2,4,2,2,1,4,2,1,2,1,0,0,2,2,0,1,2,1,0,1,0,3,1,0,1,2,1,1,3,2,0,2,0,3,2,0,1,2,1,5,1,2,2],"Common · 85 trees","","Chrysophyllum argenteum"],["Trichilia tree",0,0,[0,1,0,1,0,0,1,0,0,0,2,1,8,1,6,3,2,5,1,10,0,1,1,2,6,1,3,0,0,4,1,8,1,2,1,0,4,1,0,2,0,0,0,0,0,0,1,0,1,0],"Common · 82 trees","","Trichilia pallida"],["Stopper tree · florida",0,0,[0,1,0,7,2,0,0,1,1,3,1,1,2,1,0,0,2,2,2,1,1,1,2,1,2,1,1,0,5,3,0,1,1,4,1,2,2,3,4,1,1,2,3,2,1,4,4,1,0,0],"Common · 81 trees","","Eugenia florida"],["Bloodwood",0,0,[1,0,0,2,1,1,2,2,1,0,2,2,2,2,2,1,1,3,1,3,0,0,4,0,1,2,1,2,1,3,1,6,1,1,2,0,3,2,2,0,2,3,1,1,1,3,1,2,3,2],"Common · 80 trees","","Pterocarpus rohrii"],["Sloanea tree",0,0,[1,0,2,2,3,2,1,2,1,2,1,1,1,1,0,0,1,0,1,0,1,0,0,0,0,1,0,1,1,1,2,2,2,1,0,3,3,4,1,1,1,7,2,1,5,2,4,3,2,5],"Common · 78 trees","","Sloanea terniflora"],["Inga tree · sapindoides",0,0,[2,0,3,2,5,0,0,1,1,0,0,2,0,4,1,0,1,1,3,1,1,2,0,4,2,0,1,4,0,2,2,2,1,3,2,2,3,1,0,1,2,3,1,1,0,1,1,3,2,2],"Common · 76 trees","","Inga sapindoides"],["Miconia shrub · argentea",0,0,[2,0,1,0,1,0,1,4,0,0,0,0,5,3,0,0,3,4,0,10,0,0,0,6,0,0,2,0,2,8,0,1,0,3,3,0,2,1,1,0,1,0,0,0,0,3,3,0,0,0],"Common · 70 trees","","Miconia argentea"],["Pink trumpet tree",0,0,[1,2,1,2,3,0,1,0,0,0,0,0,6,0,0,1,1,0,0,1,2,0,4,0,0,2,0,1,0,3,2,1,5,0,0,2,1,1,4,2,1,1,0,2,1,3,3,5,2,1],"Common · 68 trees","","Tabebuia rosea"],["Muskwood · fuzzy",0,0,[1,1,0,1,3,0,0,2,0,3,1,1,0,0,2,2,0,0,0,1,3,0,2,0,1,1,1,2,3,2,0,2,1,5,0,2,2,2,1,2,0,1,1,3,7,2,0,1,1,2],"Common · 68 trees","","Guarea fuzzy"],["Prickly ash · panamense",0,0,[2,2,2,5,5,3,0,2,4,4,1,0,0,1,2,0,1,1,3,1,0,1,0,0,1,0,2,0,0,3,1,2,1,3,1,0,4,1,1,0,1,1,0,0,0,1,0,1,1,2],"Common · 67 trees","","Zanthoxylum panamense"],["Inga tree · nobilis",0,0,[0,0,1,3,1,0,2,2,2,3,0,0,0,0,5,0,1,1,0,2,1,0,0,1,0,2,2,1,0,1,0,2,0,2,0,0,0,1,1,1,2,3,6,2,2,2,3,3,2,4],"Uncommon · 67 trees","","Inga nobilis"],["Lindackeria tree",0,0,[0,0,0,0,0,0,1,0,2,2,0,1,3,4,0,0,2,5,3,2,0,2,2,6,2,1,2,1,2,1,0,2,0,0,2,0,0,0,1,0,2,0,1,0,0,7,3,0,1,1],"Uncommon · 64 trees","","Lindackeria laurina"],["Hog plum · radlkoferi",0,0,[2,0,3,3,5,0,5,0,1,1,1,0,1,0,2,2,0,3,0,3,1,1,2,1,2,0,0,0,2,1,1,1,0,1,1,3,1,0,1,2,3,1,1,0,0,1,0,2,1,1],"Uncommon · 63 trees","","Spondias radlkoferi"],["Ecuador laurel",0,0,[2,3,3,7,1,1,2,0,0,2,3,0,2,1,1,1,0,2,5,0,0,0,0,0,0,1,0,0,2,2,2,0,0,2,0,0,6,2,0,0,1,0,1,0,0,6,1,0,0,1],"Uncommon · 63 trees","","Cordia alliodora"],["Macawood",0,0,[3,3,5,1,1,1,6,0,2,0,0,0,2,2,1,1,2,1,2,0,0,0,1,2,3,1,0,4,0,0,0,2,0,2,1,0,2,1,0,0,0,2,1,1,2,2,1,0,0,0],"Uncommon · 61 trees","","Platymiscium pinnatum"],["Turpinia tree",0,0,[0,1,1,4,2,1,0,1,1,1,1,1,0,0,5,2,0,0,0,5,1,1,0,2,0,0,7,1,3,1,0,0,2,1,0,2,5,0,2,1,2,0,0,0,0,0,0,0,0,1],"Uncommon · 58 trees","","Turpinia occidentalis"],["Stopper tree · nesiotica",0,0,[0,0,1,0,0,0,5,4,3,0,0,2,2,3,2,0,2,2,1,0,1,1,1,0,0,0,2,1,0,0,0,1,1,3,0,2,0,1,2,2,0,0,3,0,1,1,1,1,2,1],"Uncommon · 55 trees","","Eugenia nesiotica"],["Coussarea tree",0,0,[0,0,0,1,0,2,1,0,1,1,0,3,4,0,0,1,4,6,3,0,0,11,2,1,0,0,2,2,0,2,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,5,1,1,0,0],"Uncommon · 55 trees","","Coussarea curvigemma"],["Maria tree",0,0,[0,2,0,2,1,2,2,2,2,0,0,0,0,4,0,1,0,4,1,2,2,1,1,2,1,0,1,1,1,0,4,0,0,0,1,0,1,1,0,1,0,1,0,2,3,2,0,2,2,0],"Uncommon · 55 trees","","Calophyllum longifolium"],["Casearia tree · sylvestris",0,0,[2,1,0,0,0,3,1,0,1,1,0,1,1,0,0,2,0,1,1,1,0,2,1,2,1,1,1,0,0,5,0,4,0,1,3,2,1,0,3,2,2,2,0,1,0,3,0,0,1,0],"Uncommon · 54 trees","","Casearia sylvestris"],["Inga tree · cocleensis",0,0,[2,4,4,6,0,0,1,6,4,5,0,0,2,3,2,0,2,1,2,2,0,3,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,2,0,0,0,0],"Uncommon · 52 trees","","Inga cocleensis"],["Aspidosperma tree",0,0,[0,0,0,1,1,1,0,0,0,1,0,0,0,1,0,0,1,0,0,0,2,0,0,0,3,0,0,2,2,0,0,1,3,3,0,3,1,3,5,3,0,2,3,2,0,1,2,2,1,2],"Uncommon · 52 trees","","Aspidosperma desmanthum"],["Lacmellea tree",0,0,[1,0,0,2,2,1,3,2,0,0,0,1,1,2,1,0,1,3,4,1,1,0,2,0,1,0,1,0,1,2,0,0,1,1,1,1,0,3,1,1,1,1,1,0,0,2,2,2,0,0],"Uncommon · 51 trees","","Lacmellea panamensis"],["Incense tree · panamense",0,0,[2,0,2,3,2,1,0,3,0,1,0,0,0,4,0,0,1,0,2,0,1,2,2,1,4,0,1,1,1,2,0,1,0,3,0,0,0,0,1,0,1,2,0,2,3,0,1,0,0,0],"Uncommon · 50 trees","","Protium panamense"],["Inga tree · goldmanii",0,0,[0,0,1,0,2,1,0,1,1,2,1,0,1,1,2,0,1,2,0,3,0,2,6,1,0,1,2,2,0,1,0,1,2,1,0,2,2,0,0,1,1,0,0,1,0,1,1,1,1,0],"Uncommon · 49 trees","","Inga goldmanii"],["Cupania tree · seemannii",0,0,[2,2,1,0,3,0,1,2,2,0,2,1,2,0,4,0,3,0,1,2,2,0,1,1,1,0,2,0,2,1,0,1,0,0,1,1,0,0,1,0,1,1,0,0,0,1,1,0,0,1],"Uncommon · 47 trees","","Cupania seemannii"],["Prickly ash · juniperinum",0,0,[0,0,1,1,0,0,0,0,1,10,0,0,2,3,6,1,0,2,1,2,2,1,0,0,3,1,1,0,0,0,1,0,0,0,0,1,0,1,1,0,0,0,0,0,1,1,1,0,0,0],"Uncommon · 45 trees","","Zanthoxylum juniperinum"],["Picramnia tree",0,0,[0,0,1,0,0,0,0,1,0,0,1,0,1,1,0,0,0,0,0,1,0,1,0,0,1,6,3,0,0,0,2,2,0,2,1,2,2,1,0,0,5,1,0,1,1,2,0,4,1,1],"Uncommon · 45 trees","","Picramnia latifolia"],["Terminalia tree · oblonga",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,3,0,0,0,0,1,1,0,0,2,5,10,0,0,0,8,2,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,2,9,0],"Uncommon · 43 trees","","Terminalia oblonga"],["Platypodium tree",0,0,[2,1,3,0,0,2,3,3,1,0,1,2,2,1,2,1,0,1,1,1,0,0,1,0,1,2,1,2,0,1,0,1,0,0,1,1,0,0,0,2,0,0,0,1,0,0,2,0,0,0],"Uncommon · 43 trees","","Platypodium elegans"],["Pilon",0,0,[0,2,0,0,0,0,0,0,1,0,0,0,1,2,0,0,0,2,1,3,1,1,5,0,2,1,0,2,1,0,1,0,0,0,3,1,3,1,0,1,2,1,0,0,0,0,2,0,1,0],"Uncommon · 41 trees","","Hieronyma alchorneoides"],["Trattinnickia tree",0,0,[3,1,1,0,2,0,0,2,2,1,0,0,0,0,1,1,3,0,3,0,1,0,0,1,0,0,1,1,0,0,0,0,0,0,0,4,1,0,0,1,0,0,0,0,0,7,1,1,0,1],"Uncommon · 40 trees","","Trattinnickia aspera"],["Kapok tree",0,0,[0,1,1,0,1,0,0,1,0,1,2,0,2,0,2,1,2,0,0,1,2,2,2,1,1,1,2,0,3,1,0,1,1,0,1,1,1,1,0,0,1,0,0,0,0,2,0,0,0,0],"Uncommon · 39 trees","","Ceiba pentandra"],["Glassywood",0,0,[6,0,1,3,0,1,2,2,0,0,0,0,0,0,0,0,2,0,0,0,1,2,0,0,0,2,0,1,1,1,1,0,1,7,1,0,0,0,2,1,0,0,0,0,0,1,0,0,0,0],"Uncommon · 39 trees","","Astronium graveolens"],["Bay cedar",0,0,[0,0,0,1,0,0,0,0,0,0,0,0,2,1,1,1,0,1,1,2,0,0,1,1,2,0,2,1,1,2,0,0,0,5,5,2,0,0,2,0,1,0,1,0,0,0,0,1,1,0],"Uncommon · 38 trees","","Guazuma ulmifolia"],["Hackberry",0,0,[0,0,0,2,2,0,1,0,0,0,0,1,0,0,1,2,1,0,1,3,2,1,1,4,0,0,0,0,0,1,0,1,1,1,0,0,0,1,1,0,1,0,1,1,3,0,2,1,1,0],"Uncommon · 38 trees","","Celtis schippii"],["Laurel tree · oblonga",0,0,[0,0,1,2,0,0,0,0,0,1,3,0,0,1,1,0,0,0,0,0,2,1,0,0,1,0,3,1,0,1,0,2,0,0,1,2,0,2,1,1,2,1,1,1,1,0,1,1,1,0],"Uncommon · 36 trees","","Ocotea oblonga"],["Trophis tree · caucana",0,0,[2,0,0,0,2,0,0,0,0,0,2,0,0,0,0,0,1,0,0,0,1,1,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,4,1,4,0,0,3,8,3],"Uncommon · 33 trees","","Trophis caucana"],["Laurel tree · cissiflora",0,0,[0,1,2,2,2,0,1,2,3,5,3,0,0,1,0,0,1,0,0,2,1,0,0,0,0,0,0,1,0,0,0,0,1,0,0,0,0,0,0,0,1,3,1,0,0,0,0,0,0,0],"Uncommon · 33 trees","","Nectandra cissiflora"],["Lacistema tree",0,0,[1,0,0,1,1,2,1,0,0,2,0,0,0,0,1,1,2,0,1,1,0,1,0,0,2,1,1,1,1,0,0,1,2,0,1,1,0,0,2,0,0,3,0,0,1,0,1,0,0,0],"Uncommon · 33 trees","","Lacistema aggregatum"],["Almendro",0,0,[1,1,3,0,0,0,0,2,1,2,0,0,0,1,1,0,0,0,1,2,0,0,0,0,0,1,1,3,1,2,0,1,1,0,0,1,0,0,0,0,0,0,2,1,2,1,0,0,0,1],"Uncommon · 33 trees","","Dipteryx oleifera"],["Wine palm",0,0,[0,1,0,0,0,1,1,0,0,0,0,0,4,4,0,1,0,2,0,0,1,1,1,1,2,2,1,0,0,0,2,0,0,0,0,0,0,1,0,0,1,1,0,0,1,1,0,2,1,0],"Uncommon · 33 trees","","Attalea butyracea"],["Trophis tree · racemosa",0,0,[1,1,0,1,0,0,1,0,0,2,0,0,0,1,0,2,0,2,3,0,0,0,1,1,2,1,1,0,0,2,1,2,1,0,0,0,0,0,0,1,0,0,1,0,0,0,2,2,0,0],"Uncommon · 32 trees","","Trophis racemosa"],["Sapote tree · stipitata",0,0,[0,0,1,0,0,0,0,0,0,1,1,0,0,1,0,1,6,1,5,2,0,1,0,0,0,0,1,0,1,1,0,0,1,0,0,1,0,0,0,0,0,0,0,0,1,3,1,0,1,0],"Uncommon · 31 trees","","Pouteria stipitata"],["Guayacan",0,0,[1,0,1,0,0,1,0,0,0,0,0,0,2,1,1,0,1,0,0,0,0,2,0,1,0,0,2,6,1,4,0,0,0,0,1,0,0,0,0,0,0,0,2,1,0,1,0,0,0,1],"Uncommon · 30 trees","","Handroanthus guayacan"],["Hog plum · mombin",0,0,[1,1,0,1,1,0,0,1,0,2,0,1,10,1,0,0,1,3,0,0,0,0,2,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1],"Uncommon · 29 trees","","Spondias mombin"],["Laurel tree · cernua",0,0,[0,0,1,1,0,0,1,0,1,0,0,2,5,1,2,0,0,1,2,1,0,0,1,1,1,0,0,0,0,1,0,0,0,2,1,0,0,0,1,0,3,0,0,0,0,0,0,0,0,0],"Uncommon · 29 trees","","Ocotea cernua"],["Terminalia tree · amazonia",0,0,[1,0,0,0,1,1,0,0,0,0,0,0,5,2,0,0,0,2,0,1,0,0,6,1,2,0,0,0,1,0,1,0,0,0,2,0,0,0,0,1,0,0,0,0,0,0,0,0,1,0],"Uncommon · 28 trees","","Terminalia amazonia"],["Sorocea tree",0,0,[1,1,1,1,0,1,0,0,0,1,1,0,0,0,1,0,0,0,1,0,0,0,1,1,0,0,2,1,1,0,2,1,0,0,0,0,0,0,0,0,0,0,1,0,1,0,3,2,3,0],"Uncommon · 28 trees","","Sorocea affinis"],["Cabbage bark tree",0,0,[0,0,0,0,1,1,0,0,1,0,1,0,0,1,0,0,0,0,2,0,0,1,1,2,0,2,0,1,1,2,0,0,2,1,0,0,0,0,0,0,1,1,2,0,0,0,0,1,2,1],"Uncommon · 28 trees","","Andira inermis"],["Laetia tree · thamnia",0,0,[0,1,1,0,0,0,0,2,1,1,1,0,3,3,2,0,1,0,3,2,0,0,1,2,1,0,1,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"Uncommon · 27 trees","","Laetia thamnia"],["Wild custard apple",0,0,[1,0,1,0,0,0,0,1,1,0,0,0,3,4,2,0,1,2,1,2,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,1,0,0,0,0,0,0,0,3,1,2,0,0],"Uncommon · 27 trees","","Annona spraguei"],["Allophylus tree",0,0,[0,0,0,0,1,0,0,0,0,0,0,2,1,0,0,3,2,0,1,0,1,4,0,1,0,0,3,0,0,0,0,0,1,0,0,0,0,1,1,1,0,0,0,0,0,0,1,1,1,1],"Uncommon · 27 trees","","Allophylus psilospermus"],["Chewstick",0,0,[0,1,1,1,2,0,0,1,1,0,0,1,0,0,2,1,0,0,0,0,2,0,0,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,2,1,0,0,2,0,1,0,1,3],"Uncommon · 26 trees","","Symphonia globulifera"],["Panama tree",0,0,[1,2,0,0,0,1,1,0,0,0,0,0,3,0,0,0,1,2,1,0,0,0,1,0,0,1,0,1,0,1,0,2,0,0,0,0,1,0,0,0,1,1,1,0,1,2,1,0,0,0],"Uncommon · 26 trees","","Sterculia apetala"],["Inga tree · acuminata",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,7,2,0,0,0,0,1,0,0,0,2,0,1,0,0,0,0,0,0,0,0,3,0,0,0,1,2,3,0,0,0,3,1,0,0],"Uncommon · 26 trees","","Inga acuminata"],["Coral tree",0,0,[0,0,0,0,0,3,0,0,1,0,1,0,0,1,1,1,0,0,0,1,0,0,1,3,0,1,0,0,0,0,0,0,0,0,0,1,1,0,0,0,0,1,2,4,1,0,0,0,2,0],"Uncommon · 26 trees","","Erythrina costaricensis"],["Nutmeg tree",0,0,[0,0,0,0,0,2,0,0,0,1,0,1,0,0,0,1,0,0,0,0,2,0,0,0,0,1,0,0,0,1,5,0,0,0,0,2,2,0,0,0,2,3,0,0,0,0,0,1,0,1],"Uncommon · 25 trees","","Virola multiflora"],["Macrocnemum tree",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,0,0,0,0,3,0,2,6,0,2,0,0,4,1,0,1,0,0,0,2,1,0,1],"Uncommon · 25 trees","","Macrocnemum roseum"],["Star apple",0,0,[0,0,0,0,0,0,1,0,0,0,0,0,0,2,1,0,0,2,1,0,0,1,2,1,2,0,1,0,1,0,0,0,1,2,0,0,0,0,0,1,0,0,2,0,1,1,1,0,0,1],"Uncommon · 25 trees","","Chrysophyllum cainito"],["Trumpet tree · obtusifolia",0,0,[0,0,0,0,1,0,0,2,0,2,0,1,1,1,0,0,0,0,3,0,4,0,3,0,1,0,0,0,1,1,0,0,1,1,0,0,0,0,0,0,0,0,0,1,0,0,0,0,1,0],"Uncommon · 25 trees","","Cecropia obtusifolia"],["Genipap",0,0,[0,0,1,0,0,0,1,0,1,1,0,0,1,1,0,2,1,1,0,0,0,0,0,0,0,1,0,0,1,0,0,0,0,0,0,1,0,0,1,0,2,0,0,0,1,1,1,0,1,3],"Uncommon · 23 trees","","Genipa americana"],["Fig tree · tonduzii",0,0,[0,0,1,2,1,0,0,0,0,0,0,1,0,0,2,1,0,0,0,3,0,0,0,0,1,0,0,0,0,0,1,0,0,0,0,1,1,1,0,0,0,2,2,0,0,0,0,1,1,1],"Uncommon · 23 trees","","Ficus tonduzii"],["Casearia tree · aculeata",0,0,[0,0,0,0,0,0,0,1,0,0,0,0,1,0,0,0,1,0,0,0,1,1,0,0,1,0,2,0,0,1,0,1,0,7,0,1,1,0,0,1,1,1,0,1,0,0,0,0,0,0],"Uncommon · 23 trees","","Casearia aculeata"],["Aegiphila tree",0,0,[0,0,0,0,1,0,1,0,0,1,0,1,1,0,0,0,1,1,1,2,1,0,0,1,1,0,4,1,0,2,0,0,1,0,0,0,0,0,0,0,1,0,1,0,0,0,0,0,0,0],"Uncommon · 23 trees","","Aegiphila panamensis"],["Laurel tree · puberula",0,0,[0,0,0,2,0,1,0,2,0,2,1,0,3,0,3,0,0,0,1,2,0,0,0,1,1,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,1,0,0],"Uncommon · 22 trees","","Ocotea puberula"],["Seagrape tree · coronata",0,0,[0,0,0,1,2,0,0,1,2,1,0,0,1,0,1,1,0,0,0,2,1,1,1,0,1,0,0,1,0,0,1,0,2,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,1,0],"Uncommon · 22 trees","","Coccoloba coronata"],["Espave",0,0,[0,0,0,0,0,0,0,1,0,0,1,0,0,0,0,0,0,2,0,0,2,0,2,1,1,0,0,2,0,0,0,0,0,0,0,0,0,0,0,2,2,0,0,0,0,0,0,3,1,2],"Uncommon · 22 trees","","Anacardium excelsum"],["Perebea tree",0,0,[0,1,0,0,1,0,0,0,8,6,0,0,0,2,1,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"Uncommon · 21 trees","","Perebea xanthochyma"],["Maytenus tree",0,0,[2,0,0,1,0,1,2,0,0,1,1,0,0,0,0,0,0,1,1,1,1,0,0,0,0,1,0,1,0,0,0,1,0,0,0,0,0,0,0,0,2,0,1,1,0,0,0,0,1,1],"Uncommon · 21 trees","","Maytenus schippii"],["American oil palm",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,6,0,0,0,0,9,1,0,0,0,5,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"Uncommon · 21 trees","","Elaeis oleifera"],["Monkey comb · tibourbou",0,0,[2,0,1,1,0,0,0,1,0,0,0,0,1,1,0,0,0,1,1,1,0,0,0,0,0,1,0,0,0,1,0,0,1,1,1,0,0,0,0,0,0,1,0,0,0,3,1,0,0,1],"Uncommon · 21 trees","","Apeiba tibourbou"],["Inga tree · pezizifera",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,3,0,0,2,5,3,0,3,0,1,3],"Uncommon · 20 trees","","Inga pezizifera"],["Quipo",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,3,1,1,0,1,1,1,1,1,1,0,0,1,1,1,0,0,1,0,0,0,2,1,0,0],"Uncommon · 19 trees","","Cavanillesia platanifolia"],["Coca relative",0,0,[0,1,0,0,0,0,0,1,1,1,0,1,0,0,1,0,0,0,0,1,0,2,1,0,1,0,1,0,0,1,0,0,0,0,1,0,1,0,0,0,0,0,0,0,0,0,0,1,1,1],"Uncommon · 18 trees","","Erythroxylum macrophyllum"],["Milk tree · glandulosum",0,0,[0,0,1,0,2,0,0,0,0,0,0,0,0,0,0,0,0,1,1,0,0,0,0,1,1,1,2,0,0,0,0,0,1,1,1,0,0,0,0,0,0,0,0,0,0,1,0,1,1,1],"Uncommon · 17 trees","","Sapium glandulosum"],["Limoncillo · pauciflora",0,0,[0,0,1,0,3,0,0,0,1,1,0,0,0,0,2,0,0,0,1,0,0,0,0,1,0,0,0,0,0,1,1,0,0,0,0,0,1,0,0,1,0,0,1,0,0,0,0,0,0,1],"Uncommon · 16 trees","","Siparuna pauciflora"],["Diospyros tree",0,0,[1,1,1,1,0,0,0,0,0,1,1,0,0,0,0,0,1,0,0,0,0,2,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,1,0,0,0,0,0,0,0,3,2,0,0,0],"Uncommon · 16 trees","","Diospyros artanthifolia"],["Cinnamon tree",0,0,[0,0,1,0,1,0,2,0,1,0,0,1,0,1,0,1,0,0,0,0,0,1,1,2,1,0,0,0,0,0,0,0,0,0,1,1,0,0,0,0,1,0,0,0,0,0,0,0,0,0],"Uncommon · 16 trees","","Cinnamomum triplinerve"],["Jamaican nettletree",0,0,[0,0,0,2,1,0,0,0,0,0,1,1,0,0,0,0,0,0,1,0,0,0,1,0,1,0,0,1,0,0,0,0,0,0,0,0,0,0,3,0,0,1,0,1,0,0,0,0,0,1],"Uncommon · 15 trees","","Trema micrantha"],["Posoqueria tree",0,0,[0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,3,0,1,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,1,3,0,3,0,0],"Uncommon · 15 trees","","Posoqueria latifolia"],["Mosannona tree",0,0,[1,0,0,0,1,1,1,0,0,1,0,0,0,0,0,0,2,1,0,1,0,1,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,0,0,0],"Uncommon · 15 trees","","Mosannona garwoodii"],["Licania tree · hypoleuca",0,0,[0,0,0,0,1,0,0,1,0,1,0,0,1,0,1,0,0,0,2,1,0,1,0,0,1,0,0,0,1,0,0,0,0,0,1,0,0,0,0,0,1,0,0,0,0,0,0,0,1,0],"Uncommon · 14 trees","","Licania hypoleuca"],["Inga tree · umbellifera",0,0,[0,0,0,1,0,0,0,2,2,1,0,0,0,0,1,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,1,0,1,0,1,1,0,0,0,0,0,0,0,1,0,0,1,0,0,0],"Uncommon · 14 trees","","Inga umbellifera"],["Inga tree · spectabilis",0,0,[0,2,0,1,0,0,0,0,0,0,1,0,0,2,1,0,1,0,1,1,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,1,1,0,1,0,0,0,0,0,0],"Uncommon · 14 trees","","Inga spectabilis"],["Limoncillo · guianensis",0,0,[3,2,1,2,0,1,1,0,0,0,1,0,0,0,0,1,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"Uncommon · 13 trees","","Siparuna guianensis"],["Pourouma tree",0,0,[5,3,0,0,1,0,0,1,1,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0],"Uncommon · 13 trees","","Pourouma bicolor"],["Hampea tree",0,0,[0,0,1,0,0,0,0,0,2,1,0,1,0,0,0,0,0,0,0,0,0,0,0,1,1,0,0,0,1,0,0,0,0,0,0,1,1,0,0,1,0,1,0,0,1,0,0,0,0,0],"Uncommon · 13 trees","","Hampea appendiculata"],["Desmopsis tree",0,0,[0,0,4,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,1,0,0,0,1,0,0,0,0,0,0,0,0,0,1,1,0,1,1,0,1,0,0,0,0,1,0,0,0,0,0,0],"Uncommon · 13 trees","","Desmopsis panamensis"],["Seagrape tree · manzinellensis",0,0,[0,0,0,0,0,0,0,2,0,0,0,0,1,0,0,0,0,2,0,0,0,1,0,0,0,0,0,0,0,2,0,0,0,1,1,1,0,0,0,0,1,0,0,0,0,0,1,0,0,0],"Uncommon · 13 trees","","Coccoloba manzinellensis"],["Vochysia tree",0,0,[0,0,0,0,0,0,0,0,0,0,0,2,3,1,0,0,1,2,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,2,1,0,0,0],"Rare · 12 trees","","Vochysia ferruginea"],["Cacao",0,0,[1,1,0,0,1,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,1,1,0,0,0,1,0,0,1,0,0,0,0,0,0,0,0,1,0,1,0,0,0,0,0,0,2],"Rare · 12 trees","","Theobroma cacao"],["Nightshade shrub",0,0,[0,0,0,0,1,0,0,0,0,2,0,0,0,0,1,2,0,0,0,0,1,0,1,0,0,0,1,0,0,0,0,1,0,0,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"Rare · 12 trees","","Solanum hayesii"],["Laetia tree · procera",0,0,[0,1,1,0,1,0,0,1,0,0,1,1,0,1,0,0,1,2,1,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"Rare · 12 trees","","Laetia procera"],["Madrono",0,0,[4,0,0,0,1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1,0,0,1,0,1,0,1,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"Rare · 12 trees","","Garcinia madruno"],["Stopper tree · galalonensis",0,0,[0,0,0,0,0,0,0,1,0,0,0,1,0,0,0,0,0,0,1,0,1,0,0,0,1,1,0,0,1,0,0,0,0,0,0,0,0,0,0,2,0,0,0,0,0,0,1,0,0,2],"Rare · 12 trees","","Eugenia galalonensis"],["Cupania tree · latifolia",0,0,[0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,2,0,0,0,1,0,0,0,0,0,0,1,0,0,0,0,0,0,1,0,1,1,0,0,0,3,0,0,0,0,1,0,0,0,0],"Rare · 12 trees","","Cupania latifolia"],["Zuelania tree",0,0,[0,0,0,1,0,2,0,0,0,0,0,0,0,0,0,0,1,1,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,1,2,0,0],"Rare · 10 trees","","Zuelania guidonia"],["Laurel tree · lineata",0,0,[0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,1,0,1,0,1,1,0,0,1,0,0,0,0,0,0,0,0,0,0,0,1,0,0,2,0,0,0,0,0,0,0,0,0,0,1],"Rare · 10 trees","","Nectandra lineata"],["Marila tree",0,0,[1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,8],"Rare · 10 trees","","Marila laxiflora"],["Licania tree · platypus",0,0,[0,0,0,0,0,0,1,0,0,0,1,0,0,0,0,0,0,0,0,0,1,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,1,2,2,0],"Rare · 10 trees","","Licania platypus"],["Inga tree · punctata",0,0,[3,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,0,0,0,0,0,1,0,0,0,0,0,0,1,1,0,0,0,0,0,1,0,0,0,0,0,0,0,0,1],"Rare · 10 trees","","Inga punctata"],["Inga tree · laurina",0,0,[0,0,0,0,1,0,0,0,0,0,0,1,1,0,0,0,0,0,1,0,1,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,3,1,0,0,0],"Rare · 10 trees","","Inga laurina"],["Muskwood · grandifolia",0,0,[0,0,0,0,0,0,0,1,0,0,1,0,0,0,2,0,0,0,0,1,0,1,0,0,0,0,0,0,1,0,0,0,1,0,0,0,1,0,1,0,0,0,0,0,0,0,0,0,0,0],"Rare · 10 trees","","Guarea grandifolia"],["Wild pepper",0,0,[0,0,0,0,2,0,0,0,0,0,1,0,0,0,0,0,1,0,0,0,0,0,0,0,0,1,1,0,0,0,0,0,0,1,0,1,0,0,0,0,0,0,0,0,0,0,0,1,0,0],"Rare · 9 trees","","Piper reticulatum"],["Pachira tree",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,9,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"Rare · 9 trees","","Pachira sessilis"],["Spachea tree",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,7,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"Rare · 8 trees","","Spachea membranacea"],["Barrigon",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,1,1,0,0,1,1,0,1,0,0,0,0,2,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"Rare · 8 trees","","Pseudobombax septenatum"],["Miconia shrub · affinis",0,0,[0,0,0,1,0,0,0,1,0,1,0,0,0,1,0,0,1,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0],"Rare · 8 trees","","Miconia affinis"],["Tetrathylacium tree",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,2,0,0,0,0,2,0,0,0,1,0,0,1,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"Rare · 7 trees","","Tetrathylacium johansenii"],["Myrospermum tree",0,0,[0,0,0,0,0,2,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,3,0,0,0,0],"Rare · 7 trees","","Myrospermum frutescens"],["Miconia shrub · hondurensis",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,0,0,0,2,1,0,2,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"Rare · 7 trees","","Miconia hondurensis"],["Heisteria tree · acuminata",0,0,[0,0,0,0,1,1,0,0,0,0,0,0,0,1,0,0,0,0,0,0,1,0,0,0,0,1,0,0,0,0,0,0,0,0,0,1,0,0,0,0,1,0,0,0,0,0,0,0,0,0],"Rare · 7 trees","","Heisteria acuminata"],["Fig tree · obtusifolia",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,1,0,2,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,0,0,1,0,0,0],"Rare · 7 trees","","Ficus obtusifolia"],["Fig tree · costaricana",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,1,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,1,0,1,2,0,0,0,0,0,0,0,0,0,0,0],"Rare · 7 trees","","Ficus costaricana"],["Fig tree · yoponensis",0,0,[1,0,0,0,0,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0],"Rare · 6 trees","","Ficus yoponensis"],["Tocoyena tree",0,0,[0,1,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1],"Rare · 5 trees","","Tocoyena pittieri"],["Necklace tree · coccinea",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,0,0,0,1,0,0,0,0,1,0,0,0,0,0,0],"Rare · 5 trees","","Ormosia coccinea"],["Balsa",0,0,[1,0,0,0,0,0,0,3,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"Rare · 5 trees","","Ochroma pyramidale"],["Myrcia tree",0,0,[1,0,0,0,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0],"Rare · 5 trees","","Myrcia gatunensis"],["Lafoensia tree",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,4,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"Rare · 5 trees","","Lafoensia punicifolia"],["Inga tree · ruiziana",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,3,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1],"Rare · 5 trees","","Inga ruiziana"],["Hirtella tree · americana",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,4,0,0,0,0],"Rare · 5 trees","","Hirtella americana"],["Fig tree · trigonata",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,1,1,1,0,0,0,0,0,1],"Rare · 5 trees","","Ficus trigonata"],["Quassia",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,3,0,0,0,0],"Rare · 4 trees","","Quassia amara"],["Costa Rican guava",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0],"Rare · 4 trees","","Psidium friedrichsthalianum"],["Laurel tree · purpurea",0,0,[1,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,0],"Rare · 4 trees","","Nectandra purpurea"],["Fig tree · maxima",0,0,[1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0],"Rare · 4 trees","","Ficus maxima"],["Cupania tree · rufescens",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,2,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"Rare · 4 trees","","Cupania rufescens"],["Acacia tree",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,2,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"Rare · 3 trees","","Vachellia melanoceras"],["Talisia tree · princeps",0,0,[1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"Rare · 3 trees","","Talisia princeps"],["Milk tree · broadleaf",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,0,0,0,0,0],"Rare · 3 trees","","Sapium broadleaf"],["Necklace tree · macrocalyx",0,0,[0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"Rare · 3 trees","","Ormosia macrocalyx"],["Fig tree · popenoei",0,0,[0,0,0,0,0,0,1,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0],"Rare · 3 trees","","Ficus popenoei"],["Fig tree · insipida",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0],"Rare · 3 trees","","Ficus insipida"],["Chamguava tree",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,2,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"Rare · 3 trees","","Chamguava schippii"],["Casearia tree · commersoniana",0,0,[0,0,1,0,1,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"Rare · 3 trees","","Casearia commersoniana"],["Amaioua tree",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,2,0,0,1,0],"Rare · 3 trees","","Amaioua corymbosa"],["Nacedero",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"Rare · 2 trees","","Trichanthera gigantea"],["Thevetia tree",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0],"Rare · 2 trees","","Thevetia ahouai"],["Brazilian fern tree",0,0,[0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"Rare · 2 trees","","Schizolobium parahyba"],["Wild coffee",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,2,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"Rare · 2 trees","","Psychotria grandis"],["Sapote tree · fossicola",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"Rare · 2 trees","","Pouteria fossicola"],["Margaritaria tree",0,0,[0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0],"Rare · 2 trees","","Margaritaria nobilis"],["Inga tree · oerstediana",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"Rare · 2 trees","","Inga oerstediana"],["Enterolobium tree",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"Rare · 2 trees","","Enterolobium schomburgkii"],["Chrysochlamys tree",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0],"Rare · 2 trees","","Chrysochlamys eclipes"],["Cespedesia tree",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0],"Rare · 2 trees","","Cespedesia spathulata"],["Spanish cedar",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"Rare · 2 trees","","Cedrela odorata"],["Casearia tree · guianensis",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0],"Rare · 2 trees","","Casearia guianensis"],["Copperleaf · diversifolia",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0],"Rare · 2 trees","","Acalypha diversifolia"],["Prickly ash · setulosum",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0],"Rare · 1 trees","","Zanthoxylum setulosum"],["Vismia tree",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0],"Rare · 1 trees","","Vismia baccifera"],["Trichospermum tree",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"Rare · 1 trees","","Trichospermum galeottii"],["Talisia tree · nervosa",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"Rare · 1 trees","","Talisia nervosa"],["Senna shrub",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0],"Rare · 1 trees","","Senna dariensis"],["Cedro espino",0,0,[0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"Rare · 1 trees","","Pachira quinata"],["Necklace tree · amazonica",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"Rare · 1 trees","","Ormosia amazonica"],["Miconia shrub · elata",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"Rare · 1 trees","","Miconia elata"],["Old fustic",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"Rare · 1 trees","","Maclura tinctoria"],["Fig tree · colubrinae",0,0,[0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"Rare · 1 trees","","Ficus colubrinae"],["Cupania tree · cinerea",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"Rare · 1 trees","","Cupania cinerea"],["Snakewood",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"Rare · 1 trees","","Colubrina glandulosa"],["Chimarrhis tree",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"Rare · 1 trees","","Chimarrhis parviflora"],["Brosimum tree",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0],"Rare · 1 trees","","Brosimum guianense"],["Banara tree",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"Rare · 1 trees","","Banara guianensis"],["Marmalade box",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"Rare · 1 trees","","Alibertia edulis"],["Alchornea tree · latifolia",0,0,[0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"Rare · 1 trees","","Alchornea latifolia"],["Copperleaf · macrostachya",0,0,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"Rare · 1 trees","","Acalypha macrostachya"],["Abarema tree",0,0,[0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"Rare · 1 trees","","Abarema macradenia"],["Heather",1,1,[0.55,0.67,0.1,0.0,0.0,0.0,4.73,4.47,0.0,24.13,3.75,0.02,0.0,0.0,0.0,0.3,0.03,3.4,0.05,0.0,0.25,0.25,2.37,0.0],"Peak cover 24.13%","","Calluna vulgaris"],["Crowberry (pine forest)",1,1,[11.13,0.17,1.55,15.13,12.68,8.92,5.12,7.33,1.63,1.9,5.65,6.45,6.93,5.3,0.13,5.75,3.65,0.63,9.3,3.47,11.5,11.0,0.67,16.0],"Peak cover 16.0%","","Empetrum nigrum"],["Marsh Labrador tea",1,1,[0.0,0.0,0.0,2.42,0.0,0.0,1.55,0.0,0.35,0.07,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,4.0],"Peak cover 4.0%","","Rhododendron tomentosum"],["Bilberry",1,1,[0.0,0.35,0.0,5.92,0.0,2.42,6.05,2.15,18.27,0.22,0.08,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.25,0.0,0.0,0.0,15.0],"Peak cover 18.27%","","Vaccinium myrtillus"],["Lingonberry",1,1,[17.8,12.13,13.47,15.97,23.73,10.28,12.4,4.33,7.13,5.3,5.3,14.13,10.6,8.2,2.75,10.5,4.43,1.98,8.5,20.5,15.8,11.9,12.9,25.0],"Peak cover 25.0%","","Vaccinium vitis-idaea"],["Scots pine",1,1,[0.07,0.12,0.25,0.0,0.03,0.12,0.1,0.1,0.05,0.12,0.1,0.07,0.02,0.0,0.03,0.1,0.0,0.05,0.03,0.25,1.2,0.25,0.8,0.25],"Peak cover 1.2%","","Pinus sylvestris"],["Wavy hair-grass",2,1,[0.0,0.0,0.0,3.7,0.0,0.02,0.78,0.0,0.4,0.0,0.0,0.0,0.1,0.05,0.0,0.0,0.0,0.05,0.0,0.0,0.0,0.0,0.0,0.5],"Peak cover 3.7%","","Deschampsia flexuosa"],["Downy birch",1,1,[0.0,0.0,0.0,0.0,0.0,0.0,0.02,0.0,0.0,0.0,0.0,0.0,0.02,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.25],"Peak cover 0.25%","","Betula pubescens"],["Bog bilberry",1,1,[1.6,0.0,0.0,1.12,0.0,0.0,2.0,0.0,0.2,0.0,0.0,0.47,0.05,8.1,0.0,0.0,1.65,0.03,0.0,0.0,0.0,0.0,0.0,0.0],"Peak cover 8.1%","","Vaccinium uliginosum"],["Groundcedar",1,1,[2.07,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.07,0.0,0.0,0.07,0.28,0.0,0.0,0.5,0.0,0.0,0.25,0.0,0.0,0.0,0.0],"Peak cover 2.07%","","Diphasiastrum complanatum"],["Fork moss",4,1,[0.0,0.33,23.43,0.0,0.0,0.0,0.03,1.02,0.3,0.02,0.0,0.85,14.02,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.25,0.0,0.0,0.25],"Peak cover 23.43%","","Dicranum sp."],["Dusky fork moss",4,1,[1.62,10.92,0.0,3.63,3.42,0.32,37.07,25.8,0.52,2.5,11.32,1.87,10.82,0.45,0.25,0.85,0.55,0.2,0.03,0.38,0.25,0.25,0.25,0.25],"Peak cover 37.07%","","Dicranum fuscescens"],["Rugose fork moss",4,1,[0.0,0.02,1.68,0.0,0.02,0.02,0.0,0.23,0.2,0.0,0.0,0.08,0.0,0.03,0.03,0.0,0.0,0.0,0.0,0.25,0.0,0.25,0.25,3.0],"Peak cover 3.0%","","Dicranum polysetum"],["Glittering wood-moss",4,1,[0.0,0.0,0.0,6.7,0.0,0.0,0.0,0.0,9.97,0.0,0.0,1.35,0.02,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],"Peak cover 9.97%","","Hylocomium splendens"],["Red-stemmed feather moss",4,1,[4.67,37.75,32.92,58.07,19.42,21.03,26.38,18.98,70.03,5.52,7.75,13.73,28.77,0.1,0.03,0.05,0.05,1.53,0.75,4.07,6.0,0.67,17.7,2.0],"Peak cover 70.03%","","Pleurozium schreberi"],["Bristly haircap moss",4,1,[0.02,0.02,0.0,0.0,0.02,0.02,0.0,0.0,0.0,0.0,0.0,0.07,0.0,0.0,0.18,0.03,0.0,0.0,0.0,0.0,0.0,0.0,0.25,0.0],"Peak cover 0.25%","","Polytrichum piliferum"],["Juniper haircap moss",4,1,[0.13,0.23,0.23,0.0,2.12,1.58,0.0,0.02,0.08,0.02,0.3,0.05,6.98,0.25,0.65,0.08,0.0,0.1,0.03,0.25,0.0,0.25,0.25,0.25],"Peak cover 6.98%","","Polytrichum juniperinum"],["Common haircap moss",4,1,[0.0,0.0,0.0,0.13,0.0,0.18,0.0,0.0,0.0,0.0,0.02,0.0,0.13,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.25],"Peak cover 0.25%","","Polytrichum commune"],["Nodding thread-moss",4,1,[0.13,0.03,0.32,0.02,0.17,0.07,0.1,0.13,0.07,0.03,0.07,0.12,0.0,0.03,0.0,0.0,0.03,0.05,0.0,0.25,0.25,0.25,0.25,0.25],"Peak cover 0.32%","","Pohlia nutans"],["Northern naugehyde liverwort",4,1,[0.12,0.02,0.03,0.08,1.8,0.27,0.03,0.1,0.03,0.25,0.0,0.0,0.22,0.0,0.0,0.08,0.03,0.0,0.03,0.25,0.0,0.0,0.67,10.0],"Peak cover 10.0%","","Ptilidium ciliare"],["Leafy liverwort",4,1,[0.0,0.0,0.0,0.08,0.02,0.02,0.0,0.0,0.0,0.07,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,3.0],"Peak cover 3.0%","","Barbilophozia hatcheri"],["Shrubby reindeer lichen",5,1,[21.73,12.05,3.58,1.42,9.08,7.23,6.1,7.13,0.17,23.07,17.45,6.8,6.0,35.0,18.5,39.0,8.8,15.73,0.48,0.46,3.6,1.3,9.67,0.7],"Peak cover 39.0%","","Cladonia arbuscula"],["Grey reindeer lichen",5,1,[21.47,8.13,5.52,7.63,9.22,4.95,3.6,14.03,0.87,23.67,1.32,11.22,2.25,42.5,59.0,37.5,29.5,20.03,24.5,4.0,14.6,8.7,29.8,4.7],"Peak cover 59.0%","","Cladonia rangiferina"],["Star-tipped reindeer lichen",5,1,[3.5,0.18,0.07,2.55,0.05,22.08,0.23,0.02,0.0,11.9,0.12,0.05,0.0,0.28,0.98,11.3,55.6,28.2,75.0,84.3,63.3,84.3,31.8,10.9],"Peak cover 84.3%","","Cladonia stellaris"],["Thorn lichen",5,1,[0.3,2.65,8.93,0.15,0.73,0.25,2.38,0.82,0.05,0.95,23.68,4.75,0.8,0.35,0.28,3.45,0.25,0.73,0.2,0.25,1.3,0.25,2.53,0.25],"Peak cover 23.68%","","Cladonia uncialis"],["Scarlet pixie-cup lichen",5,1,[0.18,0.13,0.0,0.0,0.08,0.1,0.17,0.15,0.02,0.17,0.22,0.03,0.12,0.08,0.23,0.18,0.08,0.1,0.0,0.25,0.0,0.25,0.25,0.0],"Peak cover 0.25%","","Cladonia coccifera"],["Bighorn lichen",5,1,[0.23,0.18,0.2,0.38,1.42,0.25,0.13,0.05,0.03,0.05,0.5,0.12,0.57,0.2,0.23,0.2,0.25,0.15,0.03,0.25,0.25,0.25,0.25,0.05],"Peak cover 1.42%","","Cladonia cornuta"],["Slender cladonia lichen",5,1,[0.25,0.23,0.48,0.12,0.5,0.18,0.18,0.22,0.07,0.23,0.15,0.22,0.17,0.25,0.23,0.25,0.25,0.13,0.03,0.25,0.25,0.0,0.25,0.25],"Peak cover 0.5%","","Cladonia gracilis"],["Trumpet lichen",5,1,[0.25,0.25,0.0,0.1,0.17,0.1,0.2,0.22,0.1,0.18,0.23,0.18,0.15,0.18,0.1,0.25,0.15,0.1,0.05,0.25,0.25,0.25,0.0,0.25],"Peak cover 0.25%","","Cladonia fimbriata"],["Organ-pipe lichen",5,1,[0.23,1.23,0.07,0.03,1.78,0.12,0.2,0.17,0.02,0.57,0.97,0.07,0.07,0.13,0.05,0.23,0.1,0.15,0.03,0.25,0.25,0.25,0.25,0.25],"Peak cover 1.78%","","Cladonia crispata"],["Mealy pixie-cup lichen",5,1,[0.0,0.0,0.1,0.0,0.05,0.05,0.02,0.0,0.0,0.02,0.0,0.0,0.0,0.08,0.0,0.03,0.03,0.0,0.03,0.25,0.0,0.25,0.0,0.25],"Peak cover 0.25%","","Cladonia chlorophaea"],["Cladonia botrytes",5,1,[0.0,0.0,0.02,0.02,0.05,0.02,0.0,0.0,0.02,0.07,0.0,0.02,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.25],"Peak cover 0.25%","","Cladonia botrytes"],["Quill lichen",5,1,[0.08,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.03,0.0,0.03,0.0,0.0,0.0,0.0,0.0,0.0,0.0],"Peak cover 0.08%","","Cladonia amaurocraea"],["Cladonia lichen (unidentified)",5,1,[0.02,0.0,0.0,0.02,0.0,0.0,0.02,0.02,0.0,0.07,0.0,0.02,0.02,0.0,0.0,0.03,0.0,0.05,0.0,0.25,0.0,0.0,0.0,0.0],"Peak cover 0.25%","","Cladonia sp."],["Cetraria ericetorum",5,1,[0.02,0.15,0.78,0.0,0.0,0.0,0.02,0.18,0.0,0.18,0.68,0.15,0.03,0.05,0.18,0.35,0.05,0.28,0.0,0.25,0.0,0.25,0.0,0.0],"Peak cover 0.78%","","Cetraria ericetorum"],["Iceland moss",5,1,[0.0,0.03,0.12,0.0,0.0,0.0,0.0,0.08,0.02,0.02,0.02,0.0,0.02,0.0,0.0,0.0,0.0,0.05,0.0,0.25,0.25,0.25,0.25,0.67],"Peak cover 0.67%","","Cetraria islandica"],["Crinkled snow lichen",5,1,[0.12,0.0,0.0,0.0,0.02,0.02,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.23,0.28,0.08,0.15,10.03,0.0,0.67,0.0,0.25,0.0,0.0],"Peak cover 10.03%","","Flavocetraria nivalis"],["Arctic kidney lichen",5,1,[0.02,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.02,4.87,0.2,0.0,0.0,0.15,0.0,0.0,0.0,0.0,0.0,0.0,0.0],"Peak cover 4.87%","","Nephroma arcticum"],["Foam lichen",5,1,[0.62,0.85,0.03,0.0,1.58,0.28,0.0,0.03,0.02,0.03,0.33,0.0,0.1,0.93,10.28,0.03,0.28,0.95,0.0,0.0,0.0,0.25,0.93,0.0],"Peak cover 10.28%","","Stereocaulon sp."],["Freckle pelt lichen",5,1,[0.02,0.0,0.0,0.07,0.33,0.0,0.0,0.0,0.0,0.02,0.0,0.0,0.07,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.25,0.0],"Peak cover 0.33%","","Peltigera aphthosa"],["Candy lichen",5,1,[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.07,0.0,0.0,0.02,0.0,0.0,0.03,0.1,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],"Peak cover 0.1%","","Icmadophila ericetorum"],["Ladder lichen",5,1,[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.02,0.0,0.0,0.0,0.0,0.05,0.03,0.0,0.0,0.0,0.0,0.0],"Peak cover 0.05%","","Cladonia cervicornis"],["Sulphur-cup lichen",5,1,[0.25,1.0,0.33,0.15,1.97,0.37,0.15,0.67,0.08,0.47,1.57,1.2,0.05,0.1,0.25,0.28,0.08,0.08,0.03,0.25,0.25,0.25,0.0,0.4],"Peak cover 1.97%","","Cladonia deformis"],["Cladonia phyllophora",5,1,[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.05,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.25,0.0,0.25,0.25,0.0],"Peak cover 0.25%","","Cladonia phyllophora"],["Yarrow",3,2,[1,3,0,0,2,2,2,0,0,4,0,0,0,0,0,0,2,0,0,0],"Top class 4","","Achillea millefolium"],["Creeping bentgrass",2,2,[0,0,4,8,0,0,0,4,3,0,0,4,5,4,4,7,0,0,0,5],"Top class 8","","Agrostis stolonifera"],["Early hair-grass",2,2,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,2,0,3,0],"Top class 3","","Aira praecox"],["Marsh foxtail",2,2,[0,2,7,2,0,0,0,5,3,0,0,8,5,0,0,4,0,0,0,0],"Top class 8","","Alopecurus geniculatus"],["Sweet vernal grass",2,2,[0,0,0,0,4,3,2,0,0,4,0,0,0,0,0,0,4,0,4,0],"Top class 4","","Anthoxanthum odoratum"],["Common daisy",3,2,[0,3,2,2,2,0,0,0,0,2,0,0,0,0,0,0,0,2,0,0],"Top class 3","","Bellis perennis"],["Soft brome",2,2,[0,4,0,3,2,0,2,0,0,4,0,0,0,0,0,0,0,0,0,0],"Top class 4","","Bromus hordeaceus"],["Fat hen",3,2,[0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0],"Top class 1","","Chenopodium album"],["Creeping thistle",3,2,[0,0,0,2,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"Top class 2","","Cirsium arvense"],["Marsh cinquefoil",3,2,[0,0,0,0,0,0,0,0,0,0,0,0,0,2,2,0,0,0,0,0],"Top class 2","","Comarum palustre"],["Common spike-rush",2,2,[0,0,0,0,0,0,0,4,0,0,0,0,0,4,5,8,0,0,0,4],"Top class 8","","Eleocharis palustris"],["Couch grass",2,2,[4,4,4,4,4,0,0,0,6,0,0,0,0,0,0,0,0,0,0,0],"Top class 6","","Elymus repens"],["Crowberry (dune meadow)",1,2,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,2,0],"Top class 2","","Empetrum nigrum"],["Cat’s ear",3,2,[0,0,0,0,0,0,0,0,0,0,2,0,0,0,0,0,2,0,5,0],"Top class 5","","Hypochaeris radicata"],["Jointed rush",2,2,[0,0,0,0,0,0,0,4,4,0,0,0,0,0,3,3,0,0,0,4],"Top class 4","","Juncus articulatus"],["Toad rush",2,2,[0,0,0,0,0,0,2,0,4,0,0,4,3,0,0,0,0,0,0,0],"Top class 4","","Juncus bufonius"],["Perennial ryegrass",2,2,[7,5,6,5,2,6,6,4,2,6,7,0,0,0,0,0,0,2,0,0],"Top class 7","","Lolium perenne"],["Ribwort plantain",3,2,[0,0,0,0,5,5,5,0,0,3,3,0,0,0,0,0,2,3,0,0],"Top class 5","","Plantago lanceolata"],["Kentucky bluegrass",2,2,[4,4,5,4,2,3,4,4,4,4,4,0,2,0,0,0,1,3,0,0],"Top class 5","","Poa pratensis"],["Rough meadow-grass",2,2,[2,7,6,5,6,4,5,4,5,4,0,4,9,0,0,2,0,0,0,0],"Top class 9","","Poa trivialis"],["Lesser spearwort",3,2,[0,0,0,0,0,0,0,2,0,0,0,0,2,2,2,2,0,0,0,4],"Top class 4","","Ranunculus flammula"],["Common sorrel",3,2,[0,0,0,0,5,6,3,0,2,0,0,2,0,0,0,0,0,0,0,0],"Top class 6","","Rumex acetosa"],["Procumbent pearlwort",3,2,[0,0,0,5,0,0,0,2,2,0,2,4,2,0,0,0,0,0,3,0],"Top class 5","","Sagina procumbens"],["Creeping willow",1,2,[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,3,3,5],"Top class 5","","Salix repens"],["Autumn hawkbit",3,2,[0,5,2,2,3,3,3,3,2,3,5,2,2,2,2,0,2,5,6,2],"Top class 6","","Scorzoneroides autumnalis"],["Red clover",3,2,[0,0,0,0,2,5,2,0,0,0,0,0,0,0,0,0,0,0,0,0],"Top class 5","","Trifolium pratense"],["White clover",3,2,[0,5,2,1,2,5,2,2,3,6,3,3,2,6,1,0,0,2,2,0],"Top class 6","","Trifolium repens"],["Spring vetch",3,2,[0,0,0,0,0,0,0,0,0,1,2,0,0,0,0,0,0,1,0,0],"Top class 2","","Vicia lathyroides"],["Rough-stalked feather-moss",4,2,[0,0,2,2,2,6,2,2,2,2,4,4,0,0,4,4,0,6,3,4],"Top class 6","","Brachythecium rutabulum"],["Pointed spear-moss",4,2,[0,0,0,0,0,0,0,0,0,0,0,0,0,4,0,3,0,0,0,3],"Top class 4","","Calliergonella cuspidata"],["Bristle-pointed iris",6,3,[5.1,4.9,4.7,4.6,5.0,5.4,4.6,5.0,4.4,4.9,5.4,4.8,4.8,4.3,5.8,5.7,5.4,5.1,5.7,5.1,5.4,5.1,4.6,5.1,4.8,5.0,5.0,5.2,5.2,4.7,4.8,5.4,5.2,5.5,4.9,5.0,5.5,4.9,4.4,5.1,5.0,4.5,4.4,5.0,5.1,4.8,5.1,4.6,5.3,5.0],"Mean 5.01 cm","Sepal length","Iris setosa"],["Bristle-pointed iris",6,3,[3.5,3.0,3.2,3.1,3.6,3.9,3.4,3.4,2.9,3.1,3.7,3.4,3.0,3.0,4.0,4.4,3.9,3.5,3.8,3.8,3.4,3.7,3.6,3.3,3.4,3.0,3.4,3.5,3.4,3.2,3.1,3.4,4.1,4.2,3.1,3.2,3.5,3.6,3.0,3.4,3.5,2.3,3.2,3.5,3.8,3.0,3.8,3.2,3.7,3.3],"Mean 3.43 cm","Sepal width","Iris setosa"],["Bristle-pointed iris",6,3,[1.4,1.4,1.3,1.5,1.4,1.7,1.4,1.5,1.4,1.5,1.5,1.6,1.4,1.1,1.2,1.5,1.3,1.4,1.7,1.5,1.7,1.5,1.0,1.7,1.9,1.6,1.6,1.5,1.4,1.6,1.6,1.5,1.5,1.4,1.5,1.2,1.3,1.4,1.3,1.5,1.3,1.3,1.3,1.6,1.9,1.4,1.6,1.4,1.5,1.4],"Mean 1.46 cm","Petal length","Iris setosa"],["Bristle-pointed iris",6,3,[0.2,0.2,0.2,0.2,0.2,0.4,0.3,0.2,0.2,0.1,0.2,0.2,0.1,0.1,0.2,0.4,0.4,0.3,0.3,0.3,0.2,0.4,0.2,0.5,0.2,0.2,0.4,0.2,0.2,0.2,0.2,0.4,0.1,0.2,0.2,0.2,0.2,0.1,0.2,0.2,0.3,0.3,0.2,0.6,0.4,0.3,0.2,0.2,0.2,0.2],"Mean 0.25 cm","Petal width","Iris setosa"],["Blue flag iris",6,3,[7.0,6.4,6.9,5.5,6.5,5.7,6.3,4.9,6.6,5.2,5.0,5.9,6.0,6.1,5.6,6.7,5.6,5.8,6.2,5.6,5.9,6.1,6.3,6.1,6.4,6.6,6.8,6.7,6.0,5.7,5.5,5.5,5.8,6.0,5.4,6.0,6.7,6.3,5.6,5.5,5.5,6.1,5.8,5.0,5.6,5.7,5.7,6.2,5.1,5.7],"Mean 5.94 cm","Sepal length","Iris versicolor"],["Blue flag iris",6,3,[3.2,3.2,3.1,2.3,2.8,2.8,3.3,2.4,2.9,2.7,2.0,3.0,2.2,2.9,2.9,3.1,3.0,2.7,2.2,2.5,3.2,2.8,2.5,2.8,2.9,3.0,2.8,3.0,2.9,2.6,2.4,2.4,2.7,2.7,3.0,3.4,3.1,2.3,3.0,2.5,2.6,3.0,2.6,2.3,2.7,3.0,2.9,2.9,2.5,2.8],"Mean 2.77 cm","Sepal width","Iris versicolor"],["Blue flag iris",6,3,[4.7,4.5,4.9,4.0,4.6,4.5,4.7,3.3,4.6,3.9,3.5,4.2,4.0,4.7,3.6,4.4,4.5,4.1,4.5,3.9,4.8,4.0,4.9,4.7,4.3,4.4,4.8,5.0,4.5,3.5,3.8,3.7,3.9,5.1,4.5,4.5,4.7,4.4,4.1,4.0,4.4,4.6,4.0,3.3,4.2,4.2,4.2,4.3,3.0,4.1],"Mean 4.26 cm","Petal length","Iris versicolor"],["Blue flag iris",6,3,[1.4,1.5,1.5,1.3,1.5,1.3,1.6,1.0,1.3,1.4,1.0,1.5,1.0,1.4,1.3,1.4,1.5,1.0,1.5,1.1,1.8,1.3,1.5,1.2,1.3,1.4,1.4,1.7,1.5,1.0,1.1,1.0,1.2,1.6,1.5,1.6,1.5,1.3,1.3,1.3,1.2,1.4,1.2,1.0,1.3,1.2,1.3,1.3,1.1,1.3],"Mean 1.33 cm","Petal width","Iris versicolor"],["Virginia iris",6,3,[6.3,5.8,7.1,6.3,6.5,7.6,4.9,7.3,6.7,7.2,6.5,6.4,6.8,5.7,5.8,6.4,6.5,7.7,7.7,6.0,6.9,5.6,7.7,6.3,6.7,7.2,6.2,6.1,6.4,7.2,7.4,7.9,6.4,6.3,6.1,7.7,6.3,6.4,6.0,6.9,6.7,6.9,5.8,6.8,6.7,6.7,6.3,6.5,6.2,5.9],"Mean 6.59 cm","Sepal length","Iris virginica"],["Virginia iris",6,3,[3.3,2.7,3.0,2.9,3.0,3.0,2.5,2.9,2.5,3.6,3.2,2.7,3.0,2.5,2.8,3.2,3.0,3.8,2.6,2.2,3.2,2.8,2.8,2.7,3.3,3.2,2.8,3.0,2.8,3.0,2.8,3.8,2.8,2.8,2.6,3.0,3.4,3.1,3.0,3.1,3.1,3.1,2.7,3.2,3.3,3.0,2.5,3.0,3.4,3.0],"Mean 2.97 cm","Sepal width","Iris virginica"],["Virginia iris",6,3,[6.0,5.1,5.9,5.6,5.8,6.6,4.5,6.3,5.8,6.1,5.1,5.3,5.5,5.0,5.1,5.3,5.5,6.7,6.9,5.0,5.7,4.9,6.7,4.9,5.7,6.0,4.8,4.9,5.6,5.8,6.1,6.4,5.6,5.1,5.6,6.1,5.6,5.5,4.8,5.4,5.6,5.1,5.1,5.9,5.7,5.2,5.0,5.2,5.4,5.1],"Mean 5.55 cm","Petal length","Iris virginica"],["Virginia iris",6,3,[2.5,1.9,2.1,1.8,2.2,2.1,1.7,1.8,1.8,2.5,2.0,1.9,2.1,2.0,2.4,2.3,1.8,2.2,2.3,1.5,2.3,2.0,2.0,1.8,2.1,1.8,1.8,1.8,2.1,1.6,1.9,2.0,2.2,1.5,1.4,2.3,2.4,1.8,1.8,2.1,2.4,2.3,1.9,2.3,2.5,2.3,1.9,2.0,2.3,1.8],"Mean 2.03 cm","Petal width","Iris virginica"],["Loblolly pine",7,4,[4.51,10.89,28.72,41.74,52.7,60.92,4.55,10.92,29.07,42.83,53.88,63.39,4.79,11.37,30.21,44.4,55.82,64.1,3.91,9.48,25.66,39.07,50.78,59.07,4.81,11.2,28.66,41.66,53.31,63.05,3.88,9.4,25.99,39.55,51.46,59.64,4.32,10.43,27.16,40.85,51.33,60.07,4.57,10.57,27.9,41.13,52.43,60.69,3.77,9.03,25.45,38.98,49.76,60.28,4.33,10.79,28.97,42.44,53.17,61.62,4.38,10.48,27.93,40.2,50.06,58.49,4.12,9.92,26.54,37.82,48.43,56.81,3.93,9.34,26.08,37.79,48.31,56.43,3.46,9.05,25.85,39.15,49.12,59.49],"14 seedlings","Height growth","Pinus taeda"],["Orange tree",7,5,[30.0,58.0,87.0,115.0,120.0,142.0,145.0,33.0,69.0,111.0,156.0,172.0,203.0,203.0,30.0,51.0,75.0,108.0,115.0,139.0,140.0,32.0,62.0,112.0,167.0,179.0,209.0,214.0,30.0,49.0,81.0,125.0,142.0,174.0,177.0],"5 trees","Trunk growth","Citrus sinensis"]]};
const PL = PD.pl, CATN = PD.cats, DSM = PD.ds, PAGE = 40;
let pcat = -1, pq = "", pshown = 0;
const nf = x => Number.isInteger(x) ? String(x) : (+x.toFixed(2)).toString();
function spark(v, w, h){
  let lo = v[0], hi = v[0]; for (const x of v){ if (x < lo) lo = x; if (x > hi) hi = x; }
  const sp = hi - lo || 1; let d = "";
  for (let i = 0; i < v.length; i++) d += (i ? "L" : "M") + (i / (v.length - 1) * w).toFixed(1) + " " + (h - 2 - (v[i] - lo) / sp * (h - 4)).toFixed(1);
  return '<svg viewBox="0 0 ' + w + ' ' + h + '" preserveAspectRatio="none" aria-hidden="true"><path d="' + d + '" fill="none" stroke="currentColor" stroke-width="1.8" vector-effect="non-scaling-stroke" stroke-linejoin="round"/></svg>';
}
function plantList(){
  const q = pq.toLowerCase(), out = [];
  for (let i = 0; i < PL.length; i++){ const p = PL[i];
    if ((pcat < 0 || p[1] === pcat) && (!q || (p[0] + " " + p[5] + " " + p[6] + " " + CATN[p[1]]).toLowerCase().indexOf(q) >= 0)) out.push(i); }
  return out;
}
function plantCard(i){
  const p = PL[i], b = document.createElement("button"); b.className = "pc"; b.type = "button";
  const n = document.createElement("span"), s2 = document.createElement("span"), k = document.createElement("span");
  n.className = "pn"; n.textContent = p[0]; s2.className = "ps"; s2.textContent = p[5] || CATN[p[1]]; k.className = "pk"; k.textContent = p[4];
  b.append(n, s2, k); b.insertAdjacentHTML("beforeend", spark(p[3], 100, 34)); b.onclick = () => openPlant(i); return b;
}
function drawPlants(reset){
  const list = plantList(), g = $("pgrid");
  if (reset){ g.textContent = ""; pshown = 0; }
  list.slice(pshown, pshown + PAGE).forEach(i => g.append(plantCard(i)));
  pshown = pshown + PAGE > list.length ? list.length : pshown + PAGE;
  $("more").hidden = pshown >= list.length;
  $("pcount").textContent = list.length ? "Showing " + pshown + " of " + list.length + " plants" : "No plants match. Try another word.";
}
(function(){
  const box = $("cats"), add = (label, id) => { const b = document.createElement("button"); b.type = "button"; b.textContent = label; b.setAttribute("aria-pressed", id === pcat); b.onclick = () => { pcat = id; [].forEach.call(box.children, c => c.setAttribute("aria-pressed", c === b)); drawPlants(true); }; box.append(b); };
  add("All " + PL.length, -1);
  CATN.forEach((c, i) => add(c + " " + PL.filter(p => p[1] === i).length, i));
})();
$("q").oninput = e => { pq = e.target.value.trim(); drawPlants(true); };
$("more").onclick = () => drawPlants(false);
let curPlant = -1;
function openPlant(i){
  const p = PL[i], v = p[3], m = DSM[p[2]]; curPlant = i;
  $("pdt").textContent = p[0]; $("pdsub").textContent = (p[5] ? p[5] + " · " : "") + p[6]; $("pdc").textContent = CATN[p[1]]; $("pdk").textContent = p[4];
  $("pdm").textContent = m.what; $("pdsrc").textContent = "Source: " + m.src;
  let lo = v[0], hi = v[0], sum = 0; for (const x of v){ if (x < lo) lo = x; if (x > hi) hi = x; sum += x; }
  const T = $("pds"); T.textContent = "";
  [["Numbers", v.length, "How many values"], ["Lowest", nf(lo), m.unit], ["Highest", nf(hi), m.unit], ["Average", nf(sum / v.length), m.unit]].forEach(r => T.append(tile(r[0], r[1], r[2])));
  let bars = "", bw = 400 / v.length; const sp = hi - lo || 1;
  for (let j = 0; j < v.length; j++){ const h = 4 + (v[j] - lo) / sp * 84; bars += '<rect x="' + (j * bw + 0.5).toFixed(1) + '" y="' + (92 - h).toFixed(1) + '" width="' + pmax(1, bw - 1).toFixed(1) + '" height="' + h.toFixed(1) + '" rx="1" fill="currentColor"/>'; }
  const ch = $("pdchart"); ch.setAttribute("viewBox", "0 0 400 92"); ch.innerHTML = bars;
  $("pdv").textContent = v.map(nf).join(", ");
  const d = $("pd"); if (d.showModal) d.showModal(); else d.setAttribute("open", "");
}
function loadPlant(i){
  const p = PL[i]; $("inp").value = "Plant: " + p[0] + (p[5] ? " " + p[5] : "") + "\n" + p[3].map(nf).join("\n");
  $("err").textContent = ""; countNums(); const d = $("pd"); if (d.close) d.close(); else d.removeAttribute("open");
}
$("pdx").onclick = () => $("pd").close();
$("pd").onclick = e => { if (e.target === $("pd")) $("pd").close(); };
$("pdu").onclick = () => { loadPlant(curPlant); goto("data"); };
$("pdr").onclick = () => { loadPlant(curPlant); render(); };
drawPlants(true);
countNums(); route(false);

;/* ---------- Guide: live DSP explainer, reuses the engine above ---------- */
(function(){
const SC = [0, 2, 4, 7, 9], TP = 2 * PI;
const NM = {data: "Flower wave", bell: "Bell", pluck: "Plucked string", epiano: "E-piano", organ: "Organ", flute: "Flute", pad: "Slow pad"};
let gI = null, GD = null;
const fx = (v, d) => v.toFixed(d === undefined ? 1 : d);
const kh = v => v >= 1000 ? fx(v / 1000, 2) + " kHz" : fx(v, 0) + " Hz";
const sv = (h, l, s) => '<svg class="gv" viewBox="0 0 300 ' + h + '" role="img" aria-label="' + l + '">' + s + '</svg>';
const tx = (x, y, s, a) => '<text x="' + x + '" y="' + y + '"' + (a ? ' text-anchor="' + a + '"' : '') + '>' + s + '</text>';
const ln = (x1, y1, x2, y2, c, o, w, d) => '<line x1="' + x1 + '" y1="' + y1 + '" x2="' + x2 + '" y2="' + y2 + '" stroke="' + (c || "var(--line)") + '" stroke-opacity="' + (o || 1) + '" stroke-width="' + (w || 1) + '"' + (d ? ' stroke-dasharray="3 3"' : '') + '/>';
const fig = (s, c) => '<figure>' + s + '<figcaption>' + c + '</figcaption></figure>';
function pa(a, H, lo, hi, c, w){                      // polyline across the 300-unit width
  const n = a.length, s = (H - 14) / (hi - lo || 1); let d = "";
  for (let i = 0; i < n; i++){ let y = H - 7 - (a[i] - lo) * s; if (y < 0) y = 0; if (y > H) y = H; d += (i ? "L" : "M") + fx(i / (n - 1) * 300, 1) + " " + fx(y, 1); }
  return '<path d="' + d + '" fill="none" stroke="' + c + '" stroke-width="' + (w || 1.4) + '" stroke-linejoin="round"/>';
}
const rs = (a, m) => { const n = a.length; if (n <= m) return Array.from(a); const o = []; for (let i = 0; i < m; i++) o.push(a[pfloor(i * (n - 1) / (m - 1))]); return o; };
const mxr = (a, m) => { const n = a.length, o = []; for (let i = 0; i < m; i++){ let b = -1e9; for (let k = pfloor(i * n / m), e = pmax(k + 1, pfloor((i + 1) * n / m)); k < e && k < n; k++) if (a[k] > b) b = a[k]; o.push(b); } return o; };
const db10 = p => 10 * plog(p + 1e-12) / LN10;
function gspec(x){                                    // same recipe as the pitch analyser: Hann + FFT
  const N = x.length; let M = 16; while (M * 2 <= pmin(N, 8192)) M *= 2;
  const re = new Float64Array(M), im = new Float64Array(M);
  for (let i = 0; i < M; i++) re[i] = x[pfloor(i * N / M)] * 0.5 * (1 - pcos(2 * PI * i / M));
  fft(re, im);
  const m = new Float64Array(M / 2); let kb = 1, bm = -1;
  for (let k = 1; k < M / 2; k++){ m[k] = re[k] * re[k] + im[k] * im[k]; if (m[k] > bm){ bm = m[k]; kb = k; } }
  return {m, M, kb, bm};
}
function gdata(){ let r = parseNumbers($("inp").value), own = r.length >= 16; if (!own) r = parseNumbers(roseData()); return {r, own}; }
function jb(k, I){                                    // Bessel J_k(I) by power series
  const a = I / 2, kk = pabs(k); let term = 1;
  for (let i = 1; i <= kk; i++) term *= a / i;
  let sum = term; for (let m = 1; m < 20; m++){ term *= -a * a / (m * (m + kk)); sum += term; }
  return (k < 0 && (kk & 1)) ? -sum : sum;
}
function bq(fc, Q){                                   // the exact biquad coefficients used in synth()
  const w0 = TP * fc / SR, cw = pcos(w0), al = psin(w0) / (2 * Q), a0 = 1 + al;
  return {b0: (1 - cw) / 2 / a0, b1: (1 - cw) / a0, b2: (1 - cw) / 2 / a0, a1: -2 * cw / a0, a2: (1 - al) / a0};
}
function resp(c, f){                                  // |H(e^jw)| in dB
  const w = TP * f / SR, c1 = pcos(w), s1 = psin(w), c2 = pcos(2 * w), s2 = psin(2 * w);
  const nr = c.b0 + c.b1 * c1 + c.b2 * c2, ni = -(c.b1 * s1 + c.b2 * s2), dr = 1 + c.a1 * c1 + c.a2 * c2, di = -(c.a1 * s1 + c.a2 * s2);
  return 10 * (plog(nr * nr + ni * ni + 1e-20) - plog(dr * dr + di * di + 1e-20)) / LN10;
}

/* ---------- section: your numbers ---------- */
function secNum(D){
  const r = D.r, C = condition(r), el = $("g-num");
  if (!C){ el.innerHTML = "<h2>Your numbers, step by step</h2><p>All the numbers are identical, so there is nothing to hear. Add some variation.</p>"; $("g-follow").innerHTML = ""; return; }
  const x = C.x, N = C.N, mu = C.mu, H = 110; let mn = 1e300, mxv = -1e300, pk = 0;
  for (let i = 0; i < N; i++){ if (r[i] < mn) mn = r[i]; if (r[i] > mxv) mxv = r[i]; const a = pabs(r[i] - mu); if (a > pk) pk = a; }
  const L = pmax(1, pfloor(0.05 * N)), az = analyse(x, "zcr"), af = analyse(x, "fft"), pm = val("pm"), A = pm === "fft" ? af : az;
  const sp = gspec(x), M = sp.M, kb = sp.kb, K = pmin(M / 2 - 1, pmax(32, pfloor(kb * 2)));
  const top = db10(sp.bm), dbs = []; for (let k = 1; k <= K; k++) dbs.push(db10(sp.m[k]));
  const dd = dbs.length > 300 ? mxr(dbs, 300) : dbs, mk = (i, id) => '<line id="' + id + '" x1="150" x2="150" y1="0" y2="' + H + '" stroke="var(--acc)" stroke-width="1.5"/>';
  const ym = H - 7 - (mu - mn) * ((H - 14) / (mxv - mn || 1)), tw = fx(L / N * 300, 1);
  const s1 = sv(H, "Raw data values with the mean as a dashed line", pa(rs(r, 300), H, mn, mxv, "var(--mute)") + ln(0, fx(ym, 1), 300, fx(ym, 1), "var(--brand)", 1, 1, 1) + mk(0, "gmk1") + tx(3, 10, "max " + fx(mxv, 2)) + tx(3, H - 2, "min " + fx(mn, 2)));
  const s2 = sv(H, "Data after centring, scaling and tapering", '<rect x="0" y="0" width="' + tw + '" height="' + H + '" fill="var(--acc)" fill-opacity=".14"/><rect x="' + fx(300 - L / N * 300, 1) + '" y="0" width="' + tw + '" height="' + H + '" fill="var(--acc)" fill-opacity=".14"/>' + ln(0, H / 2, 300, H / 2) + pa(rs(x, 300), H, -1, 1, "var(--brand)") + mk(0, "gmk2") + tx(3, 10, "+1") + tx(3, H - 2, "−1"));
  const px = fx((kb - 1) / (K - 1) * 300, 1);
  const s3 = sv(H, "Spectrum of the data table with the strongest bin marked", pa(dd, H, top - 60, top, "var(--brand)") + ln(px, 0, px, H, "var(--acc)", 1, 1.5) + tx(pmin(296, +px + 4), 12, "k* = " + kb, +px > 240 ? "end" : "start") + tx(3, H - 2, "bin 1") + tx(297, H - 2, "bin " + K, "end"));
  const zc = pround(az.zcr * (N - 1)), sat = az.zcr * 12 >= 1, lfo = 0.3 + 0.6 * pmin(1, az.zcr * 12), o = plog(kb) / LN2;
  const fm = "1  CENTRE + SCALE   x̂[i] = (r[i] − μ) / max|r − μ|\n   μ = Σr/N = " + fx(mu, 3) + "     max|r − μ| = " + fx(pk, 3) + "     → every value now in −1…+1\n" +
    "2  TAPER             L = ⌊0.05·N⌋ = " + L + "    w[i] = ½(1 − cos(π·i/L)) on the first and last L values\n   (pink bands above) so the loop has no click at the seam\n" +
    "3  ZERO-CROSSINGS    ZCR = crossings/(N−1) = " + zc + "/" + (N - 1) + " = " + fx(az.zcr, 4) + "\n   f0 = 110·2^(3·min(1, 12·ZCR)) = 110·2^" + fx(3 * pmin(1, az.zcr * 12), 2) + " = " + fx(az.f0, 1) + " Hz" + (sat ? "   (capped: 3 octaves above 110)" : "") + "\n" +
    "4  FFT PEAK          M = " + M + " points, Hann window, strongest bin k* = " + kb + "\n   o = log₂(k*) = " + fx(o, 2) + "    f0 = 110·2^(o − 3·⌊o/3⌋) = " + fx(af.f0, 1) + " Hz   (folded into 110…880)\n" +
    "5  MOTION            MAD = mean|x[i] − x[i−1]| = " + fx(az.mad, 5) + "    depth = min(6, 0.4 + 40·MAD) = " + fx(az.mod, 2) + "\n   LFO rate = 0.3 + 0.6·min(1, 12·ZCR) = " + fx(lfo, 2) + " Hz\n\n" +
    "Pitch source selected on the Sound page: " + (pm === "fft" ? "FFT peak" : "zero-crossings") + "  →  f0 = " + fx(A.f0, 1) + " Hz";
  el.innerHTML = "<h2>Your numbers, step by step</h2><p>Live from your Data page (or the built-in rose curve until you paste 16+ numbers). Every figure below is what the engine computes right now.</p>" +
    '<div class="g3">' + fig(s1, "1 · Raw values r[i]. Dashed line is the mean μ.") + fig(s2, "2 · After centring, scaling, taper (pink).") + fig(s3, "3 · Power spectrum in dB (60 dB range). The strongest bin sets pitch in FFT mode.") + "</div>" +
    '<div class="fm">' + fm + "</div>";

  /* follow one number */
  const P = INST[val("inst")] || INST.data, T = +$("dur").value, tile = (a, b) => "<div class=\"tile\"><dt>" + a + "</dt><dd>" + b + "</dd></div>";
  $("g-follow").innerHTML = "<h2>Follow one number</h2><p>Drag to pick a value from your data and see where it ends up in the sound for <b>" + NM[val("inst")] + "</b> (change it on the Sound page). The marker moves on charts 1 and 2 above.</p>" +
    '<input type="range" class="gs" id="gi" min="0" max="' + (N - 1) + '" value="' + pfloor(N * 0.3) + '" aria-label="Index of the data value to follow"><dl class="tiles" id="gft"></dl>' +
    '<div class="fm">t = i/N · length            which second of the sound this value is under\ndeg = clamp(⌊(x[i] + 1)·2.5⌋, 0, 4)     pentatonic step (retriggering instruments)\nnote = f0 · 2^(scale[deg]/12)      scale = [0, 2, 4, 7, 9] semitones\nfc = fc₀ + fr·|x|^0.7              Q = q₀ + q₁·|x|     (follower settled at |x|)</div>';
  const upd = () => {
    const i = +$("gi").value, xf = x[i], xc = (r[i] - mu) / pk, e = pmin(i, N - 1 - i), w = e < L ? 0.5 * (1 - pcos(PI * e / L)) : 1;
    const t = i / N * T, deg = pmax(0, pmin(4, pfloor((xf + 1) * 2.5))), st = SC[deg], note = P.retrig ? A.f0 * ppow(2, st / 12) : A.f0, ab = pabs(xf);
    const fc = pmin(0.45 * SR, P.fc + P.fr * ppow(ab, 0.7)), Q = P.q0 + P.q1 * ab;
    $("gft").innerHTML = tile("raw r[i]", fx(r[i], 3)) + tile("x̂ = (r − μ)/peak", fx(xc, 3)) + tile("taper w → x[i]", fx(w, 3) + " → " + fx(xf, 3)) + tile("heard at t", fx(t, 2) + " s of " + T) +
      tile(P.retrig ? "note, degree " + deg + " (+" + st + " st)" : "pitch (held note)", fx(note, 1) + " Hz") + tile("filter cutoff · Q", kh(fc) + " · " + fx(Q, 1));
    const mx = fx(i / (N - 1) * 300, 1); ["gmk1", "gmk2"].forEach(id => { const m = $(id); if (m){ m.setAttribute("x1", mx); m.setAttribute("x2", mx); } });
  };
  $("gi").oninput = upd; upd();
}

/* ---------- section: instruments ---------- */
const DOC = {
  data: ["No synthetic voice: one trip around your data is one cycle of the wave, so your numbers are the shape of the sound. The DFT of that shape gives the harmonics.",
    "s[n] = H(x, φ[n] + depth·0.02·N·m[n])\nφ[n+1] = φ[n] + f0·N/SR\nharmonic k sits at k·f0, strength |X[k]| = |DFT of your table|\nfc = 250 + 5200·env^0.7 Hz     Q = 0.8 + 6·env\nattack 0.05 s, one held note, FM/PM wobble fmd = 1"],
  bell: ["A new note every 0.6 s. The data value under the playhead picks the pitch, then two-operator FM makes a glassy tone. Ratio 3.5 is not a whole number, so the sidebands are inharmonic, which is what makes it metallic.",
    "deg = clamp(⌊(x(t)+1)·2.5⌋, 0, 4)       fn = f0·2^(scale[deg]/12)\nI(t) = 3·(1 + 0.5·m)·e^(−age/0.9)         modulation index, decays\ns = sin(2π·c + I(t)·sin(2π·3.5·c))        c = φ/N, carrier 1×, modulator 3.5×\namp = min(1, age/0.003)·e^(−age/1.4)\nsideband k at |fn·(1 + 3.5·k)|, strength |J_k(I)|   (Bessel function)\nfc scales by 0.35 + 0.65·amp, so the note darkens as it fades"],
  pluck: ["Karplus–Strong. Each note fills a delay line (the string) with your data plus noise, then a two-point average runs in the loop and removes high frequencies a little on every pass, so highs die first like a real string.",
    "D = round(SR/fn)                         string length in samples\nbuf[i] = 0.65·H(x, i/D·N) + 0.35·noise   i = 0…D−1  (your data bends the pluck)\neach sample:  out = buf[k]\n              buf[k] = 0.5·(buf[k] + buf[k+1])·0.9965\n              k = (k+1) mod D\noutput = 1.5·out        pitch = SR/D   (D is rounded)\nper pass harmonic h is scaled by 0.9965·cos(π·h·f/SR)"],
  epiano: ["Same note picking as the bell, but the carrier and modulator are 1:1, so every sideband lands on a whole-number harmonic. That gives the warm electric-piano tone, bright at the attack and softer as the index decays.",
    "deg = clamp(⌊(x(t)+1)·2.5⌋, 0, 4)       fn = f0·2^(scale[deg]/12)       beat 0.5 s\nI(t) = 1.8·(1 + 0.5·m)·e^(−age/0.6)\ns = sin(2π·c + I(t)·sin(2π·c))            ratio 1 : 1\namp = min(1, age/0.004)·e^(−age/1.1)\nsideband k at |fn·(1 + k)| = whole multiples of fn, strength |J_k(I)|"],
  organ: ["Additive synthesis: eight sine waves at 1× to 8× the pitch, each with a fixed strength. A little vibrato keeps it alive. The data drives pitch, brightness and wobble, not the harmonic recipe.",
    "s = 1.6 · Σ a_h·sin(2π·h·c) / Σ a_h        h = 1…8\na = [1, 0.8, 0.6, 0.5, 0.3, 0.25, 0.15, 0.1]\nvibrato: f ← f·(1 + 0.003·sin(2π·5.2·t))       attack 0.03 s, held note\nfc = 1200 + 3500·env^0.7"],
  flute: ["Few harmonics, so it is nearly a pure tone, plus breath noise that gets louder with the data’s loudness and a deeper vibrato.",
    "s = 1.6 · Σ a_h·sin(2π·h·c) / Σ a_h        a = [1, 0.35, 0.12, 0.05]\ns += 0.12 · noise · (0.4 + env)             breath, louder with the data\nvibrato 0.7% at 5.2 Hz       attack 0.08 s\nfc = 900 + 2500·env^0.7      Q = 0.7 + 1.5·env"],
  pad: ["One long held note with a slow 0.9 s swell. 85% is a soft harmonic stack and 15% is your raw waveform, so a trace of the data’s own shape shimmers inside it.",
    "tone = 1.6 · Σ a_h·sin(2π·h·c) / Σ a_h      a = [1, 0.5, 0.35, 0.25, 0.15]\ns = 0.15·H(x, φ + …) + 0.85·tone               mix = 0.85\nattack: min(1, age/0.9)       vibrato 0.3%\nfc = 300 + 3000·env^0.7       Q = 0.8 + 3·env"]
};
function mechFM(P, fn){
  const n = 60, T = 1.6, mx = P.idx * 1.5, cv = [[1, "var(--acc)"], [0, "var(--brand)"], [-1, "var(--mute)"]];
  let s = ln(0, 103, 300, 103);
  cv.forEach(c => { const a = []; for (let i = 0; i < n; i++) a.push(P.idx * (1 + 0.5 * c[0]) * pexp(-(i / (n - 1) * T) / P.idxTau)); s += pa(a, 110, 0, mx, c[1]); });
  const a = []; for (let i = 0; i < n; i++) a.push(pexp(-(i / (n - 1) * T) / P.tau) * mx); s += pa(a, 110, 0, mx, "var(--ink)", 1);
  s += tx(3, 10, "I = " + fx(mx, 1)) + tx(297, 100, "1.6 s", "end") + tx(297, 10, "dotted amplitude", "end");
  const f1 = fig(sv(110, "Modulation index over time for three values of the data motion m", s.replace('stroke="var(--ink)" stroke-width="1"', 'stroke="var(--ink)" stroke-width="1" stroke-dasharray="2 3"')), "Index I(t) for m = +1, 0, −1. A high index at the attack means many strong sidebands, then the note mellows.");
  const bars = {}, I0 = P.idx;
  for (let k = -8; k <= 8; k++){ let f = fn * (1 + k * P.ratio), v = jb(k, I0); if (f < 0){ f = -f; v = -v; } if (f < 1 || f > 6000) continue; const key = pround(f); bars[key] = (bars[key] || 0) + v; }
  const ks = Object.keys(bars).map(k => [+k, pabs(bars[k])]).sort((a, b) => b[1] - a[1]); let b = ln(0, 103, 300, 103);
  ks.forEach(e => { const xx = e[0] / 6000 * 300, h = e[1] * 92; b += ln(fx(xx, 1), 103, fx(xx, 1), fx(103 - h, 1), "var(--acc)", 1, 2); });
  ks.slice(0, 4).forEach(e => { b += tx(fx(e[0] / 6000 * 300, 1), fx(pmax(10, 98 - e[1] * 92), 1), e[0], e[0] > 5000 ? "end" : "middle"); });
  b += tx(3, 109, "0") + tx(297, 109, "6 kHz", "end");
  return f1 + fig(sv(112, "Sideband frequencies and strengths", b), "Sidebands at note start: carrier fn = " + fx(fn, 0) + " Hz, spacing " + P.ratio + "×fn" + (P.ratio % 1 ? " (not whole numbers, so inharmonic)" : " (whole multiples, so harmonic)") + ". Height is |J_k(I)|, labels in Hz.");
}
function mechKS(P, fn, x){
  const N = x.length, D = pmin(2047, pround(SR / fn)), f = SR / D; let seed = 12345; const nz = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 2147483648 - 1; };
  const b = []; for (let i = 0; i < D; i++) b.push(0.65 * herm(x, N, i / D * N) + 0.35 * nz());
  const f1 = fig(sv(110, "String buffer at note start", ln(0, 55, 300, 55) + pa(rs(b, 300), 110, -1, 1, "var(--acc)") + tx(3, 10, "D = " + D + " samples")), "Start of the note: the delay line holds one period, 65% your data and 35% noise. D = " + D + " samples = " + fx(D / SR * 1000, 2) + " ms, so pitch = " + fx(f, 1) + " Hz.");
  let s = ln(0, 103, 300, 103); const hs = [[1, "var(--acc)"], [2, "var(--brand)"], [4, "var(--mute)"], [8, "var(--ink)"]];
  hs.forEach(h => { if (h[0] * f > 0.45 * SR) return; const base = P.kdec * pcos(PI * h[0] * f / SR), a = []; for (let i = 0; i < 60; i++) a.push(ppow(base, f * (i / 59 * 3))); s += pa(a, 110, 0, 1, h[1], 1.5) + tx(297, fx(103 - a[59] * 96 - 3, 1), "h" + h[0], "end"); });
  s += tx(3, 10, "1.0") + tx(297, 100, "3 s", "end");
  return f1 + fig(sv(110, "Decay of harmonics 1, 2, 4 and 8", s), "Amplitude of harmonics h = 1, 2, 4, 8 over 3 s: (0.9965·cos(π·h·f/SR))^(f·t). Higher harmonics lose energy faster.");
}
function mechAdd(P, fn){
  const a = P.parts, nm = a.reduce((s, v) => s + v, 0), n = a.length, mxv = 1.6 * a[0] / nm; let s = ln(0, 103, 300, 103);
  for (let h = 0; h < n; h++){ const v = a[h] / nm * 1.6, w = 300 / n, hh = v / mxv * 80; s += '<rect x="' + fx(h * w + 4, 1) + '" y="' + fx(103 - hh, 1) + '" width="' + fx(w - 8, 1) + '" height="' + fx(hh, 1) + '" fill="var(--brand)" rx="2"/>' + tx(fx(h * w + w / 2, 1), fx(98 - hh, 1), fx(v, 2), "middle") + tx(fx(h * w + w / 2, 1), 109, kh(fn * (h + 1)), "middle"); }
  return fig(sv(112, "Strength of each harmonic", s), "Fixed recipe: harmonic h at " + "h × " + fx(fn, 0) + " Hz, strength a_h / Σa × 1.6.");
}
function mechData(x, fn){
  const N = x.length; let s = ln(0, 55, 300, 55) + pa(rs(x, 300), 110, -1, 1, "var(--brand)");
  [0.25, 0.5, 0.75].forEach(p => { s += ln(p * 300, 0, p * 300, 110, "var(--acc)", 0.7, 1, 1); });
  s += tx(3, 10, "one cycle = 1/f0 = " + fx(1000 / fn, 2) + " ms");
  const sp = gspec(x), top = db10(sp.bm); let b = ln(0, 103, 300, 103);
  for (let k = 1; k <= 24; k++){ const hh = pmax(0, (db10(sp.m[k]) - (top - 50)) / 50 * 84), w = 300 / 24; b += '<rect x="' + fx((k - 1) * w + 1, 1) + '" y="' + fx(103 - hh, 1) + '" width="' + fx(w - 2, 1) + '" height="' + fx(hh, 1) + '" fill="var(--acc)" rx="1"/>'; if (k % 4 === 1 || k === 24) b += tx(fx((k - 1) * w + w / 2, 1), 111, k, "middle"); }
  return fig(sv(110, "Your data table as one wave cycle", s), "The table is read at φ += f0·N/SR = " + fx(fn * N / SR, 2) + " steps per audio sample. Dashed lines mark ¼, ½, ¾ of a cycle.") +
    fig(sv(114, "Harmonic strengths of the data table", b), "Harmonic k = bin k of the DFT of the table, played at k·f0. Bars show 50 dB of range, tallest bin at 100%.");
}
function secInst(D, refocus){
  const C = condition(D.r), el = $("g-inst");
  if (!C){ el.innerHTML = ""; return; }
  const x = C.x, A = analyse(x, val("pm")), P = INST[gI], sec = gI === "pad" ? 2.6 : 1.6, out = synth(x, A, sec, 0, gI), dryN = pfloor(sec * SR);
  const fn0 = P.retrig ? A.f0 * ppow(2, SC[2] / 12) : A.f0, t0 = gI === "pad" ? 1.8 : 0.2, s0 = pfloor(t0 * SR);
  let e = ln(0, 55, 300, 55), d = "";
  for (let c = 0; c < 300; c++){ let lo = 1, hi = -1; for (let i = pfloor(c * dryN / 300), q = pfloor((c + 1) * dryN / 300); i < q; i++){ const v = out[i]; if (v < lo) lo = v; if (v > hi) hi = v; } d += "M" + c + " " + fx(55 - hi * 50, 1) + "V" + fx(55 - lo * 50 + 0.5, 1); }
  e += '<path d="' + d + '" stroke="var(--brand)" stroke-width="1" fill="none"/>';
  if (P.retrig) for (let k = 1; k * P.beat < sec; k++) e += ln(fx(k * P.beat / sec * 300, 1), 0, fx(k * P.beat / sec * 300, 1), 110, "var(--acc)", 0.6, 1, 1);
  e += tx(3, 10, "0 s") + tx(297, 10, fx(sec, 1) + " s", "end");
  const len = pmin(4000, pfloor(3.2 * SR / fn0)), seg = out.subarray(s0, s0 + len); let pk = 0.05; for (let i = 0; i < seg.length; i++) if (pabs(seg[i]) > pk) pk = pabs(seg[i]);
  const z = ln(0, 55, 300, 55) + pa(rs(seg, 300), 110, -pk, pk, "var(--acc)") + tx(3, 10, "3.2 cycles of " + fx(fn0, 0) + " Hz at t = " + fx(t0, 1) + " s");
  const M = 8192, re = new Float64Array(M), im = new Float64Array(M), st = pmax(0, s0 - M / 2);
  for (let i = 0; i < M; i++) re[i] = out[st + i] * 0.5 * (1 - pcos(2 * PI * i / M)); fft(re, im);
  const nb = pfloor(5000 * M / SR), dbs = []; let top = -1e9; for (let k = 1; k < nb; k++){ const v = db10(re[k] * re[k] + im[k] * im[k]); dbs.push(v); if (v > top) top = v; }
  let sp = pa(mxr(dbs, 300), 112, top - 70, top, "var(--brand)", 1.3);
  for (let k = 1; k * fn0 < 5000; k++) sp += ln(fx(k * fn0 / 5000 * 300, 1), 104, fx(k * fn0 / 5000 * 300, 1), 112, "var(--acc)", 1, 1.5);
  for (let q = 1; q <= 4; q++) sp += tx(fx(q / 5 * 300, 1), 100, q + "k", "middle");
  const mech = gI === "data" ? mechData(x, fn0) : (P.ratio ? mechFM(P, fn0) : (P.ks ? mechKS(P, fn0, x) : mechAdd(P, fn0)));
  el.innerHTML = "<h2>Instruments</h2><p>Pick one. Everything below is rendered right now from your data with the real engine (reverb off so you see the dry voice).</p>" +
    '<div class="chips" id="gtabs" role="group" aria-label="Instrument">' + Object.keys(NM).map(id => '<button type="button" data-i="' + id + '" aria-pressed="' + (id === gI) + '">' + NM[id] + "</button>").join("") + "</div>" +
    "<h3>" + NM[gI] + "</h3><p>" + DOC[gI][0] + '</p><div class="fm">' + DOC[gI][1] + "</div>" +
    '<h3>The mechanism</h3><div class="g2">' + mech + "</div>" +
    '<h3>The result</h3><div class="g2">' + fig(sv(110, "Output waveform over time", e), "Waveform of the whole clip" + (P.retrig ? ". Dashed lines are new notes, each picked by the data." : ".")) +
    fig(sv(110, "Zoomed waveform", z), "Zoomed in: the actual wave shape this voice makes.") + fig(sv(114, "Output spectrum", sp), "Spectrum, 0 to 5 kHz, 70 dB range. Pink ticks mark whole multiples of the note pitch: peaks on the ticks are harmonic, peaks between them are inharmonic.") + "</div>";
  if (refocus){ const b = el.querySelector('[data-i="' + gI + '"]'); if (b) b.focus(); }
}

/* ---------- section: filter ---------- */
function secFilt(){
  const P = INST[gI], el = $("g-filt"), cs = [[0, "var(--mute)"], [0.35, "var(--brand)"], [1, "var(--acc)"]]; let s = ln(0, 82, 300, 82, "var(--line)", 1, 1, 1), lg = "";
  const xf = f => plog(f / 40) / plog(300) * 300;
  [100, 1000, 10000].forEach(f => { s += ln(fx(xf(f), 1), 0, fx(xf(f), 1), 130, "var(--line)") + tx(fx(xf(f), 1), 128, f >= 1000 ? f / 1000 + "k" : f, "middle"); });
  cs.forEach(c => { const fc = pmin(0.45 * SR, P.fc + P.fr * ppow(c[0], 0.7)), Q = P.q0 + P.q1 * c[0], co = bq(fc, Q), a = []; for (let i = 0; i < 120; i++) a.push(resp(co, 40 * ppow(300, i / 119))); s += pa(a, 130, -40, 20, c[1], 1.6); lg += "env " + c[0] + ":  fc = " + fx(fc, 0) + " Hz,  Q = " + fx(Q, 2) + "\n"; });
  s += tx(3, 10, "+20 dB") + tx(3, 94, "0 dB");
  el.innerHTML = "<h2>The filter</h2><p>A resonant low-pass biquad whose cutoff and resonance follow the data’s loudness. Quiet parts of your data sound dark, loud parts open up. Showing <b>" + NM[gI] + "</b> (change it in the card above).</p>" +
    '<div class="g2">' + fig(sv(134, "Frequency response of the low-pass filter at three loudness levels", s), "Magnitude response in dB for env = 0 (closed), 0.35 and 1 (open).") + '<div class="fm" style="margin:0">' + lg + "fc = (fc₀ + fr·env^0.7)" + (P.bright ? "·(0.35 + 0.65·amp)" : "") + ",  fc₀ = " + P.fc + ",  fr = " + P.fr + "\nQ  = q₀ + q₁·env,   q₀ = " + P.q0 + ",  q₁ = " + P.q1 + "</div></div>" +
    '<div class="fm">ω₀ = 2π·fc/SR      α = sin ω₀ / (2Q)      fc capped at 0.45·SR\nb₀ = (1 − cos ω₀)/2/(1 + α)    b₁ = (1 − cos ω₀)/(1 + α)    b₂ = b₀\na₁ = −2·cos ω₀/(1 + α)        a₂ = (1 − α)/(1 + α)\ny[n] = b₀·x[n] + b₁·x[n−1] + b₂·x[n−2] − a₁·y[n−1] − a₂·y[n−2]\n\ncoefficients are recomputed on every sample, so the filter moves with the data</div>';
}

/* ---------- section: reverb and output ---------- */
function secOut(){
  const cd = [1557, 1617, 1491, 1422], fb = 0.84, T = +$("dur").value, tot = (T + 2.5) * SR, bytes = 44 + 2 * pfloor(tot);
  let e = ln(0, 103, 300, 103);
  cd.forEach((d, c) => { for (let k = 1; d * k / SR < 0.6; k++){ const xx = fx(d * k / SR / 0.6 * 300 + c * 0.6, 1), h = ppow(fb, k) * 92; e += ln(xx, 103, xx, fx(103 - h, 1), "var(--brand)", 0.8, 1.2); } });
  e += tx(3, 10, "4 combs, each echo ×0.84") + tx(297, 100, "0.6 s", "end");
  let g = ln(0, 55, 300, 55) + ln(150, 0, 150, 110), id = [], th = []; for (let i = 0; i < 100; i++){ const v = -3 + 6 * i / 99; id.push(v); th.push(tanhS(0.9 * v)); }
  g += pa(id, 110, -1.5, 1.5, "var(--line)", 1) + pa(th, 110, -1.5, 1.5, "var(--acc)", 2) + tx(3, 10, "out = tanh(0.9·in)") + tx(297, 100, "in −3…+3", "end");
  const ms = cd.map(d => fx(d / SR * 1000, 1)).join(" / "), t60 = cd[0] / SR * plog(1000) / -plog(fb);
  $("g-out").innerHTML = "<h2>Reverb and output</h2><p>Room reverb is a Schroeder design: parallel feedback combs make the echoes, series allpasses thicken them. A tanh curve then rounds off any peaks and the samples are written as a 16-bit WAV.</p>" +
    '<div class="g2">' + fig(sv(110, "Echo pattern of the four comb filters", e), "First 0.6 s of the comb echoes. They are slightly different lengths so they never line up into one obvious repeat.") + fig(sv(110, "tanh soft limiter curve", g), "Soft limiter: nearly linear for small signals, flattening smoothly near ±1.") + "</div>" +
    '<div class="fm">4 damped combs, delays 1557 / 1617 / 1491 / 1422 samples = ' + ms + ' ms\n  lp[n] = 0.75·c[n−D] + 0.25·lp[n−1]          highs fade faster in the loop\n  c[n]  = dry[n] + 0.84·lp[n]                  ≈ ' + fx(t60, 1) + ' s to fall 60 dB before damping\n2 allpasses in series, delays 225 / 556 samples = 5.1 / 12.6 ms\n  b[n] = in + 0.5·b[n−D]      out = b[n−D] − in\nmix   out = tanh( 0.9·( dry·(1 − 0.5·w) + 1.6·w·reverb ) ),   w = reverb% / 100\n      tanh(v) = (e^(2v) − 1) / (e^(2v) + 1)</div>' +
    '<h3>Writing the WAV</h3><div class="fm">length = (' + T + ' s + 2.5 s reverb tail) × 44100 = ' + pfloor(tot).toLocaleString() + ' samples\nfade in 0.05 s, fade out 0.15 s on the dry part\ns16 = round(clamp(s, −1, 1) × 32767)    (× 32768 for negatives), mono, little-endian\n  0.5 → 16384      −0.25 → −8192\nfile = 44-byte header + 2 bytes × samples = ' + bytes.toLocaleString() + ' bytes (' + fx(bytes / 1048576, 2) + ' MB)</div>';
}

function gRefresh(){
  if (!gI) gI = val("inst");
  GD = gdata(); $("g-src").textContent = GD.own ? "Using your data: " + GD.r.length.toLocaleString() + " numbers." : "Using the built-in rose-curve example. Paste 16 or more numbers on the Data page to see your own.";
  secNum(GD); secInst(GD); secFilt(); secOut();
}
$("gnav").onclick = e => { const b = e.target.closest("button[data-g]"); if (b) $(b.dataset.g).scrollIntoView({block: "start"}); };
$("g-inst").onclick = e => { const b = e.target.closest("button[data-i]"); if (!b || !GD) return; gI = b.dataset.i; secInst(GD, true); secFilt(); };
addEventListener("hashchange", () => { if (location.hash === "#guide") gRefresh(); });
if (location.hash === "#guide") gRefresh();
})();

/* Pitch-source help: one plain sentence under the Zero-crossings / FFT peak choice, updated as you switch. */
(function(){ const sync = () => { $("pmhelp").textContent = PM_HELP[val("pm")]; };
  document.querySelectorAll('input[name="pm"]').forEach(r => r.addEventListener("change", sync)); sync(); })();
