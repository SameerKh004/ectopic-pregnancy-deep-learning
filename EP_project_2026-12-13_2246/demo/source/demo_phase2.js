// Phase 2 (simulated) for the live demo: synthetic Afghan cohorts, each woman's true risk, whole-cohort
// metrics, recalibration with local records (Step B) and the Step C models. Browser and Node.
(function (root) {
  "use strict";

  const COLS = ["risk", "symptoms", "tvus", "hcg", "age", "gravidity", "parity", "abortion_hx", "surgery_hx",
    "prior_ep", "residence", "occupation", "ectopic"];
  const PACK = [["risk", 0, 1], ["symptoms", 1, 2], ["tvus", 3, 3], ["hcg", 6, 2], ["age", 8, 6], ["gravidity", 14, 5],
    ["parity", 19, 5], ["abortion_hx", 24, 1], ["surgery_hx", 25, 1], ["prior_ep", 26, 1], ["residence", 27, 1],
    ["occupation", 28, 2], ["ectopic", 30, 1]];
  const LIMITS = { risk: [0, 1], symptoms: [0, 3], tvus: [0, 6], hcg: [0, 2], age: [10, 60], gravidity: [0, 40],
    parity: [0, 40], abortion_hx: [0, 1], surgery_hx: [0, 1], prior_ep: [0, 1], residence: [0, 1], occupation: [0, 2],
    ectopic: [0, 1] };
  const HIST_CAT = ["abortion_hx", "surgery_hx", "prior_ep", "residence", "occupation"];

  const sig = z => 1 / (1 + Math.exp(-z));
  const pat4 = (r, s, t, h) => ((r * 4 + s) * 7 + t) * 3 + h;
  const pat3 = (s, t, h) => (s * 7 + t) * 3 + h;
  function clipLogit(p) {
    if (p < 1e-6) p = 1e-6; else if (p > 1 - 1e-6) p = 1 - 1e-6;
    return Math.log(p / (1 - p));
  }

  function b64ToBytes(b64) {
    if (typeof atob === "function") {
      const bin = atob(b64), out = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
      return out;
    }
    return new Uint8Array(Buffer.from(b64, "base64"));
  }

  // ---- cohorts: one Int16Array per column ------------------------------------------------
  function newCohort(n) {
    const c = { n: n, hasOutcome: true };
    for (const k of COLS) c[k] = new Int16Array(n);
    return c;
  }
  function unpack(entry) {
    const bytes = b64ToBytes(entry.b64);
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const c = newCohort(entry.n);
    for (let i = 0; i < entry.n; i++) {
      const w = view.getUint32(i * 4, true);
      for (const [k, s, b] of PACK) c[k][i] = (w >>> s) & ((1 << b) - 1);
      c.age[i] += 17;
    }
    return c;
  }
  function parseCSV(text) {
    const lines = text.split(/\r?\n/).filter(l => l.trim() !== "");
    if (lines.length < 2) throw new Error("The file has no data rows.");
    const head = lines[0].split(",").map(h => h.trim().replace(/^"|"$/g, "").toLowerCase());
    const idx = {};
    for (const k of COLS) idx[k] = head.indexOf(k);
    const missing = COLS.filter(k => k !== "ectopic" && idx[k] < 0);
    if (missing.length) throw new Error("Columns missing: " + missing.join(", ") + ".");
    const c = newCohort(lines.length - 1);
    c.hasOutcome = idx.ectopic >= 0;
    for (let i = 0; i < c.n; i++) {
      const f = lines[i + 1].split(",");
      for (const k of COLS) {
        if (idx[k] < 0) continue;
        const raw = (f[idx[k]] || "").trim().replace(/^"|"$/g, "");
        const v = Number(raw);
        if (raw === "" || !Number.isInteger(v) || v < LIMITS[k][0] || v > LIMITS[k][1])
          throw new Error(`Row ${i + 2}: ${k} = "${raw}" is not a valid value.`);
        c[k][i] = v;
      }
    }
    return c;
  }
  function row(c, i) {
    const r = {};
    for (const k of COLS) r[k] = c[k][i];
    return r;
  }

  // ---- metrics, as in the study ------------------------------------------------------------
  function auroc(y, s, mask) {
    const idx = [];
    for (let i = 0; i < s.length; i++) if (!mask || mask[i]) idx.push(i);
    const ord = Uint32Array.from(idx).sort((a, b) => s[a] - s[b]);
    const m = ord.length;
    let n1 = 0, rankSum = 0;
    for (let i = 0; i < m;) {
      let j = i;
      while (j + 1 < m && s[ord[j + 1]] === s[ord[i]]) j++;
      const r = (i + j + 2) / 2;
      for (let k = i; k <= j; k++) if (y[ord[k]] === 1) { n1++; rankSum += r; }
      i = j + 1;
    }
    const n0 = m - n1;
    return n1 && n0 ? (rankSum - n1 * (n1 + 1) / 2) / (n1 * n0) : NaN;
  }
  // P(y = 1) = sig(a + b L), Newton's method, over idx (or every row); ridge on b only, as sklearn with C = 1e6
  function logistic2(y, L, idx, ridge) {
    let a = 0, b = 0;
    const m = idx ? idx.length : L.length;
    for (let it = 0; it < 100; it++) {
      let ga = 0, gb = -ridge * b, haa = 0, hab = 0, hbb = ridge;
      for (let k = 0; k < m; k++) {
        const i = idx ? idx[k] : k, l = L[i], q = sig(a + b * l), r = y[i] - q, w = q * (1 - q);
        ga += r; gb += r * l; haa += w; hab += w * l; hbb += w * l * l;
      }
      const det = haa * hbb - hab * hab;
      if (!(det > 1e-300)) break;
      const da = (hbb * ga - hab * gb) / det, db = (haa * gb - hab * ga) / det;
      a += da; b += db;
      if (Math.abs(da) < 1e-10 && Math.abs(db) < 1e-10) break;
    }
    return { a: a, b: b };
  }
  function calibration(y, p) {
    const n = p.length, L = new Float64Array(n);
    let sy = 0, sp = 0;
    for (let i = 0; i < n; i++) { sy += y[i]; sp += p[i]; L[i] = clipLogit(p[i]); }
    return { oe: sy / sp, slope: logistic2(y, L, null, 1e-6).b };
  }
  function metrics(c, p) {
    const inc = new Uint8Array(c.n);
    let br = 0;
    for (let i = 0; i < c.n; i++) {
      inc[i] = c.tvus[i] >= 1 && c.tvus[i] <= 3 ? 1 : 0;
      const q = Math.min(1, Math.max(0, p[i]));
      br += (q - c.ectopic[i]) * (q - c.ectopic[i]);
    }
    const cal = calibration(c.ectopic, p);
    return { auroc: auroc(c.ectopic, p), auroc_inc: auroc(c.ectopic, p, inc), oe: cal.oe, slope: cal.slope, brier: br / c.n };
  }
  function percentile(v, q) {
    const s = Float64Array.from(v).sort(), pos = (s.length - 1) * q, lo = Math.floor(pos), hi = Math.ceil(pos);
    return s[lo] + (s[hi] - s[lo]) * (pos - lo);
  }

  // ---- the true risk of a synthetic woman (the simulation's oracle) ---------------------------
  function trueLogit(O, prev, r, useHistory) {
    let L1, L0;
    if (useHistory && r.prior_ep === 1) {
      const k = pat3(r.symptoms, r.tvus, r.hcg);
      L1 = O.p3[1][k]; L0 = O.p3[0][k];
    } else if (useHistory) {
      const k = pat4(r.risk, r.symptoms, r.tvus, r.hcg);
      L1 = O.p4[1][k]; L0 = O.p4[0][k];
    } else {                                   // first-visit findings only: previous EP averaged out
      const k4 = pat4(r.risk, r.symptoms, r.tvus, r.hcg), k3 = pat3(r.symptoms, r.tvus, r.hcg);
      L1 = O.p4[1][k4] * (1 - O.q1) + (r.risk === 1 ? O.p3[1][k3] * O.q1 : 0);
      L0 = O.p4[0][k4] * (1 - O.q0) + (r.risk === 1 ? O.p3[0][k3] * O.q0 : 0);
    }
    if (L1 === 0 && L0 === 0) return NaN;      // no source woman had these findings
    let z = Math.log(prev / (1 - prev)) + Math.log(L1) - Math.log(L0);
    if (useHistory) {
      const B = O.beta;
      z += B.abortion_hx * r.abortion_hx + B.surgery_hx * r.surgery_hx + B.prior_ep * r.prior_ep
        + (r.age >= 26 && r.age <= 35 ? B.age_26_35 : 0) + (r.age >= 36 ? B.age_36_plus : 0) - O.log_m;
    }
    return z;
  }

  // ---- logistic regressions exported from scikit-learn (Step C) -------------------------------
  function prepareLR(M) {
    const cats = M.cat.map(c => {
      const t = new Float64Array(64);
      c.cats.forEach((v, j) => { t[v] = c.coef[j]; });
      return { v: c.var, t: t };
    });
    return function (r, p1logit) {
      let z = M.intercept;
      for (let j = 0; j < M.num.vars.length; j++) z += M.num.coef[j] * (r[M.num.vars[j]] - M.num.mean[j]) / M.num.scale[j];
      for (const c of cats) z += c.t[r[c.v]] || 0;
      if (M.p1 !== null && M.p1 !== undefined) z += M.p1 * p1logit;
      return z;
    };
  }

  // ---- Step C transfer models: the Phase 1 network plus a history branch ----------------------
  function makeTransfer(P2, EP) {
    const W = EP.decode(P2.weights), out = {};
    for (const arch of Object.keys(W)) {
      const base = {};
      for (const k of Object.keys(W[arch])) if (k.indexOf("base.") === 0) base[k.slice(5)] = W[arch][k];
      const pat = new Float64Array(168);
      for (let r = 0; r < 2; r++) for (let s = 0; s < 4; s++) for (let t = 0; t < 7; t++) for (let h = 0; h < 3; h++)
        pat[pat4(r, s, t, h)] = EP.nets[arch](base, P2.configs[arch], [r, s, t, h]);
      out[arch] = { pat: pat, W: W[arch] };
    }
    const H = P2.hist;
    function branch(Wa, r) {
      const x = [(r.age - H.mu[0]) / H.sd[0], (r.gravidity - H.mu[1]) / H.sd[1], (r.parity - H.mu[2]) / H.sd[2]];
      HIST_CAT.forEach((k, j) => {
        const e = Wa["branch_inp.embs." + j + ".weight"], d = e.shape[1];
        for (let q = 0; q < d; q++) x.push(e.v[r[k] * d + q]);
      });
      const w1 = Wa["branch.0.weight"], b1 = Wa["branch.0.bias"], w2 = Wa["branch.2.weight"], b2 = Wa["branch.2.bias"];
      let z = b2.v[0];
      for (let o = 0; o < w1.shape[0]; o++) {
        let s = b1.v[o];
        const off = o * w1.shape[1];
        for (let i = 0; i < w1.shape[1]; i++) s += w1.v[off + i] * x[i];
        if (s > 0) z += w2.v[o] * s;
      }
      return z;
    }
    return {
      archs: Object.keys(out),
      logit(arch, r) { return out[arch].pat[pat4(r.risk, r.symptoms, r.tvus, r.hcg)] + branch(out[arch].W, r); },
    };
  }

  // ---- Step B: logistic recalibration with n local records ------------------------------------
  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function sample(n, k, rnd) {
    const a = new Uint32Array(n);
    for (let i = 0; i < n; i++) a[i] = i;
    for (let i = 0; i < k; i++) {
      const j = i + Math.floor(rnd() * (n - i));
      const t = a[i]; a[i] = a[j]; a[j] = t;
    }
    return a.subarray(0, k);
  }
  // models: {name: {poolL, testL}} clipped logits on the pool and on the test cohort.
  // One draw: n local records from the pool, a logistic recalibration per model, measured on the test cohort.
  function recalDraw(pool, test, models, n, rnd) {
    const idx = sample(pool.n, n, rnd);
    let ev = 0;
    for (const i of idx) ev += pool.ectopic[i];
    if (ev === 0 || ev === n) return null;      // no ectopic pregnancy (or no other woman) among the local records
    const out = {};
    for (const name of Object.keys(models)) {
      const m = models[name], f = logistic2(pool.ectopic, m.poolL, idx, 1e-6);
      const p = new Float64Array(test.n);
      for (let i = 0; i < test.n; i++) p[i] = sig(f.a + f.b * m.testL[i]);
      out[name] = calibration(test.ectopic, p);
    }
    return out;
  }
  function summarize(draws) {
    const res = {}, mean = v => v.reduce((s, x) => s + x, 0) / v.length;
    for (const d of draws) for (const name of Object.keys(d)) {
      res[name] = res[name] || { slope: [], oe: [] };
      res[name].slope.push(d[name].slope);
      res[name].oe.push(d[name].oe);
    }
    const out = {};
    for (const name of Object.keys(res)) {
      const r = res[name];
      out[name] = { slope: [mean(r.slope), percentile(r.slope, 0.05), percentile(r.slope, 0.95)],
        oe: [mean(r.oe), percentile(r.oe, 0.05), percentile(r.oe, 0.95)] };
    }
    return out;
  }
  function recalibrate(pool, test, models, n, draws, seed) {
    const rnd = mulberry32(seed), kept = [];
    let skipped = 0;
    for (let d = 0; d < draws; d++) {
      const r = recalDraw(pool, test, models, n, rnd);
      if (r) kept.push(r); else skipped++;
    }
    return { skipped: skipped, models: summarize(kept) };
  }

  root.EPPhase2 = { COLS, unpack, parseCSV, row, auroc, calibration, metrics, percentile, trueLogit, prepareLR,
    makeTransfer, recalibrate, recalDraw, summarize, rng: mulberry32, clipLogit, sig, pat4, pat3 };
  if (typeof module !== "undefined") module.exports = root.EPPhase2;
})(typeof window !== "undefined" ? window : globalThis);
