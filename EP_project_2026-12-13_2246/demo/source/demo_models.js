// Eval-mode forward passes of the five trained Phase 1 networks and the logistic regression.
// Inputs: risk (0-1), symptoms (0-3), ultrasound (0-6), hCG (0-2). Works in the browser and in Node.
(function (root) {
  "use strict";

  function b64ToFloat32(b64) {
    let bytes;
    if (typeof atob === "function") {
      const bin = atob(b64);
      bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    } else {
      bytes = new Uint8Array(Buffer.from(b64, "base64"));
    }
    const view = new DataView(bytes.buffer);
    const out = new Float64Array(bytes.length / 4);
    for (let i = 0; i < out.length; i++) out[i] = view.getFloat32(i * 4, true);
    return out;
  }

  function decode(weights) {
    const W = {};
    for (const arch of Object.keys(weights)) {
      W[arch] = {};
      for (const name of Object.keys(weights[arch])) {
        const [shape, b64] = weights[arch][name];
        W[arch][name] = { shape: shape, v: b64ToFloat32(b64) };
      }
    }
    return W;
  }

  // ---- building blocks ---------------------------------------------------------
  function linear(x, w, b) {
    const out = w.shape[0], inn = w.shape[1], y = new Float64Array(out);
    for (let o = 0; o < out; o++) {
      let s = b ? b.v[o] : 0;
      const off = o * inn;
      for (let i = 0; i < inn; i++) s += w.v[off + i] * x[i];
      y[o] = s;
    }
    return y;
  }
  const relu = x => x.map(v => (v > 0 ? v : 0));
  const sigmoid = v => 1 / (1 + Math.exp(-v));
  function bn(x, d, p) {
    const y = new Float64Array(x.length);
    for (let i = 0; i < x.length; i++)
      y[i] = (x[i] - d[p + "running_mean"].v[i]) / Math.sqrt(d[p + "running_var"].v[i] + 1e-5) * d[p + "weight"].v[i] + d[p + "bias"].v[i];
    return y;
  }
  function ln(x, d, p) {
    let mu = 0;
    for (const v of x) mu += v;
    mu /= x.length;
    let va = 0;
    for (const v of x) va += (v - mu) * (v - mu);
    va /= x.length;
    const y = new Float64Array(x.length), sd = Math.sqrt(va + 1e-5);
    for (let i = 0; i < x.length; i++) y[i] = (x[i] - mu) / sd * d[p + "weight"].v[i] + d[p + "bias"].v[i];
    return y;
  }
  function erf(x) { // W. J. Cody-style rational approximation via erfc; |error| < 1.2e-7
    const t = 1 / (1 + 0.5 * Math.abs(x));
    const y = 1 - t * Math.exp(-x * x - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
      t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
    return x >= 0 ? y : -y;
  }
  const gelu = x => x.map(v => 0.5 * v * (1 + erf(v / Math.SQRT2)));
  function concat(parts) {
    let n = 0;
    for (const p of parts) n += p.length;
    const y = new Float64Array(n);
    let o = 0;
    for (const p of parts) { y.set(p, o); o += p.length; }
    return y;
  }
  function embedRow(w, idx) {
    const dim = w.shape[1];
    return w.v.subarray(idx * dim, idx * dim + dim);
  }
  function embedAll(d, x, prefix) {
    return concat(x.map((c, i) => embedRow(d[prefix + i + ".weight"], c)));
  }

  // ---- the five networks ---------------------------------------------------------
  function mlp(d, cfg, x) {
    let h = embedAll(d, x, "inp.embs.");
    for (let i = 0; i < cfg.n_layers; i++) h = relu(linear(h, d["body." + 3 * i + ".weight"], d["body." + 3 * i + ".bias"]));
    return linear(h, d["head.weight"], d["head.bias"])[0];
  }
  function resnet(d, cfg, x) {
    let h = linear(embedAll(d, x, "inp.embs."), d["first.weight"], d["first.bias"]);
    for (let b = 0; b < cfg.n_blocks; b++) {
      const p = "blocks." + b + ".";
      const z = relu(linear(bn(h, d, p + "norm."), d[p + "lin1.weight"], d[p + "lin1.bias"]));
      const r = linear(z, d[p + "lin2.weight"], d[p + "lin2.bias"]);
      h = h.map((v, i) => v + r[i]);
    }
    return linear(relu(bn(h, d, "head.0.")), d["head.2.weight"], d["head.2.bias"])[0];
  }
  function dcnv2(d, cfg, x) {
    const x0 = embedAll(d, x, "inp.embs.");
    let xc = x0;
    for (let c = 0; c < cfg.n_cross; c++) {
      const l = linear(xc, d["cross." + c + ".lin.weight"], d["cross." + c + ".lin.bias"]);
      xc = x0.map((v, i) => v * l[i] + xc[i]);
    }
    let h = x0;
    for (let i = 0; i < cfg.n_deep; i++) h = relu(linear(h, d["deep." + 3 * i + ".weight"], d["deep." + 3 * i + ".bias"]));
    return linear(concat([xc, h]), d["head.weight"], d["head.bias"])[0];
  }
  function ftTransformer(d, cfg, x) {
    const D = cfg.d_token, H = cfg.n_heads, hd = D / H;
    let toks = [Float64Array.from(d["cls"].v)];
    x.forEach((c, i) => {
      const e = embedRow(d["cat_embs." + i + ".weight"], c);
      const b = d["cat_b"].v.subarray(i * D, i * D + D);
      toks.push(e.map((v, j) => v + b[j]));
    });
    const T = toks.length;
    for (let l = 0; l < cfg.n_blocks; l++) {
      const p = "encoder.layers." + l + ".";
      const qkv = toks.map(t => linear(ln(t, d, p + "norm1."), d[p + "self_attn.in_proj_weight"], d[p + "self_attn.in_proj_bias"]));
      const attnOut = [];
      for (let t = 0; t < T; t++) {
        const o = new Float64Array(D);
        for (let h = 0; h < H; h++) {
          const scores = new Float64Array(T);
          let mx = -Infinity;
          for (let u = 0; u < T; u++) {
            let s = 0;
            for (let j = 0; j < hd; j++) s += qkv[t][h * hd + j] * qkv[u][D + h * hd + j];
            scores[u] = s / Math.sqrt(hd);
            if (scores[u] > mx) mx = scores[u];
          }
          let sum = 0;
          for (let u = 0; u < T; u++) { scores[u] = Math.exp(scores[u] - mx); sum += scores[u]; }
          for (let u = 0; u < T; u++) {
            const a = scores[u] / sum;
            for (let j = 0; j < hd; j++) o[h * hd + j] += a * qkv[u][2 * D + h * hd + j];
          }
        }
        attnOut.push(linear(o, d[p + "self_attn.out_proj.weight"], d[p + "self_attn.out_proj.bias"]));
      }
      toks = toks.map((t, i) => t.map((v, j) => v + attnOut[i][j]));
      toks = toks.map(t => {
        const f = linear(gelu(linear(ln(t, d, p + "norm2."), d[p + "linear1.weight"], d[p + "linear1.bias"])), d[p + "linear2.weight"], d[p + "linear2.bias"]);
        return t.map((v, j) => v + f[j]);
      });
    }
    return linear(relu(ln(toks[0], d, "head.0.")), d["head.2.weight"], d["head.2.bias"])[0];
  }
  function sparsemax(z) {
    const zs = Array.from(z).sort((a, b) => b - a);
    let cum = 0, k = 0, cumK = 0;
    for (let i = 0; i < zs.length; i++) {
      cum += zs[i];
      if ((i + 1) * zs[i] > cum - 1) { k = i + 1; cumK = cum; }
    }
    const tau = (cumK - 1) / k;
    return z.map(v => Math.max(v - tau, 0));
  }
  function glu(x, d, p) {
    const h = bn(linear(x, d[p + "fc.weight"], null), d, p + "bn.");
    const n = h.length / 2, y = new Float64Array(n);
    for (let i = 0; i < n; i++) y[i] = h[i] * sigmoid(h[n + i]);
    return y;
  }
  function featureTransformer(x, d, p) {
    let h = glu(x, d, p + "blocks.0.");
    for (let j = 1; j < 4; j++) {
      const g = glu(h, d, p + "blocks." + j + ".");
      h = h.map((v, i) => (v + g[i]) * Math.SQRT1_2);
    }
    return h;
  }
  function tabnet(d, cfg, x) {
    const nd = cfg.n_d;
    const xin = bn(embedAll(d, x, "inp.embs."), d, "bn_in.");
    let prior = new Float64Array(xin.length).fill(1);
    let a = featureTransformer(xin, d, "initial.").subarray(nd);
    const out = new Float64Array(nd);
    for (let s = 0; s < cfg.n_steps; s++) {
      const att = bn(linear(a, d["step_att." + s + ".fc.weight"], null), d, "step_att." + s + ".bn.");
      const m = sparsemax(att.map((v, i) => v * prior[i]));
      prior = prior.map((v, i) => v * (cfg.gamma - m[i]));
      const h = featureTransformer(xin.map((v, i) => v * m[i]), d, "step_ft." + s + ".");
      for (let i = 0; i < nd; i++) out[i] += Math.max(h[i], 0);
      a = h.subarray(nd);
    }
    return linear(out, d["head.weight"], d["head.bias"])[0];
  }

  const NETS = { "MLP": mlp, "ResNet": resnet, "DCN-V2": dcnv2, "FT-Transformer": ftTransformer, "TabNet": tabnet };

  function createPredictor(assets) {
    const W = decode(assets.weights);
    function logitLR(x) {
      const c = assets.lr.coef;
      return assets.lr.intercept + c.risk[x[0]] + c.symptoms[x[1]] + c.tvus[x[2]] + c.hcg[x[3]];
    }
    return {
      models: ["Logistic regression"].concat(Object.keys(NETS)),
      logits(x) {
        const out = { "Logistic regression": logitLR(x) };
        for (const arch of Object.keys(NETS)) out[arch] = NETS[arch](W[arch], assets.configs[arch], x);
        return out;
      },
      sigmoid: sigmoid,
    };
  }

  root.EPModels = { createPredictor: createPredictor, decode: decode, nets: NETS };
  if (typeof module !== "undefined") module.exports = root.EPModels;
})(typeof window !== "undefined" ? window : globalThis);
