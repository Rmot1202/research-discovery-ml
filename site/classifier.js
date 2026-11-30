// AI-use note: drafted with Perplexity Computer (an AI assistant) at the author's direction; reviewed by the author. See AI_USE_STATEMENT.md.
/* In-browser twin of scikit-learn's TfidfVectorizer(stop_words="english", ngram_range=(1,2), sublinear_tf=True)
   + multinomial LogisticRegression. Weights are int8-quantised per class (see scripts/07_export_web.py). */
(function (root) {
  function load(M) {
    const index = new Map(M.vocab.map((t, i) => [t, i]));
    const stop = new Set(M.stop_words);
    const bin = atob(M.weights_b64), K = M.classes.length;
    const W = new Int8Array(bin.length);
    for (let i = 0; i < bin.length; i++) W[i] = (bin.charCodeAt(i) << 24) >> 24;
    const scale = Float32Array.from(M.scale), idf = Float32Array.from(M.idf), b = Float32Array.from(M.intercept);

    // token_pattern (?u)\b\w\w+\b  ->  maximal runs of word characters, length >= 2
    function tokens(text) {
      const raw = text.toLowerCase().match(/[\p{L}\p{N}_]+/gu) || [];
      return raw.filter(t => t.length >= 2 && !stop.has(t));
    }
    function vectorize(text) {
      const tk = tokens(text), counts = new Map();
      const add = t => { const j = index.get(t); if (j !== undefined) counts.set(j, (counts.get(j) || 0) + 1); };
      tk.forEach(add);
      for (let i = 0; i + 1 < tk.length; i++) add(tk[i] + " " + tk[i + 1]);
      let norm = 0; const x = [];
      counts.forEach((c, j) => { const v = (1 + Math.log(c)) * idf[j]; x.push([j, v]); norm += v * v; });
      norm = Math.sqrt(norm) || 1;
      x.forEach(e => (e[1] /= norm));
      return x;
    }
    function predict(text) {
      const x = vectorize(text), z = Float64Array.from(b);
      for (const [j, v] of x) { const o = j * K; for (let k = 0; k < K; k++) z[k] += v * W[o + k] * scale[k]; }
      const mx = Math.max(...z); let s = 0; const p = Array.from(z, v => { const e = Math.exp(v - mx); s += e; return e; }).map(e => e / s);
      const order = p.map((v, k) => k).sort((a, c) => p[c] - p[a]);
      const top = order[0];
      const contrib = x.map(([j, v]) => ({ term: M.vocab[j], w: v * W[j * K + top] * scale[top] })).sort((a, c) => c.w - a.w);
      return {
        known: x.length,
        ranked: order.map(k => ({ code: M.classes[k], name: M.labels[M.classes[k]], p: p[k] })),
        up: contrib.filter(c => c.w > 0).slice(0, 10), down: contrib.filter(c => c.w < 0).slice(-5).reverse(),
      };
    }
    return { predict, vectorize, classes: M.classes, labels: M.labels, meta: { test: M.test_metrics, features: M.vocab.length } };
  }
  root.RDNClassifier = { load };
  if (typeof module !== "undefined") module.exports = { load };
})(typeof window !== "undefined" ? window : globalThis);
