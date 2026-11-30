// AI-use note: drafted with Perplexity Computer (an AI assistant) at the author's direction; reviewed by the author. See AI_USE_STATEMENT.md.
/* Teaching a machine to file research — scroll story + in-browser classifier + live RDN calls (D3 v7) */
(() => {
const REDUCED = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const DUR = REDUCED ? 0 : 900;
const C = { blue: "#0072B2", near: "#7fb8df", bad: "#D55E00", grey: "#cfcbc2", ink: "#121212", muted: "#5c5a55", orange: "#E69F00", pale: "#bcd7ec" };
const RDN = "https://research-discovery-network.onrender.com";
const fmt = d3.format(","), pct = d3.format(".0%"), f2 = d3.format(".2f");
const isNarrow = () => innerWidth < 900;
const get = (o, path) => path.split(".").reduce((a, k) => (a == null ? a : a[k]), o);

const tip = document.getElementById("tip");
function showTip(ev, html) {
  tip.innerHTML = html; tip.hidden = false;
  const pad = 14, r = tip.getBoundingClientRect();
  let x = ev.clientX + pad, y = ev.clientY + pad;
  if (x + r.width > innerWidth - 8) x = ev.clientX - r.width - pad;
  if (y + r.height > innerHeight - 8) y = ev.clientY - r.height - pad;
  tip.style.left = x + "px"; tip.style.top = y + "px";
}
const hideTip = () => (tip.hidden = true);

/* drawing area that leaves room for the step cards (left on desktop, bottom on mobile) */
function area(W, H) {
  return isNarrow() ? { x0: 14, x1: W - 14, y0: 104, y1: Math.round(H * 0.56) } : { x0: Math.min(540, W * 0.42), x1: W - 48, y0: 124, y1: H - 56 };
}
function box(svg) { const b = svg.node().getBoundingClientRect(); svg.attr("viewBox", `0 0 ${b.width} ${b.height}`); return { W: b.width, H: b.height, A: area(b.width, b.height) }; }
function title(svg, A, t, sub) {
  if (Array.isArray(t)) t = isNarrow() ? t[1] : t[0];
  svg.append("text").attr("class", "axis-title").attr("x", A.x0).attr("y", A.y0 - (sub ? 30 : 14)).text(t);
  if (sub) svg.append("text").attr("class", "val").attr("x", A.x0).attr("y", A.y0 - 12).text(sub);
}
const short = (s, n) => (s.length > n ? s.slice(0, n - 1) + "…" : s);

Promise.all(["story", "sample", "model", "examples", "subtopics"].map(n => d3.json(`data/${n}.json`))).then(([S, SAMPLE, MODEL, EXAMPLES, SNAP]) => {
  /* fill numbers in the prose from the result files */
  document.querySelectorAll("[data-k]").forEach(el => {
    const v = get(S, el.dataset.k); if (v == null || v === "") return;
    const f = el.dataset.f; el.textContent = f === "pct" ? pct(v) : f === "int" ? fmt(v) : f === "f2" ? f2(v) : v;
  });
  const LBL = Object.fromEntries(S.per_class.map(d => [d.code, d.name]));
  const name = c => LBL[c] || c;

  /* ============ CHAPTER 1: sorting dots (canvas) ============ */
  const sort = (() => {
    const canvas = document.getElementById("sortCanvas"), ctx = canvas.getContext("2d"), labels = document.getElementById("sortLabels");
    const P = SAMPLE.map(d => ({ ...d, ok: d.true === d.pred, x: 0, y: 0, tx: 0, ty: 0, c: C.grey, tc: C.grey, r0: Math.random() }));
    let W = 0, H = 0, mode = "hero", t = null;
    function size() { const dpr = devicePixelRatio || 1, b = canvas.getBoundingClientRect(); W = b.width; H = b.height; canvas.width = W * dpr; canvas.height = H * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0); }
    function groups() {
      const n = isNarrow() ? 7 : 11;
      const top = d3.rollups(P, v => v.length, d => d.pred).sort((a, b) => b[1] - a[1]).slice(0, n).map(d => d[0]);
      return [...top, "other"];
    }
    function layout(kind) {
      const A = area(W, H); labels.innerHTML = "";
      const R = isNarrow() ? 1.9 : 2.6, sp = R * 2 + 1.4;
      if (kind === "hero" || kind === "cloud") {
        const cx = kind === "hero" && !isNarrow() ? W * 0.68 : (A.x0 + A.x1) / 2, cy = (A.y0 + A.y1) / 2;
        const spread = Math.min(A.x1 - A.x0, A.y1 - A.y0) / (2 * Math.sqrt(P.length));
        P.forEach((d, i) => { const r = spread * Math.sqrt(i + 0.5), a = i * 2.39996; d.tx = cx + r * Math.cos(a); d.ty = cy + r * Math.sin(a); d.tc = C.grey; });
        return R;
      }
      const G = groups(), units = G.length + 2, band = (A.x1 - A.x0) / units;
      const bw = k => (k === G.length - 1 ? band * 3 : band), bx = k => A.x0 + band * k + bw(k) / 2;
      const gi = d => { const k = G.indexOf(d.pred); return k < 0 ? G.length - 1 : k; };
      const base = A.y1 - 26;
      G.forEach((g, k) => {
        const members = P.filter(d => gi(d) === k);
        if (kind === "confidence") members.sort((a, b) => b.confidence - a.confidence); else members.sort((a, b) => (b.ok - a.ok) || (b.listed - a.listed) || (a.r0 - b.r0));
        const cx = bx(k), per = Math.max(2, Math.floor((bw(k) * 0.82) / sp));
        members.forEach((d, i) => {
          if (kind === "confidence") { d.tx = cx + ((i % per) - (per - 1) / 2) * sp; d.ty = A.y0 + 10 + (1 - d.confidence) * (base - A.y0 - 10); }
          else { d.tx = cx + ((i % per) - (per - 1) / 2) * sp; d.ty = base - Math.floor(i / per) * sp; }
        });
        const el = document.createElement("div"); el.className = "dl"; el.style.left = cx + "px"; el.style.top = A.y1 - 14 + "px";
        el.innerHTML = `<b style="font-size:${isNarrow() ? 11 : 12}px">${g === "other" ? "Other" : g.replace("cs.", "")}</b><span>${members.length}</span>`;
        labels.appendChild(el);
      });
      if (kind === "confidence") {
        const y = v => A.y0 + 10 + (1 - v) * (base - A.y0 - 10);
        [[1, "100% sure"], [0.6, "60%"], [0.2, "20%"]].forEach(([v, s]) => { const el = document.createElement("div"); el.className = "dl"; el.style.left = A.x0 - 4 + "px"; el.style.top = y(v) - 8 + "px"; el.style.transform = "translateX(-100%)"; el.innerHTML = `<span>${s}</span>`; labels.appendChild(el); });
      }
      P.forEach(d => { d.tc = kind === "sorted" ? C.blue : d.ok ? C.blue : kind !== "check" && d.listed ? C.near : C.bad; if (kind === "sorted") d.tc = "#7d7a73"; });
      return R;
    }
    let R = 2.6;
    function draw(k) {
      ctx.clearRect(0, 0, W, H);
      P.forEach(d => { ctx.fillStyle = d.c; ctx.beginPath(); ctx.arc(d.x, d.y, R, 0, 6.2832); ctx.fill(); });
    }
    function go(kind) {
      mode = kind; R = layout(kind);
      const from = P.map(d => [d.x, d.y, d.c]);
      if (t) t.stop();
      if (!DUR) { P.forEach(d => { d.x = d.tx; d.y = d.ty; d.c = d.tc; }); draw(); return; }
      t = d3.timer(el => {
        const k = Math.min(1, el / DUR);
        P.forEach((d, i) => { const e = d3.easeCubicInOut(Math.min(1, Math.max(0, k * 1.25 - d.r0 * 0.25))); d.x = from[i][0] + (d.tx - from[i][0]) * e; d.y = from[i][1] + (d.ty - from[i][1]) * e; d.c = d3.interpolateRgb(from[i][2], d.tc)(e); });
        draw(); if (k >= 1) t.stop();
      });
    }
    canvas.addEventListener("mousemove", ev => {
      if (mode === "hero" || mode === "cloud") return hideTip();
      const b = canvas.getBoundingClientRect(), mx = ev.clientX - b.left, my = ev.clientY - b.top;
      let best = null, bd = 64; P.forEach(d => { const dd = (d.x - mx) ** 2 + (d.y - my) ** 2; if (dd < bd) { bd = dd; best = d; } });
      if (!best) return hideTip();
      showTip(ev, `<b>${best.title}</b><br><span>Author's category:</span> ${name(best.true)}<br><span>Model:</span> ${name(best.pred)} (${pct(best.confidence)} sure)`);
    });
    canvas.addEventListener("mouseleave", hideTip);
    return { resize() { size(); R = layout(mode); P.forEach(d => { d.x = d.tx; d.y = d.ty; d.c = d.tc; }); draw(); }, step: go };
  })();

  /* ============ CHAPTER 2: pipeline diagram ============ */
  const pipe = (() => {
    const svg = d3.select("#pipeSvg"); let cur = "all";
    const N = [
      { id: "collect", t: "Collect", s: "arXiv + OpenAlex APIs, daily", r: 0, c: 0, span: 2 },
      { id: "represent", t: "Represent", s: "bge-small embeddings · TF-IDF", r: 1, c: 0, span: 2 },
      { id: "classify", t: "Classify", s: "38 fields · logistic regression", r: 2, c: 0, isNew: true },
      { id: "group", t: "Group", s: "k-means subtopics + c-TF-IDF", r: 2, c: 1 },
      { id: "score", t: "Score", s: "Discovery Score · gap score", r: 3, c: 0 },
      { id: "retrieve", t: "Retrieve + generate", s: "top-8 papers → LLM with citations", r: 3, c: 1 },
    ];
    function render() {
      svg.selectAll("*").remove(); const { A } = box(svg);
      svg.append("defs").append("marker").attr("id", "arrow").attr("viewBox", "0 0 10 10").attr("refX", 9).attr("refY", 5).attr("markerWidth", 7).attr("markerHeight", 7).attr("orient", "auto").append("path").attr("d", "M0,0L10,5L0,10z").attr("fill", "#bdb8ad");
      const gw = A.x1 - A.x0, gap = isNarrow() ? 10 : 22, cw = (gw - gap) / 2, rh = Math.min(isNarrow() ? 70 : 92, (A.y1 - A.y0 - 3 * gap * 1.6) / 4), top0 = A.y0 + Math.max(0, (A.y1 - A.y0 - 4 * rh - 3 * gap * 1.6) / 2);
      const pos = d => ({ x: A.x0 + d.c * (cw + gap), y: top0 + d.r * (rh + gap * 1.6), w: d.span === 2 ? gw : cw, h: rh });
      const rep = pos(N[1]);
      N.slice(2).forEach(d => { const p = pos(d); svg.append("path").attr("class", "edge").attr("d", `M${p.x + p.w / 2},${rep.y + rep.h} C${p.x + p.w / 2},${rep.y + rep.h + 20} ${p.x + p.w / 2},${p.y - 20} ${p.x + p.w / 2},${p.y - 2}`); });
      const c0 = pos(N[0]); svg.append("path").attr("class", "edge").attr("d", `M${c0.x + c0.w / 2},${c0.y + c0.h} L${c0.x + c0.w / 2},${rep.y - 2}`);
      const g = svg.selectAll("g.node").data(N).join("g").attr("class", d => "node" + (d.isNew ? " new" : "")).attr("transform", d => { const p = pos(d); return `translate(${p.x},${p.y})`; });
      g.append("rect").attr("rx", 6).attr("width", d => pos(d).w).attr("height", rh);
      g.append("text").attr("x", 14).attr("y", rh / 2 - 4).attr("font-weight", 600).style("font-size", isNarrow() ? "14px" : "17px").text(d => d.t + (d.isNew ? "  · new" : ""));
      g.append("text").attr("class", "sub").attr("x", 14).attr("y", rh / 2 + 16).style("font-size", isNarrow() ? "11px" : "14px").text(d => isNarrow() ? short(d.s, Math.floor(pos(d).w / 6.6)) : d.s);
      state(cur);
    }
    function state(k) { cur = k; svg.selectAll("g.node").classed("on", d => k === "all" || d.id === k).classed("dim", d => k !== "all" && d.id !== k && d.id !== "collect"); }
    return { resize: render, step: k => { cur = k; render(); } };
  })();

  /* ============ CHAPTER 3: data ============ */
  const data = (() => {
    const svg = d3.select("#dataSvg"); let cur = "years";
    function render(st) {
      cur = st; svg.selectAll("*").remove(); const { A } = box(svg);
      if (st === "years") {
        title(svg, A, "Papers per year, by source", "Clean dataset, 116,787 papers");
        const Y = S.years, x = d3.scaleBand(Y.map(d => d.year), [A.x0, A.x1]).padding(0.15), y = d3.scaleLinear([0, d3.max(Y, d => d.arxiv + d.openalex)], [A.y1 - 20, A.y0 + 10]).nice();
        svg.append("g").attr("class", "axis").attr("transform", `translate(0,${A.y1 - 20})`).call(d3.axisBottom(x).tickValues(Y.map(d => d.year).filter(v => v % 5 === 0 || v === 2026)).tickSizeOuter(0));
        svg.append("g").attr("class", "axis").attr("transform", `translate(${A.x0},0)`).call(d3.axisLeft(y).ticks(5, "~s").tickSize(-(A.x1 - A.x0))).call(g => g.select(".domain").remove());
        const b = svg.append("g").selectAll("g").data(Y).join("g");
        b.append("rect").attr("x", d => x(d.year)).attr("width", x.bandwidth()).attr("y", d => y(d.arxiv)).attr("height", d => y(0) - y(d.arxiv)).attr("fill", C.blue);
        b.append("rect").attr("x", d => x(d.year)).attr("width", x.bandwidth()).attr("y", d => y(d.arxiv + d.openalex)).attr("height", d => y(0) - y(d.openalex)).attr("fill", C.orange);
        b.on("mousemove", (ev, d) => showTip(ev, `<b>${d.year}</b><br>arXiv ${fmt(d.arxiv)}<br>OpenAlex ${fmt(d.openalex)}`)).on("mouseleave", hideTip);
        const lg = svg.append("g").attr("transform", `translate(${A.x0 + 10},${A.y0 + 16})`);
        [["arXiv", C.blue], ["OpenAlex (2026 only)", C.orange]].forEach(([t, c], i) => { lg.append("rect").attr("y", i * 20 - 9).attr("width", 11).attr("height", 11).attr("fill", c); lg.append("text").attr("class", "lab").attr("x", 18).attr("y", i * 20).text(t); });
      } else if (st === "classes") {
        title(svg, A, "arXiv papers per primary category", "Sorted largest to smallest; grey bars were dropped (< 300 papers)");
        const D = S.classes, x = d3.scaleBand(D.map(d => d.code), [A.x0, A.x1]).padding(0.12), y = d3.scaleLinear([0, D[0].n], [A.y1 - 20, A.y0 + 10]);
        svg.append("g").attr("class", "axis").attr("transform", `translate(${A.x0},0)`).call(d3.axisLeft(y).ticks(5, "~s").tickSize(-(A.x1 - A.x0))).call(g => g.select(".domain").remove());
        svg.append("g").selectAll("rect").data(D).join("rect").attr("x", d => x(d.code)).attr("width", x.bandwidth()).attr("y", d => y(d.n)).attr("height", d => y(0) - y(d.n)).attr("fill", d => (d.n < 300 ? C.grey : C.blue))
          .on("mousemove", (ev, d) => showTip(ev, `<b>${d.name}</b> (${d.code})<br>${fmt(d.n)} papers`)).on("mouseleave", hideTip);
        [D[0], D[1], D[2]].forEach((d, i) => svg.append("text").attr("class", "lab").attr("x", x(d.code) + x.bandwidth() + 6).attr("y", y(d.n) + 12 + i * 2).text(i === 0 ? `${d.name}: ${fmt(d.n)}` : ""));
        const kept = D.filter(d => d.n >= 300), last = kept[kept.length - 1];
        svg.append("text").attr("class", "ann").attr("text-anchor", "end").attr("x", A.x1).attr("y", A.y0 + 60).text(`Smallest kept: ${short(last.name, 28)}, ${fmt(last.n)}`);
        svg.append("text").attr("class", "ann ann--muted").attr("text-anchor", "end").attr("x", A.x1).attr("y", A.y0 + 80).text(`about ${Math.round(D[0].n / last.n)}× fewer than the largest`);
      } else {
        title(svg, A, "How many categories does each arXiv paper list?");
        const m = S.multi_category_share, w = A.x1 - A.x0, y0 = (A.y0 + A.y1) / 2 - 30;
        svg.append("rect").attr("x", A.x0).attr("y", y0).attr("width", w * (1 - m)).attr("height", 60).attr("fill", C.grey);
        svg.append("rect").attr("x", A.x0 + w * (1 - m)).attr("y", y0).attr("width", w * m).attr("height", 60).attr("fill", C.blue);
        svg.append("text").attr("class", "lab").attr("x", A.x0).attr("y", y0 - 10).text(`One category: ${pct(1 - m)}`);
        svg.append("text").attr("class", "lab").attr("text-anchor", "end").attr("x", A.x1).attr("y", y0 - 10).attr("font-weight", 600).text(`Two or more: ${pct(m)}`);
        svg.append("text").attr("class", "ann ann--muted").attr("x", A.x0).attr("y", y0 + 92).text("The model must pick the one the author listed first.");
      }
    }
    return { resize: () => render(cur), step: render };
  })();

  /* ============ CHAPTER 4: model comparison ============ */
  const models = (() => {
    const svg = d3.select("#modelSvg"), ctrl = document.getElementById("metricCtrl");
    const order = ["Majority baseline", "Complement NB", "Linear SVM", "Logistic Regression"];
    const base = order.map(k => S.test.find(d => d.model.includes(k))).filter(Boolean);
    const extra = (S.course_test || []).map(d => ({ ...d, extra: true }));
    let rows = base;
    const M = [["macro_f1", "Macro-F1"], ["accuracy", "Accuracy"], ["top3_accuracy", "Top-3"]];
    let metric = "macro_f1", shown = 1, cur = "baseline";
    M.forEach(([k, l]) => { const b = document.createElement("button"); b.textContent = l; b.setAttribute("aria-pressed", k === metric); b.onclick = () => { metric = k; ctrl.querySelectorAll("button").forEach(x => x.setAttribute("aria-pressed", x === b)); render(); }; ctrl.appendChild(b); });
    function render() {
      svg.selectAll("*").remove(); let { A } = box(svg); if (isNarrow()) A = { ...A, y0: A.y0 + 40 };
      const lab = M.find(m => m[0] === metric)[1];
      title(svg, A, `Test ${lab.toLowerCase()} by model`, `${fmt(S.final.n_test)} held-out papers, 38 categories`);
      const yA = { ...A, y0: A.y0 + (isNarrow() ? 30 : 10) };
      const y = d3.scaleBand(rows.map(d => d.model), [yA.y0, Math.min(yA.y1, yA.y0 + (rows.length > 4 ? 560 : 340))]).padding(0.35), x = d3.scaleLinear([0, 1], [A.x0, A.x1 - 50]);
      svg.append("g").attr("class", "axis").attr("transform", `translate(0,${y.range()[1]})`).call(d3.axisBottom(x).ticks(5, "%").tickSize(-(y.range()[1] - y.range()[0])));
      const g = svg.append("g").selectAll("g").data(rows).join("g").attr("transform", d => `translate(0,${y(d.model)})`).style("opacity", (d, i) => (i < shown ? 1 : 0.0));
      g.append("text").attr("class", "lab").attr("x", A.x0).attr("y", -6).attr("font-weight", d => (d.model.includes("Logistic") ? 600 : 400)).text(d => d.model.replace("TF-IDF + ", "").replace(" (SVD-256)", " · SVD").replace(" (cosine, TF-IDF)", ""));
      g.append("rect").attr("x", A.x0).attr("height", y.bandwidth()).attr("fill", d => (d.model.includes("Logistic") ? C.blue : d.model.includes("baseline") ? C.grey : d.extra ? C.orange : C.pale)).attr("width", 0)
        .transition().duration(DUR).attr("width", d => x(d[metric]) - A.x0);
      g.append("text").attr("class", "val").attr("x", d => x(d[metric]) + 6).attr("y", y.bandwidth() / 2 + 4).text(d => (metric === "macro_f1" ? f2(d[metric]) : pct(d[metric])));
    }
    function step(st) { cur = st; rows = st === "course" ? [...base, ...extra] : base; shown = { baseline: 1, nb: 2, svm: 3, lr: 4, course: 9 }[st]; ctrl.classList.toggle("on", st === "lr" || st === "course"); render(); }
    return { resize: render, step };
  })();

  /* ============ CHAPTER 5: learning curve + tuning ============ */
  const fit = (() => {
    const svg = d3.select("#fitSvg"); let cur = "curve";
    function render(st) {
      cur = st; svg.selectAll("*").remove(); const { A } = box(svg);
      if (st === "curve") {
        title(svg, A, ["Learning curve: macro-F1 vs training papers", "Learning curve (macro-F1)"], "Logistic regression, C = 16, balanced; validation set");
        const D = S.learning_curve, x = d3.scaleLog([D[0].train_size * 0.8, D[D.length - 1].train_size * 1.25], [A.x0 + 30, A.x1 - 60]), y = d3.scaleLinear([0.2, 1.02], [A.y1 - 24, A.y0 + 10]);
        svg.append("g").attr("class", "axis").attr("transform", `translate(0,${A.y1 - 24})`).call(d3.axisBottom(x).tickValues(D.map(d => d.train_size)).tickFormat(d3.format(",")));
        svg.append("g").attr("class", "axis").attr("transform", `translate(${A.x0 + 30},0)`).call(d3.axisLeft(y).ticks(5).tickSize(-(A.x1 - A.x0 - 90))).call(g => g.select(".domain").remove());
        [["train_macro_f1", C.orange, "Training"], ["val_macro_f1", C.blue, "Validation"]].forEach(([k, c, l]) => {
          const p = svg.append("path").datum(D).attr("fill", "none").attr("stroke", c).attr("stroke-width", 2.5).attr("d", d3.line(d => x(d.train_size), d => y(d[k])));
          const L = p.node().getTotalLength(); p.attr("stroke-dasharray", `${L} ${L}`).attr("stroke-dashoffset", L).transition().duration(DUR * 1.4).attr("stroke-dashoffset", 0);
          svg.append("g").selectAll("circle").data(D).join("circle").attr("cx", d => x(d.train_size)).attr("cy", d => y(d[k])).attr("r", 4.5).attr("fill", c);
          const e = D[D.length - 1]; svg.append("text").attr("class", "lab").attr("fill", c).attr("font-weight", 600).attr("x", x(e.train_size) + 8).attr("y", y(e[k]) + 4).text(`${l} ${f2(e[k])}`);
        });
        svg.append("text").attr("class", "ann ann--muted").attr("x", x(D[0].train_size) + 8).attr("y", y(D[0].val_macro_f1) + 22).text(`${f2(D[0].val_macro_f1)} with ${fmt(D[0].train_size)} papers`);
      } else {
        title(svg, A, ["Parameter experiments: training vs validation macro-F1", "Tuning: training vs validation macro-F1"], "Left dot = training, right dot = validation");
        const D = S.tuning.filter(d => !String(d.model).includes("baseline")).map(d => ({ ...d, lab: `${String(d.model).replace("TF-IDF + ", "").replace("Logistic Regression", "Log. regression")} · ${String(d.param).replace(/[()']/g, "").replace(", None", "").replace(",", " ·")}` }));
        const y = d3.scaleBand(D.map(d => d.lab), [A.y0 + 6, A.y1 - 24]).padding(0.4), x = d3.scaleLinear([0.45, 1.02], [A.x0 + (isNarrow() ? 0 : 210), A.x1 - 10]);
        svg.append("g").attr("class", "axis").attr("transform", `translate(0,${A.y1 - 24})`).call(d3.axisBottom(x).ticks(5).tickSize(-(A.y1 - A.y0 - 30)));
        const g = svg.append("g").selectAll("g").data(D).join("g").attr("transform", d => `translate(0,${y(d.lab) + y.bandwidth() / 2})`);
        g.append("line").attr("x1", d => x(d.val_macro_f1)).attr("x2", d => x(d.train_macro_f1)).attr("stroke", C.grey).attr("stroke-width", 3);
        g.append("circle").attr("cx", d => x(d.train_macro_f1)).attr("r", 5).attr("fill", C.orange);
        g.append("circle").attr("cx", d => x(d.val_macro_f1)).attr("r", 5.5).attr("fill", C.blue);
        g.append("text").attr("class", "lab").attr("x", isNarrow() ? A.x0 : A.x0).attr("y", isNarrow() ? -8 : 4).style("font-size", "13px").text(d => d.lab);
        g.on("mousemove", (ev, d) => showTip(ev, `<b>${d.lab}</b><br>train ${f2(d.train_macro_f1)} · val ${f2(d.val_macro_f1)}`)).on("mouseleave", hideTip);
        const best = D.reduce((a, b) => (b.val_macro_f1 > a.val_macro_f1 ? b : a));
        svg.append("text").attr("class", "val").attr("fill", C.blue).attr("x", x(best.val_macro_f1) - 8).attr("text-anchor", "end").attr("y", y(best.lab) + y.bandwidth() / 2 + 4).attr("font-weight", 600).text(`best ${f2(best.val_macro_f1)}`);
      }
    }
    return { resize: () => render(cur), step: render };
  })();

  /* ============ CHAPTER 6: per-class errors ============ */
  const err = (() => {
    const svg = d3.select("#errSvg"); let cur = "perclass";
    function render(st) {
      cur = st; svg.selectAll("*").remove(); const { A } = box(svg);
      if (st === "pairs") {
        title(svg, A, "Most common confusions on the test set", "Author's category → model's prediction");
        const D = S.confusions.slice(0, 8), y = d3.scaleBand(D.map((d, i) => i), [A.y0 + 10, Math.min(A.y1, A.y0 + 420)]).padding(0.45), x = d3.scaleLinear([0, D[0].n], [A.x0, A.x1 - 40]);
        const g = svg.append("g").selectAll("g").data(D).join("g").attr("transform", (d, i) => `translate(0,${y(i)})`);
        g.append("text").attr("class", "lab").attr("x", A.x0).attr("y", -5).text(d => `${short(name(d.true), isNarrow() ? 18 : 30)} → ${short(name(d.pred), isNarrow() ? 18 : 30)}`);
        g.append("rect").attr("x", A.x0).attr("height", y.bandwidth()).attr("fill", C.bad).attr("width", 0).transition().duration(DUR).attr("width", d => x(d.n) - A.x0);
        g.append("text").attr("class", "val").attr("x", d => x(d.n) + 6).attr("y", y.bandwidth() / 2 + 4).text(d => fmt(d.n));
        return;
      }
      title(svg, A, "Test F1 for each category", "Sorted best to worst; hover a dot for details");
      const D = [...S.per_class].sort((a, b) => b.f1 - a.f1), weak = new Set(D.slice(-6).map(d => d.code));
      const lw = isNarrow() ? 70 : 230, y = d3.scaleBand(D.map(d => d.code), [A.y0 + 4, A.y1 - 22]).padding(0.2), x = d3.scaleLinear([0, 1], [A.x0 + lw, A.x1 - 10]);
      svg.append("g").attr("class", "axis").attr("transform", `translate(0,${A.y1 - 22})`).call(d3.axisBottom(x).ticks(5).tickSize(-(A.y1 - A.y0 - 26)));
      const g = svg.append("g").selectAll("g").data(D).join("g").attr("transform", d => `translate(0,${y(d.code) + y.bandwidth() / 2})`);
      const col = d => (st === "weak" ? (weak.has(d.code) ? C.bad : C.grey) : C.blue);
      g.append("line").attr("x1", x(0)).attr("x2", d => x(d.f1)).attr("stroke", "#eceae4");
      g.append("circle").attr("cx", d => x(d.f1)).attr("r", Math.max(2.5, Math.min(5, y.bandwidth() / 2))).attr("fill", col);
      g.append("text").attr("x", A.x0 + lw - 8).attr("text-anchor", "end").attr("y", 4).style("font-size", y.bandwidth() > 15 ? "12px" : "10px").attr("fill", d => (st === "weak" && weak.has(d.code) ? C.ink : C.muted))
        .attr("font-weight", d => (st === "weak" && weak.has(d.code) ? 600 : 400)).text(d => (isNarrow() ? d.code.replace("cs.", "") : short(d.name, 34)));
      g.on("mousemove", (ev, d) => showTip(ev, `<b>${d.name}</b> (${d.code})<br>F1 ${f2(d.f1)} · precision ${f2(d.precision)} · recall ${f2(d.recall)}<br>${fmt(d.n)} test papers`)).on("mouseleave", hideTip);
    }
    return { resize: () => render(cur), step: render };
  })();

  /* ============ CHAPTER 7: shift ============ */
  const shift = (() => {
    const svg = d3.select("#shiftSvg"); let cur = "time";
    function render(st) {
      cur = st; svg.selectAll("*").remove(); const { A } = box(svg);
      if (st === "time") {
        title(svg, A, "Trained on 1991–2015 papers", "Macro-F1 and accuracy on two test sets");
        const T = S.temporal_named, D = [["Held out, 1991–2015", T.same], ["New papers, 2026", T.shift]];
        const ms = [["macro_f1", "Macro-F1"], ["accuracy", "Accuracy"]];
        const x0 = d3.scaleBand(ms.map(m => m[0]), [A.x0 + 30, A.x1]).padding(0.25), x1 = d3.scaleBand([0, 1], [0, x0.bandwidth()]).padding(0.1), y = d3.scaleLinear([0, 1], [A.y1 - 30, A.y0 + 30]);
        svg.append("g").attr("class", "axis").attr("transform", `translate(${A.x0 + 30},0)`).call(d3.axisLeft(y).ticks(5).tickSize(-(A.x1 - A.x0 - 30))).call(g => g.select(".domain").remove());
        ms.forEach(([k, l]) => {
          svg.append("text").attr("class", "lab").attr("text-anchor", "middle").attr("x", x0(k) + x0.bandwidth() / 2).attr("y", A.y1 - 8).attr("font-weight", 600).text(l);
          D.forEach(([lab, m], i) => {
            svg.append("rect").attr("x", x0(k) + x1(i)).attr("width", x1.bandwidth()).attr("y", y(0)).attr("height", 0).attr("fill", i ? C.bad : C.blue).transition().duration(DUR).attr("y", y(m[k])).attr("height", y(0) - y(m[k]));
            svg.append("text").attr("class", "val").attr("text-anchor", "middle").attr("x", x0(k) + x1(i) + x1.bandwidth() / 2).attr("y", y(m[k]) - 6).text(f2(m[k]));
          });
        });
        D.forEach(([lab], i) => { svg.append("rect").attr("x", A.x0 + 30 + i * (isNarrow() ? 150 : 200)).attr("y", A.y0 + 2).attr("width", 11).attr("height", 11).attr("fill", i ? C.bad : C.blue); svg.append("text").attr("class", "lab").attr("x", A.x0 + 48 + i * (isNarrow() ? 150 : 200)).attr("y", A.y0 + 12).text(lab); });
      } else {
        title(svg, A, ["OpenAlex papers: model agrees with the site's keyword rule", "OpenAlex: model vs keyword rule"], "Share of papers where both pick the same category");
        const D = S.openalex_by_rule, y = d3.scaleBand(D.map(d => d.code), [A.y0 + 16, Math.min(A.y1 - 20, A.y0 + 420)]).padding(0.4), x = d3.scaleLinear([0, 1], [A.x0, A.x1 - 50]);
        svg.append("g").attr("class", "axis").attr("transform", `translate(0,${y.range()[1]})`).call(d3.axisBottom(x).ticks(5, "%").tickSize(-(y.range()[1] - y.range()[0])));
        const g = svg.append("g").selectAll("g").data(D).join("g").attr("transform", d => `translate(0,${y(d.code)})`);
        g.append("text").attr("class", "lab").attr("x", A.x0).attr("y", -5).text(d => `Rule says ${short(name(d.code), isNarrow() ? 26 : 40)} (${fmt(d.n)})`);
        g.append("rect").attr("x", A.x0).attr("height", y.bandwidth()).attr("fill", C.pale).attr("width", x(1) - A.x0);
        g.append("rect").attr("x", A.x0).attr("height", y.bandwidth()).attr("fill", C.blue).attr("width", 0).transition().duration(DUR).attr("width", d => x(d.agree) - A.x0);
        g.append("text").attr("class", "val").attr("x", x(1) + 6).attr("y", y.bandwidth() / 2 + 4).text(d => pct(d.agree));
        const ov = S.openalex.agreement; svg.append("line").attr("x1", x(ov)).attr("x2", x(ov)).attr("y1", y.range()[0] - 10).attr("y2", y.range()[1]).attr("stroke", C.ink).attr("stroke-dasharray", "3 3");
        svg.append("text").attr("class", "val").attr("x", x(ov) + 4).attr("y", y.range()[0] - 12).attr("fill", C.ink).text(`overall ${pct(ov)}`);
      }
    }
    return { resize: () => render(cur), step: render };
  })();

  /* ============ CHAPTER 8: site subtopics ============ */
  const groups = (() => {
    const svg = d3.select("#groupSvg"); let cur = "site";
    function render(st) {
      cur = st; svg.selectAll("*").remove(); const { A } = box(svg);
      if (st === "site") {
        title(svg, A, ["Can text alone tell the site's subtopics apart?", "Site subtopics vs chance"], isNarrow() ? "Nearest-centroid accuracy, 8 examples each" : "Leave-one-out nearest-centroid accuracy on each subtopic's 8 examples");
        const D = [...S.site_groups].sort((a, b) => b.loo_nearest_centroid_accuracy - a.loo_nearest_centroid_accuracy);
        const lw = isNarrow() ? 50 : 230, y = d3.scaleBand(D.map(d => d.category), [A.y0 + 16, A.y1 - 22]).padding(0.2), x = d3.scaleLinear([0, 1], [A.x0 + lw, A.x1 - 10]);
        svg.append("g").attr("class", "axis").attr("transform", `translate(0,${A.y1 - 22})`).call(d3.axisBottom(x).ticks(5, "%").tickSize(-(A.y1 - A.y0 - 40)));
        const g = svg.append("g").selectAll("g").data(D).join("g").attr("transform", d => `translate(0,${y(d.category) + y.bandwidth() / 2})`);
        g.append("line").attr("x1", d => x(d.chance_accuracy)).attr("x2", d => x(d.loo_nearest_centroid_accuracy)).attr("stroke", "#e3e0d8").attr("stroke-width", 2);
        g.append("circle").attr("cx", d => x(d.chance_accuracy)).attr("r", 3.5).attr("fill", C.grey);
        g.append("circle").attr("cx", d => x(d.loo_nearest_centroid_accuracy)).attr("r", Math.max(2.5, Math.min(4.5, y.bandwidth() / 2))).attr("fill", C.blue);
        g.append("text").attr("x", A.x0 + lw - 8).attr("text-anchor", "end").attr("y", 4).attr("fill", C.muted).style("font-size", y.bandwidth() > 15 ? "12px" : "10px").text(d => (isNarrow() ? d.category.replace("cs.", "") : short(name(d.category), 34)));
        g.on("mousemove", (ev, d) => showTip(ev, `<b>${name(d.category)}</b><br>${d.site_subtopics} subtopics, ${d.example_papers} examples<br>accuracy ${pct(d.loo_nearest_centroid_accuracy)} vs chance ${pct(d.chance_accuracy)}`)).on("mouseleave", hideTip);
      } else {
        title(svg, A, "Re-clustering with different k", "Mean over categories; TF-IDF + SVD, k-means");
        const D = S.k_scan, x = d3.scaleLinear(d3.extent(D, d => d.k), [A.x0 + 30, A.x1 - 90]), y = d3.scaleLinear([0, Math.max(0.3, d3.max(D, d => Math.max(d.silhouette, d.nmi_secondary)) * 1.15)], [A.y1 - 24, A.y0 + 10]);
        svg.append("g").attr("class", "axis").attr("transform", `translate(0,${A.y1 - 24})`).call(d3.axisBottom(x).ticks(D.length).tickFormat(d3.format("d")));
        svg.append("g").attr("class", "axis").attr("transform", `translate(${A.x0 + 30},0)`).call(d3.axisLeft(y).ticks(5).tickSize(-(A.x1 - A.x0 - 120))).call(g => g.select(".domain").remove());
        svg.append("text").attr("class", "val").attr("x", (A.x0 + A.x1) / 2).attr("y", A.y1 + 6).attr("text-anchor", "middle").text("k (number of subtopics)");
        [["silhouette", C.orange, "Silhouette"], ["nmi_secondary", C.blue, "NMI vs secondary categories"]].forEach(([k, c, l]) => {
          svg.append("path").datum(D).attr("fill", "none").attr("stroke", c).attr("stroke-width", 2.5).attr("d", d3.line(d => x(d.k), d => y(d[k])));
          svg.append("g").selectAll("circle").data(D).join("circle").attr("cx", d => x(d.k)).attr("cy", d => y(d[k])).attr("r", 4).attr("fill", c);
          const e = D[D.length - 1]; svg.append("text").attr("class", "lab").attr("fill", c).attr("font-weight", 600).attr("x", x(e.k) + 8).attr("y", y(e[k]) + 4).text(isNarrow() ? (k === "silhouette" ? "Silh." : "NMI") : l.split(" vs")[0]);
        });
      }
    }
    return { resize: () => render(cur), step: render };
  })();

  /* ============ CHAPTER 9: retrieval ============ */
  const ret = (() => {
    const svg = d3.select("#retSvg"); let cur = "full";
    const nm = m => m.startsWith("BM25") ? "BM25" : m.startsWith("Two-stage") ? "Two-stage (site)" : m.startsWith("TF-IDF") ? "TF-IDF cosine" : "Keyword overlap";
    function render(st) {
      cur = st; svg.selectAll("*").remove(); const { A } = box(svg);
      title(svg, A, "Recall@8: is the paper in the top 8 results?", "2,000 known-item queries over 20,000 abstracts");
      const methods = ["Keyword overlap", "TF-IDF cosine", "BM25", "Two-stage (site)"];
      const val = (m, q) => (S.retrieval.find(d => nm(d.method) === m && d.query.startsWith(q)) || {})["recall@8"];
      const y = d3.scaleBand(methods, [A.y0 + 20, Math.min(A.y1 - 20, A.y0 + 400)]).padding(0.3), y1 = d3.scaleBand([0, 1], [0, y.bandwidth()]).padding(0.12), x = d3.scaleLinear([0, 1], [A.x0, A.x1 - 50]);
      svg.append("g").attr("class", "axis").attr("transform", `translate(0,${y.range()[1]})`).call(d3.axisBottom(x).ticks(5, "%").tickSize(-(y.range()[1] - y.range()[0])));
      const qs = st === "full" ? [["full", "Full title", C.blue]] : [["full", "Full title", C.pale], ["3", "3 keywords", C.blue]];
      const g = svg.append("g").selectAll("g").data(methods).join("g").attr("transform", d => `translate(0,${y(d)})`);
      g.append("text").attr("class", "lab").attr("x", A.x0).attr("y", -5).attr("font-weight", d => (d.startsWith("Two") ? 600 : 400)).text(d => d);
      qs.forEach(([q, l, c], i) => {
        const h = st === "full" ? y.bandwidth() : y1.bandwidth(), off = st === "full" ? 0 : y1(i);
        g.append("rect").attr("x", A.x0).attr("y", off).attr("height", h).attr("fill", c).attr("width", 0).transition().duration(DUR).attr("width", d => x(val(d, q)) - A.x0);
        g.append("text").attr("class", "val").attr("x", d => x(val(d, q)) + 6).attr("y", off + h / 2 + 4).text(d => pct(val(d, q)));
      });
      if (st !== "full") qs.forEach(([q, l, c], i) => { svg.append("rect").attr("x", A.x0 + i * 120).attr("y", A.y0 - 4).attr("width", 11).attr("height", 11).attr("fill", c); svg.append("text").attr("class", "lab").attr("x", A.x0 + 18 + i * 120).attr("y", A.y0 + 6).text(l); });
    }
    return { resize: () => render(cur), step: render };
  })();

  /* ============ TRY IT: in-browser model + live RDN ============ */
  const clf = RDNClassifier.load(MODEL);
  const ta = document.getElementById("tryText"), out = document.getElementById("tryOut");
  EXAMPLES.forEach(e => { const b = document.createElement("button"); b.className = "pill"; b.textContent = `Example: ${e.label}`; b.onclick = () => { ta.value = e.text; run(); }; document.getElementById("tryExamples").appendChild(b); });
  document.getElementById("tryBtn").onclick = run;
  ta.addEventListener("keydown", e => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) run(); });
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  function run() {
    const text = ta.value.trim().slice(0, 2000);
    if (text.split(/\s+/).length < 4) { out.innerHTML = `<p class="muted">Please paste at least a title, ideally with the abstract.</p>`; return; }
    const r = clf.predict(text), top = r.ranked[0];
    out.innerHTML = `<p class="out-h">Predicted field</p><p class="pred-top">${esc(top.name)} <span class="muted" style="font-size:14px">${top.code}</span></p>
      ${r.ranked.slice(0, 5).map(d => `<div class="pred-row"><span>${esc(short(d.name, 38))}</span><span class="bar"><i style="width:${(d.p * 100).toFixed(1)}%"></i></span><span class="p">${pct(d.p)}</span></div>`).join("")}
      <p class="out-h">Words that pushed it towards ${esc(short(top.name, 30))}</p><div class="words">${r.up.map(w => `<span>${esc(w.term)}</span>`).join("") || '<span class="muted">none in vocabulary</span>'}</div>
      ${r.down.length ? `<p class="out-h">Words that pulled against it</p><div class="words">${r.down.map(w => `<span class="neg">${esc(w.term)}</span>`).join("")}</div>` : ""}
      <p class="small" style="margin-top:14px">${r.known} known words and phrases. ${top.p < 0.6 ? "Low confidence: the top three are a better guide than the single label." : ""}</p>`;
    const kw = r.up.filter(w => !w.term.includes(" ")).slice(0, 3).map(w => w.term);
    live(top.code, kw.length ? kw : text.split(/\s+/).slice(0, 4));
  }

  const timeout = (ms) => { const c = new AbortController(); setTimeout(() => c.abort(), ms); return c.signal; };
  const getJSON = (path, ms = 12000) => fetch(RDN + path, { signal: timeout(ms) }).then(r => { if (!r.ok) throw new Error(r.status); return r.json(); });
  let liveSeq = 0;
  async function live(code, kw) {
    const seq = ++liveSeq, q = kw.join(" ");
    document.getElementById("live").hidden = false;
    const badge = document.getElementById("liveBadge"); badge.className = "badge"; badge.textContent = "connecting to the live site… (it may take up to a minute to wake)";
    document.getElementById("liveCat").textContent = name(code);
    const sub = document.getElementById("liveSub"), pap = document.getElementById("livePapers"), gap = document.getElementById("liveGap");
    sub.innerHTML = pap.innerHTML = "<li class='muted'>Loading…</li>"; gap.innerHTML = "<p class='muted'>Loading…</p>";
    const subList = d => (d.clusters || []).slice(0, 6).map(k => `<li><b>${esc(k.label)}</b><small>${fmt(k.size)} papers · ${esc((k.terms || []).slice(0, 4).join(", "))}</small></li>`).join("");
    let done = 0, okN = 0;
    const settle = (ok) => { if (seq !== liveSeq) return false; done++; if (ok) okN++;
      if (okN) { badge.className = "badge live-ok"; badge.textContent = `live · ${okN} of 3 requests answered${done < 3 ? " so far" : ""}`; }
      else if (done === 3) { badge.className = "badge snap"; badge.textContent = "live site unreachable from this page · showing saved snapshot"; }
      return true; };
    const run = (path, ms, onOk, onErr) => getJSON(path, ms).then(v => { if (settle(true)) onOk(v); }, () => { if (settle(false)) onErr(); });
    const showSnapSubs = () => { sub.innerHTML = SNAP[code] ? subList(SNAP[code]) + `<li class="muted" style="list-style:none">Snapshot from the live site</li>` : "<li class='muted'>No subtopics saved for this field.</li>"; };
    // Show the saved snapshot right away; replace it if the live site answers.
    showSnapSubs();
    const papFail = (found) => `<li class="muted" style="list-style:none">${found ? "No matches for" : "Couldn't reach search for"} “${esc(q)}”. <a href="${RDN}/?q=${encodeURIComponent(q)}" target="_blank" rel="noopener">Search on the site</a></li>`;
    await Promise.allSettled([
      run(`/api/topics/${code}/subtopics`, 60000, v => { sub.innerHTML = subList(v) || sub.innerHTML; }, showSnapSubs),
      run(`/api/papers?q=${encodeURIComponent(q)}&category=${code}&limit=5&sort=score`, 60000, v => {
        pap.innerHTML = v.papers?.length ? v.papers.map(x => `<li><a href="${esc(x.url || `https://arxiv.org/abs/${x.arxiv_id}`)}" target="_blank" rel="noopener">${esc(short(x.title, 110))}</a><small>${esc(x.published ? String(x.published).slice(0, 10) : x.arxiv_id)}</small></li>`).join("") : papFail(true); }, () => { pap.innerHTML = papFail(false); }),
      run(`/api/gaps/idea?q=${encodeURIComponent(q)}&category=${code}`, 60000, v => { const c = v.components || {};
        gap.innerHTML = `<p><span class="big">${v.index ?? "—"}</span> / 100 · <b>${esc(v.verdict || "")}</b></p><p class="muted">Query: “${esc(q)}” · ${fmt(v.metrics?.papers ?? 0)} matching papers · confidence ${esc(v.confidence || "—")}</p>
        <dl>${Object.entries(c).map(([k, x]) => `<dt>${k.replace("_gap", "").replace("_", " ")}</dt><dd>${x}</dd>`).join("")}</dl>`; },
        () => { gap.innerHTML = `<p class="muted">The gap score needs the live site. <a href="${RDN}/" target="_blank" rel="noopener">Open the Research Discovery Network</a></p>`; }),
    ]);
  }

  /* ============ Scroll + slide controller (same as the InfoVis story) ============ */
  const handlers = { sort, pipe, data, models, fit, err, shift, groups, ret };
  const steps = [...document.querySelectorAll(".step")];
  const counter = document.getElementById("slideCount");
  let current = 0;
  function activate(i) {
    if (i < 0) return; current = i; const el = steps[i];
    steps.forEach((s, j) => s.classList.toggle("is-active", j === i));
    const ch = el.closest(".chapter");
    if (ch) handlers[ch.dataset.chapter].step(el.dataset.step);
    counter.textContent = `${i + 1} / ${steps.length}`;
    renderNotes();
  }
  const io = new IntersectionObserver(ents => ents.forEach(e => { if (e.isIntersecting) activate(steps.indexOf(e.target)); }), { rootMargin: "-48% 0px -48% 0px" });
  steps.forEach(s => io.observe(s));
  function goTo(i) {
    i = Math.max(0, Math.min(steps.length - 1, i)); const el = steps[i];
    const tall = el.offsetHeight > innerHeight * 0.95;
    const top = el.getBoundingClientRect().top + scrollY - (tall ? 56 : (innerHeight - el.offsetHeight) / 2);
    window.scrollTo({ top, behavior: REDUCED ? "auto" : "smooth" });
    activate(i);
  }
  addEventListener("keydown", e => {
    if (e.target.closest("input, textarea, select") || e.metaKey || e.ctrlKey || e.altKey) return;
    if (["ArrowRight", "ArrowDown", "PageDown"].includes(e.key) || (e.key === " " && !e.target.closest("button, [role=button]"))) { e.preventDefault(); goTo(current + 1); }
    else if (["ArrowLeft", "ArrowUp", "PageUp"].includes(e.key)) { e.preventDefault(); goTo(current - 1); }
    else if (e.key === "n" || e.key === "N") toggleNotes();
    else if (e.key === "Home") { e.preventDefault(); goTo(0); }
    else if (e.key === "End") { e.preventDefault(); goTo(steps.length - 1); }
  });

  const panel = document.getElementById("notesPanel"), nb = document.getElementById("notesBody"), btn = document.getElementById("notesBtn");
  let t0 = null;
  function renderNotes() {
    if (panel.hidden) return;
    const el = steps[current], n = el.querySelector(":scope > aside.notes, :scope aside.notes"), h = el.querySelector("h1, h2");
    document.getElementById("notesTitle").textContent = `Slide ${current + 1} of ${steps.length} · ${h ? h.textContent : ""}`;
    nb.innerHTML = n ? n.innerHTML : "<p>No notes for this slide.</p>";
  }
  function toggleNotes(force) {
    const open = force ?? panel.hidden; panel.hidden = !open; btn.setAttribute("aria-pressed", open); document.body.classList.toggle("notes-open", open);
    if (open && !t0) { t0 = Date.now(); setInterval(() => { const s = Math.floor((Date.now() - t0) / 1000); document.getElementById("notesTimer").textContent = `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`; }, 1000); }
    renderNotes();
  }
  btn.addEventListener("click", () => toggleNotes());
  document.getElementById("notesClose").addEventListener("click", () => toggleNotes(false));
  if (new URLSearchParams(location.search).has("notes")) toggleNotes(true);

  Object.values(handlers).forEach(hd => hd.resize());
  activate(0);
  let rz; addEventListener("resize", () => { clearTimeout(rz); rz = setTimeout(() => Object.values(handlers).forEach(hd => hd.resize()), 150); });
}).catch(err => { console.error(err); document.body.insertAdjacentHTML("afterbegin", `<p class="load-error">The data failed to load. Reload the page to try again.</p>`); });
})();
