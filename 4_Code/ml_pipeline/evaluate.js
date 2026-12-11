// Evaluate the exported models with the same JS inference code the browser runs.
const fs = require('fs');
const G = require('./gen.js');
const TCN = JSON.parse(fs.readFileSync('tcn_weights.json'));
const GBM = JSON.parse(fs.readFileSync('gbm_weights.json'));
const Phi = z => 0.5 * (1 + erf(z / Math.SQRT2));
function erf(x) { const s = Math.sign(x); x = Math.abs(x); const t = 1 / (1 + 0.3275911 * x);
  return s * (1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x)); }
const sig = z => 1 / (1 + Math.exp(-z));

function runCase(D) {
  const ts = D.worker.ts, n = ts.t.length, ceil = D.worker.acgih_hr_ceiling_bpm;
  const { rows } = G.stepFeatures(D);
  return ts.t.map((_, i) => {
    const o = G.tcnForward(TCN, G.windowAt(rows, i), G.staticAt(D, i));
    return { hr: ts.hr[i], above: ts.hr[i] >= ceil, mu: [0, 1, 2].map(k => ts.hr[i] + 10 * o[k]), sg: [3, 4, 5].map(k => 10 * Math.exp(Math.max(-4, Math.min(3, o[k])))), p: sig(o[6]) };
  });
}
// old stand-in heuristic (v4 page) for comparison
function heuristic(D) {
  const g = G.grids(D), ts = D.worker.ts, ceil = D.worker.acgih_hr_ceiling_bpm;
  return ts.t.map((_, i) => {
    const hot = G.hotNearby(g.temp, ts.x[i], ts.y[i], 3), dT = Math.max(0, hot.p90 - ts.temp[i]);
    const lvl = i > 0 ? (ts.hr[i] + ts.hr[i - 1]) / 2 : ts.hr[i];
    const aS = i > 0 ? (ts.acute[i] - ts.acute[Math.max(0, i - 2)]) / Math.min(2, i) : 0;
    return Math.max(...[1, 2, 4].map(h => { const mu = lvl + 2.7 * (1 - Math.pow(0.8, h)) * dT + 4 * aS * h; return 1 - Phi((ceil - mu) / (3.1 * Math.sqrt(1 + h))); }));
  });
}
function collect(cases) {
  const S = [];
  cases.forEach((D, ci) => {
    const ts = D.worker.ts, n = ts.t.length, ceil = D.worker.acgih_hr_ceiling_bpm, R = runCase(D), Hh = heuristic(D);
    R.forEach((r, i) => {
      const fut = [1, 2, 4].map(h => i + h < n ? ts.hr[i + h] : null);
      let cross = 0, seen = 0; for (let h = 1; h <= 4; h++) if (i + h < n) { seen++; if (ts.hr[i + h] >= ceil) cross = 1; }
      S.push({ ci, i, n, r, heur: Hh[i], fut, cross, labelled: cross || seen === 4, ceil, hrs: ts.hr });
    });
  });
  return S;
}
function auc(pos, neg) { let s = 0; const nn = neg.slice().sort((a, b) => a - b);
  pos.forEach(p => { let lo = 0, hi = nn.length; while (lo < hi) { const m = (lo + hi) >> 1; if (nn[m] < p) lo = m + 1; else hi = m; } let eq = 0; for (let k = lo; k < nn.length && nn[k] === p; k++) eq++; s += lo + eq / 2; });
  return s / (pos.length * neg.length); }
function warnMetrics(S, key, thr) {
  const B = S.filter(s => !s.r.above && s.labelled);
  const tp = B.filter(s => s[key](s) >= thr && s.cross).length, fp = B.filter(s => s[key](s) >= thr && !s.cross).length, fn = B.filter(s => s[key](s) < thr && s.cross).length;
  // episodes: a crossing preceded by at least one reading below the ceiling
  const eps = []; let leadSum = [];
  const byCase = {}; S.forEach(s => (byCase[s.ci] = byCase[s.ci] || []).push(s));
  Object.values(byCase).forEach(arr => arr.forEach((s, i) => {
    if (i > 0 && s.r.above && !arr[i - 1].r.above) {
      let j = i - 1; while (j >= 0 && !arr[j].r.above && arr[j][key](arr[j]) >= thr && i - j <= 4) j--;
      const lead = (i - 1 - j) * 15; eps.push(lead);
    }
  }));
  const warned = eps.filter(l => l > 0);
  warned.sort((a, b) => a - b);
  return { precision: tp / Math.max(1, tp + fp), recall: tp / Math.max(1, tp + fn), episodes: eps.length, warnedFrac: warned.length / Math.max(1, eps.length),
    medianLead: warned.length ? warned[Math.floor(warned.length / 2)] : 0, meanLead: warned.length ? warned.reduce((a, b) => a + b, 0) / warned.length : 0,
    auc: auc(B.filter(s => s.cross).map(s => s[key](s)), B.filter(s => !s.cross).map(s => s[key](s))) };
}
const pTCN = s => s.r.p, pH = s => s.heur;
const gen = (a, b) => { const out = []; for (let s = a; s <= b; s++) out.push(G.generateCase(s)); return out; };
const val = collect(gen(4001, 4600)), test = collect(gen(5001, 5600));
// threshold chosen on validation to maximise F1 among readings currently below the ceiling
let best = { f1: 0, thr: 0.5 };
val.forEach(s => s.pk = pTCN); test.forEach(s => s.pk = pTCN); val.forEach(s => s.hk = pH); test.forEach(s => s.hk = pH);
for (let thr = 0.1; thr <= 0.9001; thr += 0.025) { const m = warnMetrics(val, 'pk', thr); const f1 = 2 * m.precision * m.recall / (m.precision + m.recall); if (f1 > best.f1) best = { f1, thr: +thr.toFixed(3) }; }
const thr = best.thr;
function regress(S) {
  const out = {};
  [0, 1, 2].forEach(k => {
    const A = S.filter(s => s.fut[k] !== null);
    const mae = A.reduce((a, s) => a + Math.abs(s.r.mu[k] - s.fut[k]), 0) / A.length;
    const pers = A.reduce((a, s) => a + Math.abs(s.r.hr - s.fut[k]), 0) / A.length;
    const cov = A.filter(s => Math.abs(s.r.mu[k] - s.fut[k]) <= s.r.sg[k]).length / A.length;
    out[['+15', '+30', '+60'][k]] = { mae: +mae.toFixed(2), persistence: +pers.toFixed(2), cov1sigma: +cov.toFixed(3) };
  });
  return out;
}
const res = { threshold: thr, valF1: +best.f1.toFixed(3), data: { trainShifts: 4000, trainReadings: 144494, valShifts: 600, testShifts: 600, testReadings: test.length }, test: { regression: regress(test), tcn: warnMetrics(test, 'pk', thr), heuristic: warnMetrics(test, 'hk', 0.5) } };
// original three shifts
const names = ['safe', 'fatigued', 'critical'];
const orig = names.map(k => JSON.parse(fs.readFileSync(`./case_${k}.json`)));
const O = collect(orig); O.forEach(s => { s.pk = pTCN; s.hk = pH; });
res.orig = { regression: regress(O), tcn: warnMetrics(O, 'pk', thr), heuristic: warnMetrics(O, 'hk', 0.5) };
// cause model vs the original pipeline's primary-driver labels (interventional SHAP, 64-reading background)
const BG = JSON.parse(fs.readFileSync('shap_background.json'));
function shapBG(x) { const names = ['heat', 'exertion', 'fatigue'], v = []; for (let m = 0; m < 8; m++) { let s = 0; for (const b of BG) { const z = b.slice(); names.forEach((g, gi) => { if (m & (1 << gi)) G.CAUSE_GROUPS[g].forEach(f => { z[f] = x[f]; }); }); s += G.gbmPredict(GBM, z); } v.push(s / BG.length); }
  const fact = [1, 1, 2, 6], phi = {}; names.forEach((g, gi) => { let s = 0; for (let m = 0; m < 8; m++) { if (m & (1 << gi)) continue; let sz = 0; for (let b = 0; b < 3; b++) if (m & (1 << b)) sz++; s += fact[sz] * fact[2 - sz] / 6 * (v[m | (1 << gi)] - v[m]); } phi[g] = s; }); return { phi }; }
{ let ae = 0, se = 0, ss = 0, nT = 0, mean = 0; const T = gen(5001, 5600); const ys = [];
  T.forEach(D => D.worker.ts.t.forEach((_, i) => ys.push([G.gbmPredict(GBM, G.causeRow(D, i)), D.worker.ts.hr[i]])));
  mean = ys.reduce((a, r) => a + r[1], 0) / ys.length; ys.forEach(([p, y]) => { ae += Math.abs(p - y); se += (p - y) ** 2; ss += (y - mean) ** 2; });
  res.causeModel = { testMAE: +(ae / ys.length).toFixed(2), testR2: +(1 - se / ss).toFixed(3), testReadings: ys.length }; }
let agree = 0, tot = 0; const conf = {};
orig.forEach(D => { const ts = D.worker.ts; ts.t.forEach((_, i) => {
  const sh = shapBG(G.causeRow(D, i)).phi;
  const top = Object.keys(sh).reduce((a, b) => sh[a] >= sh[b] ? a : b)[0];
  const lab = ts.driver ? ts.driver[i] : null; if (!lab) return; tot++; if (top === lab) agree++; conf[lab + '>' + top] = (conf[lab + '>' + top] || 0) + 1; }); });
res.cause = { agreeWithPipeline: agree + '/' + tot, confusion: conf };
// per-episode detail on original shifts
res.origEpisodes = names.map((k, ci) => { const A = O.filter(s => s.ci === ci); const out = [];
  A.forEach((s, i) => { if (s.r.above && (i === 0 || !A[i - 1].r.above)) { let j = i - 1; while (j >= 0 && !A[j].r.above && A[j].r.p >= thr && i - j <= 4) j--; out.push({ at: i * 15, lead: i === 0 ? null : (i - 1 - j) * 15, pPrev: i ? +A[i - 1].r.p.toFixed(2) : null }); } });
  const falseW = A.filter((s, i) => !s.r.above && s.r.p >= thr && !s.cross).length;
  return { case: k, crossings: out, falseWarnReadings: falseW }; });
fs.writeFileSync('eval_results.json', JSON.stringify(res, null, 1));
console.log(JSON.stringify(res, null, 1));
