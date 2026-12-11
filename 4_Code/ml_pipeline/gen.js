/* Synthetic shift generator + shared feature extraction.
   One file used three ways: Node (training data), Node (evaluation), and the browser demo.
   Vital-sign equations were fitted to the three shifts exported by the original generator:
     acute_i   = 0.85·acute_{i-1} + 0.444·exertion + 0.045·max(0, T − ambient)      (RMSE 0.004)
     chronic_i = 0.5876·fatigue_debt · 0.98^i                                        (exact)
     strain    = acute + chronic                                                       (exact)
     HR        = base_w + 1.76·T + 42·exertion + 3.8·strain + N(0, 3.1)               (resid. SD 3.1)
*/
(function (root) {
  'use strict';

  /* ---------- seeded RNG (mulberry32) ---------- */
  function rng(seed) {
    let a = (seed >>> 0) ^ 0x9e3779b9;
    const next = () => {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    let spare = null;
    const r = {
      u: next,
      uni: (lo, hi) => lo + (hi - lo) * next(),
      int: (lo, hi) => lo + Math.floor(next() * (hi - lo + 1)),
      pick: arr => arr[Math.floor(next() * arr.length)],
      norm: (mu = 0, sd = 1) => {
        if (spare !== null) { const s = spare; spare = null; return mu + sd * s; }
        let u = 0, v = 0; while (u === 0) u = next(); v = next();
        const m = Math.sqrt(-2 * Math.log(u)); spare = m * Math.sin(2 * Math.PI * v);
        return mu + sd * m * Math.cos(2 * Math.PI * v);
      },
    };
    return r;
  }

  const W = 40, H = 25, RES = 0.5, NX = 81, NY = 51;
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  // air-temperature rise at the machine (°C) and spread (m), per machine type
  const MTYPES = {
    furnace:    { amp: [14, 20], L: 3.0, w: 1.0 },
    boiler:     { amp: [13, 18], L: 2.8, w: 0.8, moist: [5, 9] },
    welding:    { amp: [7, 11],  L: 2.0, w: 1.4 },
    compressor: { amp: [4, 8],   L: 2.5, w: 1.4 },
    cnc:        { amp: [3, 5],   L: 2.0, w: 1.2 },
    packaging:  { amp: [1, 2.5], L: 1.5, w: 1.6 },
    conveyor:   { amp: [0.8, 2], L: 1.5, w: 1.4 },
  };
  const es = T => 6.112 * Math.exp(17.62 * T / (243.12 + T));   // Magnus (Sonntag 1990), hPa

  function segCross(ax, ay, bx, by, w) {
    const cx = w.x1, cy = w.y1, dx = w.x2, dy = w.y2;
    const d = (bx - ax) * (dy - cy) - (by - ay) * (dx - cx);
    if (Math.abs(d) < 1e-12) return false;
    const t = ((cx - ax) * (dy - cy) - (cy - ay) * (dx - cx)) / d;
    const u = ((cx - ax) * (by - ay) - (cy - ay) * (bx - ax)) / d;
    return t > 0 && t < 1 && u >= 0 && u <= 1;
  }
  const blocked = (ax, ay, bx, by, walls) => walls.some(w => segCross(ax, ay, bx, by, w));
  function distSeg(px, py, w) {
    const vx = w.x2 - w.x1, vy = w.y2 - w.y1, l2 = vx * vx + vy * vy;
    const t = clamp(((px - w.x1) * vx + (py - w.y1) * vy) / l2, 0, 1);
    return Math.hypot(px - (w.x1 + t * vx), py - (w.y1 + t * vy));
  }

  function fatigueDebt(prev) {
    let L = 0, run = 0, maxRun = 0;
    prev.forEach(s => {
      L += Math.max(0, s.hours_worked - 8) / 4 + Math.max(0, 11 - s.rest_gap_hours_before_next) / 5;
      run = s.hours_worked > 10 ? run + 1 : 0; maxRun = Math.max(maxRun, run);
    });
    L += 0.5 * maxRun;
    return Math.round(10 * (1 - Math.exp(-L / 4)) * 100) / 100;
  }

  function generateCase(seed, opts) {
    opts = opts || {};
    const R = rng(seed);
    const base = Math.round(R.uni(29, 32) * 10) / 10;
    // walls: 0–2 partial walls from an edge, so the floor stays connected
    const walls = [];
    const nw = R.pick([0, 1, 1, 2]);
    for (let k = 0; k < nw; k++) {
      if ((k === 0 && R.u() < 0.5) || (k === 1 && walls[0] && walls[0].x1 === walls[0].x2)) {
        const y = Math.round(R.uni(8, 17) * 100) / 100, len = R.uni(0.4, 0.7) * W;
        walls.push(R.u() < 0.5 ? { x1: 0, y1: y, x2: +len.toFixed(2), y2: y } : { x1: +(W - len).toFixed(2), y1: y, x2: W, y2: y });
      } else {
        const x = Math.round(R.uni(12, 30) * 100) / 100, len = R.uni(0.4, 0.65) * H;
        walls.push(R.u() < 0.5 ? { x1: x, y1: 0, x2: x, y2: +len.toFixed(2) } : { x1: x, y1: +(H - len).toFixed(2), x2: x, y2: H });
      }
    }
    // machines
    const tnames = Object.keys(MTYPES), tw = tnames.map(t => MTYPES[t].w), tws = tw.reduce((a, b) => a + b, 0);
    const pickType = () => { let u = R.u() * tws; for (let i = 0; i < tnames.length; i++) { u -= tw[i]; if (u <= 0) return tnames[i]; } return tnames[0]; };
    const machines = [];
    let guard = 0;
    while (machines.length < 8 && guard++ < 2000) {
      const x = R.uni(2, 38), y = R.uni(2, 23);
      if (machines.some(m => Math.hypot(m.x - x, m.y - y) < 2.5)) continue;
      if (walls.some(w => distSeg(x, y, w) < 1.2)) continue;
      const type = pickType(), spec = MTYPES[type];
      machines.push({ name: `M${machines.length + 1}-${type}`, x: +x.toFixed(2), y: +y.toFixed(2), type,
        _amp: R.uni(spec.amp[0], spec.amp[1]), _L: spec.L * R.uni(0.85, 1.15), _moist: spec.moist ? R.uni(spec.moist[0], spec.moist[1]) : 0 });
    }
    const anchors = [];
    for (let k = 0; k < 3; k++) anchors.push({ name: `WBGT-${k + 1}`, x: +R.uni(3, 37).toFixed(2), y: +R.uni(3, 22).toFixed(2) });

    // thermal + humidity fields
    const rh0 = R.uni(45, 55), e0 = rh0 / 100 * es(base);
    const waves = [0, 1, 2].map(() => ({ kx: R.uni(0.05, 0.25), ky: R.uni(0.05, 0.25), p: R.uni(0, 6.28), a: R.uni(0.15, 0.35) }));
    const temp = new Float32Array(NX * NY), rh = new Float32Array(NX * NY);
    for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) {
      const x = i * RES, y = j * RES;
      let T = base, e = e0;
      waves.forEach(w => { T += w.a * Math.sin(w.kx * x + w.ky * y + w.p); });
      machines.forEach(m => {
        const d = Math.hypot(m.x - x, m.y - y);
        if (d > 4 * m._L + 2) return;
        if (walls.length && blocked(m.x, m.y, x, y, walls)) return;
        const f = Math.exp(-0.5 * (d / m._L) ** 2);
        T += m._amp * f;
        if (m._moist) e += m._moist * Math.exp(-0.5 * (d / (m._L * 1.3)) ** 2);
      });
      const k = j * NX + i;
      temp[k] = Math.round(T * 10) / 10;
      rh[k] = Math.round(clamp(100 * e / es(T), 5, 95) * 5) / 5;
    }
    const D = { case_name: `Generated shift (seed ${seed})`, seed, generated: true, width_m: W, height_m: H, ambient_baseline_c: base,
      machines: machines.map(({ name, x, y, type }) => ({ name, x, y, type })), walls, anchors,
      grid_nx: NX, grid_ny: NY, grid_res: RES, temp_raw: temp, rh_raw: rh };

    // worker
    const age = opts.age || R.int(22, 60);
    let homeIdx = R.int(0, machines.length - 1);
    const home0 = machines[homeIdx];
    const nSteps = opts.steps || R.int(29, 43);
    const prev = [];
    for (let d = 6; d >= 1; d--) prev.push({ days_ago: d, hours_worked: +clamp(R.norm(9.4, 1.4), 6, 12.5).toFixed(1), rest_gap_hours_before_next: +clamp(R.norm(12, 2.8), 6, 17).toFixed(1) });
    const debt = opts.debt != null ? opts.debt : fatigueDebt(prev);
    const baseHR = R.norm(20, 4), baseHRV = R.norm(62, 7), skinOff = R.norm(0, 0.4), spo2Base = R.norm(98.6, 0.2);
    const exMean = R.uni(0.42, 0.62), exPer = R.uni(90, 200), exPh = R.uni(0, 6.28);
    const reassignAt = R.u() < 0.2 ? R.int(Math.floor(nSteps * 0.5), nSteps - 4) : -1;
    let x = clamp(home0.x + R.norm(0, 1.2), 0.3, W - 0.3), y = clamp(home0.y + R.norm(0, 1.2), 0.3, H - 0.3);
    if (walls.length && blocked(home0.x, home0.y, x, y, walls)) { x = home0.x + 0.9; y = home0.y; }
    let errand = null, exAR = 0, acute = 0;
    const ts = { t: [], x: [], y: [], temp: [], rh: [], exertion: [], acute: [], chronic: [], strain: [], hr: [], hrv: [], skin: [], spo2: [], tier: '' };
    const sample = (g, px, py) => sampleRaw(g, px, py);
    for (let i = 0; i < nSteps; i++) {
      if (i > 0) {
        if (i === reassignAt) { homeIdx = (homeIdx + R.int(1, machines.length - 1)) % machines.length; }
        if (!errand && R.u() < 0.08) errand = { m: machines[R.int(0, machines.length - 1)], left: R.int(1, 4) };
        const tgt = errand ? errand.m : machines[homeIdx], pull = errand ? 0.55 : 0.3;
        for (let tries = 0; tries < 8; tries++) {
          const nx = clamp(x + pull * (tgt.x - x) + R.norm(0, 1.1), 0.3, W - 0.3), ny = clamp(y + pull * (tgt.y - y) + R.norm(0, 1.1), 0.3, H - 0.3);
          if (walls.length && blocked(x, y, nx, ny, walls)) continue;
          x = nx; y = ny; break;
        }
        machines.forEach(m => { const d = Math.hypot(x - m.x, y - m.y); if (d < 0.8) { const a = d < 1e-6 ? 0 : Math.atan2(y - m.y, x - m.x); x = m.x + 0.8 * Math.cos(a); y = m.y + 0.8 * Math.sin(a); } });
        if (errand && --errand.left <= 0) errand = null;
      }
      const T = sample(temp, x, y), RH = sample(rh, x, y);
      exAR = 0.7 * exAR + R.norm(0, 0.035);
      const ex = clamp(exMean + 0.07 * Math.sin(2 * Math.PI * (i * 15) / exPer + exPh) + exAR, 0.25, 0.9);
      acute = (i ? 0.85 * acute : 0) + 0.444 * ex + 0.045 * Math.max(0, T - base);
      const chronic = 0.5876 * debt * Math.pow(0.98, i), strain = acute + chronic;
      const hr = baseHR + 1.76 * T + 42 * ex + 3.8 * strain + R.norm(0, 3.1);
      ts.t.push(i * 15); ts.x.push(+x.toFixed(2)); ts.y.push(+y.toFixed(2)); ts.temp.push(+T.toFixed(2)); ts.rh.push(+RH.toFixed(1));
      ts.exertion.push(+ex.toFixed(2)); ts.acute.push(+acute.toFixed(2)); ts.chronic.push(+chronic.toFixed(2)); ts.strain.push(+strain.toFixed(2));
      ts.hr.push(+hr.toFixed(1)); ts.hrv.push(+(baseHRV - 0.28 * T - 19 * ex + 0.32 * strain + R.norm(0, 2)).toFixed(1));
      ts.skin.push(+(26 + 0.236 * T + skinOff + R.norm(0, 0.14)).toFixed(2)); ts.spo2.push(+clamp(spo2Base - 0.27 * ex + R.norm(0, 0.2), 94, 100).toFixed(1));
    }
    const ceil = 180 - age;
    ts.tier = ts.hr.map((h, i) => h >= ceil ? (i > 0 && ts.hr[i - 1] >= ceil ? 'c' : 'f') : 's').join('');
    D.worker = { worker_id: 'W' + String(100 + (seed % 900)).padStart(3, '0'), age, acgih_hr_ceiling_bpm: ceil, exposure_group: home0.type, home_machine: home0.name,
      fatigue_debt_score: debt, previous_shifts: prev, ts, _truth: { baseHR } };
    return D;
  }

  /* ---------- grids ---------- */
  function decodeGrid(g) {
    const bin = typeof atob === 'function' ? atob(g.b64) : Buffer.from(g.b64, 'base64').toString('binary');
    const a = new Float32Array(bin.length);
    for (let i = 0; i < bin.length; i++) a[i] = Math.round((g.lo + bin.charCodeAt(i) * g.step) * 10) / 10;
    return a;
  }
  function grids(D) {
    if (!D._g) D._g = { temp: D.temp_raw || decodeGrid(D.temp_grid), rh: D.rh_raw || decodeGrid(D.rh_grid) };
    return D._g;
  }
  function sampleRaw(grid, x, y) {
    const fx = clamp(x / RES, 0, NX - 1), fy = clamp(y / RES, 0, NY - 1);
    const x0 = Math.floor(fx), y0 = Math.floor(fy), x1 = Math.min(NX - 1, x0 + 1), y1 = Math.min(NY - 1, y0 + 1), tx = fx - x0, ty = fy - y0;
    const g = (i, j) => grid[j * NX + i];
    return (g(x0, y0) * (1 - tx) + g(x1, y0) * tx) * (1 - ty) + (g(x0, y1) * (1 - tx) + g(x1, y1) * tx) * ty;
  }
  function hotNearby(grid, x, y, Rm) {
    const vals = []; let best = -Infinity, bx = x, by = y;
    const i0 = Math.max(0, Math.floor((x - Rm) / RES)), i1 = Math.min(NX - 1, Math.ceil((x + Rm) / RES));
    const j0 = Math.max(0, Math.floor((y - Rm) / RES)), j1 = Math.min(NY - 1, Math.ceil((y + Rm) / RES));
    for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) {
      const dx = i * RES - x, dy = j * RES - y; if (dx * dx + dy * dy > Rm * Rm) continue;
      const v = grid[j * NX + i]; vals.push(v); if (v > best) { best = v; bx = i * RES; by = j * RES; }
    }
    vals.sort((a, b) => a - b);
    return { p90: vals.length ? vals[Math.floor(0.9 * (vals.length - 1))] : sampleRaw(grid, x, y), x: bx, y: by };
  }

  /* ---------- model features (identical in training and in the browser) ---------- */
  const WIN = 8;                         // 8 readings = 2 h of history
  const SEQ_F = ['hr_vs_ceiling', 'hr', 'air_vs_ambient', 'hot_gap_3m', 'home_gap', 'exertion', 'acute', 'chronic', 'rh', 'valid'];
  const STAT_F = ['age', 'ceiling', 'fatigue_debt', 'time_in_shift'];
  function stepFeatures(D) {
    const g = grids(D), ts = D.worker.ts, n = ts.t.length, ceil = D.worker.acgih_hr_ceiling_bpm, base = D.ambient_baseline_c;
    const home = D.machines.find(m => m.name === D.worker.home_machine) || D.machines[0];
    const homeHot = hotNearby(g.temp, home.x, home.y, 3).p90;
    const rows = [], hot = [];
    for (let i = 0; i < n; i++) {
      const h = hotNearby(g.temp, ts.x[i], ts.y[i], 3); hot.push(h);
      rows.push([(ts.hr[i] - ceil) / 10, (ts.hr[i] - 120) / 15, (ts.temp[i] - base) / 5, Math.max(0, h.p90 - ts.temp[i]) / 5,
        (homeHot - ts.temp[i]) / 5, (ts.exertion[i] - 0.5) / 0.1, ts.acute[i] / 2, ts.chronic[i] / 3, (ts.rh[i] - 45) / 10, 1]);
    }
    return { rows, hot };
  }
  function windowAt(rows, i) {
    const out = [];
    for (let k = WIN - 1; k >= 0; k--) {
      const j = i - k;
      if (j >= 0) out.push(rows[j]);
      else { const r = rows[0].slice(); r[r.length - 1] = 0; out.push(r); }   // pad with first reading, valid = 0
    }
    return out;
  }
  function staticAt(D, i) {
    const w = D.worker;
    return [(w.age - 40) / 10, (w.acgih_hr_ceiling_bpm - 140) / 15, (w.fatigue_debt_score - 6) / 2, w.ts.t[i] / 600];
  }
  // cause-model features, grouped for Shapley: heat | exertion | fatigue
  const CAUSE_F = ['air_temp', 'rh', 'exertion', 'acute', 'chronic'];
  const CAUSE_GROUPS = { heat: [0, 1], exertion: [2], fatigue: [3, 4] };
  function causeRow(D, i) { const ts = D.worker.ts; return [ts.temp[i] - D.ambient_baseline_c, ts.rh[i], ts.exertion[i], ts.acute[i], ts.chronic[i]]; }
  // reference point = rested worker doing light work at this floor's ambient air
  function causeRef(D, i) {
    const ts = D.worker.ts, base = D.ambient_baseline_c;
    const e = ts.rh[i] / 100 * es(ts.temp[i]);
    return [0, clamp(100 * e / es(base), 5, 95), 0.35, 0, 0];
  }

  /* ---------- model inference (weights exported from training) ---------- */
  function relu(v) { return v > 0 ? v : 0; }
  function tcnForward(M, win, stat) {
    // win: WIN × F, causal dilated conv stack (kernel 2, dilations 1,2,4) with residuals
    let h = win;
    M.layers.forEach((L, li) => {
      const d = L.dil, C = L.b.length, Fin = h[0].length, out = [];
      for (let t = 0; t < h.length; t++) {
        const cur = h[t], past = t - d >= 0 ? h[t - d] : null, o = new Array(C);
        for (let c = 0; c < C; c++) {
          let s = L.b[c];
          for (let f = 0; f < Fin; f++) { s += cur[f] * L.w1[f][c]; if (past) s += past[f] * L.w0[f][c]; }
          o[c] = relu(s);
        }
        if (L.res) for (let c = 0; c < C; c++) {
          let r = 0; if (L.res === 'id') r = cur[c]; else { r = L.rb[c]; for (let f = 0; f < Fin; f++) r += cur[f] * L.rw[f][c]; }
          o[c] += r;
        }
        out.push(o);
      }
      h = out;
    });
    const z = h[h.length - 1].concat(stat);
    const hd = M.head.b1.map((b, c) => { let s = b; for (let f = 0; f < z.length; f++) s += z[f] * M.head.w1[f][c]; return relu(s); });
    const o = M.head.b2.map((b, c) => { let s = b; for (let f = 0; f < hd.length; f++) s += hd[f] * M.head.w2[f][c]; return s; });
    return o;   // [mu1, mu2, mu4, logsig1, logsig2, logsig4, logit]
  }
  function treePredict(tr, x) { let n = 0; while (tr.l[n] !== -1) n = x[tr.f[n]] <= tr.t[n] ? tr.l[n] : tr.r[n]; return tr.v[n]; }
  function gbmPredict(G, x) { let s = G.init; for (const t of G.trees) s += G.lr * treePredict(t, x); return s; }
  function groupShapley(G, x, ref) {
    // exact Shapley over 3 feature groups against one reference point (baseline Shapley)
    const names = Object.keys(CAUSE_GROUPS), k = names.length, val = {};
    for (let mask = 0; mask < (1 << k); mask++) {
      const z = ref.slice();
      names.forEach((g, gi) => { if (mask & (1 << gi)) CAUSE_GROUPS[g].forEach(f => { z[f] = x[f]; }); });
      val[mask] = gbmPredict(G, z);
    }
    const fact = [1, 1, 2, 6], phi = {};
    names.forEach((g, gi) => {
      let s = 0;
      for (let mask = 0; mask < (1 << k); mask++) {
        if (mask & (1 << gi)) continue;
        let sz = 0; for (let b = 0; b < k; b++) if (mask & (1 << b)) sz++;
        s += fact[sz] * fact[k - sz - 1] / fact[k] * (val[mask | (1 << gi)] - val[mask]);
      }
      phi[g] = s;
    });
    return { phi, ref: val[0], full: val[(1 << k) - 1] };
  }

  const api = { rng, generateCase, fatigueDebt, decodeGrid, grids, sampleRaw, hotNearby, stepFeatures, windowAt, staticAt,
    causeRow, causeRef, tcnForward, gbmPredict, groupShapley, WIN, SEQ_F, STAT_F, CAUSE_F, CAUSE_GROUPS, MTYPES };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.GEN = api;
})(typeof self !== 'undefined' ? self : this);
