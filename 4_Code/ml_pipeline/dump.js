// Generate shifts with the seeded generator and write model-ready arrays (Float32 binary + JSON meta).
// usage: node dump.js <firstSeed> <lastSeed> <outPrefix> [caseJson ...]
const fs = require('fs');
const G = require('./gen.js');
const [, , a, b, out, ...caseFiles] = process.argv;
const HZ = [1, 2, 4];
const X = [], S = [], Y = [], M = [], C = [], CY = [], meta = [];
function addCase(D, tag) {
  const ts = D.worker.ts, n = ts.t.length, ceil = D.worker.acgih_hr_ceiling_bpm;
  const { rows } = G.stepFeatures(D);
  for (let i = 0; i < n; i++) {
    X.push(...G.windowAt(rows, i).flat());
    S.push(...G.staticAt(D, i));
    const y = [], m = [];
    HZ.forEach(h => { if (i + h < n) { y.push((ts.hr[i + h] - ts.hr[i]) / 10); m.push(1); } else { y.push(0); m.push(0); } });
    let cross = 0, seen = 0;
    for (let h = 1; h <= 4; h++) if (i + h < n) { seen++; if (ts.hr[i + h] >= ceil) cross = 1; }
    y.push(cross); m.push(cross || seen === 4 ? 1 : 0);
    Y.push(...y); M.push(...m);
    C.push(...G.causeRow(D, i)); CY.push(ts.hr[i]);
    meta.push([tag, i, ts.hr[i] >= ceil ? 1 : 0, ceil, ts.hr[i]]);
  }
}
if (caseFiles.length) caseFiles.forEach((f, k) => addCase(JSON.parse(fs.readFileSync(f, 'utf8')), k));
else for (let s = +a; s <= +b; s++) addCase(G.generateCase(s), s);
const w = (name, arr) => fs.writeFileSync(`${out}_${name}.f32`, Buffer.from(new Float32Array(arr).buffer));
w('X', X); w('S', S); w('Y', Y); w('M', M); w('C', C); w('CY', CY);
fs.writeFileSync(`${out}_meta.json`, JSON.stringify({ n: meta.length, win: G.WIN, f: G.SEQ_F.length, s: G.STAT_F.length, meta }));
console.log(out, meta.length, 'samples');
