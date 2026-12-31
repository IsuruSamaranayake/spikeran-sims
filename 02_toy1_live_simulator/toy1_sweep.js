// SPIKE-RAN toy 1: headless sweep of the live simulator (index.html).
// It reads the simulator's own JavaScript from index.html, runs it without a browser,
// and sweeps the jammer-to-signal ratio (JSR) in the "auto tour" mode.
// Run:  node toy1_sweep.js        (Node 18 or newer; no packages needed)
// Writes toy1_results.csv next to this file.
const fs = require('fs');
const path = require('path');
const here = __dirname;
const html = fs.readFileSync(path.join(here, 'index.html'), 'utf8');
const m = html.match(/<script>\n(\{[\s\S]*?\n\})\n<\/script>/);
if (!m) throw new Error('simulator script not found in index.html');
const START = 'reset();for(let i=0;i<150;i++)tick();lbl();setPlay(playing);render();requestAnimationFrame(frame);';
if (!m[1].includes(START)) throw new Error('start-up line not found in index.html');

// Minimal stand-ins for the browser objects the page uses.
const values = { att: 'tour', jsr: '0', thr: '3', spd: '8' };
const els = {};
const ctx = new Proxy({}, { get: () => () => {}, set: () => true });
globalThis.document = {
  getElementById: id => els[id] || (els[id] = {
    id, value: values[id] ?? '', checked: true, textContent: '', innerHTML: '', className: '', style: {},
    addEventListener() {}, getBoundingClientRect() { return { width: 600, height: 300 }; },
    getContext() { return ctx; }, width: 0, height: 0 }),
  documentElement: { dataset: {} },
};
globalThis.window = { devicePixelRatio: 1 };
globalThis.matchMedia = () => ({ matches: false, addEventListener() {} });
globalThis.ResizeObserver = class { observe() {} };
globalThis.MutationObserver = class { observe() {} };
globalThis.requestAnimationFrame = () => {};

const SLOTS = 5200;   // 20 auto-tour cycles of 260 slots
const sweep = `
const out=['jsr_db,condition,slots_counted,sentinel_correct,region_rule_correct,woken_share,lif_work_share,false_claims_injected,false_claims_caught,sentinel_mistakes_flagged'];
for(const j of [10,5,0,-5,-10,-15]){
  document.getElementById('jsr').value=String(j);reset();
  for(let i=0;i<${SLOTS};i++)tick();
  for(const k of Object.keys(ATT)){const s=S.sc[k];
    out.push([j,ATT[k],s.obs,(s.lif/s.obs).toFixed(4),(s.rule/s.obs).toFixed(4),(S.woke/S.t).toFixed(4),(S.ops/S.dense).toFixed(4),S.inj,S.caught,S.err].join(','))}
}
globalThis.__csv=out.join('\\n')+'\\n';`;
eval(m[1].replace(START, sweep));
fs.writeFileSync(path.join(here, 'toy1_results.csv'), globalThis.__csv);
console.log(globalThis.__csv);
