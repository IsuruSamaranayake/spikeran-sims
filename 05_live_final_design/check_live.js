// SPIKE-RAN final-design live page: headless check.
// Runs the page's own JavaScript (index.html) without a browser and prints, for each SSB period,
// the share of attack windows caught at -10 dB and the false-alarm share on clean windows,
// plus the detection margin of each detector.
// Run:  node check_live.js     (Node 18 or newer; no packages needed)
const fs = require('fs');
const path = require('path');
const html = fs.readFileSync(path.join(__dirname, 'index.html'), 'utf8');
const m = html.match(/<script>\n(\{[\s\S]*?\n\})\n<\/script>/);
const START = 'curves(20);margin();rnd=mul(7);reset();for(let i=0;i<4000;i++)tick();setPlay(playing);render();requestAnimationFrame(frame);';
if (!m || !m[1].includes(START)) throw new Error('page script or start-up line not found');
const values = { jsr: '-10', per: '20', spd: '12' };
const els = {};
const ctx = new Proxy({}, { get: () => () => {}, set: () => true });
globalThis.document = {
  getElementById: id => els[id] || (els[id] = { id, value: values[id] ?? '', textContent: '', innerHTML: '', className: '', style: {},
    addEventListener() {}, getBoundingClientRect() { return { width: 800, height: 340 }; }, getContext() { return ctx; } }),
  documentElement: { dataset: {} },
};
globalThis.window = { devicePixelRatio: 1 };
globalThis.matchMedia = () => ({ matches: false, addEventListener() {} });
globalThis.ResizeObserver = class { observe() {} };
globalThis.MutationObserver = class { observe() {} };
globalThis.requestAnimationFrame = () => {};
const run = `
const out=[];
for(const P of [5,10,20,40,80,160]){
  document.getElementById('per').value=String(P);curves(P);rnd=mul(7);reset();
  for(let i=0;i<4000*20;i++)tick();
  DET.forEach((d,k)=>{const c=S.sc[k];out.push([P,d.name,(c.ah/c.a).toFixed(3),(c.ch/c.c).toFixed(3),d.det,d.det===null?'':DMG-d.det].join(' | '))});
}
console.log('period ms | detector | caught at -10 dB | false alarms | 90% detection at (dB) | margin (dB)');
console.log(out.join('\\n'));`;
eval(m[1].replace(START, run));
