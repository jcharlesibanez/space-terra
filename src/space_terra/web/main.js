import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { CSS2DRenderer, CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';

const $ = (id) => document.getElementById(id);
const report = (msg) => { try { window.pywebview?.api?.log(String(msg)); } catch (_) { /* ignore */ } };
window.addEventListener('error', (e) => report(`${e.message} @ ${e.filename}:${e.lineno}`));
window.addEventListener('unhandledrejection', (e) => report(`unhandled: ${e.reason?.message || ''} ${e.reason?.stack || e.reason}`));
const api = () => window.pywebview.api;
const RED = new THREE.Color('#ff2a1f');
const REDUCED_MOTION = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const fmtYear = (y) => Math.floor(y).toLocaleString('en-US');
const fmtPop = (m) => m >= 1000 ? `${(m / 1000).toPrecision(3)}B` : m >= 1 ? `${m.toPrecision(3)}M` : m >= 0.001 ? `${(m * 1000).toPrecision(3)}k` : `${Math.round(m * 1e6)}`;

/* ------------------------------------------------------------------ scene */

const viewport = $('viewport');
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setClearColor(0x000000, 1);
viewport.appendChild(renderer.domElement);

const labelRenderer = new CSS2DRenderer();
labelRenderer.setSize(window.innerWidth, window.innerHeight);
Object.assign(labelRenderer.domElement.style, { position: 'absolute', top: '0', left: '0', pointerEvents: 'none' });
viewport.appendChild(labelRenderer.domElement);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(50, window.innerWidth / window.innerHeight, 0.05, 5000);
camera.position.set(0, 14, 38);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.07;
controls.rotateSpeed = 0.6;
controls.zoomSpeed = 0.8;
controls.minDistance = 1.5;
controls.maxDistance = 400;
controls.autoRotate = !REDUCED_MOTION;
controls.autoRotateSpeed = 0.25;

const composer = new EffectComposer(renderer);
composer.addPass(new RenderPass(scene, camera));
const bloom = new UnrealBloomPass(new THREE.Vector2(window.innerWidth, window.innerHeight), 1.1, 0.55, 0.05);
composer.addPass(bloom);
composer.addPass(new OutputPass());

window.addEventListener('resize', () => {
  const w = window.innerWidth, h = window.innerHeight;
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h);
  composer.setSize(w, h);
  labelRenderer.setSize(w, h);
});

function canvasTexture(draw, size = 128) {
  const c = document.createElement('canvas');
  c.width = c.height = size;
  draw(c.getContext('2d'), size);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}
const TEX_GLOW = canvasTexture((g, s) => {
  const r = g.createRadialGradient(s / 2, s / 2, 0, s / 2, s / 2, s / 2);
  r.addColorStop(0, 'rgba(255,255,255,1)');
  r.addColorStop(0.12, 'rgba(255,255,255,0.85)');
  r.addColorStop(0.3, 'rgba(255,255,255,0.22)');
  r.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = r; g.fillRect(0, 0, s, s);
});
const TEX_RING = canvasTexture((g, s) => {
  g.strokeStyle = 'rgba(255,255,255,1)';
  g.lineWidth = s * 0.025;
  g.beginPath(); g.arc(s / 2, s / 2, s * 0.42, 0, Math.PI * 2); g.stroke();
}, 256);
const TEX_DOT = canvasTexture((g, s) => {
  const r = g.createRadialGradient(s / 2, s / 2, 0, s / 2, s / 2, s / 2);
  r.addColorStop(0, 'rgba(255,255,255,1)');
  r.addColorStop(0.25, 'rgba(255,255,255,0.6)');
  r.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = r; g.fillRect(0, 0, s, s);
}, 64);

function sprite(tex, color, opacity = 1, scale = 1) {
  const m = new THREE.SpriteMaterial({ map: tex, color, transparent: true, opacity, depthWrite: false, blending: THREE.AdditiveBlending });
  const s = new THREE.Sprite(m);
  s.scale.setScalar(scale);
  return s;
}

// distant dust for depth
(function dust() {
  const n = 2500, pos = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const u = Math.random() * 2 - 1, th = Math.random() * Math.PI * 2, r = 600 + Math.random() * 900;
    const q = Math.sqrt(1 - u * u);
    pos.set([r * q * Math.cos(th), r * u, r * q * Math.sin(th)], i * 3);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  scene.add(new THREE.Points(g, new THREE.PointsMaterial({ color: 0x5a3a36, size: 1.2, sizeAttenuation: false, transparent: true, opacity: 0.7 })));
})();

const world = new THREE.Group();
scene.add(world);

/* ------------------------------------------------------------------ state */

let STATIC = null;
let SNAP = null;
let dispYear = 0;
let eventCount = 0;
let events = [];
let selected = null;
let hovered = null;
let focusTarget = null;
const civById = new Map();
const starObjs = new Map();
const flightObjs = new Map();
const emissionObjs = new Map();
const bursts = [];
let gridGroup = null;

/* ------------------------------------------------------------------ stars */

function buildWorld(st) {
  clearWorld();
  STATIC = st;
  const R = st.radius;
  gridGroup = new THREE.Group();
  const gridMat = new THREE.LineBasicMaterial({ color: RED, transparent: true, opacity: 0.07 });
  for (let r = 5; r <= R + 5; r += 5) {
    const pts = [];
    for (let i = 0; i <= 128; i++) { const a = (i / 128) * Math.PI * 2; pts.push(new THREE.Vector3(Math.cos(a) * r, 0, Math.sin(a) * r)); }
    gridGroup.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), gridMat));
  }
  for (let i = 0; i < 12; i++) {
    const a = (i / 12) * Math.PI * 2, r = Math.ceil(R / 5) * 5;
    gridGroup.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3(Math.cos(a) * r, 0, Math.sin(a) * r)]), gridMat));
  }
  world.add(gridGroup);

  const dropMat = new THREE.LineBasicMaterial({ color: RED, transparent: true, opacity: 0.16 });
  for (const s of st.stars) {
    const [x, y, z] = s.pos;
    const g = new THREE.Group();
    g.position.set(x, y, z);
    const color = new THREE.Color(s.color);
    const size = 0.45 + 0.28 * Math.log10(1 + s.lum * 4);
    const core = sprite(TEX_GLOW, color, 0.9, size);
    const halo = sprite(TEX_RING, RED, 0, size * 2.6);
    const ring = sprite(TEX_RING, RED, 0, size * 4.2);
    const pick = new THREE.Sprite(new THREE.SpriteMaterial({ transparent: true, opacity: 0, depthWrite: false }));
    pick.scale.setScalar(Math.max(1.4, size * 2.2));
    pick.userData.starId = s.id;
    g.add(core, halo, ring, pick);

    const el = document.createElement('div');
    el.className = 'label faint';
    el.textContent = s.name;
    const label = new CSS2DObject(el);
    label.position.set(0, 0, 0);
    g.add(label);
    world.add(g);

    const drop = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(x, y, z), new THREE.Vector3(x, 0, z)]), dropMat);
    const foot = sprite(TEX_DOT, RED, 0.25, 0.18);
    foot.position.set(x, 0, z);
    world.add(drop, foot);
    starObjs.set(s.id, { def: s, g, core, halo, ring, pick, el, label, size, life: 'none', phase: Math.random() * 10 });
  }
  const dist = Math.max(18, R * 2.6);
  camera.position.set(0, dist * 0.42, dist);
  controls.target.set(0, 0, 0);
}

function clearWorld() {
  for (const o of [...world.children]) {
    world.remove(o);
    o.traverse?.((c) => { if (c.isCSS2DObject) c.element.remove(); c.geometry?.dispose?.(); });
  }
  starObjs.clear(); flightObjs.clear(); emissionObjs.clear(); bursts.length = 0;
  events = []; eventCount = 0; SNAP = null; selected = null; dispYear = 0;
  summaries.clear(); feedTop = null; $('feed').innerHTML = '';
  selectedTransit = null; followFlight = null; hoveredFlight = null;
}

function updateStarStates(snap) {
  const civsAt = new Map();
  for (const c of snap.civs) {
    if (!c.alive) continue;
    if (!civsAt.has(c.star)) civsAt.set(c.star, []);
    civsAt.get(c.star).push(c);
  }
  for (const s of snap.stars) {
    const o = starObjs.get(s.id);
    if (!o) continue;
    o.life = s.life; o.settled = s.settled;
    const civs = civsAt.get(s.id) || [];
    o.thinking = civs.some((c) => c.thinking);
    if (s.life === 'sapient') {
      o.el.className = 'label sapient' + (selected === s.id ? ' selected' : '');
      const names = civs.slice(0, 2).map((c) => esc(c.name)).join(' · ') + (civs.length > 2 ? ` +${civs.length - 2}` : '');
      o.el.innerHTML = `${esc(o.def.name)} <b>${names}</b>`;
    } else if (s.life === 'primitive' || s.life === 'ruins') {
      o.el.className = 'label' + (selected === s.id ? ' selected' : '');
      o.el.textContent = o.def.name + (s.life === 'ruins' ? ' — silent' : '');
    } else {
      o.el.className = 'label faint' + (selected === s.id || hovered === s.id ? ' show selected' : '');
      o.el.textContent = o.def.name;
    }
  }
}

/* ------------------------------------------------------------------ flights */

const flightLineMat = new THREE.LineDashedMaterial({ color: RED, transparent: true, opacity: 0.22, dashSize: 0.35, gapSize: 0.35 });
const flightLineSel = new THREE.LineDashedMaterial({ color: RED, transparent: true, opacity: 0.85, dashSize: 0.35, gapSize: 0.2 });
const trailMat = new THREE.LineBasicMaterial({ color: 0xffb3aa, transparent: true, opacity: 0.6, blending: THREE.AdditiveBlending });
const CRAFT_COLOR = { crew: '#ffffff', strike: '#ff2a1f', probe: '#ffc8c0' };
const craftKind = (f) => (!f.decel ? 'strike' : f.crewed ? 'crew' : 'probe');

function starPos(id) { const p = STATIC.stars[id].pos; return new THREE.Vector3(p[0], p[1], p[2]); }

let selectedTransit = null; // { kind: 'object' | 'signal', id }
let hoveredFlight = null;
let followFlight = null;
const isSel = (kind, id) => selectedTransit?.kind === kind && selectedTransit.id === id;

function syncFlights(snap) {
  const live = new Set();
  for (const f of snap.flights) {
    live.add(f.id);
    if (flightObjs.has(f.id)) { flightObjs.get(f.id).f = f; continue; }
    const a = starPos(f.from), b = starPos(f.to);
    const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints([a, b]), flightLineMat);
    line.computeLineDistances();
    const kind = craftKind(f);
    const size = kind === 'crew' ? 0.55 : 0.34;
    const dot = sprite(TEX_DOT, new THREE.Color(CRAFT_COLOR[kind]), 1, size);
    const pick = new THREE.Sprite(new THREE.SpriteMaterial({ transparent: true, opacity: 0, depthWrite: false }));
    pick.scale.setScalar(1.2 / size);
    pick.userData.flightId = f.id;
    dot.add(pick);
    const el = document.createElement('div');
    el.className = 'label craft-label';
    el.textContent = `${f.name} · ${f.owner_name}`;
    const label = new CSS2DObject(el);
    label.visible = false;
    dot.add(label);
    const trail = new THREE.Line(new THREE.BufferGeometry().setFromPoints([a, a.clone()]), trailMat);
    world.add(line, dot, trail);
    flightObjs.set(f.id, { f, a, b, line, dot, trail, pick, label, el });
  }
  for (const [id, o] of flightObjs) {
    if (!live.has(id)) {
      world.remove(o.line, o.dot, o.trail);
      o.el.remove();
      o.line.geometry.dispose(); o.trail.geometry.dispose();
      flightObjs.delete(id);
      if (followFlight === id) followFlight = null;
    }
  }
}

function animateFlights() {
  // hundreds of additive dots, trails and routes wash out the view; fade them as traffic grows
  const crowd = Math.min(1, 30 / Math.max(1, flightObjs.size));
  flightLineMat.opacity = 0.22 * Math.max(0.15, crowd);
  trailMat.opacity = 0.6 * crowd;
  for (const o of flightObjs.values()) {
    const { f, a, b } = o;
    const t = THREE.MathUtils.clamp((dispYear - f.t0) / Math.max(1e-6, f.t1 - f.t0), 0, 1);
    const p = a.clone().lerp(b, t);
    o.dot.position.copy(p);
    const sel = isSel('object', f.id);
    o.dot.material.opacity = sel || hoveredFlight === f.id ? 1 : Math.max(0.12, crowd);
    o.trail.visible = sel || crowd > 0.2;
    o.line.material = sel ? flightLineSel : flightLineMat;
    o.label.visible = sel || hoveredFlight === f.id;
    o.el.classList.toggle('selected', sel);
    const trailLen = Math.min(a.distanceTo(p), 1.6);
    const tail = p.clone().add(a.clone().sub(b).normalize().multiplyScalar(trailLen));
    const arr = o.trail.geometry.attributes.position.array;
    arr.set([tail.x, tail.y, tail.z, p.x, p.y, p.z]);
    o.trail.geometry.attributes.position.needsUpdate = true;
  }
}

/* ------------------------------------------------------------------ emissions (light-speed shells and beams) */

const SHELL_GEO = new THREE.SphereGeometry(1, 64, 32);
function shellMaterial(color) {
  return new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    uniforms: { uColor: { value: new THREE.Color(color) }, uOpacity: { value: 0.0 } },
    vertexShader: `varying vec3 vN; varying vec3 vV;
      void main(){ vec4 mv = modelViewMatrix * vec4(position,1.0); vN = normalize(normalMatrix*normal); vV = normalize(-mv.xyz); gl_Position = projectionMatrix*mv; }`,
    fragmentShader: `uniform vec3 uColor; uniform float uOpacity; varying vec3 vN; varying vec3 vV;
      void main(){ float rim = 1.0 - abs(dot(vN, vV)); float a = pow(rim, 2.6) * uOpacity; gl_FragColor = vec4(uColor * a, a); }`,
  });
}

function syncEmissions(snap) {
  const live = new Set();
  for (const e of snap.emissions) {
    live.add(e.id);
    if (emissionObjs.has(e.id)) { emissionObjs.get(e.id).e = e; continue; }
    const origin = starPos(e.origin);
    if (e.toward === null || e.toward === undefined) {
      const mesh = new THREE.Mesh(SHELL_GEO, shellMaterial(e.kind === 'report' ? '#ff8a7a' : '#ff2a1f'));
      mesh.position.copy(origin);
      mesh.scale.setScalar(0.001);
      world.add(mesh);
      emissionObjs.set(e.id, { e, mesh, origin });
    } else {
      const dest = starPos(e.toward);
      const dir = dest.clone().sub(origin);
      const len = dir.length(); dir.normalize();
      const mat = new THREE.LineBasicMaterial({ color: e.kind === 'report' ? 0xff9a8a : 0xff3a2a, transparent: true, opacity: 0.9, blending: THREE.AdditiveBlending });
      const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints([origin, origin.clone()]), mat);
      const head = sprite(TEX_DOT, e.kind === 'report' ? new THREE.Color('#ff9a8a') : RED, 1, 0.35);
      const pick = new THREE.Sprite(new THREE.SpriteMaterial({ transparent: true, opacity: 0, depthWrite: false }));
      pick.scale.setScalar(1.2 / 0.35);
      pick.userData.emissionId = e.id;
      head.add(pick);
      world.add(line, head);
      emissionObjs.set(e.id, { e, line, head, origin, dir, len });
    }
  }
  for (const [id, o] of emissionObjs) {
    const r = dispYear - o.e.t0;
    const gone = !live.has(id) && (o.mesh ? r - o.e.dur > (STATIC.radius * 2 + 2) : r - Math.max(o.e.dur, 0.5) > o.len);
    if (gone) removeEmission(id, o);
  }
}

function removeEmission(id, o) {
  if (o.mesh) { world.remove(o.mesh); o.mesh.material.dispose(); }
  if (o.line) { world.remove(o.line, o.head); o.line.geometry.dispose(); o.line.material.dispose(); }
  emissionObjs.delete(id);
}

function animateEmissions() {
  const maxR = STATIC ? STATIC.radius * 2 + 2 : 40;
  // additive shells pile up; dim each one as more are in flight so the view never washes out
  let shells = 0;
  for (const o of emissionObjs.values()) if (o.mesh && dispYear > o.e.t0) shells++;
  const crowd = Math.min(1, 6 / Math.max(1, shells));
  for (const [id, o] of emissionObjs) {
    const r = dispYear - o.e.t0;
    if (o.mesh) {
      if (r <= 0) { o.mesh.visible = false; continue; }
      o.mesh.visible = true;
      o.mesh.scale.setScalar(Math.max(0.01, r));
      const fade = Math.max(0, 1 - r / maxR);
      // a selected broadcast stays clearly visible until it leaves the region
      o.mesh.material.uniforms.uOpacity.value = isSel('signal', id) ? Math.max(0.6, 0.95 * fade) : 0.85 * fade * fade * crowd;
      if (r > maxR) removeEmission(id, o);
    } else {
      const head = Math.min(r, o.len);
      const tail = Math.max(0, Math.min(r - Math.max(o.e.dur, 0.6), o.len));
      if (r <= 0 || tail >= o.len) { o.line.visible = o.head.visible = false; if (tail >= o.len) removeEmission(id, o); continue; }
      o.line.visible = o.head.visible = true;
      const sel = isSel('signal', id);
      o.line.material.opacity = sel ? 1 : 0.9;
      o.head.scale.setScalar(sel ? 0.7 : 0.35);
      const a = o.origin.clone().addScaledVector(o.dir, tail), b = o.origin.clone().addScaledVector(o.dir, head);
      o.line.geometry.attributes.position.array.set([a.x, a.y, a.z, b.x, b.y, b.z]);
      o.line.geometry.attributes.position.needsUpdate = true;
      o.head.position.copy(b);
    }
  }
}

/* ------------------------------------------------------------------ bursts (arrivals, impacts, awakenings) */

const BURST_KINDS = { arrival: '#ffc8c0', impact: '#ffffff', settlement: '#ff2a1f', sapience: '#ff2a1f', contact: '#ff2a1f', extinction: '#8a6560', panspermia: '#ff8a7a', technosignature: '#ff2a1f' };
const MAX_BURSTS = 24;
function burst(starId, color) {
  const o = starObjs.get(starId);
  if (!o || bursts.length >= MAX_BURSTS) return;
  const s = sprite(TEX_RING, new THREE.Color(color), 1, 0.2);
  s.position.copy(o.g.position);
  world.add(s);
  bursts.push({ s, t: 0 });
}
function animateBursts(dt) {
  for (let i = bursts.length - 1; i >= 0; i--) {
    const b = bursts[i];
    b.t += dt;
    const k = b.t / 2.4;
    b.s.scale.setScalar(0.3 + k * 5);
    b.s.material.opacity = Math.max(0, 1 - k);
    if (k >= 1) { world.remove(b.s); b.s.material.dispose(); bursts.splice(i, 1); }
  }
}

/* ------------------------------------------------------------------ render loop */

const clock = new THREE.Clock();
function animate() {
  requestAnimationFrame(animate);
  const dt = Math.min(clock.getDelta(), 0.1);
  const t = clock.elapsedTime;
  if (SNAP) {
    const gap = SNAP.year - dispYear;
    if (gap > 0) dispYear += gap * (1 - Math.exp(-dt * (gap > 300 ? 8 : 1.8)));
    if (SNAP.year - dispYear < 0.01) dispYear = SNAP.year;
    $('year').textContent = fmtYear(dispYear);
  }
  for (const o of starObjs.values()) {
    const pulse = REDUCED_MOTION ? 0.5 : 0.5 + 0.5 * Math.sin(t * 1.6 + o.phase);
    if (o.life === 'sapient') {
      o.core.material.opacity = 1;
      o.core.scale.setScalar(o.size * 1.25);
      o.halo.material.opacity = (o.thinking ? 0.55 + 0.4 * pulse : 0.35);
      o.halo.scale.setScalar(o.size * (2.6 + (o.thinking ? 0.4 * pulse : 0)));
      o.ring.material.opacity = o.settled ? 0.25 : 0;
    } else if (o.life === 'primitive') {
      o.core.material.opacity = 0.85;
      o.core.scale.setScalar(o.size);
      o.halo.material.opacity = 0.07 + 0.08 * pulse;
      o.ring.material.opacity = 0;
    } else if (o.life === 'ruins') {
      o.core.material.opacity = 0.55;
      o.halo.material.opacity = 0.08;
      o.halo.material.color.set('#6e5753');
      o.ring.material.opacity = 0;
    } else {
      o.core.material.opacity = 0.5;
      o.core.scale.setScalar(o.size * 0.8);
      o.halo.material.opacity = 0;
      o.ring.material.opacity = 0;
    }
    if (selected === o.def.id) { o.ring.material.opacity = 0.7; o.ring.scale.setScalar(o.size * 4.2 + 0.25 * pulse); }
  }
  animateFlights();
  animateEmissions();
  animateBursts(dt);
  if (followFlight !== null && flightObjs.has(followFlight)) {
    controls.target.lerp(flightObjs.get(followFlight).dot.position, 1 - Math.exp(-dt * 4));
  } else if (focusTarget) {
    controls.target.lerp(focusTarget, 1 - Math.exp(-dt * 4));
    if (controls.target.distanceTo(focusTarget) < 0.01) focusTarget = null;
  }
  controls.update();
  composer.render();
  labelRenderer.render(scene, camera);
  if (frameEvery && performance.now() - lastFrame > frameEvery) {
    lastFrame = performance.now();
    api().save_frame(renderer.domElement.toDataURL('image/png'), document.getElementById('hud').innerText);
  }
}
let frameEvery = 0, lastFrame = 0;
animate();

/* ------------------------------------------------------------------ picking */

const ray = new THREE.Raycaster();
const ndc = new THREE.Vector2();
let downAt = null;
function shownInWorld(obj) {
  for (let o = obj; o; o = o.parent) if (!o.visible) return false;
  return true;
}
function pickAny(ev) {
  if (!STATIC) return null;
  ndc.set((ev.clientX / window.innerWidth) * 2 - 1, -(ev.clientY / window.innerHeight) * 2 + 1);
  ray.setFromCamera(ndc, camera);
  const targets = [...starObjs.values()].map((o) => o.pick);
  for (const o of flightObjs.values()) targets.push(o.pick);
  for (const o of emissionObjs.values()) if (o.head) targets.push(o.head.children[0]);
  const hit = ray.intersectObjects(targets, false).find((h) => shownInWorld(h.object));
  if (!hit) return null;
  const u = hit.object.userData;
  if (u.flightId !== undefined) return { kind: 'object', id: u.flightId };
  if (u.emissionId !== undefined) return { kind: 'signal', id: u.emissionId };
  return { kind: 'star', id: u.starId };
}
renderer.domElement.addEventListener('pointerdown', (e) => { downAt = [e.clientX, e.clientY]; controls.autoRotate = false; $('b-rotate').classList.remove('on'); });
renderer.domElement.addEventListener('pointermove', (e) => {
  const p = pickAny(e);
  const star = p?.kind === 'star' ? p.id : null;
  hoveredFlight = p?.kind === 'object' ? p.id : null;
  renderer.domElement.style.cursor = p ? 'pointer' : 'default';
  if (star !== hovered) {
    hovered = star;
    if (SNAP) updateStarStates(SNAP);
  }
});
renderer.domElement.addEventListener('pointerup', (e) => {
  if (!downAt || Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 4) return;
  const p = pickAny(e);
  if (!p) closeDetail();
  else if (p.kind === 'star') select(p.id);
  else selectTransit(p.kind, p.id);
});

/* ------------------------------------------------------------------ HUD */

function renderPhase(s) {
  const el = $('phase');
  if (s.error) { el.innerHTML = `<span class="pulse">■</span> halted — see error`; return; }
  if (s.replay) {
    const r = s.replay;
    const where = r.ended ? 'end of recording' : `turn ${Math.min(s.tick, r.total)} of ${r.total}`;
    el.innerHTML = `<span style="color:var(--red)">REPLAY</span> <span style="color:var(--ink-3)">· ${where}${s.paused && !r.ended ? ' · paused' : ''}`
      + (r.diverged ? ` · <span style="color:var(--red)">${r.diverged} actions played out differently (rules changed since recording)</span>` : '') + '</span>';
    return;
  }
  if (s.paused && s.phase === 'idle') { el.textContent = 'PAUSED'; return; }
  if (s.phase === 'thinking') {
    const names = s.thinking.map((id) => civById.get(id)?.name).filter(Boolean);
    const awake = s.civs.filter((c) => c.alive).length;
    el.innerHTML = `<span class="pulse">●</span> ${names.length ? `${esc(names.join(', '))} deliberating` : 'minds deliberating'} <span style="color:var(--ink-3)">· ${awake} civilizations · last turn ${s.last_tick_seconds.toFixed(1)}s</span>`;
  } else {
    el.innerHTML = `<span style="color:var(--ink-3)">${s.agent === 'llm' ? esc(s.model) : 'scripted minds'} · turn ${s.tick} · ${s.years_per_tick} yrs/turn</span>`;
  }
}

function renderCivList(s) {
  const living = s.civs.filter((c) => c.alive).sort((a, b) => b.pop - a.pop);
  const dead = s.civs.filter((c) => !c.alive);
  const row = (c) => `<div class="civ-row ${c.alive ? '' : 'dead'}" data-star="${c.star}">
      <i class="tk ${c.thinking ? 'on' : ''}"></i><span class="nm">${esc(c.name)}</span><span class="pp">${c.alive ? fmtPop(c.pop) : '—'}</span></div>`;
  $('civlist').innerHTML = `<div class="section-title">CIVILIZATIONS</div>` + living.map(row).join('') + dead.map(row).join('');
}
$('civlist').addEventListener('click', (e) => { const r = e.target.closest('.civ-row'); if (r) select(+r.dataset.star); });

let feedTop = null;
function renderFeed() {
  const items = events.filter((e) => e.major).slice(-6).reverse();
  const top = items[0] ? `${items[0].tick}:${items[0].text}` : null;
  $('feed').innerHTML = items.length ? `<div class="feed-head">NOW</div>` + items.map((e, i) =>
    `<div class="feed-item k-${e.kind}${i === 0 && top !== feedTop ? ' fresh' : ''}" data-star="${e.stars.at(-1) ?? ''}" style="opacity:${1 - i * 0.13}">
      <span class="y">${fmtYear(e.year)}</span><span>${esc(e.text)}</span></div>`).join('') : '';
  feedTop = top;
}
$('feed').addEventListener('click', (e) => { const it = e.target.closest('.feed-item'); if (it && it.dataset.star !== '') select(+it.dataset.star); });

function renderLog() {
  const all = $('log-all').checked;
  const list = events.filter((e) => all || e.major).slice(-150);
  $('log-items').innerHTML = list.reverse().map((e) =>
    `<li class="k-${e.kind} ${e.major ? 'major' : ''}" data-star="${e.stars.at(-1) ?? ''}"><span class="y">${fmtYear(e.year)}</span><span>${esc(e.text)}</span></li>`).join('');
}
$('log-all').addEventListener('change', renderLog);

/* ------------------------------------------------------------------ in space: signals and objects in transit */

let tab = 'record';
function setTab(t) {
  tab = t;
  for (const [id, name] of [['tab-record', 'record'], ['tab-space', 'space']]) {
    $(id).classList.toggle('on', t === name);
    $(id).setAttribute('aria-selected', String(t === name));
  }
  $('log-items').classList.toggle('hidden', t !== 'record');
  $('log-all-wrap').classList.toggle('hidden', t !== 'record');
  $('space-items').classList.toggle('hidden', t !== 'space');
  if (SNAP) renderSpace(SNAP);
}
$('tab-record').addEventListener('click', () => setTab('record'));
$('tab-space').addEventListener('click', () => setTab('space'));

const starName = (id) => STATIC?.stars[id]?.name ?? `star ${id}`;
const fmtW = (w) => { const u = ['W', 'kW', 'MW', 'GW', 'TW', 'PW', 'EW']; let i = 0; while (w >= 1000 && i < u.length - 1) { w /= 1000; i++; } return `${w.toPrecision(3)} ${u[i]}`; };

function renderSpace(snap) {
  const year = snap.year;
  const sigs = snap.emissions.filter((e) => year - e.t0 >= 0);
  $('space-count').textContent = String(snap.flights.length + sigs.length);
  if (tab !== 'space') return;
  const rows = [];
  for (const f of snap.flights) {
    const kind = craftKind(f);
    rows.push({ t: f.t0, html: `<li class="${isSel('object', f.id) ? 'sel' : ''}" data-kind="object" data-id="${f.id}">
      <i class="glyph craft ${kind === 'probe' ? '' : kind}"></i>
      <span><b>${esc(f.name)}</b> <span class="dim">${esc(f.owner_name)}</span>${f.inscribed ? ' <span class="dim">· inscribed</span>' : ''}<br>
      <span class="dim">${esc(starName(f.from))} → ${esc(starName(f.to))} · ${f.speed.toPrecision(2)}c · ${kind === 'strike' ? 'impact' : 'arrives'} ${fmtYear(f.t1)}</span></span></li>` });
  }
  for (const e of sigs) {
    const where = e.toward === null || e.toward === undefined ? 'broadcast' : `beam → ${esc(starName(e.toward))}`;
    rows.push({ t: e.t0, html: `<li class="${isSel('signal', e.id) ? 'sel' : ''}" data-kind="signal" data-id="${e.id}">
      <i class="glyph shell ${e.kind === 'report' ? 'report' : ''}"></i>
      <span><b>${e.kind === 'report' ? 'report' : 'signal'}</b> <span class="dim">${esc(e.sender)} · ${esc(starName(e.origin))} · ${where} · ${fmtW(e.power)}</span><br>
      <span class="msg">${esc(e.preview) || '<span class="dim">(no message)</span>'}</span></span></li>` });
  }
  rows.sort((a, b) => b.t - a.t);
  const shown = rows.slice(0, 150);
  $('space-items').innerHTML = shown.length ? shown.map((r) => r.html).join('') + (rows.length > shown.length ? `<li class="empty">${rows.length - shown.length} older items not shown</li>` : '') : `<li class="empty">Nothing in transit yet. Signals and launched objects appear here.</li>`;
}
$('space-items').addEventListener('click', (e) => {
  const li = e.target.closest('li[data-kind]');
  if (li) selectTransit(li.dataset.kind, +li.dataset.id);
});
$('log-items').addEventListener('click', (e) => { const li = e.target.closest('li'); if (li && li.dataset.star !== '') select(+li.dataset.star); });

/* ------------------------------------------------------------------ detail panel */

async function select(id) {
  selected = id;
  selectedTransit = null; followFlight = null;
  focusTarget = starObjs.get(id)?.g.position.clone() ?? null;
  if (SNAP) updateStarStates(SNAP);
  $('detail').classList.remove('hidden');
  await refreshDetail();
}
async function selectTransit(kind, id) {
  selected = null;
  selectedTransit = { kind, id };
  followFlight = kind === 'object' ? id : null;
  if (kind === 'signal') {
    const em = SNAP?.emissions.find((e) => e.id === id);
    if (em) focusTarget = starPos(em.origin);
  }
  if (SNAP) { updateStarStates(SNAP); renderSpace(SNAP); }
  $('detail').classList.remove('hidden');
  $('detail').scrollTop = 0;
  await refreshDetail();
}
function closeDetail() {
  selected = null;
  selectedTransit = null; followFlight = null;
  $('detail').classList.add('hidden');
  if (SNAP) { updateStarStates(SNAP); renderSpace(SNAP); }
}
$('detail-close').addEventListener('click', closeDetail);
$('detail-body').addEventListener('click', (e) => {
  const a = e.target.closest('[data-goto-star]');
  if (a) select(+a.dataset.gotoStar);
  const b = e.target.closest('[data-summarize]');
  if (b && !b.disabled) requestSummary(+b.dataset.summarize);
});

let detailOpenState = {};
async function refreshDetail() {
  if (selected === null && !selectedTransit) return;
  let d, html;
  if (selectedTransit) {
    const want = selectedTransit;
    d = await (want.kind === 'object' ? api().flight(want.id) : api().emission(want.id));
    if (selectedTransit !== want) return;
    html = d ? (d.kind === 'object' ? renderObject(d) : renderSignal(d)) : `<h2>Gone</h2><div class="sub">It is no longer in space.</div>`;
  } else {
    d = await api().star(selected);
    if (!d || d.id !== selected) return;
    html = renderStar(d);
  }
  // keep <details> open/closed across refreshes
  document.querySelectorAll('#detail-body details[data-k]').forEach((el) => { detailOpenState[el.dataset.k] = el.open; });
  const body = $('detail-body');
  const scroll = $('detail').scrollTop;
  body.innerHTML = html;
  document.querySelectorAll('#detail-body details[data-k]').forEach((el) => { if (detailOpenState[el.dataset.k] !== undefined) el.open = detailOpenState[el.dataset.k]; });
  $('detail').scrollTop = scroll;
}

const kv = (obj) => `<dl class="kv">${Object.entries(obj).map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join('')}</dl>`;

function renderStar(d) {
  const w = d.world;
  let h = `<h2>${esc(d.name)}</h2>
    <div class="sub">${esc(d.spectral)}-type star · ${d.lum.toFixed(2)} L☉ · ${d.pos.map((v) => v.toFixed(1)).join(', ')} ly</div>
    <h4>World</h4>${kv({ biosphere: w.complexity === null ? 'none' : `complexity ${w.complexity}`, biomass: w.biomass, 'open habitat': w.capacity, ...w.deposits })}`;
  if (d.visitors.length) h += `<h4>Objects that came here</h4><ul class="mem">${d.visitors.map((v) => `<li>${esc(v)}</li>`).join('')}</ul>`;
  for (const c of d.civs) h += renderCiv(c);
  return h;
}

const starLink = (name, id) => (id === null || id === undefined ? esc(name) : `<a class="goto" data-goto-star="${id}">${esc(name)}</a>`);

function renderObject(d) {
  const pct = (d.progress * 100).toFixed(d.progress < 0.01 ? 2 : 1);
  let h = `<h2>${esc(d.name)}</h2>
    <div class="sub">object #${d.id} of the ${esc(d.owner)} · ${esc(d.status === 'inflight' ? 'in flight' : d.status)}</div>
    <h4>Voyage</h4>
    <div class="route">${starLink(d.from, d.owner_star)} <span>→</span> ${starLink(d.to, d.to_id)} <small>${d.distance_ly} ly</small></div>
    <div class="bar"><i style="width:${Math.min(100, d.progress * 100)}%"></i></div>
    <div class="sub">${pct}% · launched ${fmtYear(d.launched)} · ${d.status === 'inflight' ? `arrives ~${fmtYear(d.arrives)}` : d.status === 'destroyed' ? `struck ~${fmtYear(d.arrives)}` : `arrived ~${fmtYear(d.arrives)}`}</div>
    <h4>Vessel</h4>${kv(d.facts)}`;
  if (Object.keys(d.composition).length) h += `<h4>Carrying</h4>${kv(d.composition)}`;
  if (d.inscription) h += `<h4>Inscription</h4><div class="thought">${esc(d.inscription)}</div>`;
  return h;
}

function renderSignal(d) {
  const place = (r) => `<li>${starLink(r.star, r.id)} <span class="dim">${r.ly} ly · ${fmtYear(r.year)}</span></li>`;
  let h = `<h2>${d.type === 'report' ? 'Probe report' : 'Signal'}</h2>
    <div class="sub">${d.type === 'report' ? 'telemetry for' : 'sent by'} the ${esc(d.sender)} from ${starLink(d.origin, d.origin_id)}</div>
    <h4>Transmission</h4>${kv(d.facts)}
    <h4>Message</h4><div class="thought">${esc(d.message) || '<span class="dim">(no message)</span>'}</div>`;
  h += `<h4>Decoded by</h4>` + (d.heard_by.length
    ? `<ul class="mem">${d.heard_by.map((x) => `<li>${esc(x.civ)} <span class="dim">${fmtYear(x.year)} · ${Math.round(x.fidelity * 100)}% legible</span></li>`).join('')}</ul>`
    : `<div class="sub">no one yet</div>`);
  if (d.reached.length) h += `<h4>Has reached (${d.reached.length})</h4><ul class="mem">${d.reached.map(place).join('')}</ul>`;
  if (d.pending.length) h += `<h4>Still travelling to</h4><ul class="mem">${d.pending.map(place).join('')}</ul>`;
  return h;
}

const summaries = new Map(); // civ id -> { text, year, source, pending }

async function requestSummary(cid) {
  summaries.set(cid, { ...(summaries.get(cid) || {}), pending: true });
  refreshDetail();
  try {
    const r = await api().summarize(cid);
    summaries.set(cid, r ? { ...r, pending: false } : { pending: false, text: 'No record.', source: 'records' });
  } catch (e) {
    summaries.set(cid, { pending: false, text: `Could not summarize: ${e}`, source: 'error' });
  }
  refreshDetail();
}

function renderSummary(c) {
  const s = summaries.get(c.id);
  const label = s?.text ? 'Rewrite summary' : 'Summarize recent history';
  let h = `<div class="summary-box"><button class="btn small" data-summarize="${c.id}" ${s?.pending ? 'disabled' : ''}>${s?.pending ? 'Writing…' : label}</button>`;
  if (s?.text) h += `<p class="summary">${esc(s.text)}</p><div class="sub">as of year ${fmtYear(s.year)} · ${s.source === 'model' ? 'written by the model' : 'from the records'}</div>`;
  return h + '</div>';
}

function renderCiv(c) {
  const lt = c.last_turn || {};
  const thoughts = (lt.thoughts || []).filter((t) => t && t !== '(scripted policy)');
  const acts = lt.actions || [];
  const labor = Object.entries(c.labor).map(([k, v]) => `<div><span>${esc(k.replace('extract_', 'mine '))}</span> ${(v * 100).toFixed(0)}%<div class="bar"><i style="width:${Math.min(100, v * 100)}%"></i></div></div>`).join('');
  const skills = Object.entries(c.skills).map(([k, v]) => `<div><span>${esc(k.replace('extract_', 'mine '))}</span> ${v < 1 ? (v * 100).toPrecision(3) + '%' : '×' + v.toPrecision(3)}</div>`).join('');
  let h = `<h3>${esc(c.name)} <small>${c.alive ? esc(c.population) : `extinct ${fmtYear(c.death)}`}</small></h3>
    <p class="species">${esc(c.species)}${c.parent ? ` Settlers from the ${esc(c.parent)}.` : ''}</p>${renderSummary(c)}`;
  if (lt.year !== undefined) {
    h += `<h4>Year ${fmtYear(lt.year)} — their deliberation${lt.model ? ` <span class="dim">· ${esc(lt.model)}${lt.routine ? ' (routine)' : ''}</span>` : ''}</h4>`;
    h += thoughts.length ? thoughts.slice(0, 4).map((t) => `<div class="thought">${esc(t)}</div>`).join('') : `<div class="sub">${lt.error ? esc(lt.error) : 'no words'}</div>`;
    if (acts.length) h += `<ul class="acts">${acts.map((a) => `<li class="${a.ok ? '' : 'fail'}"><b>${esc(a.verb)}</b> ${a.ok ? '' : '✗ '}${esc(a.result.slice(0, 220))}</li>`).join('')}</ul>`;
  }
  h += `<h4>State</h4>${kv({ population: c.population, room: c.capacity, fed: `${c.fed}×`, 'energy reserve': c.energy_reserve, 'energy income': c.energy_income, 'radio leakage': c.leak, ...c.installed })}`;
  h += `<h4>Labor</h4><div class="skills">${labor || '<div class="sub">idle</div>'}</div>`;
  h += `<h4>Stock</h4>${kv(c.stocks)}`;
  if (c.objects.length) h += `<h4>Objects</h4><ul class="mem">${c.objects.map((o) => `<li>${esc(o)}</li>`).join('')}</ul>`;
  if (c.knows.technosignatures.length || c.knows.biosignatures.length)
    h += `<h4>Has detected</h4>${kv({ 'artificial radiation': c.knows.technosignatures.join(', ') || '—', 'living worlds': c.knows.biosignatures.join(', ') || '—' })}`;
  h += `<details data-k="skills-${c.id}"><summary>Skills</summary><div class="skills">${skills}</div></details>`;
  h += `<details data-k="mem-${c.id}"><summary>Notes (${c.memory.length})</summary><ul class="mem">${c.memory.slice().reverse().map((m) => `<li>${esc(m)}</li>`).join('')}</ul></details>`;
  if ((lt.news || []).length) h += `<details data-k="news-${c.id}"><summary>What reached them (${lt.news.length})</summary><ul class="mem news">${lt.news.map((m) => `<li>${esc(m)}</li>`).join('')}</ul></details>`;
  if (c.history.length > 1) h += `<details data-k="hist-${c.id}"><summary>Earlier turns</summary>${c.history.slice(1).map((t) => `<h4>Year ${fmtYear(t.year)}</h4>${t.thoughts.filter((x) => x !== '(scripted policy)').map((x) => `<div class="thought">${esc(x)}</div>`).join('')}<ul class="acts">${t.actions.map((a) => `<li>${esc(a)}</li>`).join('')}</ul>`).join('')}</details>`;
  return h;
}

/* ------------------------------------------------------------------ polling */

let polling = null, busy = false, lastDetail = 0;
async function poll() {
  if (busy) return;
  busy = true;
  try {
    const s = await api().snapshot(eventCount);
    if (!s) return;
    const fresh = s.events;
    eventCount = s.event_count;
    if (fresh.length) {
      events.push(...fresh);
      if (events.length > 2000) events = events.slice(-1500);
      for (const e of fresh.slice(-40)) if (e.major && BURST_KINDS[e.kind] && e.stars.length) burst(e.stars.at(-1), BURST_KINDS[e.kind]);
      renderLog();
      renderFeed();
    }
    const newTick = !SNAP || s.tick !== SNAP.tick;
    SNAP = s;
    civById.clear(); for (const c of s.civs) civById.set(c.id, c);
    updateStarStates(s);
    syncFlights(s);
    syncEmissions(s);
    renderSpace(s);
    renderPhase(s);
    if (s.mem_pct != null) { $('mem').textContent = `${Math.round(s.mem_pct)}%`; $('mem').classList.toggle('hot', s.mem_pct >= 85); }
    renderCivList(s);
    $('b-play').textContent = s.paused ? '▶' : '❚❚';
    $('b-play').classList.toggle('on', s.paused);
    if (document.activeElement !== $('b-years')) $('b-years').value = s.years_per_tick;
    const err = $('error');
    if (s.error) { err.textContent = s.error; err.classList.remove('hidden'); } else err.classList.add('hidden');
    if ((selected !== null || selectedTransit) && (newTick || performance.now() - lastDetail > 2500)) { lastDetail = performance.now(); refreshDetail(); }
  } catch (e) {
    report(e?.stack || e);
  } finally {
    busy = false;
  }
}

/* ------------------------------------------------------------------ setup */

function mixText() {
  const a = +$('f-sapient').value, b = +$('f-primitive').value, c = +$('f-none').value, t = a + b + c || 1;
  $('o-mix').textContent = `${Math.round(100 * a / t)} / ${Math.round(100 * b / t)} / ${Math.round(100 * c / t)} %`;
}
['f-sapient', 'f-primitive', 'f-none'].forEach((id) => $(id).addEventListener('input', mixText));
$('f-stars').addEventListener('input', () => { $('o-stars').textContent = $('f-stars').value; });
let DEFAULTS = null;
function fillModels() {
  const engine = $('f-agent').value;
  const note = $('setup-note');
  $('f-model').disabled = engine === 'mock';
  note.classList.remove('warn');
  if (!DEFAULTS) return;
  let models = [], current = '';
  if (engine === 'mlx') {
    models = DEFAULTS.mlx_models.length ? DEFAULTS.mlx_models : [DEFAULTS.mlx_model];
    current = DEFAULTS.mlx_model;
    note.textContent = DEFAULTS.mlx_models.includes(DEFAULTS.mlx_model)
      ? 'Runs inside this app on Apple silicon. Each civilization is one mind.'
      : 'The model downloads from Hugging Face on first use (~3 GB).';
  } else if (engine === 'ollama') {
    models = DEFAULTS.models.length ? DEFAULTS.models : [DEFAULTS.model];
    current = DEFAULTS.model;
    if (!DEFAULTS.models.length) { note.textContent = 'Ollama is not reachable. Start it, or choose MLX or scripted minds.'; note.classList.add('warn'); }
    else note.textContent = `${DEFAULTS.models.length} Ollama model${DEFAULTS.models.length > 1 ? 's' : ''} found. Each civilization is one mind.`;
  } else {
    note.textContent = 'Scripted minds follow a fixed policy. No model runs.';
  }
  $('f-model').innerHTML = models.map((m) => `<option ${m === current ? 'selected' : ''}>${esc(m)}</option>`).join('');
}
$('f-agent').addEventListener('change', fillModels);

async function initSetup() {
  const d = await api().defaults();
  $('f-stars').value = d.n_stars; $('o-stars').textContent = d.n_stars;
  $('f-years').value = d.years_per_tick;
  $('f-conc').value = d.concurrency;
  $('f-every').value = d.decide_every;
  DEFAULTS = d;
  const runs = d.runs || [];
  $('replay-pick').classList.toggle('hidden', !runs.length);
  $('f-run').innerHTML = runs.map((r) => `<option value="${esc(r.dir)}">${esc(r.name)} · ${r.stars} stars · ${r.ticks} turns · ${r.years.toLocaleString('en-US')} yrs${r.agent === 'mock' ? ' · scripted' : ''}</option>`).join('');
  $('f-agent').value = d.agent === 'mock' ? 'mock' : d.backend;
  if (d.seed !== null) $('f-seed').value = d.seed;
  fillModels();
  mixText();
  frameEvery = d.frame_every || 0;
  if (d.replay) startReplay(d.replay);
  else if (d.autostart) { d.autostart = false; $('begin').click(); }
}

$('begin').addEventListener('click', async () => {
  $('begin').disabled = true;
  try {
    const cfg = {
      n_stars: +$('f-stars').value,
      mix: { sapient: +$('f-sapient').value, primitive: +$('f-primitive').value, none: +$('f-none').value },
      years_per_tick: +$('f-years').value || 10,
      seed: $('f-seed').value.trim() === '' ? null : +$('f-seed').value,
      agent: $('f-agent').value === 'mock' ? 'mock' : 'llm',
      ...($('f-agent').value === 'mlx' ? { backend: 'mlx', mlx_model: $('f-model').value } : {}),
      ...($('f-agent').value === 'ollama' ? { backend: 'ollama', model: $('f-model').value } : {}),
      concurrency: +$('f-conc').value || 1,
      decide_every: +$('f-every').value || 1,
    };
    enterWorld(await api().start(cfg), false);
  } finally {
    $('begin').disabled = false;
  }
});

function enterWorld(st, replay) {
  buildWorld(st);
  $('years-wrap').classList.toggle('hidden', replay);
  $('speed-wrap').classList.toggle('hidden', !replay);
  $('setup').classList.add('hidden');
  $('hud').classList.remove('hidden');
  renderLog();
  polling = setInterval(poll, 450);
  poll();
}
async function startReplay(dir) {
  $('b-replay').disabled = true;
  try {
    enterWorld(await api().start_replay(dir), true);
    api().set_replay_speed(+$('b-speed').value);
  } finally {
    $('b-replay').disabled = false;
  }
}
$('b-replay').addEventListener('click', () => { if ($('f-run').value) startReplay($('f-run').value); });
$('b-speed').addEventListener('change', () => api().set_replay_speed(+$('b-speed').value));

/* ------------------------------------------------------------------ controls */

$('b-play').addEventListener('click', () => (SNAP?.paused ? api().resume() : api().pause()));
$('b-step').addEventListener('click', () => { api().pause(); api().step(); });
$('b-years').addEventListener('change', () => api().set_years_per_tick(+$('b-years').value || 10));
$('b-rotate').addEventListener('click', () => { controls.autoRotate = !controls.autoRotate; $('b-rotate').classList.toggle('on', controls.autoRotate); });
$('b-rotate').classList.toggle('on', controls.autoRotate);
$('b-new').addEventListener('click', async () => {
  await api().stop();
  clearInterval(polling);
  clearWorld();
  closeDetail();
  $('hud').classList.add('hidden');
  $('setup').classList.remove('hidden');
  initSetup();
});
window.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT' || !SNAP) return;
  if (e.code === 'Space') { e.preventDefault(); $('b-play').click(); }
  if (e.key === 'r' || e.key === 'R') $('b-rotate').click();
  if (e.key === 'Escape') closeDetail();
  if (e.key === 'n' || e.key === 'N') $('b-step').click();
});

let setupStarted = false;
function boot() { if (setupStarted) return; setupStarted = true; initSetup().catch((e) => report(e?.stack || e)); }
if (typeof window.pywebview?.api?.defaults === 'function') boot();
else window.addEventListener('pywebviewready', boot);
