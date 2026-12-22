// The living figure of the notebook. A line drawn across it parts it, and each
// piece grows whole again. The rule runs here, on worker threads, because numpy
// in the browser is too slow for it: Rule and Body are the twins of `step` in
// ki.py, and tests/test_ki.py checks that both give the same numbers.
// The drawing is read, at the size of the screen, at the place each cell
// believes it has.

// --- the rule -------------------------------------------------------------------

export class Rule {
  constructor(meta, flat) {
    const {c, hidden} = meta, i = 3 * c;
    this.c = c; this.n = hidden; this.i = i;
    this.w1 = Float64Array.from(flat.subarray(0, i * hidden));  // doubles: no conversions in the loops
    this.b1 = Float64Array.from(flat.subarray(i * hidden, i * hidden + hidden));
    this.w2 = new Float64Array((hidden + 1) * c); this.w2.set(flat.subarray(i * hidden + hidden));
    this.h = new Float64Array(hidden + 1); this.x = new Float64Array(i); this.y = new Float64Array(c); this.on = new Int32Array(hidden + 4);
  }
  // ds of the cell at (row, col), added into out at o
  cell(s, H, W, r, q, out, o) {
    const c = this.c, n = this.n, x = this.x, h = this.h, w1 = this.w1, w2 = this.w2, y = this.y;
    const up = r > 0, dn = r < H - 1, lf = q > 0, rt = q < W - 1, p = (r * W + q) * c, R = W * c;
    for (let k = 0; k < c; k++) {
      const a = up && lf ? s[p - R - c + k] : 0, b = up ? s[p - R + k] : 0, d = up && rt ? s[p - R + c + k] : 0;
      const e = lf ? s[p - c + k] : 0, f = rt ? s[p + c + k] : 0;
      const g = dn && lf ? s[p + R - c + k] : 0, u = dn ? s[p + R + k] : 0, v = dn && rt ? s[p + R + c + k] : 0;
      x[k] = s[p + k];
      x[c + k] = (d - a + 2 * (f - e) + v - g) / 8;
      x[2 * c + k] = (g - a + 2 * (u - b) + v - d) / 8;
    }
    h.set(this.b1);
    // eight inputs, then four hidden, at a time: far fewer trips to memory
    for (let i = 0, j = 0; i < this.i; i += 8, j += 8 * n) {
      const a = x[i], b = x[i + 1], d = x[i + 2], e = x[i + 3], f = x[i + 4], g = x[i + 5], u = x[i + 6], v = x[i + 7];
      const jb = j + n, jd = jb + n, je = jd + n, jf = je + n, jg = jf + n, ju = jg + n, jv = ju + n;
      for (let k = 0; k < n; k++)
        h[k] += a * w1[j + k] + b * w1[jb + k] + d * w1[jd + k] + e * w1[je + k] + f * w1[jf + k] + g * w1[jg + k] + u * w1[ju + k] + v * w1[jv + k];
    }
    let m = 0; const on = this.on;
    for (let i = 0; i < n; i++) if (h[i] > 0) on[m++] = i;
    while (m % 4) on[m++] = n;  // a hidden unit that is always zero
    for (let q = 0; q < m; q += 4) {
      const i = on[q], a = on[q + 1], b = on[q + 2], d = on[q + 3], hi = h[i], ha = h[a], hb = h[b], hd = h[d];
      const ji = i * c, ja = a * c, jb = b * c, jd = d * c;
      for (let k = 0; k < c; k++) y[k] += hi * w2[ji + k] + ha * w2[ja + k] + hb * w2[jb + k] + hd * w2[jd + k];
    }
    for (let k = 0; k < c; k++) { out[o + k] += y[k]; y[k] = 0; }
  }
}

export class Body {
  constructor(meta, rule, state, chance = 1) {
    this.m = meta; this.rule = rule; this.H = meta.gh; this.W = meta.gw; this.chance = chance >>> 0;
    const n = this.H * this.W;
    this.s = state || new Float32Array(n * meta.c);
    this.next = new Float32Array(n * meta.c);
    this.pre = new Uint8Array(n); this.post = new Uint8Array(n); this.near = new Uint8Array(n);
    this.born = new Float32Array(n).fill(-1e4); this.t = 0;
  }
  random() {  // mulberry32: the same seed, the same growth
    let t = this.chance = (this.chance + 0x6D2B79F5) >>> 0;
    t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  static seed(meta, rule, chance) {
    const b = new Body(meta, rule, null, chance), p = (meta.seed[0] * b.W + meta.seed[1]) * meta.c;
    for (let k = 0; k < meta.c; k++) b.s[p + k] = 1;
    b.s[p] = b.s[p + 2] = 0; b.born.fill(1e6);
    return b;
  }
  living(s, out) {  // a 3x3 neighbour above 0.1
    const {H, W} = this, c = this.m.c; out.fill(0);
    for (let r = 0, i = 0; r < H; r++) for (let q = 0; q < W; q++, i++) if (s[i * c + 1] > 0.1)
      for (let a = Math.max(r - 1, 0); a <= Math.min(r + 1, H - 1); a++)
        for (let b = Math.max(q - 1, 0); b <= Math.min(q + 1, W - 1); b++) out[a * W + b] = 1;
  }
  spread(a, out) {
    const {H, W} = this; out.fill(0);
    for (let r = 0, i = 0; r < H; r++) for (let q = 0; q < W; q++, i++) if (a[i])
      for (let u = Math.max(r - 1, 0); u <= Math.min(r + 1, H - 1); u++)
        for (let v = Math.max(q - 1, 0); v <= Math.min(q + 1, W - 1); v++) out[u * W + v] = 1;
  }
  step(mask) {
    const {H, W, s, next, pre, post, near, born} = this, c = this.m.c, fire = this.m.fire;
    this.living(s, pre); next.set(s);
    this.spread(pre, near);  // the dead cells at the border fire too: they may keep a neighbour alive
    for (let r = 0, i = 0; r < H; r++) for (let q = 0; q < W; q++, i++)
      if (near[i] && (mask ? mask[i] : this.random() < fire)) this.rule.cell(s, H, W, r, q, next, i * c);
    this.living(next, post); this.t++;
    let n = 0;
    for (let i = 0; i < H * W; i++) {
      if (!(pre[i] && post[i])) for (let k = 0; k < c; k++) next[i * c + k] = 0;
      if (next[i * c + 1] > 0.5) { n++; if (born[i] > 1e5) born[i] = this.t; } else born[i] = 1e6;
    }
    this.cells = n; this.s = next; this.next = s;
  }
}

// --- the drawing ----------------------------------------------------------------

const VS = `#version 300 es
in vec2 p; uniform vec4 box; uniform vec2 res; out vec2 px;
void main(){ px = box.xy + (p*.5+.5)*box.zw; vec2 q = px/res*2.-1.; gl_Position = vec4(q.x,-q.y,0,1); }`;
const FS = `#version 300 es
precision highp float; precision highp sampler2D;
in vec2 px; out vec4 o;
uniform sampler2D F, A, B; uniform vec2 G, at; uniform float sc, K, span, gap, fade, swap; uniform vec3 paper, ink, gold;
vec4 w4(float t){ return vec4(((-.5*t+1.)*t-.5)*t, (1.5*t-2.5)*t*t+1., ((-1.5*t+2.)*t+.5)*t, (.5*t-.5)*t*t); }
vec4 field(vec2 u){ vec2 b = floor(u-.5), t = u-.5-b; vec4 X=w4(t.x), Y=w4(t.y), s=vec4(0.); ivec2 m=ivec2(G)-1;
  for(int j=0;j<4;j++) for(int i=0;i<4;i++) { vec4 c = texelFetch(F, clamp(ivec2(b)+ivec2(i-1,j-1), ivec2(0), m), 0); if (c.z > 1.5) c.z -= 2.; s += X[i]*Y[j]*c; } return s; }
void main(){
  vec2 x = (px-at)/sc, u = x+G*.5;
  if (any(lessThan(u,vec2(0.)))||any(greaterThan(u,G))) discard;
  vec4 v = field(u); float foot = K/sc;
  vec2 a = clamp((mix(texture(A,(u+v.xy)/G).rg, texture(B,(u+v.xy)/G).rg, swap)-.5)*2.*span/foot+.5, 0., 1.);
  float ink_ = a.r, bod = a.g, m = (v.z-.5)*2., live = clamp(m*sc+.5,0.,1.), heat = clamp(v.w,0.,1.);
  float wide = min(max(.1,1.6/sc),.35), rim = clamp((wide-m)*sc+.5,0.,1.)*live;
  ink_ = max(ink_, rim*step(.5,bod));
  if (gap > 0.) {
    vec2 c = floor(u)+.5; float hs = .5-gap, r = .2*hs; vec2 d = abs(u-c)-hs+r;
    float e = r-length(max(d,0.))-max(min(max(d.x,d.y),0.),-9.), g = min(gap/.05,1.);
    if (gap > .02) { live = step(1.5, texelFetch(F, ivec2(c), 0).z); ink_ = a.r; }
    float tr = clamp((max(.01,1.2/sc)-e)*sc+.5,0.,1.)*g*.4; ink_ = max(ink_, tr);
    float b = smoothstep(.35,.85,heat); ink_ += (1.-ink_)*b*g; bod += (1.-bod)*g;
    float t = clamp(e*sc+.5,0.,1.); live *= gap > .02 ? t : 1.+(t-1.)*gap/.02;
  }
  float A_ = live*bod*fade, I = ink_*A_, H = I*heat;
  o = vec4(paper*(A_-I)+ink*(I-H)+gold*H, A_);
}`;
const hex = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16) / 255);
const PAPER = "#f4f0e8", GOLD = "#c39a3e";

// Who goes where: places `to` in the order of the pieces standing `at`, swapped
// until no swap makes the ways shorter, so that pieces do not cross.
export function settle(at, to) {
  const p = to.slice(), d = (a, b) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2;
  for (let again = true; again;) {
    again = false;
    for (let i = 0; i < p.length; i++) for (let j = i + 1; j < p.length; j++)
      if (d(at[i], p[j]) + d(at[j], p[i]) < d(at[i], p[i]) + d(at[j], p[j]) - 1e-6) { [p[i], p[j]] = [p[j], p[i]]; again = true; }
  }
  return p;
}

export const LIFE = {
  growing: 34, idle: 5,  // steps a second while a piece grows, and once it is whole
  settle: 290, sprout: 420,  // steps before a cut piece, or a single cell, counts as whole
  most: 9, least: 60,  // figures on the page at once; cells a scrap needs to be kept
  gold: 45,  // steps in which a newborn cell loses most of its gold
  follow: 0.35,  // how fast the drawing follows a cell that changes its mind
  open: 0.1,  // space around an open cell, each side, in cells
  threads: 4,
};

// Smoothed fields of a body, one texel a cell: how far the cell is from the place
// it believes it has (x, y), whether it lives (plus 2 for the living cells
// themselves), how new it is.
export function fields(body, d, has, k, gold) {
  const {s, born, t, H, W} = body, C = body.m.c, N = H * W, out = new Float32Array(N * 4), age = new Float32Array(N);
  for (let r = 0, i = 0; r < H; r++) for (let q = 0; q < W; q++, i++) {
    const on = s[i * C + 1] > 0.5;
    if (on) {
      const u = s[i * C] * H / 2 - (q + 0.5 - W / 2), v = s[i * C + 2] * H / 2 - (r + 0.5 - H / 2), a = has[i] ? k : 1;
      d[2 * i] += (u - d[2 * i]) * a; d[2 * i + 1] += (v - d[2 * i + 1]) * a; age[i] = Math.exp(-(t - born[i]) / gold);
    }
    has[i] = on ? 1 : 0;
  }
  const g = [0, 1, 2].map(i => Math.exp(-i * i / 1.125)), sum = g[0] + 2 * g[1] + 2 * g[2];
  for (let r = 0, i = 0; r < H; r++) for (let q = 0; q < W; q++, i++) {
    let a = 0, u = 0, v = 0, h = 0;
    for (let y = Math.max(r - 2, 0); y <= Math.min(r + 2, H - 1); y++) for (let x = Math.max(q - 2, 0); x <= Math.min(q + 2, W - 1); x++) {
      const p = y * W + x; if (!has[p]) continue;
      const w = g[Math.abs(y - r)] * g[Math.abs(x - q)]; a += w; u += w * d[2 * p]; v += w * d[2 * p + 1]; h += w * age[p];
    }
    const w = 1 / Math.max(a, 1e-3);
    out[4 * i] = u * w; out[4 * i + 1] = v * w; out[4 * i + 2] = a / (sum * sum) + (has[i] ? 2 : 0); out[4 * i + 3] = h * w;
  }
  return out;
}

// --- threads --------------------------------------------------------------------

// Runs in a worker: takes a body's arrays, lives a few steps, hands them back.
export function worker(self) {
  const rules = {};
  self.onmessage = ({data: j}) => {
    if (j.rule) { rules[j.name] = {meta: j.meta, rule: new Rule(j.meta, j.rule)}; return; }
    const R = rules[j.name], b = R.body || (R.body = new Body(R.meta, R.rule));
    b.s = j.s; b.born = j.born; b.t = j.t; b.chance = j.chance;
    for (let i = 0; i < j.steps; i++) b.step();
    const f = fields(b, j.d, j.has, j.follow, j.gold);
    self.postMessage({id: j.id, s: b.s, born: b.born, t: b.t, chance: b.chance, cells: b.cells, d: j.d, has: j.has, f},
      [b.s.buffer, b.born.buffer, j.d.buffer, j.has.buffer, f.buffer]);
  };
}

class Threads {  // one pool for every figure of the page
  constructor() {
    this.jobs = new Map(); this.id = 0; this.known = new Set(); this.w = []; this.load = [];
    const src = `${Rule}\n${Body}\n${fields}\n(${worker})(self);`;
    const n = Math.max(1, Math.min(LIFE.threads, (navigator.hardwareConcurrency || 2) - 1));
    try {
      const url = URL.createObjectURL(new Blob([src], {type: "text/javascript"}));
      for (let i = 0; i < n; i++) { this.w.push(new Worker(url)); this.load.push(0); }
    } catch (e) {  // no workers here: the page itself does the work
      const me = {postMessage: m => this.done(m, 0)}; worker(me);
      this.w = [{postMessage: m => setTimeout(() => me.onmessage({data: m}))}]; this.load = [0];
    }
    this.w.forEach((w, i) => { w.onmessage = e => this.done(e.data, i); });
  }
  done(m, i) { this.load[i]--; const go = this.jobs.get(m.id); this.jobs.delete(m.id); go(m); }
  learn(fig) { if (this.known.has(fig.meta.name)) return; this.known.add(fig.meta.name); for (const w of this.w) w.postMessage({name: fig.meta.name, meta: fig.meta, rule: fig.weights}); }
  run(job, give) {
    const i = this.load.indexOf(Math.min(...this.load)); job.id = ++this.id; this.load[i]++;
    return new Promise(go => { this.jobs.set(job.id, go); this.w[i].postMessage(job, give); });
  }
}
const threads = () => globalThis.__ki_threads || (globalThis.__ki_threads = new Threads());

// --- other drawings for the same cells --------------------------------------------

// A picture like the figure's own (red: ink, green: body), drawn here: what a cell
// shows is only what is written at its place.
export function drawing(fig, kind, words) {
  const {gw, gh, k, seed} = fig.meta, w = gw * k, h = gh * k, c = document.createElement("canvas"); c.width = w; c.height = h;
  const x = c.getContext("2d", {willReadFrequently: true, colorSpace: "srgb"});
  x.drawImage(fig.art, 0, 0); const own = x.getImageData(0, 0, w, h), o = own.data;
  x.fillStyle = "#000"; x.fillRect(0, 0, w, h); x.strokeStyle = x.fillStyle = "#fff";
  const line = (width, f) => { x.lineWidth = width; x.beginPath(); f(); x.stroke(); };
  if (kind === "map") {
    for (let q = 0; q <= gw; q += 2) line(q % 10 ? 3 : 8, () => { x.moveTo(q * k, 0); x.lineTo(q * k, h); });
    for (let r = 0; r <= gh; r += 2) line(r % 10 ? 3 : 8, () => { x.moveTo(0, r * k); x.lineTo(w, r * k); });
  } else if (kind === "rings") {
    const cx = (seed[1] + 0.5) * k, cy = (seed[0] + 0.5) * k;
    for (let n = 1, R = 14; R < Math.hypot(w, h); n++, R += 26 + 16 * Math.sin(n * 1.7) * Math.sin(n * 0.6)) line(7 + 4 * Math.sin(n * 2.1), () => {
      for (let i = 0; i <= 360; i++) { const a = i * Math.PI / 180, e = R * (1 + 0.035 * Math.sin(3 * a + 0.4) + 0.025 * Math.sin(5 * a + n * 0.03) + 0.012 * Math.sin(11 * a + n * 0.05)); x.lineTo(cx + e * Math.cos(a), cy + e * 1.12 * Math.sin(a)); } });
  } else if (kind === "dots") {
    const p = 1.15 * k, m = Math.round(0.6 * k), n = Math.ceil(Math.hypot(w, h) / p);
    for (let i = -n; i < n; i++) for (let j = -n; j < n; j++) {
      const X = Math.round(w / 2 + (i - j) * p * Math.SQRT1_2), Y = Math.round(h / 2 + (i + j) * p * Math.SQRT1_2);
      if (X < m || Y < m || X >= w - m || Y >= h - m) continue;
      let t = 0, all = 0; for (let a = -m; a < m; a += 4) for (let b = -m; b < m; b += 4) { t += o[4 * ((Y + a) * w + X + b)] > 127 ? 1 : 0; all++; }
      const R = p * 0.62 * Math.sqrt(t / all); if (R > 1.5) { x.beginPath(); x.arc(X, Y, R, 0, 7); x.fill(); }
    }
  } else if (kind === "words") {
    const text = (words || "").trim() || "ki", size = 4.6 * k; x.font = `${size}px "Instrument Serif", Georgia, serif`; x.textBaseline = "alphabetic";
    const s = text + "  ", l = Math.max(x.measureText(s).width, k);
    for (let r = 0, y = size * 0.7; y < h + size; r++, y += size * 0.78) for (let X = -((r * 0.37) % 1) * l; X < w; X += l) x.fillText(s, X, y);
  }
  const im = x.getImageData(0, 0, w, h), a = im.data;
  for (let i = 0; i < a.length; i += 4) { a[i + 1] = o[i + 1]; a[i + 2] = 0; }
  // the outline of the body, as an engraver would leave it
  for (let i = 0; i < a.length; i += 4) { const e = o[i + 1]; if (e > 127 && e < 255) a[i] = Math.max(a[i], 255 - (e - 127) * 1.2); }
  return im;
}

// --- a stage ----------------------------------------------------------------------

export function mount(el, fig, opt = {}) {
  const pool = threads(); let meta, H, W, C, N;
  const canvas = document.createElement("canvas"), over = document.createElement("canvas");
  for (const c of [canvas, over]) { c.style.cssText = "display:block;width:100%;height:100%;"; el.append(c); }
  over.style.cssText += `position:absolute;inset:0;cursor:${opt.still ? "pointer" : "crosshair"};touch-action:${opt.still ? "manipulation" : "none"};`;
  const gl = canvas.getContext("webgl2", {alpha: true, premultipliedAlpha: true, antialias: false}), cx = over.getContext("2d");
  if (!gl) { el.textContent = "This figure needs WebGL 2, and this browser has none."; return null; }
  const P = gl.createProgram();
  for (const [t, s] of [[gl.VERTEX_SHADER, VS], [gl.FRAGMENT_SHADER, FS]]) {
    const h = gl.createShader(t); gl.shaderSource(h, s); gl.compileShader(h);
    if (!gl.getShaderParameter(h, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(h));
    gl.attachShader(P, h);
  }
  gl.linkProgram(P); gl.useProgram(P);
  const at_ = {}, U = n => at_[n] || (at_[n] = gl.getUniformLocation(P, n));
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  const pl = gl.getAttribLocation(P, "p"); gl.enableVertexAttribArray(pl); gl.vertexAttribPointer(pl, 2, gl.FLOAT, false, 0, 0);
  const tex = filter => { const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
    for (const k of ["MIN", "MAG"]) gl.texParameteri(gl.TEXTURE_2D, gl["TEXTURE_" + k + "_FILTER"], filter);
    for (const k of ["S", "T"]) gl.texParameteri(gl.TEXTURE_2D, gl["TEXTURE_WRAP_" + k], gl.CLAMP_TO_EDGE); return t; };
  gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
  const picture = src => { gl.activeTexture(gl.TEXTURE0); const t = tex(gl.LINEAR);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB8, gl.RGB, gl.UNSIGNED_BYTE, src);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.generateMipmap(gl.TEXTURE_2D); return t; };
  gl.uniform1i(U("A"), 0); gl.uniform1i(U("F"), 1); gl.uniform1i(U("B"), 2);
  gl.uniform3fv(U("paper"), hex(PAPER)); gl.uniform3fv(U("gold"), hex(GOLD));
  gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

  let artA = null, artB = null, swap = 0, seeds = opt.chance || 7;
  let all = [], gone = [], ghost = null, show = opt.cells ? 1 : 0, want = show, line = null, trail = null, asked = null;
  let last = 0, dead = false, seen = true, touched = false, mark = null, clock = 0;

  class Living {
    constructor(b, x, y, s) { this.b = b; this.x = x; this.y = y; this.s = s; this.to = [x, y, s]; this.mx = this.my = 0; this.fade = 1; this.busy = 0; this.due = 0; this.away = false;
      this.d = new Float32Array(N * 2); this.has = new Uint8Array(N); this.tex = tex(gl.NEAREST); this.put(fields(b, this.d, this.has, 1, LIFE.gold)); this.few = this.dots(); }
    put(f) { gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.tex); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, W, H, 0, gl.RGBA, gl.FLOAT, f); }
    live(steps) {
      const b = this.b; this.away = true; this.busy = Math.max(0, this.busy - steps);
      return pool.run({name: meta.name, s: b.s, born: b.born, t: b.t, chance: b.chance, d: this.d, has: this.has, steps, follow: LIFE.follow, gold: LIFE.gold},
        [b.s.buffer, b.born.buffer, this.d.buffer, this.has.buffer]).then(m => {
        b.s = m.s; b.born = m.born; b.t = m.t; b.chance = m.chance; b.cells = m.cells; this.d = m.d; this.has = m.has; this.away = false;
        this.few = this.dots(); if (!this.lost) this.put(m.f); });
    }
    dots() { const out = []; if (this.b.cells < 12) for (let i = 0; i < N; i++) if (this.has[i]) out.push([(i % W) + 0.5, (i / W | 0) + 0.5]); return out; }
    lose() { this.lost = true; gl.deleteTexture(this.tex); }
  }
  const count = b => { let n = 0; for (let i = 0; i < N; i++) if (b.s[i * C + 1] > 0.5) n++; b.cells = n; return b; };
  const grown = () => count(new Body(meta, null, fig.grown.slice(), seeds++));
  const size = () => { const r = el.getBoundingClientRect(), k = Math.min(devicePixelRatio || 1, 2), w = Math.max(1, Math.round(r.width * k)), h = Math.max(1, Math.round(r.height * k));
    if (canvas.width === w && canvas.height === h) return false; for (const c of [canvas, over]) { c.width = w; c.height = h; } return true; };
  const slots = n => {  // places for n figures, as big as they can be
    const w = canvas.width, h = canvas.height, fill = opt.fill || 0.95; let best = null;
    for (let c = 1; c <= n; c++) { const r = Math.ceil(n / c), s = Math.min(w * 0.97 / (c * W * 0.93), h * fill / (r * H * 0.93)); if (!best || s > best.s + 1e-6) best = {c, r, s}; }
    const {c, r, s} = best;
    return Array.from({length: n}, (_, i) => { const row = (i / c) | 0, m = row === r - 1 ? n - c * (r - 1) : c;
      return [w / 2 + (i % c - (m - 1) / 2) * W * 0.93 * s, h / 2 + (row - (r - 1) / 2) * H * 0.93 * s, s]; });
  };
  const place = snap => { const p = settle(all.map(a => [a.x + a.mx * a.s, a.y + a.my * a.s]), slots(all.length));
    all.forEach((a, i) => { a.to = p[i]; a.mx = a.my = 0; if (snap) [a.x, a.y, a.s] = a.to; }); if (ghost) [ghost.x, ghost.y, ghost.s] = p[0]; };
  const set = (body, busy) => { for (const a of [...all, ...gone]) a.lose(); gone = []; size(); const [x, y, s] = slots(1)[0], a = new Living(body, x, y, s); a.busy = busy; all = [a]; asked = null; place(true); };
  const start = one => one ? set(count(Body.seed(meta, null, seeds++)), LIFE.sprout) : set(grown(), 0);
  const scrap = (n, r0, q0) => {  // the n cells of the whole figure nearest to a place, alone
    const g = fig.grown, on = []; for (let i = 0; i < N; i++) if (g[i * C + 1] > 0.5) on.push(i);
    const far = i => ((i / W | 0) - r0) ** 2 + (i % W - q0) ** 2; on.sort((a, b) => far(a) - far(b));
    const b = new Body(meta, null, null, seeds++); b.born.fill(1e6);
    for (const i of on.slice(0, n)) { b.s.set(g.subarray(i * C, i * C + C), i * C); b.born[i] = -1e4; }
    set(count(b), LIFE.sprout); all[0].hold = 1.1; return on.length;
  };
  const use = f => { fig = f; meta = f.meta; H = meta.gh; W = meta.gw; C = meta.c; N = H * W; pool.learn(f);
    for (const t of [artA, artB]) if (t) gl.deleteTexture(t); artA = picture(f.art); artB = null; swap = 0;
    gl.uniform2f(U("G"), W, H); gl.uniform1f(U("K"), meta.k); gl.uniform1f(U("span"), meta.span); gl.uniform3fv(U("ink"), hex(meta.ink));
    if (ghost) ghost.lose(); ghost = null; start(!!opt.one); if (opt.ghost) { ghost = new Living(grown(), ...slots(1)[0]); ghost.fade = 0.13; place(true); } };
  const redraw = src => { if (artB) { gl.deleteTexture(artA); artA = artB; } artB = picture(src); swap = 0; };

  const part = pts => {
    const born = [];
    for (const a of all.slice()) {
      const b = a.b, cell = pts.map(([x, y]) => [(x - a.x) / a.s + W / 2, (y - a.y) / a.s + H / 2]), hit = new Uint8Array(N); let any = false;
      for (let i = 1; i < cell.length; i++) {
        const [x0, y0] = cell[i - 1], [x1, y1] = cell[i], n = Math.max(1, Math.ceil(Math.hypot(x1 - x0, y1 - y0) / 0.3));
        for (let k = 0; k <= n; k++) { const x = x0 + (x1 - x0) * k / n, y = y0 + (y1 - y0) * k / n;
          for (let r = Math.floor(y - 0.8); r <= y + 0.8; r++) for (let q = Math.floor(x - 0.8); q <= x + 0.8; q++)
            if (r >= 0 && q >= 0 && r < H && q < W && Math.hypot(q + 0.5 - x, r + 0.5 - y) < 0.85 && b.s[(r * W + q) * C + 1] > 0.1) { hit[r * W + q] = 1; any = true; } }
      }
      if (!any) continue;
      const lab = new Int32Array(N), parts = [];
      for (let i = 0; i < N; i++) if (!lab[i] && !hit[i] && b.s[i * C + 1] > 0.1) {
        const list = [i]; lab[i] = 1;
        for (let k = 0; k < list.length; k++) { const r = (list[k] / W) | 0, q = list[k] % W;
          for (const [u, v] of [[-1, 0], [1, 0], [0, -1], [0, 1]]) { const y = r + u, x = q + v, p = y * W + x;
            if (y >= 0 && x >= 0 && y < H && x < W && !lab[p] && !hit[p] && b.s[p * C + 1] > 0.1) { lab[p] = 1; list.push(p); } } }
        parts.push(list);
      }
      if (!parts.length) continue;
      parts.sort((p, q) => q.length - p.length);
      const room = Math.max(1, LIFE.most - all.length - born.length + 1);
      parts.forEach((list, i) => {
        if (i && list.length < 3) return;
        const nb = new Body(meta, null, null, seeds++); nb.t = b.t; nb.born.fill(1e6);
        for (const p of list) { nb.s.set(b.s.subarray(p * C, p * C + C), p * C); nb.born[p] = b.born[p]; }
        const l = new Living(count(nb), a.x, a.y, a.s); l.busy = LIFE.settle;
        for (const p of list) { l.mx += (p % W + 0.5 - W / 2) / list.length; l.my += ((p / W | 0) + 0.5 - H / 2) / list.length; }  // the middle of the piece, in cells
        if (i < room && (i === 0 || list.length >= LIFE.least)) born.push(l); else { l.vy = 0; gone.push(l); }  // too small, or no room: it falls
      });
      all.splice(all.indexOf(a), 1); a.lose();
    }
    if (born.length) { all.push(...born); place(); }
  };

  const at = e => { const r = over.getBoundingClientRect(); return [(e.clientX - r.left) * over.width / r.width, (e.clientY - r.top) * over.height / r.height]; };
  const cellAt = ([x, y]) => { const a = ghost || all[0]; return [Math.floor((y - a.y) / a.s + H / 2), Math.floor((x - a.x) / a.s + W / 2)]; };
  over.addEventListener("pointerdown", e => {
    touched = true; if (opt.still) { const [r, q] = cellAt(at(e)); if (r > 0 && q > 0 && r < H - 1 && q < W - 1) opt.still(r, q); return; }
    over.setPointerCapture(e.pointerId); line = [at(e)]; e.preventDefault(); });
  over.addEventListener("pointermove", e => { if (line) line.push(at(e)); });
  over.addEventListener("pointerup", () => { if (line && line.length > 1) { asked = line; trail = {p: line, a: 1}; } line = null; });
  over.addEventListener("pointercancel", () => { line = null; });

  const draw = a => {
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, a.tex);
    gl.uniform4f(U("box"), a.x - W / 2 * a.s, a.y - H / 2 * a.s, W * a.s, H * a.s);
    gl.uniform2f(U("at"), a.x, a.y); gl.uniform1f(U("sc"), a.s); gl.uniform1f(U("fade"), a.fade); gl.uniform1f(U("gap"), LIFE.open * show);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  };
  const stroke = (pts, alpha, width) => { cx.globalAlpha = alpha; cx.strokeStyle = GOLD; cx.lineWidth = width; cx.lineJoin = cx.lineCap = "round";
    cx.beginPath(); pts.forEach(([x, y], i) => i ? cx.lineTo(x, y) : cx.moveTo(x, y)); cx.stroke(); cx.globalAlpha = 1; };
  const frame = now => {
    if (dead) return; requestAnimationFrame(frame);
    const dt = Math.min((now - last) / 1000, 0.1); last = now; if (!seen || !all.length) return; clock += dt;
    if (size()) place(true);
    show += (want - show) * Math.min(1, dt * 6); if (Math.abs(show - want) < 0.01) show = want;
    if (artB) { swap = Math.min(1, swap + dt / 0.6); if (swap === 1) { gl.deleteTexture(artA); artA = artB; artB = null; swap = 0; } }
    if (asked && !all.some(a => a.away)) { part(asked); asked = null; }  // a cut waits for the pieces to be home
    if (!line && !asked && !opt.still) for (const a of all) {
      if (a.hold > 0) { a.hold -= dt; continue; }
      if (a.b.cells === 0) continue;
      a.due = Math.min(a.due + dt * (a.busy > 0 ? LIFE.growing : LIFE.idle), 6);
      if (!a.away && a.due >= 1) { const n = Math.floor(a.due); a.due -= n; a.live(n); }
    }
    if (all.length > 1 && all.some(a => a.b.cells === 0)) { all = all.filter(a => a.b.cells !== 0 || (a.lose(), false)); if (all.length) place(); else start(false); }
    const e = 1 - Math.exp(-dt * 4.5);
    for (const a of all) { a.x += (a.to[0] - a.x) * e; a.y += (a.to[1] - a.y) * e; a.s *= Math.pow(a.to[2] / a.s, e); }
    for (const g of gone) { g.vy += dt * canvas.height * 1.4; g.y += g.vy * dt; g.fade -= dt * 1.6; }
    gone = gone.filter(g => g.fade > 0 || (g.lose(), false));
    gl.viewport(0, 0, canvas.width, canvas.height); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT); gl.uniform2f(U("res"), canvas.width, canvas.height);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, artA); gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, artB || artA); gl.uniform1f(U("swap"), swap);
    if (ghost) draw(ghost); for (const a of [...all, ...gone]) draw(a);
    const k = Math.min(devicePixelRatio || 1, 2); cx.clearRect(0, 0, over.width, over.height);
    if (trail && (trail.a -= dt * 3) <= 0) trail = null;
    if (line) stroke(line, 1, 2 * k); else if (trail) stroke(trail.p, trail.a, 2 * k);
    if (opt.hint && !touched) {  // the invitation: a line that draws itself, until the first touch
      const t = (clock % 5) - 1.6, a = all[0]; if (t > 0 && t < 2) { const u = Math.min(1, t / 0.9), v = u * u * (3 - 2 * u), p = [a.x + 0.26 * W * a.s, a.y - 0.5 * H * a.s], q = [a.x - 0.24 * W * a.s, a.y + 0.5 * H * a.s];
        cx.setLineDash([7 * k, 7 * k]); stroke([p, [p[0] + (q[0] - p[0]) * v, p[1] + (q[1] - p[1]) * v]], Math.min(1, (2 - t) * 2), 1.5 * k); cx.setLineDash([]); } }
    if (show < 0.5) for (const a of all) for (const [x, y] of a.few) {  // too few cells to make a drawing: show them as they are
      cx.fillStyle = GOLD; cx.beginPath(); cx.arc(a.x + (x - W / 2) * a.s, a.y + (y - H / 2) * a.s, Math.max(0.55 * a.s, 2 * k), 0, 7); cx.fill(); }
    if (mark) { const a = all[0], s = a.s, x = a.x + (mark[1] - 1 - W / 2) * s, y = a.y + (mark[0] - 1 - H / 2) * s; cx.strokeStyle = GOLD; cx.lineWidth = 2 * k; cx.strokeRect(x, y, 3 * s, 3 * s); cx.fillStyle = GOLD; cx.globalAlpha = 0.55; cx.fillRect(x + s, y + s, s, s); cx.globalAlpha = 1; }
    if (opt.onframe) opt.onframe({bodies: all.length, cells: all.reduce((s, a) => s + a.b.cells, 0), growing: all.some(a => a.busy > 0)});
  };
  const eye = new IntersectionObserver(e => { seen = e[e.length - 1].isIntersecting; }, {rootMargin: "80px"}); eye.observe(el);
  use(fig); requestAnimationFrame(t => { last = t; frame(t); });
  return {start, scrap, use, redraw, cells: v => { want = v ? 1 : 0; }, cut: p => { asked = p; }, mark: c => { mark = c; }, get all() { return all; }, get fig() { return fig; },
    stop: () => { dead = true; eye.disconnect(); const x = gl.getExtension("WEBGL_lose_context"); if (x) x.loseContext(); }};
}

// --- the widget --------------------------------------------------------------------

// A figure is sent once and shared by every stage of the page.
const shelf = globalThis.__ki_shelf || (globalThis.__ki_shelf = {});
const slot = name => shelf[name] || (shelf[name] = (() => { let go; const p = new Promise(r => { go = r; }); p.go = go; return p; })());
const floats = v => { const a = new Uint8Array(v.byteLength); a.set(new Uint8Array(v.buffer, v.byteOffset, v.byteLength)); return new Float32Array(a.buffer); };
async function unpack(f) {
  const art = await createImageBitmap(new Blob([f.art], {type: "image/png"}), {colorSpaceConversion: "none", premultiplyAlpha: "none"});
  return {meta: f.meta, weights: floats(f.weights), grown: floats(f.grown), art};
}

async function render({model, el}) {
  const get = k => model.get(k), kind = get("kind"), view = document.createElement("div"); view.className = "ki";
  const stage = document.createElement("div"), bar = document.createElement("div"), note = document.createElement("span");
  stage.className = `ki-stage ki-${kind}`; bar.className = "ki-bar"; note.className = "ki-note"; view.append(stage, bar); el.append(view);
  const own = get("carry"); if (own && own.name) unpack({meta: own, art: get("art"), weights: get("weights"), grown: get("grown")}).then(slot(own.name).go);
  let live = null, stopped = false; note.textContent = "waking up\u2026"; bar.append(note);
  const name = get("figure"), fig = await slot(name); if (stopped) return;
  const button = (text, f) => { const b = document.createElement("button"); b.type = "button"; b.textContent = text; b.onclick = () => f(b); bar.insertBefore(b, note); return b; };
  const say = (n, what) => `${n} ${what}${n === 1 ? "" : "s"}`, num = n => n.toLocaleString("en");
  const opt = {hint: kind === "hero", cells: kind === "look", onframe: s => { const t = tell(s); if (note.textContent !== t) note.textContent = t; }};
  let tell = s => `${say(s.bodies, live.fig.meta.name)}, ${num(s.cells)} cells`;
  if (kind === "look") { opt.still = (r, q) => { live.mark([r, q]); model.set("cell", [r, q]); model.save_changes(); }; tell = () => "pick a cell"; }
  if (kind === "scrap") opt.ghost = true;
  live = mount(stage, fig, opt); if (!live) return;
  if (kind === "hero") button("whole again", () => live.start(false));
  if (kind === "try") {
    let open = false; const figs = get("figures"), pick = {};
    for (const n of figs) pick[n] = button(n, async () => { live.use(await slot(n)); for (const m of figs) pick[m].classList.toggle("on", m === n); });
    pick[name].classList.add("on");
    button("show the cells", b => { open = !open; live.cells(open); b.textContent = open ? "hide the cells" : "show the cells"; });
    button("from one cell", () => live.start(true)); button("whole again", () => live.start(false));
  }
  if (kind === "map") { live.redraw(drawing(fig, "map")); button("from one cell", () => live.start(true)); button("whole again", () => live.start(false)); }
  if (kind === "drawings") {
    const kinds = {engraving: null, map: "map", rings: "rings", dots: "dots", words: "words"}, b = {}, field = document.createElement("input");
    const to = k => { for (const n in b) b[n].classList.toggle("on", n === k); field.hidden = k !== "words"; live.redraw(kinds[k] ? drawing(fig, kinds[k], field.value) : fig.art); };
    for (const k in kinds) b[k] = button(k, () => to(k)); field.value = "a tree grows"; field.maxLength = 40; field.setAttribute("aria-label", "words to draw with"); field.hidden = true;
    let wait; field.oninput = () => { clearTimeout(wait); wait = setTimeout(() => to("words"), 250); }; bar.insertBefore(field, note); b.engraving.classList.add("on");
  }
  if (kind === "scrap") {
    const s = document.createElement("input"), whole = live.all[0].b.cells; s.type = "range"; s.min = 0; s.max = 100; s.value = 52; s.setAttribute("aria-label", "cells in the scrap");
    const n = () => Math.max(1, Math.round(Math.pow(400, s.value / 100))); let k = 0, places = get("places");
    const go = () => live.scrap(n(), ...places[k % places.length]);
    s.oninput = go; bar.insertBefore(s, note); button("again", go); button("another place", () => { k++; go(); });
    tell = f => f.cells === 0 ? `${say(n(), "cell")}: it died` : `${say(n(), "cell")} of ${num(whole)}, now ${num(f.cells)}`; go();
  }
  if (kind === "look") live.mark(get("cell"));
  view.ki = live;
  return () => { stopped = true; live.stop(); };
}
export default {render: ({model, el}) => { let end; const p = render({model, el}).then(f => { end = f; }, e => { el.append(String(e)); throw e; }); return () => p.then(() => end && end()); }};
