/* v3.js (Claude, 22 Dec 2026): the section menu, the problem row and its two layer stacks, the two ladder
   explorers, the trip viewer, the findings charts, and the zoom of every picture box.
   No library and no request to another computer. Every moving picture has a plain picture under it, so the page
   still reads without scripts; only the trip viewer uses WebGL, and it has a plain path too. */
(function () {
  'use strict';
  var doc = document, V = window.V3 || null, API = {};
  function $(s, r) { return (r || doc).querySelector(s); }
  function $$(s, r) { return Array.prototype.slice.call((r || doc).querySelectorAll(s)); }
  function clamp(x, a, b) { return x < a ? a : x > b ? b : x; }
  function ease(t) { return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2; }
  function press(el, on) { el.setAttribute('aria-pressed', on ? 'true' : 'false'); }
  function esc(s) { return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;'); }
  function inCtl(el) { return !!(el && el.closest && el.closest('.zm-ctl, button, a, input')); }
  function watch(el, fn, threshold) {           /* fn(true/false) when the element comes into view or leaves it */
    if (!window.IntersectionObserver) { fn(true); return; }
    var th = threshold || 0.3;
    new IntersectionObserver(function (es) { fn(es[0].isIntersecting && es[0].intersectionRatio >= th - 0.001); }, { threshold: th }).observe(el);
  }
  var REDUCE = !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  /* ---------------- autoplay (mx, 23 Dec: every moving figure plays by itself, with a button to stop) ----------------
     A figure runs while the reader wants it, it is in view and the tab is shown. At first the reader wants it, unless the
     system asks for reduced motion. Its button, in the top-right corner of the moving picture, says Pause or Play. Pause,
     or a choice the reader makes in the figure, stops it until Play; leaving the view only holds it. */
  var AUTOS = [];
  function Auto(what, area, btn, run, hold, reduce) {
    var self = this;
    this.what = what; this.area = area || null; this.btn = btn || null; this.run = run; this.hold = hold;
    this.want = !(reduce === undefined ? REDUCE : reduce); this.seen = false; this.on = false;
    if (this.btn) {
      this.btn.hidden = false;
      this.btn.addEventListener('click', function (e) { e.stopPropagation(); self.set(!self.want); });
    }
    this.sync();
    if (this.area) { AUTOS.push(this); watch(this.area, function (v) { self.view(v); }, 0.3); }
  }
  Auto.prototype.view = function (v) { this.seen = !!v; this.sync(); };
  Auto.prototype.set = function (want) { this.want = !!want; this.sync(); };
  Auto.prototype.state = function () { return this.on ? 'playing' : 'paused'; };
  Auto.prototype.sync = function () {
    var go = this.want && this.seen && !doc.hidden;
    if (this.btn) {
      this.btn.textContent = this.want ? 'Pause' : 'Play';
      this.btn.setAttribute('data-state', this.want ? 'pause' : 'play');
      this.btn.setAttribute('aria-label', (this.want ? 'Pause ' : 'Play ') + this.what);
    }
    if (this.area) this.area.setAttribute('data-auto', go ? 'playing' : 'paused');
    if (go === this.on) return;
    this.on = go;
    if (go) this.run(); else this.hold();
  };
  doc.addEventListener('visibilitychange', function () { AUTOS.forEach(function (a) { a.sync(); }); });
  var STEEL = [0.231, 0.427, 0.588], CORAL = [0.710, 0.345, 0.310];
  /* ---------------- pictures: loaded once ---------------- */
  var IMG = {};
  function load(url) {
    if (!IMG[url]) {
      IMG[url] = new Promise(function (ok, no) {
        var im = new Image();
        im.decoding = 'async';
        im.onload = function () { ok(im); };
        im.onerror = function () { delete IMG[url]; no(new Error('picture ' + url)); };
        im.src = url;
      });
    }
    return IMG[url];
  }

  /* a picture drawn to the exact size of its box (halved step by step, so thin map lines stay clean) */
  function fitted(im, cw, ch, fit) {
    var iw = im.naturalWidth, ih = im.naturalHeight;
    var s = fit === 'cover' ? Math.max(cw / iw, ch / ih) : Math.min(cw / iw, ch / ih);
    var src = im, sw = iw, sh = ih, c, x;
    while (s < 0.5) {
      c = doc.createElement('canvas'); c.width = Math.max(1, sw >> 1); c.height = Math.max(1, sh >> 1);
      x = c.getContext('2d'); x.imageSmoothingEnabled = true; x.imageSmoothingQuality = 'high';
      x.drawImage(src, 0, 0, c.width, c.height);
      src = c; sw = c.width; sh = c.height; s *= 2;
    }
    var out = doc.createElement('canvas'); out.width = cw; out.height = ch;
    var o = out.getContext('2d');
    o.fillStyle = '#ffffff'; o.fillRect(0, 0, cw, ch);
    o.imageSmoothingEnabled = true; o.imageSmoothingQuality = 'high';
    o.drawImage(src, (cw - sw * s) / 2, (ch - sh * s) / 2, sw * s, sh * s);
    out.x0 = clamp((cw - sw * s) / 2 / cw, 0, 1); out.x1 = clamp((cw + sw * s) / 2 / cw, 0, 1);
    return out;
  }

  /* ---------------- Fx: one picture changes into the next ---------------- */
  var VERT = 'attribute vec2 p; varying vec2 v; void main(){ v = p * 0.5 + 0.5; gl_Position = vec4(p, 0.0, 1.0); }';
  var FRAG = [
    '#ifdef GL_FRAGMENT_PRECISION_HIGH',
    'precision highp float;',
    '#else',
    'precision mediump float;',
    '#endif',
    'varying vec2 v;',
    'uniform sampler2D a; uniform sampler2D b;',
    'uniform float t; uniform float mode; uniform vec3 ink; uniform vec2 span;',
    'float h(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }',
    'float n(vec2 p){ vec2 i = floor(p); vec2 f = fract(p); f = f * f * (3.0 - 2.0 * f);',
    '  return mix(mix(h(i), h(i + vec2(1.0, 0.0)), f.x), mix(h(i + vec2(0.0, 1.0)), h(i + vec2(1.0, 1.0)), f.x), f.y); }',
    'float fbm(vec2 p){ float s = 0.0; float w = 0.5; for (int i = 0; i < 4; i++) { s += w * n(p); p *= 2.03; w *= 0.5; } return s; }',
    'void main(){',
    '  vec2 uv = vec2(v.x, 1.0 - v.y);',
    '  float e = fbm(uv * vec2(3.2, 2.6) + 3.7);',
    '  float live = step(0.002, t) * step(t, 0.998);',
    '  if (mode < 0.5) {',                                   /* sweep: a slanted, uneven front crosses the picture */
    '    float x = (uv.x - span.x) / max(span.y - span.x, 0.001) * 0.62 + uv.y * 0.20 + e * 0.32;',
    '    float front = t * 1.42 - 0.14;',
    '    float m = 1.0 - smoothstep(front - 0.018, front + 0.018, x);',
    '    float edge = (1.0 - smoothstep(0.0, 0.024, abs(x - front))) * live;',
    '    vec2 d = vec2(0.008, 0.003) * edge;',
    '    vec3 ca = texture2D(a, uv + d).rgb; vec3 cb = texture2D(b, uv - d * 0.5).rgb;',
    '    gl_FragColor = vec4(mix(mix(ca, cb, m), ink, edge * 0.7), 1.0);',
    '  } else {',                                            /* build: what differs between the two pictures appears first */
    '    vec3 ca = texture2D(a, uv).rgb; vec3 cb = texture2D(b, uv).rgb;',
    '    float diff = clamp(length(ca - cb) * 1.5, 0.0, 1.0);',
    '    float k = diff * 0.6 + e * 0.4;',
    '    float th = 1.08 - t * 1.26;',
    '    float m = smoothstep(th - 0.1, th + 0.1, k);',
    '    float edge = smoothstep(th - 0.1, th, k) * (1.0 - smoothstep(th, th + 0.1, k)) * live * smoothstep(0.05, 0.3, diff);',
    '    gl_FragColor = vec4(mix(mix(ca, cb, m), ink, edge * 0.4), 1.0);',
    '  }',
    '}'
  ].join('\n');

  function Fx(host, opt) {
    this.host = host; this.img = $('.fx-img', host); this.canvas = $('canvas', host);
    this.fit = opt.fit || 'cover'; this.mode = opt.mode === 'build' ? 1 : 0; this.dur = opt.dur || 1000; this.ink = opt.ink || STEEL;
    this.cur = null; this.next = null; this.t = 1; this.raf = 0; this.token = 0; this.want = null; this.tex = {}; this.gl = null;
    if (this.canvas) this.start();
    host.setAttribute('data-fx-mode', this.gl ? 'gl' : 'img');
    var self = this;
    if (this.gl && window.ResizeObserver) {
      new ResizeObserver(function () { if (self.size()) self.again(); }).observe(host);
    }
  }
  Fx.prototype.start = function () {
    var gl = null, self = this;
    try { gl = this.canvas.getContext('webgl', { antialias: false, alpha: false }); } catch (e) { gl = null; }
    if (!gl) return;
    function shader(type, src) {
      var s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
      return gl.getShaderParameter(s, gl.COMPILE_STATUS) ? s : null;
    }
    var vs = shader(gl.VERTEX_SHADER, VERT), fs = shader(gl.FRAGMENT_SHADER, FRAG);
    if (!vs || !fs) return;
    var pr = gl.createProgram(); gl.attachShader(pr, vs); gl.attachShader(pr, fs); gl.linkProgram(pr);
    if (!gl.getProgramParameter(pr, gl.LINK_STATUS)) return;
    gl.useProgram(pr);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    var loc = gl.getAttribLocation(pr, 'p'); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
    this.u = { t: gl.getUniformLocation(pr, 't'), mode: gl.getUniformLocation(pr, 'mode'), ink: gl.getUniformLocation(pr, 'ink'), span: gl.getUniformLocation(pr, 'span') };
    gl.uniform1i(gl.getUniformLocation(pr, 'a'), 0); gl.uniform1i(gl.getUniformLocation(pr, 'b'), 1);
    this.gl = gl;
    this.canvas.addEventListener('webglcontextlost', function (ev) {
      ev.preventDefault(); cancelAnimationFrame(self.raf);
      self.gl = null; self.tex = {}; self.cur = self.next = null;
      self.host.classList.remove('is-gl'); self.host.setAttribute('data-fx-mode', 'img');
      if (self.want && self.img) self.img.src = self.want;
    });
    this.size();
  };
  Fx.prototype.size = function () {              /* true when the drawing size changed */
    if (!this.gl) return false;
    var r = this.canvas.getBoundingClientRect(), d = Math.min(window.devicePixelRatio || 1, 2);
    var w = Math.max(2, Math.round(r.width * d)), h = Math.max(2, Math.round(r.height * d));
    if (this.canvas.width === w && this.canvas.height === h) return false;
    this.canvas.width = w; this.canvas.height = h; this.gl.viewport(0, 0, w, h);
    return true;
  };
  Fx.prototype.make = function (url, im) {
    var gl = this.gl, T = this.tex[url], w = this.canvas.width, h = this.canvas.height;
    if (T && T.w === w && T.h === h) return T;
    if (T) gl.deleteTexture(T.tx);
    var tx = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tx);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, 0);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    var pic = fitted(im, w, h, this.fit);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, pic);
    T = this.tex[url] = { tx: tx, url: url, im: im, w: w, h: h, x0: pic.x0, x1: pic.x1 };
    var keys = Object.keys(this.tex), i, k;
    for (i = 0; keys.length - i > 7; i++) {      /* keep the graphics memory small */
      k = this.tex[keys[i]];
      if (k === T || k === this.cur || k === this.next) continue;
      gl.deleteTexture(k.tx); delete this.tex[keys[i]];
    }
    return T;
  };
  Fx.prototype.draw = function () {
    var gl = this.gl; if (!gl || !this.cur) return;
    var B = this.next || this.cur;
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.cur.tx);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, B.tx);
    gl.uniform1f(this.u.t, this.next ? this.t : 1); gl.uniform1f(this.u.mode, this.mode); gl.uniform3fv(this.u.ink, this.ink);
    gl.uniform2f(this.u.span, Math.min(this.cur.x0, B.x0), Math.max(this.cur.x1, B.x1));
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  };
  Fx.prototype.again = function () {             /* after a change of size: draw the present picture anew */
    if (!this.gl || !this.cur) return;
    cancelAnimationFrame(this.raf);
    var last = this.next || this.cur;
    this.next = null; this.cur = this.make(last.url, last.im); this.draw();
  };
  Fx.prototype.fail = function () {              /* WebGL gave up: from now on the plain picture is used */
    cancelAnimationFrame(this.raf);
    this.gl = null; this.tex = {}; this.cur = this.next = null;
    this.host.classList.remove('is-gl'); this.host.setAttribute('data-fx-mode', 'img');
  };
  Fx.prototype.to = function (url, instant) {
    var self = this;
    if (this.want === url) return;
    this.want = url;
    var token = ++this.token;
    load(url).then(function (im) {
      if (token !== self.token) return;
      if (self.gl) {
        try { self.glTo(url, im, instant); return; } catch (e) { self.fail(); }
      }
      self.plain(url);
    }).catch(function () { /* the picture did not load: the one before stays */ });
  };
  Fx.prototype.glTo = function (url, im, instant) {
    var self = this;
    this.size();
    if (this.next) { cancelAnimationFrame(this.raf); this.cur = this.next; this.next = null; }
    if (this.cur && (this.cur.w !== this.canvas.width || this.cur.h !== this.canvas.height)) this.cur = this.make(this.cur.url, this.cur.im);
    var T = this.make(url, im);
    if (!this.cur || instant || REDUCE || T === this.cur) {
      this.cur = T; this.next = null; this.draw();
      if (!this.ok) { if (this.gl.getError() !== this.gl.NO_ERROR) throw new Error('webgl'); this.ok = true; }
      this.host.classList.add('is-gl'); return;
    }
    this.next = T; this.t = 0;
    var t0 = 0;
    var step = function (now) {
      if (!self.gl) return;
      if (!t0) t0 = now;
      var raw = clamp((now - t0) / self.dur, 0, 1);
      self.t = ease(raw); self.draw();
      if (raw < 1) { self.raf = requestAnimationFrame(step); } else { self.cur = self.next; self.next = null; self.draw(); }
    };
    this.raf = requestAnimationFrame(step);
  };
  Fx.prototype.plain = function (url) {          /* without WebGL: the new picture fades in over the old one */
    var img = this.img, host = this.host, self = this;
    if (!img) return;
    if (this.top) { clearTimeout(this.swap); img.src = this.topUrl; host.removeChild(this.top); this.top = null; }
    if (REDUCE || !img.getAttribute('src')) { img.src = url; return; }
    var top = img.cloneNode(false);
    top.alt = ''; top.classList.add('fx-top'); top.style.opacity = '0'; top.src = url;
    host.insertBefore(top, img.nextSibling);
    this.top = top; this.topUrl = url;
    var show = function () {
      if (self.top !== top) return;
      top.getBoundingClientRect(); top.style.opacity = '1';
      self.swap = setTimeout(function () {
        if (self.top !== top) return;
        img.src = url; self.top = null;
        setTimeout(function () { if (top.parentNode) top.parentNode.removeChild(top); }, 90);
      }, 480);
    };
    if (top.decode) top.decode().then(show, show); else show();
  };

  /* ---------------- section menu ---------------- */
  function nav() {
    var btn = $('[data-nav-toggle]'), menu = $('#nav-menu'), now = $('[data-now]');
    if (!btn || !menu) return;
    function open(on) { btn.setAttribute('aria-expanded', on ? 'true' : 'false'); menu.hidden = !on; }
    btn.addEventListener('click', function (e) { e.stopPropagation(); open(menu.hidden); });
    doc.addEventListener('click', function (e) { if (!menu.hidden && !menu.contains(e.target)) open(false); });
    doc.addEventListener('keydown', function (e) { if (e.key === 'Escape' && !menu.hidden) { open(false); btn.focus(); } });
    var links = $$('a[data-nav]', menu);
    var secs = links.map(function (a) { return doc.getElementById(a.getAttribute('href').slice(1)); });
    links.forEach(function (a) { a.addEventListener('click', function () { open(false); }); });
    function mark() {
      var y = window.innerHeight * 0.4, best = -1, k;
      for (k = 0; k < secs.length; k++) { if (secs[k] && secs[k].getBoundingClientRect().top <= y) best = k; }
      links.forEach(function (a, i) { if (i === best) a.setAttribute('aria-current', 'true'); else a.removeAttribute('aria-current'); });
      if (now) now.textContent = best < 0 ? 'Contents' : links[best].getAttribute('data-nav');
    }
    var wait = false;
    window.addEventListener('scroll', function () {
      if (wait) return; wait = true;
      requestAnimationFrame(function () { wait = false; mark(); });
    }, { passive: true });
    mark();
  }

  /* ---------------- the beginning: pause the moving band ---------------- */
  function hero() {
    var wrap = $('[data-hx]'), btn = $('[data-hx-pause]');
    if (!wrap || !btn) return;
    watch(wrap, function (v) { wrap.classList.toggle('is-off', !v); }, 0.05);   /* out of view: the background holds */
    btn.addEventListener('click', function () {
      var on = !wrap.classList.contains('is-paused');
      wrap.classList.toggle('is-paused', on); press(btn, on);
      btn.textContent = on ? 'Play background' : 'Pause background';
    });
  }


  /* ---------------- zoom and move, for every picture box ----------------
     buttons, two-finger pinch, ctrl + wheel (also a touchpad pinch) and double click. A plain wheel and one finger
     on a whole picture always scroll the page; once zoomed in, one finger or the mouse moves the picture. */
  function Zoom(box, max) {
    var self = this;
    this.box = box; this.layer = $('.zm-layer', box); this.max = max || 4; this.s = 1; this.x = 0; this.y = 0;
    var host = box.closest ? box.closest('[data-zoom-host]') : null, ctl = $('.zm-ctl', host || box);
    this.onUse = null;                     /* set by a figure that plays by itself: a zoom stops it */
    function used() { if (self.onUse) self.onUse(); }
    this.bIn = ctl && $('[data-zm="in"]', ctl); this.bOut = ctl && $('[data-zm="out"]', ctl); this.bReset = ctl && $('[data-zm="reset"]', ctl);
    if (ctl) {
      this.bIn.addEventListener('click', function () { used(); self.by(1.6); });
      this.bOut.addEventListener('click', function () { used(); self.by(1 / 1.6); });
      this.bReset.addEventListener('click', function () { self.reset(); });
    }
    function local(cx, cy) { var r = box.getBoundingClientRect(); return [cx - r.left, cy - r.top]; }
    box.addEventListener('wheel', function (e) {
      if (!e.ctrlKey) return;
      e.preventDefault(); used();
      var p = local(e.clientX, e.clientY), d = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaY;
      self.at(Math.exp(-clamp(d, -60, 60) * 0.006), p[0], p[1], false);
    }, { passive: false });
    box.addEventListener('dblclick', function (e) {
      if (inCtl(e.target)) return;
      var p = local(e.clientX, e.clientY);
      if (self.s > 1.02) self.reset(); else { used(); self.at(2.2, p[0], p[1], true); }
    });
    var drag = null;
    box.addEventListener('pointerdown', function (e) {
      if (e.pointerType === 'touch' || self.s <= 1.001 || inCtl(e.target) || e.button !== 0) return;
      drag = { id: e.pointerId, x: e.clientX, y: e.clientY, ox: self.x, oy: self.y };
      try { box.setPointerCapture(e.pointerId); } catch (er) { /* fine */ }
      box.classList.add('is-drag'); e.preventDefault();
    });
    box.addEventListener('pointermove', function (e) {
      if (!drag || e.pointerId !== drag.id) return;
      self.set(self.s, drag.ox + e.clientX - drag.x, drag.oy + e.clientY - drag.y, false);
    });
    function endDrag() { drag = null; box.classList.remove('is-drag'); }
    box.addEventListener('pointerup', endDrag);
    box.addEventListener('pointercancel', endDrag);
    var t0 = null;
    function grab(ts) {
      var a = ts[0], b = ts[1] || ts[0], dx = a.clientX - b.clientX, dy = a.clientY - b.clientY;
      return { cx: (a.clientX + b.clientX) / 2, cy: (a.clientY + b.clientY) / 2, d: Math.max(1, Math.sqrt(dx * dx + dy * dy)), n: ts.length, s: self.s, x: self.x, y: self.y };
    }
    box.addEventListener('touchstart', function (e) {
      if (inCtl(e.target)) { t0 = null; return; }
      t0 = (e.touches.length >= 2 || self.s > 1.001) ? grab(e.touches) : null;
    }, { passive: true });
    box.addEventListener('touchmove', function (e) {
      if (!t0) return;
      var t = grab(e.touches);
      if (t.n !== t0.n) { t0 = t; return; }
      if (e.cancelable) e.preventDefault();
      if (t.n >= 2) used();
      var r = box.getBoundingClientRect(), s = clamp(t0.s * (t.n >= 2 ? t.d / t0.d : 1), 1, self.max);
      self.set(s, (t.cx - r.left) - ((t0.cx - r.left) - t0.x) * s / t0.s, (t.cy - r.top) - ((t0.cy - r.top) - t0.y) * s / t0.s, false);
    }, { passive: false });
    box.addEventListener('touchend', function (e) { t0 = e.touches.length && (e.touches.length >= 2 || self.s > 1.001) ? grab(e.touches) : null; });
    if (window.ResizeObserver) new ResizeObserver(function () { if (self.s > 1) self.set(self.s, self.x, self.y, false); }).observe(box);
    this.set(1, 0, 0, false);
  }
  Zoom.prototype.set = function (s, x, y, anim) {
    var w = this.box.clientWidth, h = this.box.clientHeight;
    s = clamp(s, 1, this.max);
    if (s < 1.001) { s = 1; x = 0; y = 0; }
    this.s = s; this.x = clamp(x, w - w * s, 0); this.y = clamp(y, h - h * s, 0);
    this.layer.classList.toggle('zm-anim', !!anim);
    this.layer.style.transform = s === 1 ? '' : 'translate(' + this.x.toFixed(1) + 'px,' + this.y.toFixed(1) + 'px) scale(' + s.toFixed(3) + ')';
    this.box.classList.toggle('is-zoomed', s > 1);
    if (this.bIn) { this.bIn.disabled = s >= this.max - 0.001; this.bOut.disabled = s === 1; this.bReset.disabled = s === 1; }
  };
  Zoom.prototype.at = function (f, px, py, anim) {
    var s = clamp(this.s * f, 1, this.max), k = s / this.s;
    this.set(s, px - (px - this.x) * k, py - (py - this.y) * k, anim);
  };
  Zoom.prototype.by = function (f) { this.at(f, this.box.clientWidth / 2, this.box.clientHeight / 2, true); };
  Zoom.prototype.reset = function () { this.set(1, 0, 0, true); };

  /* ---------------- one picture changes into the next, without WebGL: a sweep or a fade ---------------- */
  function Swap(holder) {
    this.h = holder; this.imgs = $$('img', holder); this.c = 0; this.t = 0;
    this.sweep = holder.classList.contains('is-sweep');
    this.ms = parseInt(holder.getAttribute('data-ms'), 10) || 0;
    if (this.ms) holder.style.setProperty('--swd', ((this.ms - 40) / 1000).toFixed(2) + 's');
    this.want = this.imgs[0].getAttribute('src');
  }
  Swap.prototype.to = function (url, instant, alt) {
    var self = this, cur = this.imgs[this.c], nxt = this.imgs[1 - this.c];
    if (alt) cur.alt = alt;
    if (url === this.want) return;
    this.want = url;
    clearTimeout(this.t); this.h.classList.remove('is-run'); nxt.classList.remove('is-next', 'is-go');
    if (instant || REDUCE) { cur.src = url; return; }
    load(url).then(function () {
      if (self.want !== url) return;
      nxt.src = url; nxt.alt = alt || cur.alt; nxt.removeAttribute('aria-hidden');
      nxt.classList.add('is-next'); nxt.getBoundingClientRect();
      self.h.classList.add('is-run'); nxt.classList.add('is-go');
      self.t = setTimeout(function () {
        cur.classList.remove('is-cur'); cur.alt = ''; cur.setAttribute('aria-hidden', 'true');
        nxt.classList.remove('is-next', 'is-go'); nxt.classList.add('is-cur');
        self.h.classList.remove('is-run'); self.c = 1 - self.c;
      }, self.ms || (self.sweep ? 860 : 640));
    }).catch(function () { /* the picture did not load: the one before stays */ });
  };

  /* ---------------- the problem: what the robot sees, what it holds ---------------- */
  function ask() {
    var root = $('[data-ask]');
    if (!root) return;
    var imgs = $$('[data-ask-img]', root), word = $('[data-ask-dir]', root), dial = $('.ask-dial', root), T = window.TRIP, words = {};
    if (T && T.views) T.views.forEach(function (v) { words[v[0]] = v[1]; });
    var i = 0, turns = 0, timer = 0, live = false;
    function show(k) {
      turns += 1; i = k % imgs.length;
      imgs.forEach(function (im, j) { im.classList.toggle('is-on', j === i); });
      var key = imgs[i].getAttribute('data-ask-img');
      word.textContent = words[key] || key;
      if (dial) dial.style.setProperty('--a', (turns * 90) + 'deg');
    }
    turns = -1; show(0);
    function later() {
      clearTimeout(timer); timer = 0;
      if (!live) return;
      timer = setTimeout(function () { show(i + 1); later(); }, 1700);
    }
    var auto = new Auto('the camera views', $('.ask-cam', root), $('[data-ask-play]', root), function () { live = true; later(); }, function () { live = false; later(); });
    API.ask = { auto: auto, next: function () { show(i + 1); }, dir: function () { return imgs[i].getAttribute('data-ask-img'); } };
  }

  /* ---------------- the problem: two layer stacks, each with its own play, steps and zoom ---------------- */
  var DESIGN_W = 520;
  function Stack(root) {
    var self = this;
    this.root = root; this.ms = parseInt(root.getAttribute('data-ms'), 10) || 2600;
    this.sheets = $$('[data-sheet]', root); this.btns = $$('[data-step]', root);
    this.play = $('[data-stk-play]', root); this.line = $('[data-stk-line]', root);
    this.n = this.btns.length; this.k = 0; this.live = false; this.timer = 0;
    this.M = root.getAttribute('data-moments') ? JSON.parse(root.getAttribute('data-moments')) : null;
    if (this.M) {                         /* the world card: 15 moments, two synced panes, a time bar */
      this.n = this.M.f.length;
      this.eye = $('.wd-eye .sw', root) ? new Swap($('.wd-eye .sw', root)) : null;
      this.chip = $('[data-wd-chip]', root); this.bar = $('[data-wd-time]', root); this.dot = this.bar && $('.wt-dot', this.bar);
      if (this.bar) this.bar.addEventListener('click', function (e) {
        var r = self.bar.getBoundingClientRect();
        self.pause(); self.go(clamp(Math.floor((e.clientX - r.left) / r.width * self.n), 0, self.n - 1));
      });
      root.addEventListener('click', function (e) { if (!self.play.contains(e.target)) self.pause(); });   /* any click stops the time-lapse */
    }
    var view = $('.stk-view', root), scene = $('.stk-scene', root);
    this.blk = $('[data-blk]', root) ? new Blk($('[data-blk]', root), view) : null;
    function fit() { var w = view.clientWidth; if (w && scene) scene.style.setProperty('--fit', (w / DESIGN_W).toFixed(4)); if (self.blk) self.blk.place(); }
    fit();
    if (window.ResizeObserver) new ResizeObserver(fit).observe(view); else window.addEventListener('resize', fit);
    this.zoom = new Zoom(view, 3);
    this.btns.forEach(function (b, i) {
      b.addEventListener('click', function () { self.pause(); self.go(self.M ? self.M.reps[i] : i); });
      b.addEventListener('keydown', function (e) {
        var d = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0;
        if (!d) return;
        var now = self.M ? self.M.f[self.k].p : self.k, nk = clamp(now + d, 0, self.btns.length - 1);
        e.preventDefault(); self.pause(); self.go(self.M ? self.M.reps[nk] : nk); self.btns[nk].focus();
      });
    });
    this.go(this.M ? this.M.reps[0] : 0);
    this.auto = new Auto(this.M ? 'the world over time' : 'the map layers', root, this.play,
                         function () { self.live = true; self.later(); }, function () { self.live = false; self.later(); });
    this.zoom.onUse = function () { self.pause(); };
  }
  Stack.prototype.go = function (k) {
    this.k = k;
    if (this.M) {
      var f = this.M.f[k], nx = (k + 1) % this.n;
      this.btns.forEach(function (b, i) { press(b, i === f.p); });
      this.line.innerHTML = f.l;
      if (this.blk) this.blk.go(k);
      if (this.eye) this.eye.to(f.e, false, '');
      if (this.chip) this.chip.textContent = f.c;
      if (this.dot) this.dot.style.left = ((k + 0.5) / this.n * 100).toFixed(2) + '%';
      load(this.M.f[nx].e).catch(function () {});
      if (this.blk) load(this.blk.D.b[nx]).catch(function () {});
      return;
    }
    this.sheets.forEach(function (s, i) { s.classList.toggle('is-on', i === k); s.classList.toggle('is-above', i > k); s.classList.toggle('is-below', i < k); });
    this.btns.forEach(function (b, i) { press(b, i === k); });
    this.line.innerHTML = this.btns[k].getAttribute('data-line');
    if (this.blk) this.blk.go(k);
  };
  Stack.prototype.pause = function () { this.auto.set(false); };   /* a choice of the reader's: the time-lapse stops until Play */
  Stack.prototype.later = function () {
    var self = this;
    clearTimeout(this.timer); this.timer = 0;
    if (!this.live) return;
    this.timer = setTimeout(function () {
      self.timer = 0;
      if (!self.live) return;
      self.go((self.k + 1) % self.n); self.later();
    }, this.ms);
  };
  /* ---------------- the world as a real 3D block, the plan as a glass sheet floating above it ----------------
     The scout gives three quads of the plan picture's corners in the block picture (fractions of its width and
     height; top-left, top-right, bottom-right, bottom-left): on the floor, at the wall tops, and where the floating
     sheet belongs. The sheet shows only the drawn part of the plan (crop), put on its quad with a homography. */
  function quadMap(q) {                 /* maps the 0..1 box onto the four corner points q */
    var x0 = q[0][0], y0 = q[0][1], x1 = q[1][0], y1 = q[1][1], x2 = q[2][0], y2 = q[2][1], x3 = q[3][0], y3 = q[3][1];
    var dx1 = x1 - x2, dx2 = x3 - x2, dx3 = x0 - x1 + x2 - x3, dy1 = y1 - y2, dy2 = y3 - y2, dy3 = y0 - y1 + y2 - y3, a, b, d, e, g, k;
    if (Math.abs(dx3) < 1e-12 && Math.abs(dy3) < 1e-12) { g = 0; k = 0; a = x1 - x0; b = x3 - x0; d = y1 - y0; e = y3 - y0; }
    else {
      var den = dx1 * dy2 - dx2 * dy1;
      g = (dx3 * dy2 - dx2 * dy3) / den; k = (dx1 * dy3 - dx3 * dy1) / den;
      a = x1 - x0 + g * x1; b = x3 - x0 + k * x3; d = y1 - y0 + g * y1; e = y3 - y0 + k * y3;
    }
    var f = function (u, v) { var w = g * u + k * v + 1; return [(a * u + b * v + x0) / w, (d * u + e * v + y0) / w]; };
    f.m = [a, b, x0, d, e, y0, g, k];
    return f;
  }
  function matrix3d(w, h, q) {            /* the CSS transform that puts a w x h box onto the four points q */
    var m = quadMap(q).m, v = [m[0] / w, m[3] / w, 0, m[6] / w, m[1] / h, m[4] / h, 0, m[7] / h, 0, 0, 1, 0, m[2], m[5], 0, 1];
    return 'matrix3d(' + v.map(function (x) { return +x.toFixed(9); }).join(',') + ')';
  }
  /* the red marker of what is new at a step. When the step is chosen the new parts glow for 2.5 s and a caption names them.
     Holding the caption (hover, focus, press and hold) shows the red again for as long as it is held; a tap pins it. */
  var GLOW_MS = 2500;
  function NewMark(el, cap) {
    var self = this;
    this.el = el; this.cap = cap || null; this.txt = cap && $('[data-nw-text]', cap); this.pin = false; this.still = false; this.t = 0; this.lt = 0; this.long = false;
    if (!cap) return;
    function touch(e) { return e.pointerType === 'touch' || e.pointerType === 'pen'; }
    cap.addEventListener('pointerenter', function (e) { if (!touch(e)) self.hold(true); });
    cap.addEventListener('pointerleave', function (e) { if (!touch(e) && !self.pin) self.hold(false); });
    cap.addEventListener('pointerdown', function (e) {
      e.stopPropagation();               /* not a drag of the zoomed picture under it */
      if (!touch(e)) return;
      self.long = false; self.hold(true); clearTimeout(self.lt); self.lt = setTimeout(function () { self.long = true; }, 450);
    });
    ['pointerup', 'pointercancel'].forEach(function (n) {
      cap.addEventListener(n, function (e) { if (!touch(e)) return; clearTimeout(self.lt); if (self.long && !self.pin) self.hold(false); });
    });
    cap.addEventListener('click', function () {
      if (self.long) { self.long = false; return; }   /* the end of a press and hold, not a tap */
      self.setPin(!self.pin);
    });
    cap.addEventListener('dblclick', function (e) { e.stopPropagation(); });
    cap.addEventListener('focus', function () { self.hold(true); });
    cap.addEventListener('blur', function () { if (!self.pin) self.hold(false); });
    cap.addEventListener('contextmenu', function (e) { e.preventDefault(); });
  }
  NewMark.prototype.hold = function (on) {
    clearTimeout(this.t); this.el.classList.remove('is-pulse', 'is-still'); this.el.classList.toggle('is-held', on);
    if (this.cap) this.cap.classList.toggle('is-on', on);
  };
  NewMark.prototype.setPin = function (on) { this.pin = on; if (this.cap) press(this.cap, on); this.hold(on); };
  NewMark.prototype.show = function (text) {   /* a new step: the old red goes, the caption names what is new, or hides */
    this.pin = false; this.long = false; this.hold(false);
    if (!this.cap) return;
    press(this.cap, false); this.cap.hidden = !text; this.txt.textContent = text || '';
  };
  NewMark.prototype.glow = function () {
    var c = this.el.classList, self = this;
    clearTimeout(this.t); c.remove('is-pulse', 'is-still', 'is-held'); this.el.getBoundingClientRect();
    if (REDUCE || this.still) { c.add('is-still'); if (!this.still) this.t = setTimeout(function () { if (!self.pin) c.remove('is-still'); }, GLOW_MS); }
    else c.add('is-pulse');
  };

  function Blk(box, view) {
    var self = this, D = JSON.parse(box.getAttribute('data-blk')), c = D.crop;
    this.box = box; this.view = view; this.D = D; this.k = 0; this.t = 0; this.laid = false; this.anim = 0;
    this.sw = new Swap($('.blk-sw', box));
    this.float = $('.blk-float', box); this.plan = $('.blk-plan', box); this.lines = $('.blk-lines', box); this.tag = $('.blk-tag', box);
    this.lay = $('[data-blk-lay]', view.parentNode) || $('[data-blk-lay]');
    /* the quads of the drawn part of the plan, in block fractions */
    this.Q = {};
    ['floor', 'top', 'lift'].forEach(function (n) {
      if (!D.q[n]) return;
      var f = quadMap(D.q[n]);
      self.Q[n] = [f(c[0], c[1]), f(c[2], c[1]), f(c[2], c[3]), f(c[0], c[3])];
    });
    this.down = this.Q.top || this.Q.floor;
    this.L = D.fq || null;                /* the smaller sheet floating above the block, when the builder gives it */
    this.nw = $('.blk-new', box); this.nwImg = this.nw && $('img', this.nw);
    this.mark = this.nw ? new NewMark(this.nw, $('[data-nw-cap]', view)) : null;
    if (D.spot) { var fl = quadMap(D.q.floor); this.cam = [fl(D.spot[0], D.spot[1]), fl(D.spot[2], D.spot[3])]; }
    this.closerBtn = $('[data-blk-closer]', view.parentNode) || $('[data-blk-closer]'); this.cl = false;
    if (this.closerBtn) this.closerBtn.addEventListener('click', function () { self.setCloser(!self.cl); });
    this.off = [0, 0]; this.want = [0, 0]; this.raf = 0;
    if (!REDUCE) {
      view.addEventListener('pointermove', function (e) {
        if (e.pointerType === 'touch') return;
        var r = view.getBoundingClientRect();
        self.aim(clamp((e.clientX - r.left) / r.width * 2 - 1, -1, 1), clamp((e.clientY - r.top) / r.height * 2 - 1, -1, 1));
      });
      view.addEventListener('pointerleave', function () { self.aim(0, 0); });
    }
    if (this.lay) this.lay.addEventListener('click', function () { self.setLaid(!self.laid); });
    this.place();
  }
  Blk.prototype.go = function (k) { this.k = k; this.sw.to(this.D.b[k], false, ''); this.pulse(k); };
  Blk.prototype.pulse = function (k) {   /* what is new since the moment before glows for a moment, then fades */
    var self = this, m = this.D.m && this.D.m[k], sh = this.D.s && this.D.s[k];
    if (!this.nw) return;
    var on = !!m && sh > 0.005;
    this.mark.show(on ? (this.D.nt && this.D.nt[k]) || '' : '');
    if (!on) { this.nwImg.hidden = true; return; }
    load(m).then(function () {
      if (self.k !== k) return;
      self.nwImg.src = m; self.nwImg.hidden = false; self.mark.glow();
    }).catch(function () {});
  };
  Blk.prototype.setCloser = function (on) {   /* zoom to the part of the block the scout marked */
    this.cl = on;
    if (this.closerBtn) { press(this.closerBtn, on); this.closerBtn.textContent = on ? 'Whole floor' : 'Closer'; }
    this.box.classList.toggle('is-closer', on);
    this.frame();
  };
  Blk.prototype.frame = function () {
    if (!this.cl || !this.D.focus || !this.px) { this.box.style.transform = ''; return; }
    var F = this.D.focus, a = this.px([F[0], F[1]]), b = this.px([F[2], F[3]]), vw = this.view.clientWidth, vh = this.view.clientHeight;
    var z = Math.min(vw / (b[0] - a[0]), vh / (b[1] - a[1])) * 0.96;
    this.box.style.transform = 'translate(' + (vw / 2 - z * (a[0] + b[0]) / 2).toFixed(1) + 'px,' + (vh / 2 - z * (a[1] + b[1]) / 2).toFixed(1) + 'px) scale(' + z.toFixed(3) + ')';
  };
  Blk.prototype.setLaid = function (on, instant) {   /* the four corners glide from the floating quad to the wall tops, or back */
    var self = this, from = this.t, to = on ? 1 : 0, t0 = 0;
    this.laid = on;
    if (this.lay) { press(this.lay, on); if (!this.L) this.lay.textContent = on ? 'Lift the plan again' : 'Lay the plan on the floor'; }
    if (this.L && this.D.pl) this.plan.src = this.D.pl[on ? 1 : 0];   /* compare: thin steel-blue lines, no veil */
    this.box.classList.toggle('is-laid', on);
    cancelAnimationFrame(this.anim);
    if (instant || REDUCE) { this.t = to; this.shift(); return; }
    var step = function (now) {
      if (!t0) t0 = now;
      var r = clamp((now - t0) / 1000, 0, 1);
      self.t = from + (to - from) * ease(r); self.shift();
      if (r < 1) self.anim = requestAnimationFrame(step);
    };
    this.anim = requestAnimationFrame(step);
  };
  Blk.prototype.aim = function (x, y) {
    var self = this;
    this.want = [x, y];
    if (this.raf) return;
    var step = function () {
      self.off[0] += (self.want[0] - self.off[0]) * 0.12; self.off[1] += (self.want[1] - self.off[1]) * 0.12;
      if (Math.abs(self.want[0] - self.off[0]) < 0.002 && Math.abs(self.want[1] - self.off[1]) < 0.002) { self.off = self.want.slice(); self.raf = 0; }
      else self.raf = requestAnimationFrame(step);
      self.shift();
    };
    this.raf = requestAnimationFrame(step);
  };
  Blk.prototype.place = function () {
    var D = this.D, F = D.fit, vw = this.view.clientWidth, vh = this.view.clientHeight;
    if (!vw || !vh) return;
    /* the part of the block picture to show (fit), in block units: width 1, height 1 / ar; the near end runs out under a fade */
    var bw = F[2] - F[0], bh = (F[3] - F[1]) / D.ar;
    var mv = this.L ? 40 : 56, s = Math.min((vw - 16) / bw, (vh - mv) / bh), ox = (vw - bw * s) / 2 - F[0] * s, oy = (vh - bh * s) / 2 + (this.L ? 16 : 14) - F[1] / D.ar * s;
    this.px = function (p) { return [ox + p[0] * s, oy + p[1] / D.ar * s]; };
    var sw = $('.blk-sw', this.box);
    [sw, this.nw].forEach(function (el) { if (el) { el.style.left = ox + 'px'; el.style.top = oy + 'px'; el.style.width = s + 'px'; el.style.height = (s / D.ar) + 'px'; } });
    this.frame();
    this.W = 400; this.H = Math.round(400 / D.pa);
    this.plan.style.width = this.W + 'px'; this.plan.style.height = this.H + 'px';
    this.shift();
  };
  Blk.prototype.quad = function () {      /* the sheet's corners now: between floating and laid down, in px */
    var t = this.t, L = this.L || this.Q.lift, B = this.down, self = this;
    return L.map(function (p, i) { return self.px([p[0] + (B[i][0] - p[0]) * t, p[1] + (B[i][1] - p[1]) * t]); });
  };
  Blk.prototype.shift = function () {     /* parallax: the sheet moves more than the block, so the gap between them is felt */
    if (!this.px) return;
    var lift = 1 - this.t, px = this.off[0] * 9 * lift, py = this.off[1] * 6 * lift, bx = -this.off[0] * 3 * lift, by = -this.off[1] * 2 * lift;
    var Q = this.quad();
    this.plan.style.transform = matrix3d(this.W, this.H, Q);
    this.float.style.transform = 'translate3d(' + (px + bx).toFixed(2) + 'px,' + (py + by).toFixed(2) + 'px,0)';
    $('.blk-sw', this.box).style.transform = 'translate3d(' + bx.toFixed(2) + 'px,' + by.toFixed(2) + 'px,0)';
    if (this.nw) this.nw.style.transform = $('.blk-sw', this.box).style.transform;
    var self = this, B = this.down.map(function (p) { var q = self.px(p); return [q[0] + bx, q[1] + by]; }), L = Q.map(function (p) { return [p[0] + px + bx, p[1] + py + by]; });
    var poly = function (P) { return P.map(function (p) { return p[0].toFixed(1) + ',' + p[1].toFixed(1); }).join(' '); };
    var h = '';
    if (!this.L) {
      h = '<polygon class="blk-base" points="' + poly(B) + '"/>';
      for (var i = 0; i < 4; i++) h += '<line class="blk-tie" x1="' + B[i][0].toFixed(1) + '" y1="' + B[i][1].toFixed(1) + '" x2="' + L[i][0].toFixed(1) + '" y2="' + L[i][1].toFixed(1) + '"/>';
    }
    if (this.cam) {                       /* where the eye-level camera stands, and which way it looks */
      var c0 = this.px(this.cam[0]), c1 = this.px(this.cam[1]), cx = c0[0] + bx, cy = c0[1] + by;
      var ang = Math.atan2(c1[1] - c0[1], c1[0] - c0[0]), R = 30, w = 0.5;
      var ax = cx + Math.cos(ang - w) * R, ay = cy + Math.sin(ang - w) * R, ex = cx + Math.cos(ang + w) * R, ey = cy + Math.sin(ang + w) * R;
      h += '<g class="blk-cam"><path d="M' + cx.toFixed(1) + ' ' + cy.toFixed(1) + 'L' + ax.toFixed(1) + ' ' + ay.toFixed(1) + 'A' + R + ' ' + R + ' 0 0 1 ' + ex.toFixed(1) + ' ' + ey.toFixed(1) + 'Z"/>' +
        '<circle cx="' + cx.toFixed(1) + '" cy="' + cy.toFixed(1) + '" r="6"/></g>';
    }
    this.lines.innerHTML = h;
    var top = L.reduce(function (a, p) { return p[1] < a[1] ? p : a; }, L[0]);
    this.tag.style.left = top[0].toFixed(1) + 'px'; this.tag.style.top = top[1].toFixed(1) + 'px';
  };
  function stacks() {
    var m = $('[data-stack="map"]'), w = $('[data-stack="world"]');
    if (m) API.stackMap = new Stack(m);
    if (w) API.stackWorld = new Stack(w);
    /* no card changes its height while a ladder plays (sw36): each caption line keeps the height of the tallest text its card
       can show at the current width; side by side, both lines keep the taller of the two, so tiles and captions stay level */
    var all = [API.stackMap, API.stackWorld].filter(function (s) { return s && s.line; }), widths = '';
    if (!all.length) return;
    function tallest(s) {
      var line = s.line, probe = line.cloneNode(false), h = 0;
      probe.removeAttribute('data-stk-line'); probe.removeAttribute('aria-live'); probe.setAttribute('aria-hidden', 'true');
      probe.style.cssText = 'position:absolute;left:0;top:0;visibility:hidden;pointer-events:none;width:' + line.getBoundingClientRect().width + 'px';
      s.root.appendChild(probe);
      (s.M ? s.M.f.map(function (f) { return f.l; }) : s.btns.map(function (b) { return b.getAttribute('data-line'); })).forEach(function (t) {
        probe.innerHTML = t; h = Math.max(h, probe.getBoundingClientRect().height);
      });
      s.root.removeChild(probe);
      return h;
    }
    function reserve() {
      var now = all.map(function (s) { return s.root.getBoundingClientRect().width.toFixed(2); }).join(',');
      if (now === widths) return;
      widths = now;
      var hs = all.map(tallest), r = all.map(function (s) { return s.root.getBoundingClientRect().top; });
      var side = all.length === 2 && Math.abs(r[0] - r[1]) < 1, top = Math.max.apply(null, hs);
      all.forEach(function (s, i) {
        var cs = getComputedStyle(s.line), h = side ? top : hs[i];
        if (cs.boxSizing !== 'border-box') h -= parseFloat(cs.paddingTop) + parseFloat(cs.paddingBottom) + parseFloat(cs.borderTopWidth) + parseFloat(cs.borderBottomWidth);
        s.line.style.minHeight = h.toFixed(2) + 'px';
      });
    }
    var queued = 0;
    function later() { if (!queued) queued = requestAnimationFrame(function () { queued = 0; reserve(); }); }
    reserve();
    if (window.ResizeObserver) { var ro = new ResizeObserver(later); all.forEach(function (s) { ro.observe(s.root); }); } else window.addEventListener('resize', later);
    if (doc.fonts && doc.fonts.ready) doc.fonts.ready.then(function () { widths = ''; reserve(); });
    API.reserveLines = function () { widths = ''; reserve(); };
  }

  /* ---------------- one definition card under a stepper ---------------- */
  function DefCard(root, steps) {
    var self = this;
    this.card = $('[data-dcard]', root); this.steps = steps; this.open = false;
    if (!this.card) return;
    $('[data-dcard-close]', this.card).addEventListener('click', function () { self.set(false); });
    steps.forEach(function (b) { b.setAttribute('aria-expanded', 'false'); });
  }
  DefCard.prototype.set = function (on) {
    if (!this.card) return;
    this.open = !!on; this.card.hidden = !on;
    this.steps.forEach(function (b) { b.setAttribute('aria-expanded', on && b.getAttribute('aria-pressed') === 'true' ? 'true' : 'false'); });
  };
  DefCard.prototype.sync = function () { this.set(this.open); };

  /* ---------------- map ladder ---------------- */
  function mapLadder() {
    var root = $('[data-mx]');
    if (!root || !V) return;
    var M = V.map, si = 0, level = 0, timer = 0, auto = null;
    var world = $('[data-mx-world]', root), sw = new Swap($('[data-mx-map] .sw', root));
    var steps = $$('[data-level]', root), tabs = $$('[data-scene]', root), defs = $$('[data-def]', root);
    var name = $('[data-mx-name]', root), cap = $('[data-mx-cap]', root), play = $('[data-mx-play]', root);
    var zooms = $$('[data-zoom-box]', root).map(function (b) { var z = new Zoom(b, 4); z.onUse = function () { stop(); }; return z; });
    var card = new DefCard(root, steps);
    function render(instant) {
      var sc = M.scenes[si], L = M.levels[level];
      sw.to(sc.maps[level], instant, 'The map of this place at level ' + L.plain + ', ' + L.short + '.');
      name.innerHTML = L.name; cap.innerHTML = L.name + '. ' + esc(L.drop) + '.';
      steps.forEach(function (b, i) { press(b, i === level); });
      defs.forEach(function (d, i) { d.classList.toggle('is-on', i === level); });
      card.sync();
      if (level + 1 < M.levels.length) load(sc.maps[level + 1]).catch(function () {});
    }
    function stop() { if (auto) auto.set(false); }   /* a choice of the reader's stops the autoplay until Play */
    function pick(i) { stop(); level = clamp(i, 0, steps.length - 1); render(false); }
    steps.forEach(function (b, i) {
      b.addEventListener('click', function () {
        if (card.open && i === level && !(auto && auto.on)) { card.set(false); return; }
        pick(i); card.set(true);
      });
      b.addEventListener('keydown', function (e) {
        var d = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0;
        if (!d) return;
        e.preventDefault(); pick(level + d); steps[level].focus();
      });
    });
    tabs.forEach(function (b, i) {
      b.addEventListener('click', function () {
        si = i; tabs.forEach(function (t, k) { press(t, k === i); });
        world.src = M.scenes[i].world; zooms.forEach(function (z) { z.reset(); }); render(true);
      });
    });
    function tick() { level = (level + 1) % M.levels.length; render(false); }   /* loops */
    render(true);
    auto = new Auto('the map ladder', $('.lad-stage', root) || root, play,
                    function () { clearInterval(timer); timer = setInterval(tick, 800); }, function () { clearInterval(timer); timer = 0; });   /* one level per 0.8 s, as the world time-lapse */
    API.mx = { auto: auto, msw: sw, steps: steps, tabs: tabs, defs: defs, zooms: zooms, world: world, cap: cap, play: play, card: card, tick: tick, level: function () { return level; },
      playing: function () { return auto.on; }, stop: stop, show: function (k) { pick(k); card.set(true); } };
  }

  /* ---------------- world ladder, by time ---------------- */
  function worldLadder() {
    var root = $('[data-wx]');
    if (!root || !V) return;
    var W = V.world, n = W.frames.length, i = W.reps[0], timer = 0, auto = null;
    var sw = new Swap($('[data-wx-floor] .sw', root)), steps = $$('[data-wstep]', root), defs = $$('[data-def]', root), play = $('[data-wx-play]', root);
    var name = $('[data-wx-name]', root), cap = $('[data-wx-cap]', root);
    var eye = $('[data-wx-eye]', root), eyeImg = eye && $('img', eye), eyeSay = eye && $('[data-wx-eye-say]', eye), big = false;
    var card = new DefCard(root, steps);
    var zooms = $$('[data-zoom-box]', root).map(function (b) { var z = new Zoom(b, 4); z.onUse = function () { stop(); }; return z; });
    var eyeSw = $('[data-wx-eyepane] .sw', root) ? new Swap($('[data-wx-eyepane] .sw', root)) : null;
    var chip = $('[data-wx-chip]', root), wbar = $('[data-wx-time]', root), wdot = wbar && $('.wt-dot', wbar), nw = $('.wx-new', root), mark = nw ? new NewMark(nw, $('[data-wx-floor] [data-nw-cap]', root)) : null;
    function pulse(f, instant) {
      if (!nw) return;
      var on = !!f.new && f.share > 0.005;
      mark.show(on ? f.change || '' : '');
      if (!on) { nw.hidden = true; return; }
      load(f.new).then(function () {
        if (W.frames[i] !== f) return;
        nw.src = f.new; nw.hidden = false; if (!instant) mark.glow();
      }).catch(function () {});
    }
    if (wbar) wbar.addEventListener('click', function (e) { var r = wbar.getBoundingClientRect(); stop(); i = clamp(Math.floor((e.clientX - r.left) / r.width * n), 0, n - 1); render(false); });
    function render(instant) {
      var f = W.frames[i], two = !!(f.eye && eye), at = ' at moment ' + (i + 1) + ' of ' + n + ': ' + f.name + '.';
      sw.to(two && big ? f.eye : f.src, instant, two && big ? 'The robot’s own camera view at the marked spot' + at : 'The whole floor' + at);
      if (eye) {
        eye.hidden = !two;
        if (two) { eyeImg.src = big ? f.src : f.eye; eyeSay.textContent = big ? 'The whole floor' : 'Robot’s eye view at the marked spot'; press(eye, big); }
      }
      if (eyeSw) {
        eyeSw.to(f.eye || f.src, instant, 'The robot’s own camera view at the marked spot' + at);
        if (chip) chip.textContent = f.chip || '';
        if (wdot) wdot.style.left = ((i + 0.5) / n * 100).toFixed(2) + '%';
        pulse(f, instant);
      }
      name.textContent = f.name;
      cap.innerHTML = 'Moment ' + (i + 1) + ' of ' + n + ' · W<sub>' + (f.phase + 1) + '</sub> ' + esc(W.phases[f.phase]) +
        (f.age === null || f.age === undefined ? '' : ' · ' + esc(W.age[f.age]));
      steps.forEach(function (b, k) { press(b, k === f.phase); });
      defs.forEach(function (d, k) { d.classList.toggle('is-on', k === f.phase); });
      card.sync();
      var nx = W.frames[(i + 1) % n];
      load(nx.src).catch(function () {});
      if (nx.eye) load(nx.eye).catch(function () {});
    }
    if (eye) eye.addEventListener('click', function () { big = !big; render(false); });
    function stop() { if (auto) auto.set(false); }   /* a choice of the reader's stops the autoplay until Play */
    function pick(k) { stop(); i = W.reps[clamp(k, 0, W.reps.length - 1)]; render(false); }
    steps.forEach(function (b, k) {
      b.addEventListener('click', function () {
        if (card.open && k === W.frames[i].phase && !(auto && auto.on)) { card.set(false); return; }
        pick(k); card.set(true);
      });
      b.addEventListener('keydown', function (e) {
        var d = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0;
        if (!d) return;
        e.preventDefault(); var k2 = clamp(W.frames[i].phase + d, 0, steps.length - 1); pick(k2); steps[k2].focus();
      });
    });
    function tick() { i = (i + 1) % n; render(false); }   /* loops */
    render(true);
    auto = new Auto('the world ladder', $('.lad-stage', root) || root, play,
                    function () { clearInterval(timer); timer = setInterval(tick, 800); }, function () { clearInterval(timer); timer = 0; });   /* one moment per 0.8 s, as the world time-lapse */
    API.wx = { auto: auto, mark: mark, eyeSw: eyeSw, chip: chip, card: card, tick: tick, steps: steps, defs: defs, zooms: zooms, cap: cap, play: play, eye: eye, big: function () { return big; }, sw: sw, playing: function () { return auto.on; }, stop: stop, frame: function () { return i; } };
  }
  /* ---------------- watch a trip ---------------- */
  function trip() {
    var root = $('[data-trip]');
    var list = window.TRIPS && window.TRIPS.length ? window.TRIPS : (window.TRIP && window.TRIP.steps && window.TRIP.steps.length ? [{ trip: window.TRIP }] : []);
    if (!root || !list.length) return;
    var T, S, n, i = 0, dir = 'a', timer = 0, auto = null, whole = false, shown = 0, raf = 0, mapIm = null, cur = -1, words, MW, MH, P, near;
    var picks = $$('[data-trip-pick]'), noteSpan = $('[data-trip-note]'), levelSpan = $('[data-trip-level]');
    var gal = $('[data-gal]'), tabs = $$('[data-gal-tab]'), glist = $('[data-gal-list]');
    var gTitle = $('[data-gal-title]'), gLevel = $('[data-gal-level]'), gSet = $('[data-gal-setting]'), gBadge = $('[data-gal-badge]');
    function showGroup(g) {                       /* the gallery: one group's samples in the list */
      tabs.forEach(function (t) { press(t, t.getAttribute('data-gal-tab') === g); });
      picks.forEach(function (b) { b.hidden = b.getAttribute('data-group') !== g; });
    }
    function keepInView(row) {                    /* scroll the list's own box, never the page */
      var box = glist;
      if (!box || !row) return;
      if (box.scrollHeight > box.clientHeight + 2) {
        if (row.offsetTop < box.scrollTop) box.scrollTop = row.offsetTop - 6;
        else if (row.offsetTop + row.offsetHeight > box.scrollTop + box.clientHeight) box.scrollTop = row.offsetTop + row.offsetHeight - box.clientHeight + 6;
      }
      if (box.scrollWidth > box.clientWidth + 2) {
        if (row.offsetLeft < box.scrollLeft) box.scrollLeft = row.offsetLeft - 6;
        else if (row.offsetLeft + row.offsetWidth > box.scrollLeft + box.clientWidth) box.scrollLeft = row.offsetLeft + row.offsetWidth - box.clientWidth + 6;
      }
    }
    function galHead(it) {
      showGroup(it.group);
      gTitle.textContent = it.title || it.label || '';
      gLevel.textContent = it.level_word || ''; gLevel.hidden = !gLevel.textContent;
      gSet.textContent = it.setting || ''; gSet.hidden = !it.setting;
      gBadge.textContent = it.arrived === true ? 'Arrived' : it.arrived === false ? 'Did not arrive' : '';
      gBadge.className = 'gal-badge' + (it.arrived === true ? ' is-yes' : it.arrived === false ? ' is-no' : '');
      gBadge.hidden = !gBadge.textContent;
    }
    var fx = new Fx($('[data-trip-fx]', root), { fit: 'cover', mode: 'build', dur: 600, ink: [1, 1, 1] });
    var thumbs = $$('[data-dir]', root), dirWord = $('[data-trip-dir]', root), range = $('[data-trip-range]', root);
    var count = $('[data-trip-count]', root), move = $('[data-trip-move]', root), dist = $('[data-trip-dist]', root);
    var play = $('[data-trip-play]', root), cv = $('[data-trip-map]', root), ctx = cv.getContext('2d'), wholeBtn = $('[data-trip-whole]', root);
    function use(k) {                              /* show sample k: its pictures load only now */
      halt(); cancelAnimationFrame(raf);
      cur = k; T = list[k].trip; S = T.steps; n = S.length; i = 0; dir = 'a'; mapIm = null;
      words = {}; T.views.forEach(function (v) { words[v[0]] = v[1]; });
      MW = T.map.w; MH = T.map.h; P = T.path;
      /* what the map view shows: the walk plus some room around it, with equal sides */
      var x0 = 1, y0 = 1, x1 = 0, y1 = 0;
      P.concat([[T.goal[0], T.goal[1], 0]]).forEach(function (p) { x0 = Math.min(x0, p[0]); x1 = Math.max(x1, p[0]); y0 = Math.min(y0, p[1]); y1 = Math.max(y1, p[1]); });
      var side = Math.max((x1 - x0) * MW, (y1 - y0) * MH) * 1.5 + 60;
      near = { cx: (x0 + x1) / 2 * MW, cy: (y0 + y1) / 2 * MH, side: Math.min(side, Math.max(MW, MH)) };
      range.max = String(n - 1);
      if (auto && auto.on) timer = setInterval(tick, 2100);   /* a new sample plays on from its start when the figure plays */
      picks.forEach(function (b, j) { press(b, j === k); });
      if (noteSpan && list[k].note !== undefined) { noteSpan.textContent = list[k].note; if (gal) noteSpan.hidden = !list[k].note; }
      if (gal) { galHead(list[k]); keepInView(picks[k]); }
      if (levelSpan && window.TRIPS) {          /* the map level, when the sample names it; else nothing rather than a wrong one */
        var lv = T.map.level != null ? T.map.level : list[k].level;
        var Lv = typeof lv === 'number' && V && V.map.levels[lv];
        levelSpan.innerHTML = Lv ? ' · ' + Lv.tag + ' ' + Lv.word : '';
      }
      load(T.map.src).then(function (im) { if (cur === k) { mapIm = im; drawMap(); } }).catch(function () {});
      render(true);
    }
    function at(m) {                               /* the point of the walk after m metres */
      var a = P[0], b, q, f;
      for (q = 1; q < P.length; q++) { b = P[q]; if (b[2] >= m) { f = b[2] > a[2] ? (m - a[2]) / (b[2] - a[2]) : 0; return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, q]; } a = b; }
      return [a[0], a[1], P.length];
    }
    function sayMove(st, k) {
      if (!k) return 'Start: it looks around';
      var parts = (st.moves || []).map(function (m) {
        return m[0] === 'turn' ? 'turns ' + (m[1] < 0 ? 'left ' : 'right ') + Math.round(Math.abs(m[1])) + '°' : 'walks ' + Math.round(m[1]) + ' m';
      });
      var s = parts.length ? 'It ' + parts.join(', then ') : 'It looks again';
      if (k !== n - 1) return s;
      return list[cur].arrived === false ? s + ', and the walk ends without reaching the goal' : s + ' and says: arrived';   /* a walk that did not arrive claims no arrival */
    }
    function drawMap() {
      var r = cv.getBoundingClientRect(), d = Math.min(window.devicePixelRatio || 1, 2);
      var cw = Math.max(2, Math.round(r.width * d)), ch = Math.max(2, Math.round(r.height * d));
      if (cv.width !== cw || cv.height !== ch) { cv.width = cw; cv.height = ch; }
      ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, cw, ch);
      if (!mapIm) return;
      var sc, ox, oy;
      if (whole) { sc = Math.min(cw / MW, ch / MH) * 0.96; ox = (cw - MW * sc) / 2; oy = (ch - MH * sc) / 2; }
      else { sc = Math.min(cw, ch) / near.side; ox = cw / 2 - near.cx * sc; oy = ch / 2 - near.cy * sc; }
      ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(mapIm, ox, oy, MW * sc, MH * sc);
      function X(u) { return ox + u * MW * sc; } function Y(v) { return oy + v * MH * sc; }
      var here = at(shown), q, k;
      ctx.lineJoin = 'round'; ctx.lineCap = 'round';
      [[7 * d, 'rgba(255,255,255,.95)'], [3.2 * d, '#1e293b']].forEach(function (pen) {
        ctx.beginPath(); ctx.moveTo(X(P[0][0]), Y(P[0][1]));
        for (q = 1; q < here[2]; q++) ctx.lineTo(X(P[q][0]), Y(P[q][1]));
        ctx.lineTo(X(here[0]), Y(here[1])); ctx.lineWidth = pen[0]; ctx.strokeStyle = pen[1]; ctx.stroke();
      });
      /* the goal: a ring, with the word beside it */
      var gx = X(T.goal[0]), gy = Y(T.goal[1]), gr = Math.max(9 * d, T.goal_radius * MW * sc);
      ctx.beginPath(); ctx.arc(gx, gy, gr, 0, 6.2832); ctx.lineWidth = 5 * d; ctx.strokeStyle = '#fff'; ctx.stroke();
      ctx.beginPath(); ctx.arc(gx, gy, gr, 0, 6.2832); ctx.lineWidth = 2.6 * d; ctx.strokeStyle = '#10b478'; ctx.stroke();
      ctx.font = '600 ' + (12 * d) + 'px Inter, sans-serif'; ctx.textBaseline = 'middle';
      ctx.lineWidth = 4 * d; ctx.strokeStyle = '#fff'; ctx.strokeText('goal', gx + gr + 6 * d, gy); ctx.fillStyle = '#0b7d53'; ctx.fillText('goal', gx + gr + 6 * d, gy);
      /* the stops so far */
      for (k = 0; k <= i; k++) {
        if (S[k].walked_m > shown + 0.01) break;
        ctx.beginPath(); ctx.arc(X(S[k].pos[0]), Y(S[k].pos[1]), 3.4 * d, 0, 6.2832); ctx.fillStyle = '#fff'; ctx.fill(); ctx.lineWidth = 1.6 * d; ctx.strokeStyle = '#1e293b'; ctx.stroke();
      }
      /* the robot: where it is and where it faces */
      var rx = X(here[0]), ry = Y(here[1]), dv = S[i].dir, ang = Math.atan2(dv[1] * MH, dv[0] * MW);
      ctx.beginPath(); ctx.moveTo(rx, ry); ctx.arc(rx, ry, 26 * d, ang - 0.5, ang + 0.5); ctx.closePath(); ctx.fillStyle = 'rgba(223,82,54,.28)'; ctx.fill();
      ctx.beginPath(); ctx.arc(rx, ry, 7.5 * d, 0, 6.2832); ctx.fillStyle = '#fff'; ctx.fill();
      ctx.beginPath(); ctx.arc(rx, ry, 5.2 * d, 0, 6.2832); ctx.fillStyle = '#df5236'; ctx.fill();
      if (!whole) {                                /* a small whole map in the corner shows where this part lies */
        var iw = Math.min(cw, ch) * 0.24, is = iw / Math.max(MW, MH), ix = 10 * d, iy = ch - MH * is - 10 * d;
        ctx.fillStyle = '#fff'; ctx.fillRect(ix - 3 * d, iy - 3 * d, MW * is + 6 * d, MH * is + 6 * d);
        ctx.drawImage(mapIm, ix, iy, MW * is, MH * is);
        ctx.lineWidth = 1 * d; ctx.strokeStyle = '#93a3b8'; ctx.strokeRect(ix - 3 * d, iy - 3 * d, MW * is + 6 * d, MH * is + 6 * d);
        ctx.lineWidth = 1.6 * d; ctx.strokeStyle = '#df5236';
        ctx.strokeRect(ix + (near.cx - near.side / 2) * is, iy + (near.cy - near.side / 2) * is, near.side * is, near.side * is);
      }
    }
    function glide(to) {                           /* the trail grows to the new stop */
      cancelAnimationFrame(raf);
      var from = shown, t0 = 0;
      if (REDUCE || Math.abs(to - from) < 0.05) { shown = to; drawMap(); return; }
      var step = function (now) {
        if (!t0) t0 = now;
        var raw = clamp((now - t0) / 720, 0, 1);
        shown = from + (to - from) * ease(raw); drawMap();
        if (raw < 1) raf = requestAnimationFrame(step);
      };
      raf = requestAnimationFrame(step);
    }
    function render(instant) {
      var st = S[i];
      fx.to(st.img[dir], instant);
      thumbs.forEach(function (b) { var key = b.getAttribute('data-dir'); $('img', b).src = st.img[key]; press(b, key === dir); });
      dirWord.textContent = words[dir];
      if (fx.img) fx.img.alt = 'The robot’s own camera picture at stop ' + (i + 1) + ', looking ' + words[dir] + '.';
      count.textContent = 'Stop ' + (i + 1) + ' of ' + n; move.textContent = sayMove(st, i);
      dist.textContent = Math.round(st.walked_m) + ' m of ' + Math.round(T.walked_m) + ' m walked';
      range.value = String(i);
      if (instant) { shown = st.walked_m; drawMap(); } else { glide(st.walked_m); }
      if (i + 1 < n) load(S[i + 1].img.a).catch(function () {});
    }
    function halt() { clearInterval(timer); timer = 0; }
    function stop() { if (auto) auto.set(false); }   /* a choice of the reader's stops the autoplay until Play */
    function tick() { if (i >= n - 1) { i = 0; dir = 'a'; render(true); return; } dir = 'a'; go(i + 1); }   /* loops */
    function go(k) { i = clamp(k, 0, n - 1); render(false); }
    thumbs.forEach(function (b) { b.addEventListener('click', function () { stop(); dir = b.getAttribute('data-dir'); render(false); }); });
    $('[data-trip-prev]', root).addEventListener('click', function () { stop(); go(i - 1); });
    $('[data-trip-next]', root).addEventListener('click', function () { stop(); go(i + 1); });
    range.addEventListener('input', function () { stop(); go(parseInt(range.value, 10) || 0); });
    wholeBtn.addEventListener('click', function () { whole = !whole; press(wholeBtn, whole); drawMap(); });
    if (window.ResizeObserver) new ResizeObserver(drawMap).observe(cv);
    picks.forEach(function (b, j) { b.addEventListener('click', function () { if (j !== cur) use(j); }); });
    tabs.forEach(function (t) {
      t.addEventListener('click', function () {
        var g = t.getAttribute('data-gal-tab'), j;
        if (list[cur] && list[cur].group === g) return;
        for (j = 0; j < list.length; j++) if (list[j].group === g) { use(j); return; }
      });
    });
    if (glist) glist.addEventListener('keydown', function (e) {   /* up and down (left and right on a phone) move in the list */
      var d = e.key === 'ArrowDown' || e.key === 'ArrowRight' ? 1 : e.key === 'ArrowUp' || e.key === 'ArrowLeft' ? -1 : 0;
      if (!d) return;
      var vis = picks.filter(function (b) { return !b.hidden; }), at = vis.indexOf(doc.activeElement);
      if (at < 0) at = vis.indexOf(picks[cur]);
      var nx = vis[clamp(at + d, 0, vis.length - 1)];
      e.preventDefault();
      if (nx && nx !== picks[cur]) { nx.focus(); nx.click(); }
    });
    use(0);
    auto = new Auto('the walk', $('.trip-grid', root) || root, play, function () { halt(); timer = setInterval(tick, 2100); }, halt);
    API.trip = { auto: auto, next: function () { $('[data-trip-next]', root).click(); }, prev: function () { $('[data-trip-prev]', root).click(); }, count: function () { return count.textContent; },
      picks: picks, list: list, use: use, cur: function () { return cur; }, tabs: tabs, glist: glist, gTitle: gTitle, gBadge: gBadge, src: function () { return S[i].img[dir]; } };
  }

  /* ---------------- findings: point at a question, its chart shows beside it ---------------- */
  function find() {
    var items = $$('[data-find-item]');
    if (!items.length) return;
    function on(k) { items.forEach(function (it, i) { it.classList.toggle('is-on', i === k); }); }
    items.forEach(function (it, i) {
      var t = $('.find-text', it);
      t.addEventListener('pointerenter', function (e) { if (e.pointerType === 'mouse') on(i); });
      t.addEventListener('focus', function () { on(i); });
      t.addEventListener('click', function () { on(i); });
    });
    API.find = { on: on, items: items, charts: charts() };
    /* computer layout: every panel of the list gets the height of the tallest, so switching items does not jump */
    var figs = items.map(function (it) { return $('.find-fig', it); }).filter(Boolean), evenT = 0;
    function even() {
      figs.forEach(function (g) { g.style.minHeight = ''; });
      if (window.matchMedia('(max-width: 900px)').matches) return;
      var m = Math.max.apply(null, figs.map(function (g) { return g.offsetHeight; }));
      figs.forEach(function (g) { g.style.minHeight = m + 'px'; });
    }
    even();
    window.addEventListener('resize', function () { clearTimeout(evenT); evenT = setTimeout(even, 200); });
    window.addEventListener('load', even);
    API.find.even = even;
  }

  /* the charts draw from window.RESULTS (assets/js/results.data.js, written by the site builder) */
  /* the teaser's colours (vivid set, 23 Dec), checked with the palette validator on white: never told, told every step, may ask once.
     Told once at the start: a darker step of the page's sage green, 3:1 on white. The two maps of the closed-way probe: the page's
     coral for the map that draws the corridor, its steel ink for the map that leaves it out (both sets pass the validator) */
  var SET_COL = { 'never told': '#1b6fd8', 'told every step': '#8e44ad', 'told once at the start': '#0e9f6e', 'may ask once': '#c08a00',
                  'map draws the corridor': '#df5236', 'map leaves the corridor out': '#124fa3' };
  var HOLLOW = { 'told every step': '#f4ecf7' };   /* as in the teaser: told every step is drawn hollow (outline, pale fill), a second cue next to the colour */
  function swatch(col, setting) {
    return HOLLOW[setting] ? '<i style="background:' + HOLLOW[setting] + ';box-shadow:inset 0 0 0 2px ' + col + '"></i>' : '<i style="background:' + col + '"></i>';
  }
  var MOD_COL = { opus: '#0b7d53', astra: '#1b6fd8', both: '#1b6fd8' };   /* both models together: the teaser's blue */
  var NOMAP_COL = '#93a3b8';    /* the no-map reference bar: a neutral */
  var MORE_COL = ['#617289', '#124fa3', '#0b7d53', '#b5351e'];
  var SVGNS = 'http://www.w3.org/2000/svg';
  function charts() {
    var R = window.RESULTS, out = [];
    if (!R || R.pending || !R.charts) return out;          /* the page already says that the results are being prepared */
    var names = {};
    (R.models || []).forEach(function (m) { names[m.id] = m.name; });
    $$('[data-chart]').forEach(function (host) {
      var id = host.getAttribute('data-chart'), C = null;
      R.charts.forEach(function (c) { if (c.id === id) C = c; });
      if (C) out.push(new Chart(host, C, names, R.models || []));
    });
    return out;
  }
  function pct(k, n) { return Math.round(100 * k / n); }
  /* a series carries k of n per bar, or pct: one percent per bar as the paper prints it (both models together) */
  function val(s, ci) { return s.pc ? s.pct[ci] / 100 : s.k[ci] / s.n[ci]; }
  function pv(s, ci) { return s.pc ? s.pct[ci] : pct(s.k[ci], s.n[ci]); }
  /* the words for one bar: a percent series names its measure */
  function amount(C, s, ci, sep) {
    if (s.pc) return (C.unit || 'success rate') + ' ' + pv(s, ci) + ' %';
    var kn = s.k[ci] + ' of ' + s.n[ci] + ' walks arrive';
    return sep === '(' ? kn + ' (' + pct(s.k[ci], s.n[ci]) + ' %)' : kn + ', ' + pct(s.k[ci], s.n[ci]) + ' %';
  }
  function catHtml(c) { return esc(c).replace(/^([MW])(\d)$/, '$1<tspan class="ch-sub" dy="3">$2</tspan>'); }

  function Chart(host, C, names, models) {
    var self = this, extra = 0, colOf = {};
    this.host = host; this.C = C; this.w = 0;
    var cats = C.cats, nc = cats.length;
    var settings = [];
    C.series.forEach(function (s) { if (settings.indexOf(s.setting) < 0) settings.push(s.setting); });
    this.byModel = settings.length > 1;                    /* several settings: one panel per model, colour by setting */
    this.series = C.series.map(function (s, si) {
      var n = Array.isArray(s.n) ? s.n.slice() : cats.map(function () { return s.n; });
      var pc = Array.isArray(s.pct), vs = pc ? s.pct : s.k;
      var st = cats.map(function (c, ci) {
        if (vs === null || vs === undefined) return 'none';
        if (vs[ci] === null || vs[ci] === undefined) return 'absent';
        return pc || n[ci] > 0 ? 'ok' : 'none';
      });
      var key = self.byModel ? s.setting : s.model;
      if (!colOf[key]) colOf[key] = (self.byModel ? SET_COL[s.setting] : MOD_COL[s.model]) || MORE_COL[(extra++) % MORE_COL.length];
      var nOk = n.filter(function (v, ci) { return st[ci] !== 'absent'; });
      return { i: si, model: s.model, name: names[s.model] || s.model, setting: s.setting, note: s.note || '', n: n, k: s.k, pc: pc, pct: pc ? s.pct : null,
               st: st, col: colOf[key],
               any: st.indexOf('ok') >= 0, uniform: nOk.every(function (v) { return v === nOk[0]; }) ? nOk[0] : null };
    });
    this.settings = settings;
    host.innerHTML = '';
    host.classList.add('is-drawn');
    var head = doc.createElement('div'); head.className = 'ch-head';
    head.innerHTML = '<p class="ch-title">' + esc(C.title || 'Share of walks that arrive') + '</p>' + (C.basis ? '<p class="ch-basis">' + esc(C.basis) + '</p>' : '');
    host.appendChild(head);
    this.leg = doc.createElement('ul'); this.leg.className = 'ch-leg'; host.appendChild(this.leg);
    this.plot = doc.createElement('div'); this.plot.className = 'ch-plot'; host.appendChild(this.plot);
    this.tip = doc.createElement('div'); this.tip.className = 'ch-tip'; this.tip.hidden = true; this.tip.setAttribute('role', 'status'); host.appendChild(this.tip);
    var foot = doc.createElement('div'); foot.className = 'ch-foot'; host.appendChild(foot);
    this.tbtn = doc.createElement('button'); this.tbtn.type = 'button'; this.tbtn.className = 'ghost ch-tbtn'; this.tbtn.textContent = 'Show as table';
    this.tbtn.setAttribute('aria-expanded', 'false'); foot.appendChild(this.tbtn);
    this.table = doc.createElement('div'); this.table.className = 'ch-table'; this.table.hidden = true; host.appendChild(this.table);
    this.tbtn.addEventListener('click', function () { self.toggleTable(); });
    this.legend(); this.makeTable();
    this.draw();
    if (window.ResizeObserver) new ResizeObserver(function () { if (Math.abs(self.plot.clientWidth - self.w) > 2) self.draw(); }).observe(this.plot);
  }
  Chart.prototype.nText = function (s) {
    if (!s.any || s.pc) return '';
    return s.uniform !== null ? 'n = ' + s.uniform + ' walks per bar' : 'n differs per bar';
  };
  Chart.prototype.legend = function () {
    var self = this, h = '';
    if (this.byModel) {
      this.settings.forEach(function (st) {
        var col = null;
        self.series.forEach(function (s) { if (s.setting === st) col = s.col; });
        var any = self.series.some(function (s) { return s.setting === st && s.any; }), note = '';
        self.series.forEach(function (s) { if (s.setting === st && s.note) note = s.note; });   /* a setting still running says so */
        h += '<li' + (any ? '' : ' class="is-none"') + '>' + swatch(col, st) + esc(st) + (st === 'never told' ? ' <span>(main test)</span>' : '') + (any || !note ? '' : ' <span>' + esc(note) + '</span>') + '</li>';
      });
    } else if (this.series.length > 1) {          /* one series: no legend; the title and the basis line say what it shows */
      this.series.forEach(function (s) { h += '<li' + (s.any ? '' : ' class="is-none"') + '><i style="background:' + s.col + '"></i>' + esc(s.name) + ' <span>' + self.nText(s) + '</span></li>'; });
      if (this.settings.length === 1) h += '<li class="ch-set">Setting: ' + esc(this.settings[0]) + '</li>';
    }
    this.leg.innerHTML = h;
    this.leg.style.display = h ? '' : 'none';
  };
  Chart.prototype.panels = function () {
    var self = this;
    if (!this.byModel) return [{ title: null, series: this.series }];
    var order = [], P = [];
    this.series.forEach(function (s) { if (order.indexOf(s.model) < 0) order.push(s.model); });
    order.forEach(function (m) {
      var ss = self.series.filter(function (s) { return s.model === m; });
      var any = ss.filter(function (s) { return s.any && !s.pc; });
      var meta = !any.length ? '' : (any.every(function (s) { return s.uniform !== null && s.uniform === any[0].uniform; }) ? 'n = ' + any[0].uniform + ' walks per bar' : 'n differs per bar');
      /* a single panel of percent bars has no title: the models are named once, in the line above the list of questions */
      P.push({ title: order.length > 1 || meta ? ss[0].name : null, meta: meta, series: ss });
    });
    return P;
  };
  Chart.prototype.draw = function () {
    var self = this, W = Math.max(240, this.plot.clientWidth || 480);
    this.w = this.plot.clientWidth;
    this.bars = [];
    var html = '';
    this.panels().forEach(function (P) {
      var live = P.series.filter(function (s) { return s.any; });
      html += '<div class="ch-panel' + (live.length ? '' : ' is-empty') + '">';
      if (P.title) html += '<p class="ch-ptitle"><b>' + esc(P.title) + '</b> <span>' + P.meta + '</span></p>';
      html += live.length ? self.svg(live, W) : '<p class="ch-none">–</p>';
      html += '</div>';
    });
    this.plot.innerHTML = html;
    $$('.ch-hit', this.plot).forEach(function (r) {
      var b = self.bars[+r.getAttribute('data-b')];
      var show = function () { self.show(b, r); }, hide = function () { self.hide(); };
      r.addEventListener('pointerenter', show); r.addEventListener('pointerleave', hide);
      r.addEventListener('focus', show); r.addEventListener('blur', hide);
      r.addEventListener('click', show);
    });
  };
  Chart.prototype.svg = function (live, W) {
    var self = this, C = this.C, cats = C.cats, nc = cats.length;
    var two = cats.every(function (c) { return c.split(', ').length === 2; });
    var phone = W < 420, H = phone ? 168 : 196;
    var ml = 36, mr = 6, mt = 22, plotH, ax = C.axis ? 16 : 0;    /* a chart that names its axis (SPL) gets one row on top for the name */
    var band = (W - ml - mr) / nc;
    var perCat = cats.map(function (c, ci) { return live.filter(function (s) { return s.st[ci] !== 'absent'; }); });
    var most = Math.max.apply(null, perCat.map(function (a) { return a.length; }).concat([1]));
    /* two or more bars side by side: wider gaps where there is room, and upright values when two values side by side would touch */
    var gap = most > 1 ? clamp(band * 0.78 / most - 22, 3, 8) : 3, bw = clamp((band * 0.78 - gap * (most - 1)) / most, 6, 22),
        turned = bw + gap < (most > 1 ? 30 : 25);
    mt = turned ? 36 : 22; plotH = H - mt; mt += ax;       /* narrow bars: the value stands upright above its bar */
    var labelLines = two ? 2 : (cats.some(function (c) { return c.length * 6.4 > band - 4; }) ? 2 : 1);
    var nRow = live.some(function (s) { return !s.pc && s.uniform === null; });
    var mb = 10 + labelLines * 14 + (nRow ? 14 : 0) + (two ? 18 : 0);
    var Ht = H + ax + mb, base = mt + plotH;
    var y = function (v) { return base - v * plotH; };
    var s = '<svg class="ch-svg" viewBox="0 0 ' + W + ' ' + Ht + '" width="' + W + '" height="' + Ht + '" role="group" aria-label="' + esc('Bar chart: ' + (C.title || 'share of walks that arrive') + '. ' + (C.basis || '')) + '">';
    if (ax) s += '<text class="ch-tick ch-axis" x="0" y="11">' + esc(C.axis) + '</text>';
    [0, 0.25, 0.5, 0.75, 1].forEach(function (v) {
      s += '<line class="ch-grid" x1="' + ml + '" x2="' + (W - mr) + '" y1="' + y(v).toFixed(1) + '" y2="' + y(v).toFixed(1) + '"/>';
      if (v === 0 || v === 0.5 || v === 1) s += '<text class="ch-tick" x="' + (ml - 7) + '" y="' + y(v).toFixed(1) + '" text-anchor="end" dominant-baseline="middle">' + Math.round(v * 100) + '%</text>';
    });
    s += '<line class="ch-base" x1="' + ml + '" x2="' + (W - mr) + '" y1="' + base + '" y2="' + base + '"/>';
    cats.forEach(function (c, ci) {
      var row = perCat[ci], cx = ml + band * (ci + 0.5), tot = row.length * bw + (row.length - 1) * gap, x0 = cx - tot / 2;
      var allNone = row.length && row.every(function (sr) { return sr.st[ci] === 'none'; });
      if (allNone) s += '<text class="ch-norun" x="' + cx.toFixed(1) + '" y="' + (base - plotH * 0.5).toFixed(1) + '" text-anchor="middle">–</text>';
      row.forEach(function (sr, j) {
        var x = x0 + j * (bw + gap), b = { s: sr, ci: ci, cat: c, x: x, w: bw };
        if (sr.st[ci] === 'ok') {
          var v = val(sr, ci), top = y(v), hgt = base - top, r = Math.min(4, bw / 2, hgt);
          b.v = v; b.top = top;
          if (hgt > 0.5) {
            var hol = c !== 'no map' && self.byModel && HOLLOW[sr.setting];
            s += '<path class="ch-bar' + (hol ? ' is-hollow" stroke="' + sr.col + '" stroke-width="2' : '') + '" fill="' + (c === 'no map' ? NOMAP_COL : hol ? HOLLOW[sr.setting] : sr.col) + '" d="M' + x.toFixed(1) + ' ' + base + 'V' + (top + r).toFixed(1) + 'Q' + x.toFixed(1) + ' ' + top.toFixed(1) + ' ' + (x + r).toFixed(1) + ' ' + top.toFixed(1) +
              'H' + (x + bw - r).toFixed(1) + 'Q' + (x + bw).toFixed(1) + ' ' + top.toFixed(1) + ' ' + (x + bw).toFixed(1) + ' ' + (top + r).toFixed(1) + 'V' + base + 'Z"/>';
          }
          var p = pv(sr, ci) + '%', lx = (x + bw / 2).toFixed(1), ly = (top - 4).toFixed(1);
          if (!turned) s += '<text class="ch-val" x="' + lx + '" y="' + (top - 6).toFixed(1) + '" text-anchor="middle">' + p + '</text>';
          else s += '<text class="ch-val is-turned" x="' + lx + '" y="' + ly + '" transform="rotate(-90 ' + lx + ' ' + ly + ')" text-anchor="start" dominant-baseline="central">' + p + '</text>';
        } else if (!allNone) {
          b.v = null; b.top = base;
          s += '<line class="ch-nobar" x1="' + x.toFixed(1) + '" x2="' + (x + bw).toFixed(1) + '" y1="' + (base - 1.5) + '" y2="' + (base - 1.5) + '"/>';
          if (bw + gap >= 40) s += '<text class="ch-norun" x="' + (x + bw / 2).toFixed(1) + '" y="' + (base - 9) + '" text-anchor="middle">–</text>';
          else s += '<text class="ch-val is-none" x="' + (x + bw / 2).toFixed(1) + '" y="' + (base - 7) + '" text-anchor="middle">–</text>';
        } else { b.v = null; b.top = base; }
        b.id = self.bars.length; self.bars.push(b);
        var hx = Math.min(x - gap / 2, x), hw = bw + gap;
        s += '<rect class="ch-hit" data-b="' + b.id + '" tabindex="0" x="' + hx.toFixed(1) + '" y="' + mt + '" width="' + hw.toFixed(1) + '" height="' + (plotH + 4) + '" aria-label="' + esc(self.say(b)) + '"/>';
      });
      /* the category under its bars: one or two lines, and the n of each series when it differs */
      var words = two ? c.split(', ')[1] : c, ly = base + 16;
      var lines = labelLines === 2 && !two ? wrap(words, Math.max(6, Math.floor((band - 4) / 6.4))) : [words];
      lines.forEach(function (ln, li) { s += '<text class="ch-cat" x="' + cx.toFixed(1) + '" y="' + (ly + li * 14) + '" text-anchor="middle">' + catHtml(ln) + '</text>'; });
      if (nRow) {
        var ns = row.filter(function (sr) { return sr.st[ci] !== 'absent'; }).map(function (sr) { return sr.n[ci]; });
        s += '<text class="ch-n" x="' + cx.toFixed(1) + '" y="' + (ly + labelLines * 14) + '" text-anchor="middle">n = ' + ns.join(' / ') + '</text>';
      }
    });
    if (two) {                                              /* "a, b" names: a is written once over its run of columns */
      var gy = base + 16 + labelLines * 14 + (nRow ? 14 : 0) + 4, start = 0;
      for (var ci = 1; ci <= nc; ci++) {
        if (ci === nc || cats[ci].split(', ')[0] !== cats[start].split(', ')[0]) {
          var x1 = ml + band * start + 6, x2 = ml + band * ci - 6;
          s += '<line class="ch-group" x1="' + x1.toFixed(1) + '" x2="' + x2.toFixed(1) + '" y1="' + (gy - 9) + '" y2="' + (gy - 9) + '"/>';
          s += '<text class="ch-gname" x="' + ((x1 + x2) / 2).toFixed(1) + '" y="' + (gy + 4) + '" text-anchor="middle">' + esc(cats[start].split(', ')[0]) + '</text>';
          start = ci;
        }
      }
    }
    return s + '</svg>';
  };
  function wrap(text, max) {
    var out = [], cur = '';
    text.split(' ').forEach(function (w) { if ((cur + ' ' + w).trim().length > max && cur) { out.push(cur); cur = w; } else cur = (cur + ' ' + w).trim(); });
    if (cur) out.push(cur);
    if (out.length > 2) out = [out[0], out.slice(1).join(' ')];
    return out;
  }
  Chart.prototype.say = function (b) {
    var s = b.s, who = s.name + (this.byModel || this.settings.length > 1 ? ', ' + s.setting : '');
    if (s.st[b.ci] === 'ok') return who + ', ' + b.cat + ': ' + amount(this.C, s, b.ci, '(');
    return who + ', ' + b.cat + ': –';
  };
  Chart.prototype.show = function (b, el) {
    var s = b.s, t = this.tip, hr = this.host.getBoundingClientRect(), r = el.getBoundingClientRect();
    t.innerHTML = '<b>' + (this.byModel ? swatch(s.col, s.setting) : '<i style="background:' + s.col + '"></i>') + esc(s.name) + '</b>' + (this.byModel || this.settings.length > 1 ? '<span>' + esc(s.setting) + '</span>' : '') +
      '<span>' + esc(b.cat) + ': ' + (s.st[b.ci] === 'ok' ? esc(amount(this.C, s, b.ci, ',')) : '–') + '</span>';
    t.hidden = false;
    var tw = t.offsetWidth, th = t.offsetHeight, cx = r.left - hr.left + r.width / 2;
    var top = (b.top !== undefined ? r.top - hr.top + (b.top - parseFloat(el.getAttribute('y'))) * (r.height / parseFloat(el.getAttribute('height'))) : r.top - hr.top) - th - 10;
    t.style.left = clamp(cx - tw / 2, 0, hr.width - tw).toFixed(0) + 'px';
    t.style.top = Math.max(0, top).toFixed(0) + 'px';
    this.shown = b;
  };
  Chart.prototype.hide = function () { this.tip.hidden = true; this.shown = null; };
  Chart.prototype.makeTable = function () {
    var C = this.C, h = '<table><thead><tr><th scope="col">Map or case</th>';
    var byModel = this.byModel;   /* the colour of each setting follows into the grid view */
    this.series.forEach(function (s) { h += '<th scope="col">' + esc(s.name) + '<span>' + (byModel ? swatch(s.col, s.setting) : '') + esc(s.setting) + '</span></th>'; });
    h += '</tr></thead><tbody>';
    C.cats.forEach(function (c, ci) {
      h += '<tr><th scope="row">' + esc(c) + '</th>';
      this.series.forEach(function (s) {
        var st = s.st[ci];
        h += '<td>' + (st === 'ok' ? (s.pc ? '<b>' + pv(s, ci) + ' %</b>' : s.k[ci] + ' of ' + s.n[ci] + ' <b>' + pct(s.k[ci], s.n[ci]) + ' %</b>')
          : st === 'none' ? esc(s.note || '–') : '—') + '</td>';
      });
      h += '</tr>';
    }, this);
    this.table.innerHTML = '<div class="ch-tscroll">' + h + '</tbody></table></div>';
  };
  Chart.prototype.toggleTable = function () {
    var on = this.table.hidden;
    this.table.hidden = !on; this.tbtn.setAttribute('aria-expanded', on ? 'true' : 'false');
    this.tbtn.textContent = on ? 'Hide the table' : 'Show as table';
  };
  /* ---------------- harness: switch between the drawings of the pipeline ---------------- */
  function drawings() {
    var root = $('[data-hc]');
    if (!root) return;
    var tabs = $$('[data-hc-tab]', root), panels = $$('[data-hc-panel]', root);
    function on(k) { tabs.forEach(function (b, i) { press(b, i === k); }); panels.forEach(function (p, i) { p.hidden = i !== k; }); }
    tabs.forEach(function (b, i) { b.addEventListener('click', function () { on(i); }); });
    API.hc = { on: on, tabs: tabs, panels: panels };
  }

  /* ---------------- small things ---------------- */
  function zoom() {
    var dlg = $('[data-zoom-dialog]');
    if (!dlg || !dlg.showModal) { $$('[data-zoom]').forEach(function (b) { b.hidden = true; }); return; }
    var img = $('img', dlg);
    $$('[data-zoom]').forEach(function (b) {
      function open() { img.src = b.getAttribute('data-zoom'); dlg.showModal(); }
      b.addEventListener('click', open);
      if (b.tagName !== 'BUTTON') b.addEventListener('keydown', function (e) { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); open(); } });
    });
    $('[data-zoom-close]', dlg).addEventListener('click', function () { dlg.close(); });
    dlg.addEventListener('click', function (e) { if (e.target === dlg) dlg.close(); });
  }
  function bib() {
    var btn = $('#copy-bib'), pre = $('#bibtex'), status = $('#bib-status');
    if (!btn || !pre) return;
    btn.addEventListener('click', function () {
      var done = function (ok) { if (status) status.textContent = ok ? 'Copied.' : 'Select the text and copy it by hand.'; };
      if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(pre.textContent).then(function () { done(true); }, function () { done(false); });
      else done(false);
    });
  }

  /* ---------------- debug builds only: a self-test that works every control by code ---------------- */
  function selftest() {
    var box = $('[data-selftest]');
    if (!box || !doc.body.hasAttribute('data-debug')) return;
    var res = [];
    function t(name, fn) {
      var ok = false;
      try { ok = !!fn(); } catch (e) { name += ' (' + (e && e.message) + ')'; }
      res.push([name, ok]);
    }
    function zoomRound(z) { z.by(1.6); var a = z.s > 1.2 && z.box.classList.contains('is-zoomed'); z.by(1 / 1.6); z.by(1.6); z.reset(); return a && z.s === 1 && !z.box.classList.contains('is-zoomed'); }
    var sm = API.stackMap, sw = API.stackWorld, mx = API.mx, wx = API.wx, f = API.find;
    var want0 = AUTOS.map(function (a) { return a.want; }), closedM = !mx.card.open && mx.card.card.hidden, closedW = !wx.card.open && wx.card.card.hidden;
    t('definition cards closed on load', function () { return closedM && closedW; });
    t('map card opens, toggles and closes', function () {
      mx.steps[2].click(); var a = mx.card.open && !mx.card.card.hidden && mx.defs[2].classList.contains('is-on') && mx.steps[2].getAttribute('aria-expanded') === 'true';
      mx.steps[2].click(); var b = !mx.card.open && mx.card.card.hidden;
      mx.steps[1].click(); $('[data-dcard-close]', mx.card.card).click(); var c = !mx.card.open;
      mx.steps[0].click(); mx.card.set(false); return a && b && c; });
    t('map card follows play', function () {
      mx.steps[0].click(); mx.tick(); var a = mx.card.open && mx.level() === 1 && mx.defs[1].classList.contains('is-on') && !mx.card.card.hidden;
      mx.stop(); mx.steps[0].click(); mx.card.set(false); return a; });
    t('world card opens, toggles and closes', function () {
      wx.steps[3].click(); var a = wx.card.open && wx.defs[3].classList.contains('is-on');
      wx.steps[3].click(); var b = !wx.card.open;
      wx.steps[1].click(); $('[data-dcard-close]', wx.card.card).click(); var c = !wx.card.open;
      wx.steps[0].click(); wx.card.set(false); return a && b && c; });
    t('world card follows play', function () {
      wx.steps[0].click(); var f0 = wx.frame(); wx.tick(); var ph = V.world.frames[wx.frame()].phase;
      var a = wx.card.open && wx.frame() === f0 + 1 && wx.defs[ph].classList.contains('is-on');
      wx.stop(); wx.steps[0].click(); wx.card.set(false); return a; });
    if (sw.blk) {
      if (sw.M) {
        t('world tiles: both panes and the chip follow', function () {
          sw.btns[2].click(); var k = sw.M.reps[2], f = sw.M.f[k];
          var a = sw.k === k && sw.blk.sw.want === sw.blk.D.b[k] && sw.btns[2].getAttribute('aria-pressed') === 'true' && (!sw.eye || sw.eye.want === f.e) && sw.chip.textContent === f.c && /Moment /.test(sw.line.textContent);
          sw.go(sw.M.reps[0]); return a && sw.blk.sw.want === sw.blk.D.b[sw.M.reps[0]];
        });
        t('world time-lapse covers every moment', function () {
          var a = sw.n === sw.M.f.length && sw.n === sw.blk.D.b.length; sw.go(7);
          var b = !sw.dot || Math.abs(parseFloat(sw.dot.style.left) - 7.5 / sw.n * 100) < 0.05; sw.go(sw.M.reps[0]); return a && b;
        });
        t('world: no pulse where nothing is new', function () {
          var b = sw.blk, z = -1; b.D.s.forEach(function (v, i) { if (z < 0 && (v === null || v <= 0.005)) z = i; });
          if (z < 0) return true; b.go(z); var a = b.nwImg.hidden && !b.nw.classList.contains('is-pulse') && b.mark.cap.hidden; sw.go(sw.M.reps[0]); return a;
        });
        t('world: a caption names what is new, and holds the red', function () {
          var b = sw.blk, k = -1, mk = b.mark; b.D.s.forEach(function (v, i) { if (k < 0 && v > 0.005 && b.D.m[i]) k = i; });
          if (k < 0) return false; b.go(k);
          var a = !mk.cap.hidden && mk.txt.textContent === b.D.nt[k] && mk.txt.textContent.length > 2;
          mk.setPin(true); var c = b.nw.classList.contains('is-held') && mk.cap.getAttribute('aria-pressed') === 'true';
          mk.setPin(false); var d = !b.nw.classList.contains('is-held');
          wx.steps[1].click(); var f = V.world.frames[wx.frame()], wm = wx.mark;
          var e = !wm || (f.share > 0.005 ? !wm.cap.hidden && wm.txt.textContent === f.change : wm.cap.hidden);
          wx.steps[0].click(); wx.card.set(false); var f0 = V.world.frames[wx.frame()], g = !wm || wm.cap.hidden === !(f0.new && f0.share > 0.005);
          sw.go(sw.M.reps[0]); if (!(a && c && d && e && g)) throw new Error('parts ' + [a, c, d, e, g].join(' ')); return true;
        });
        t('closer and back', function () {
          var b = sw.blk; if (!b.closerBtn) return true;
          b.closerBtn.click(); var a = /scale/.test(b.box.style.transform) && b.closerBtn.getAttribute('aria-pressed') === 'true';
          b.closerBtn.click(); return a && !/scale/.test(b.box.style.transform);
        });
      }
      t('plan on its quad', function () { return /matrix3d/.test(sw.blk.plan.style.transform) && (sw.blk.L ? (!sw.blk.D.spot || !!sw.blk.lines.querySelector('.blk-cam')) : sw.blk.lines.querySelectorAll('line').length === 4); });
      t('lay the plan down and lift it', function () {
        var b = sw.blk; b.setLaid(true, true); var q = b.quad(), d = b.px(b.down[0]), a = Math.abs(q[0][0] - d[0]) < 0.5 && Math.abs(q[0][1] - d[1]) < 0.5 && b.lay.getAttribute('aria-pressed') === 'true';
        b.setLaid(false, true); var q2 = b.quad(), l = b.px((b.L || b.Q.lift)[0]); return a && Math.abs(q2[0][0] - l[0]) < 0.5 && !b.laid;
      });
    }
    if (API.trip && API.trip.picks.length) {
      t('trip samples', function () {
        var tr = API.trip, ok = true;
        tr.picks.forEach(function (b, j) {
          b.click();
          ok = ok && tr.cur() === j && b.getAttribute('aria-pressed') === 'true' && tr.count() === 'Stop 1 of ' + tr.list[j].trip.steps.length && tr.src() === tr.list[j].trip.steps[0].img.a;
        });
        tr.picks[0].click(); return ok && tr.cur() === 0;
      });
    }
    if (API.trip && API.trip.tabs.length) {
      t('gallery tabs, list keys and header', function () {
        var tr = API.trip, ok = true;
        tr.tabs.forEach(function (b) {
          if (b.disabled) return;
          b.click();
          var g = b.getAttribute('data-gal-tab'), it = tr.list[tr.cur()];
          var shown = tr.picks.filter(function (r) { return !r.hidden; });
          ok = ok && it.group === g && b.getAttribute('aria-pressed') === 'true' && shown.length === +b.querySelector('.gal-n').textContent
            && shown.every(function (r) { return r.getAttribute('data-group') === g; }) && tr.gTitle.textContent === (it.title || it.label)
            && tr.gBadge.hidden === (it.arrived !== true && it.arrived !== false);
          if (shown.length > 1) {
            var c0 = tr.cur(); shown[0].focus();
            tr.glist.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowDown', bubbles: true }));
            ok = ok && tr.cur() === +shown[1].getAttribute('data-trip-pick') && tr.cur() !== c0;
            tr.glist.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowUp', bubbles: true }));
            ok = ok && tr.cur() === +shown[0].getAttribute('data-trip-pick');
          }
        });
        tr.picks[0].click(); return ok && tr.cur() === 0 && !tr.picks[0].hidden;
      });
    }
    if (API.hc) {
      t('harness drawings switch', function () {
        var h = API.hc, ok = true;
        h.tabs.forEach(function (b, j) { b.click(); ok = ok && !h.panels[j].hidden && h.panels.filter(function (p) { return !p.hidden; }).length === 1; });
        h.tabs[0].click(); return ok;
      });
    }
    t('no enlarge button', function () { return !$$('button[data-zoom]').length && !!$('img[data-zoom]'); });
    t('map stack steps', function () { sm.btns[3].click(); var a = sm.sheets[3].classList.contains('is-on') && sm.sheets[4].classList.contains('is-above') && sm.sheets[1].classList.contains('is-below') && /M4|M<sub>4/.test(sm.line.innerHTML); sm.go(0); return a; });
    t('world stack steps', function () { sw.btns[4].click(); var a = (sw.M ? sw.k === sw.M.reps[4] : sw.sheets[4].classList.contains('is-on')) && sw.btns[4].getAttribute('aria-pressed') === 'true'; sw.go(sw.M ? sw.M.reps[0] : 0); return a; });
    t('map stack zoom', function () { return zoomRound(sm.zoom); });
    t('world stack zoom', function () { return zoomRound(sw.zoom); });
    t('problem camera turns', function () { var d = API.ask.dir(); API.ask.next(); var a = API.ask.dir() !== d; return a; });
    t('map stepper', function () { mx.steps[2].click(); var a = mx.defs[2].classList.contains('is-on') && !mx.defs[0].classList.contains('is-on') && /M<sub>3<\/sub>/.test(mx.cap.innerHTML); mx.steps[0].click(); return a; });
    t('tabs', function () { mx.tabs[1].click(); var a = mx.world.getAttribute('src') === V.map.scenes[1].world && mx.tabs[1].getAttribute('aria-pressed') === 'true'; mx.tabs[0].click(); return a && mx.world.getAttribute('src') === V.map.scenes[0].world; });
    t('world stepper', function () { wx.steps[4].click(); var a = wx.defs[4].classList.contains('is-on') && V.world.frames[wx.frame()].phase === 4; wx.steps[0].click(); return a && wx.frame() === V.world.reps[0]; });
    if (wx.eyeSw) t('explorer: eye level follows the phase', function () {
      wx.steps[2].click(); var f = V.world.frames[wx.frame()], a = wx.eyeSw.want === (f.eye || f.src) && wx.chip.textContent === f.chip; wx.steps[0].click(); return a;
    });
    if (wx.eye && !wx.eye.hidden) t('eye view swaps', function () { var f0 = V.world.frames[wx.frame()]; wx.eye.click(); var a = wx.big() && wx.sw.want === f0.eye && wx.eye.getAttribute('aria-pressed') === 'true'; wx.eye.click(); return a && !wx.big() && wx.sw.want === f0.src; });
    mx.zooms.concat(wx.zooms).forEach(function (z, i) { t('pane zoom ' + (i + 1), function () { return zoomRound(z) && !!z.bIn && !!z.bIn.closest('.card-tag'); }); });
    if (f) t('findings switch', function () { var k = f.items.length - 1; f.on(k); var a = k > 0 && f.items[k].classList.contains('is-on') && !f.items[0].classList.contains('is-on'); f.on(0); return a && f.items[0].classList.contains('is-on'); });
    if (f && $('[data-planned]')) t('planned item: 3 cards and no chart, then a question shows its chart again', function () {
      var k = f.items.length - 1, it = f.items[k]; f.on(k);
      var fig = $('.find-fig', it), a = it.classList.contains('is-on') && $$('.pex-card', fig).length === 3 && !$('[data-chart], svg, .ch-bar, dl', fig) && getComputedStyle(fig).visibility === 'visible';
      f.on(1); var g = $('.find-fig', f.items[1]);
      var b = f.items[1].classList.contains('is-on') && !it.classList.contains('is-on') && getComputedStyle(g).visibility === 'visible' && !!$('svg .ch-bar', g);
      f.on(0); return a && b && f.items[0].classList.contains('is-on');
    });
    if (!f) {
      t('evaluation: three questions, no chart, no results', function () { return $$('.find-qs li').length === 3 && !$('[data-chart]') && !window.RESULTS && !$('[data-results-badge]'); });
    } else if (f.charts.length) {
      t('charts drawn', function () { return f.charts.length > 0 && f.charts.length === (window.RESULTS.charts || []).length && f.charts.every(function (c) { return c.plot.querySelector('svg, .ch-none'); }) && $$('.ch-bar').length > 0; });
      t('chart table', function () { var c = f.charts[0]; c.toggleTable(); var a = !c.table.hidden && c.table.querySelectorAll('tbody tr').length === c.C.cats.length; c.toggleTable(); return a && c.table.hidden; });
      t('chart tooltip', function () { var c = f.charts[0], r = c.plot.querySelector('.ch-hit'); c.show(c.bars[+r.getAttribute('data-b')], r); var a = !c.tip.hidden && c.tip.textContent.length > 5; c.hide(); return a; });
    } else {
      t('results pending note', function () { return $$('[data-chart]').length > 0 && $$('[data-chart] .ch-wait').length === $$('[data-chart]').length; });
    }
    t('trip next', function () { API.trip.next(); var a = /Stop 2 /.test(API.trip.count()); API.trip.prev(); return a && /Stop 1 /.test(API.trip.count()); });
    /* map level names: readers see M1 to M5; the files and the data keep M0 to M4 inside */
    t('map levels shown as M1 to M5, never M0 or M6', function () {
      var c = doc.body.cloneNode(true);
      $$('script, style', c).forEach(function (e) { e.textContent = ''; });
      var txt = [c.textContent];
      $$('[alt], [aria-label], [title]').forEach(function (e) { ['alt', 'aria-label', 'title'].forEach(function (a) { if (e.hasAttribute(a)) txt.push(e.getAttribute(a)); }); });
      txt.push(JSON.stringify([V.map.levels, window.TRIPS || [], window.RESULTS || {}]).replace(/"data:[^"]*"/g, '').replace(/<\/?sub>/g, ''));
      var names = function (bs) { return bs.map(function (b) { return b.textContent.replace(/\s+/g, ''); }).sort().join(' '); };
      return !/(^|[^A-Za-z0-9_\/])M[06](?![0-9])/.test(txt.join('\n')) && names(mx.steps) === 'M1 M2 M3 M4 M5' && names(sm.btns) === 'M1 M2 M3 M4 M5';
    });
    t('the level shown as M1 loads the L0 picture', function () {
      mx.steps[0].click(); mx.card.set(false);
      var src = mx.msw.want || '';
      return mx.steps[0].textContent.replace(/\s+/g, '') === 'M1' && V.map.scenes.some(function (sc) { return sc.maps[0] === src; }) && /\/M[01]\.webp$/.test(src);
    });
    /* the two ladders play in a loop: the map ladder through its five levels, the world ladder through all its moments */
    t('map ladder loops through the five levels', function () {
      mx.steps[0].click(); mx.card.set(false); var seen = [];
      for (var k = 0; k < 5; k++) { mx.tick(); seen.push(mx.level()); }
      return seen.join(',') === '1,2,3,4,0';
    });
    t('world ladder loops through all five phases', function () {
      wx.steps[0].click(); wx.card.set(false); var f0 = wx.frame(), n = V.world.frames.length, ph = {};
      for (var k = 0; k < n; k++) { wx.tick(); ph[V.world.frames[wx.frame()].phase] = 1; }
      var ok = wx.frame() === f0 && Object.keys(ph).length === 5;
      wx.steps[0].click(); wx.card.set(false); return ok;
    });
    /* the math of the ladders: every level card has its formula and one where line; each full definition opens with its symbols */
    t('ladder math complete', function () {
      var cards = $$('.dcard .ldefs .def');
      var full = $$('.dcard .def-full > div');
      var txt = $('#ladders').textContent;
      return cards.length === 10 && cards.every(function (c) {
        var m = $('.def-math', c), w = $('.def-where', c);
        return m && w && m.textContent.trim().length > 8 && w.textContent.trim().length > 30;
      }) && full.length === 2 && full.every(function (f) { return f.firstElementChild && f.firstElementChild.matches('dl.def-syms') && $$('dt', f).length >= 10; })
        && !/content\(|Homeo|\u03c0|min \{|Each run pairs|\u2113\(M/.test(txt);
    });
    /* the hint above the levels of each ladder, and a click during the autoplay */
    t('ladder hints above the levels', function () {
      return ['#map-ladder', '#world-ladder'].every(function (id) {
        var L = $(id), h = $$('[data-lhint]', L), s = $('.steps', L);
        if (h.length !== 1 || !s) return false;
        var r = h[0].getBoundingClientRect(), q = s.getBoundingClientRect(), cs = getComputedStyle(h[0]);
        return !h[0].hidden && r.height > 10 && r.width > 100 && cs.visibility === 'visible' && +cs.opacity > 0.9 && r.bottom <= q.top + 1 &&
          h[0].textContent.trim() === 'Click a level to see its detailed definition.' && !!$('svg', h[0]) && L.textContent.indexOf('for its definition') < 0;
      });
    });
    t('map ladder: a click during autoplay opens that level and stays', function () {
      var A = mx.auto, s0 = A.seen;
      mx.steps[0].click(); mx.card.set(false); A.set(true); A.view(true); mx.tick(); mx.tick();
      var a = A.state() === 'playing' && mx.level() === 2;
      mx.steps[2].click();
      var b = A.state() === 'paused' && mx.level() === 2 && mx.card.open && mx.defs[2].classList.contains('is-on');
      A.set(true); mx.card.set(true); mx.tick(); mx.steps[3].click();
      var c = A.state() === 'paused' && mx.level() === 3 && mx.card.open && mx.defs[3].classList.contains('is-on');
      mx.steps[3].click(); var d = !mx.card.open && mx.level() === 3;
      A.view(s0); mx.steps[0].click(); mx.card.set(false);
      if (!(a && b && c && d)) throw new Error('parts ' + [a, b, c, d].join(' '));
      return true;
    });
    t('world ladder: a click during autoplay opens that level and stays', function () {
      var A = wx.auto, s0 = A.seen, g = 0, ph = function () { return V.world.frames[wx.frame()].phase; };
      wx.steps[0].click(); wx.card.set(false); A.set(true); A.view(true);
      while (ph() !== 2 && g++ < 60) wx.tick();
      var a = A.state() === 'playing' && ph() === 2;
      wx.steps[2].click();
      var b = A.state() === 'paused' && ph() === 2 && wx.card.open && wx.defs[2].classList.contains('is-on');
      A.set(true); wx.card.set(true); g = 0; while (ph() !== 3 && g++ < 60) wx.tick(); wx.steps[3].click();
      var c = A.state() === 'paused' && ph() === 3 && wx.card.open && wx.defs[3].classList.contains('is-on');
      wx.steps[3].click(); var d = !wx.card.open && ph() === 3;
      A.view(s0); wx.steps[0].click(); wx.card.set(false);
      if (!(a && b && c && d)) throw new Error('parts ' + [a, b, c, d].join(' '));
      return true;
    });
    /* autoplay: every moving figure plays in view, its button pauses it, it stays paused out of view and back, Play resumes it */
    AUTOS.forEach(function (A) {
      t('autoplay: ' + A.what, function () {
        var s0 = A.seen;
        A.set(true); A.view(false); var a0 = A.state() === 'paused';
        A.view(true); var a = A.state() === 'playing' && A.area.getAttribute('data-auto') === 'playing' && A.btn.textContent === 'Pause' && !A.btn.hidden;
        A.btn.click(); var b = A.state() === 'paused' && A.btn.textContent === 'Play';
        A.view(false); A.view(true); var c = A.state() === 'paused';
        A.btn.click(); var d = A.state() === 'playing';
        A.view(s0);
        if (!(a0 && a && b && c && d)) throw new Error('parts ' + [a0, a, b, c, d].join(' '));
        return true;
      });
    });
    t('autoplay: the six moving figures', function () { return AUTOS.length === 6 && AUTOS.every(function (A) { return A.btn && A.btn.classList.contains('auto-btn'); }); });
    t('autoplay: a choice stops it, Play resumes it', function () {
      var cases = [[mx.auto, function () { mx.steps[1].click(); mx.card.set(false); }], [wx.auto, function () { wx.steps[1].click(); wx.card.set(false); }],
                   [sm.auto, function () { sm.btns[2].click(); }], [sw.auto, function () { sw.btns[2].click(); }], [API.trip.auto, function () { API.trip.next(); }],
                   [mx.auto, function () { mx.zooms[1].bIn.click(); mx.zooms[1].reset(); }], [sm.auto, function () { sm.zoom.bIn.click(); sm.zoom.reset(); }],
                   [API.trip.auto, function () { var b = $('[data-trip] [data-dir="b"]'); if (b) b.click(); var a = $('[data-trip] [data-dir="a"]'); if (a) a.click(); }]];
      var ok = cases.every(function (c) {
        var A = c[0], s0 = A.seen; A.set(true); A.view(true); c[1](); var a = A.state() === 'paused' && !A.want;
        A.btn.click(); var b = A.state() === 'playing'; A.view(s0); return a && b;
      });
      mx.steps[0].click(); mx.card.set(false); wx.steps[0].click(); wx.card.set(false); sm.go(0); sw.go(sw.M ? sw.M.reps[0] : 0); API.trip.prev();
      return ok;
    });
    t('autoplay: reduced motion starts nothing, Play still works', function () {
      var ran = 0, b = doc.createElement('button'), R = new Auto('a test', null, b, function () { ran += 1; }, function () {}, true);
      R.view(true); var a = R.state() === 'paused' && ran === 0 && b.textContent === 'Play';
      b.click(); var c = R.state() === 'playing' && ran === 1 && b.textContent === 'Pause';
      var real = AUTOS.every(function (A, i) { return want0[i] === !REDUCE; });
      return a && c && real;
    });
    AUTOS.forEach(function (A, i) { A.set(want0[i]); });
    var bad = res.filter(function (r) { return !r[1]; }).map(function (r) { return r[0]; });
    box.textContent = 'selftest ' + (bad.length ? 'FAILED' : 'ok') + ' ' + (res.length - bad.length) + '/' + res.length + (bad.length ? ' · failed: ' + bad.join(', ') : '');
    box.classList.toggle('is-bad', !!bad.length);
    mx.show(2);          /* debug build only: the map card stays open at M2, so a screenshot shows it */
    var dv = doc.body.getAttribute('data-debug-view') || '';
    if (sw.blk && /laid/.test(dv)) { sw.pause(); sw.go(sw.M ? sw.M.reps[3] : 3); sw.blk.setLaid(true, true); }
    m = /\bw(\d)\b/.exec(dv);           /* the world card held at a phase, with what is new shown still */
    if (m && sw.M) { sw.pause(); var calm = /calm/.test(dv); if (sw.blk.mark) sw.blk.mark.still = !calm; if (wx.mark) wx.mark.still = !calm; sw.go(sw.M.reps[+m[1] - 1]); wx.steps[+m[1] - 1].click(); }
    /* w3-calm: the same step after its glow, with only the caption left */
    if (sw.blk && /closer/.test(dv)) { sw.pause(); sw.blk.setCloser(true); }
    m = /\bm(\d)\b/.exec(dv); if (m && sm) { sm.pause(); sm.go(+m[1]); }   /* the map card held at a level */
    var m = /trip(\d)/.exec(dv); if (m && API.trip && API.trip.picks.length > +m[1]) API.trip.use(+m[1]);
    m = /hc(\d)/.exec(dv); if (m && API.hc) API.hc.on(+m[1]);
  }

  function report(e) {
    if (window.console) console.error(e);
    if (doc.body.hasAttribute('data-debug')) { var box = doc.createElement('pre'); box.className = 'dbg-err'; box.textContent = String((e && e.stack) || e); doc.body.insertBefore(box, doc.body.firstChild); }
  }
  [nav, hero, ask, stacks, mapLadder, worldLadder, trip, drawings, find, zoom, bib].forEach(function (part) {
    try { part(); } catch (e) { report(e); }                    /* one broken part never stops the others */
  });
  try { selftest(); } catch (e) { report(e); }
})();
