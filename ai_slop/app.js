/* VAE CelebA Lab — интерактивная страница */
(function () {
  'use strict';

  /* ---------------- helpers ---------------- */
  const $ = (sel, root) => (root || document).querySelector(sel);
  const $$ = (sel, root) => Array.from((root || document).querySelectorAll(sel));
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const lerp = (a, b, t) => a + (b - a) * t;
  const smoothstep = (a, b, x) => {
    const t = clamp((x - a) / (b - a), 0, 1);
    return t * t * (3 - 2 * t);
  };
  const sigmoid = (x) => 1 / (1 + Math.exp(-x));
  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  function mulberry32(a) {
    return function () {
      a |= 0;
      a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function roundRect(ctx, x, y, w, h, r) {
    const rr = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rr, y);
    ctx.arcTo(x + w, y, x + w, y + h, rr);
    ctx.arcTo(x + w, y + h, x, y + h, rr);
    ctx.arcTo(x, y + h, x, y, rr);
    ctx.arcTo(x, y, x + w, y, rr);
    ctx.closePath();
  }

  /* ---------------- stylised face renderer ---------------- */
  function renderFace(ctx, size, params, opts) {
    const p = Object.assign({
      seed: 1, skin: 0.5, warm: 0, male: 0.35, glasses: 0,
      blond: 0.2, young: 0.7, pale: 0.3, makeup: 0.2, mustache: 0,
      smile: 0, blink: 0
    }, params || {});
    opts = opts || {};

    const rnd = mulberry32(((p.seed >>> 0) ^ 0x9E3779B9) >>> 0);
    const r = () => rnd();

    const cx = 50 + (r() - 0.5) * 2.6;
    const cy = 46 + (r() - 0.5) * 2;
    const rx = 22.6 + p.male * 3 + (r() - 0.5) * 2.6;
    const ry = 28.6 + p.male * 1.2 + (r() - 0.5) * 2;

    const skinHue = 22 + p.warm * 6;
    const skinL = 40 + p.skin * 30 + p.pale * 7;
    const skinSat = 34 + p.makeup * 6;
    const skin = 'hsl(' + skinHue + ' ' + skinSat + '% ' + skinL + '%)';
    const skinShade = 'hsl(' + skinHue + ' ' + skinSat + '% ' + (skinL - 14) + '%)';
    const skinLight = 'hsl(' + skinHue + ' ' + skinSat + '% ' + Math.min(95, skinL + 10) + '%)';

    const hairHue = 22 + p.blond * 24;
    const hairSat = 20 + p.blond * 55;
    const hairL = 13 + p.blond * 45;
    const hair = 'hsl(' + hairHue + ' ' + hairSat + '% ' + hairL + '%)';
    const hairLight = 'hsl(' + hairHue + ' ' + hairSat + '% ' + (hairL + 15) + '%)';

    const clothHue = Math.floor(r() * 360);
    const cloth = 'hsl(' + clothHue + ' 24% 24%)';
    const clothLight = 'hsl(' + clothHue + ' 28% 33%)';

    ctx.save();
    ctx.scale(size / 100, size / 100);

    if (opts.bg !== false) {
      const bg = ctx.createLinearGradient(0, 0, 0, 100);
      bg.addColorStop(0, '#161b2b');
      bg.addColorStop(1, '#080a12');
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, 100, 100);

      const glow = ctx.createRadialGradient(cx, cy - 8, 2, cx, cy - 8, 54);
      glow.addColorStop(0, 'rgba(139,92,246,0.20)');
      glow.addColorStop(0.55, 'rgba(34,211,238,0.06)');
      glow.addColorStop(1, 'rgba(0,0,0,0)');
      ctx.fillStyle = glow;
      ctx.fillRect(0, 0, 100, 100);
    }

    /* neck */
    ctx.fillStyle = skinShade;
    ctx.beginPath();
    ctx.moveTo(cx - 8, cy + ry * 0.7);
    ctx.lineTo(cx + 8, cy + ry * 0.7);
    ctx.lineTo(cx + 8.5, cy + ry + 10);
    ctx.lineTo(cx - 8.5, cy + ry + 10);
    ctx.closePath();
    ctx.fill();

    /* shoulders */
    const shoulderY = cy + ry + 9;
    ctx.fillStyle = cloth;
    ctx.beginPath();
    ctx.moveTo(cx - 36, 103);
    ctx.quadraticCurveTo(cx - 31, shoulderY + 2, cx - 12, shoulderY - 4);
    ctx.quadraticCurveTo(cx, shoulderY + 3, cx + 12, shoulderY - 4);
    ctx.quadraticCurveTo(cx + 31, shoulderY + 2, cx + 36, 103);
    ctx.closePath();
    ctx.fill();
    ctx.strokeStyle = clothLight;
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    ctx.moveTo(cx - 11, shoulderY - 2);
    ctx.quadraticCurveTo(cx, shoulderY + 6, cx + 11, shoulderY - 2);
    ctx.stroke();

    /* hair behind */
    const longHair = (1 - p.male) > 0.45;
    const shortHair = p.male > 0.55;
    ctx.fillStyle = hair;
    ctx.beginPath();
    ctx.ellipse(cx, cy - 2, rx + (shortHair ? 1.6 : 3.5), ry + (shortHair ? 1.2 : 3), 0, 0, Math.PI * 2);
    ctx.fill();
    if (longHair) {
      ctx.beginPath();
      ctx.moveTo(cx - rx - 3, cy - 6);
      ctx.quadraticCurveTo(cx - rx - 7, cy + ry * 0.85, cx - rx + 1, cy + ry + 9);
      ctx.lineTo(cx + rx - 1, cy + ry + 9);
      ctx.quadraticCurveTo(cx + rx + 7, cy + ry * 0.85, cx + rx + 3, cy - 6);
      ctx.closePath();
      ctx.fill();
    }

    /* ears */
    ctx.fillStyle = skinShade;
    ctx.beginPath(); ctx.ellipse(cx - rx + 0.8, cy + 3, 4.2, 6, 0, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.ellipse(cx + rx - 0.8, cy + 3, 4.2, 6, 0, 0, Math.PI * 2); ctx.fill();

    /* head */
    const headGrad = ctx.createRadialGradient(cx - rx * 0.35, cy - ry * 0.42, rx * 0.2, cx, cy, ry * 1.55);
    headGrad.addColorStop(0, skinLight);
    headGrad.addColorStop(0.58, skin);
    headGrad.addColorStop(1, skinShade);
    ctx.fillStyle = headGrad;
    ctx.beginPath();
    ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
    ctx.fill();

    /* fringe */
    const fringe = ry * (0.3 + (1 - p.male) * 0.16) + (r() - 0.5) * 4;
    ctx.fillStyle = hair;
    ctx.beginPath();
    ctx.moveTo(cx - rx - 0.5, cy + 3);
    ctx.quadraticCurveTo(cx - rx - 2.5, cy - ry - 5, cx, cy - ry - 4);
    ctx.quadraticCurveTo(cx + rx + 2.5, cy - ry - 5, cx + rx + 0.5, cy + 3);
    ctx.quadraticCurveTo(cx + rx * 0.82, cy - ry * 0.5, cx + rx * 0.18, cy - ry + fringe);
    ctx.quadraticCurveTo(cx - rx * 0.5, cy - ry + fringe * 0.72, cx - rx - 0.5, cy + 3);
    ctx.closePath();
    ctx.fill();

    ctx.strokeStyle = hairLight;
    ctx.globalAlpha = 0.45;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.arc(cx - 2, cy - 2, rx - 4, Math.PI * 1.06, Math.PI * 1.42);
    ctx.stroke();
    ctx.globalAlpha = 1;

    /* eyes & brows */
    const eyeY = cy - ry * 0.12;
    const eyeDX = rx * (0.41 + (r() - 0.5) * 0.06);
    const browY = eyeY - ry * 0.23;
    const browTilt = (p.male - 0.4) * 1.4;

    ctx.strokeStyle = hair;
    ctx.lineCap = 'round';
    ctx.lineWidth = 2 + p.male * 1.2;
    [-1, 1].forEach(function (s) {
      const bx = cx + s * eyeDX;
      ctx.beginPath();
      ctx.moveTo(bx - 5.2, browY + browTilt * s);
      ctx.quadraticCurveTo(bx, browY - 1.7, bx + 5.2, browY - browTilt * 0.4 * s);
      ctx.stroke();
    });

    const open = Math.max(0.05, 1 - p.blink * 0.95);
    const eyeW = 4.6 + r() * 1.1;
    const eyeH = 3 * open;
    [-1, 1].forEach(function (s) {
      const ex = cx + s * eyeDX;
      ctx.fillStyle = 'rgba(250,250,255,0.93)';
      ctx.beginPath();
      ctx.ellipse(ex, eyeY, eyeW, eyeH, 0, 0, Math.PI * 2);
      ctx.fill();

      if (open > 0.28) {
        const irisHue = 18 + (p.seed % 55);
        ctx.fillStyle = 'hsl(' + irisHue + ' 45% ' + (26 + p.blond * 10) + '%)';
        ctx.beginPath(); ctx.arc(ex, eyeY, 2.45 * open, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = '#0a0a10';
        ctx.beginPath(); ctx.arc(ex, eyeY, 1.2 * open, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = 'rgba(255,255,255,0.9)';
        ctx.beginPath(); ctx.arc(ex - 0.8, eyeY - 0.9, 0.55, 0, Math.PI * 2); ctx.fill();
      }

      ctx.strokeStyle = 'rgba(24,18,28,0.55)';
      ctx.lineWidth = 0.8 + p.makeup * 0.7;
      ctx.beginPath();
      ctx.moveTo(ex - eyeW, eyeY);
      ctx.quadraticCurveTo(ex, eyeY - eyeH * 1.45, ex + eyeW, eyeY);
      ctx.stroke();
    });

    /* glasses */
    if (p.glasses > 0.02) {
      ctx.globalAlpha = Math.min(1, p.glasses);
      ctx.strokeStyle = 'rgba(226,232,246,0.85)';
      ctx.lineWidth = 1.5;
      [-1, 1].forEach(function (s) {
        const ex = cx + s * eyeDX;
        roundRect(ctx, ex - 6.5, eyeY - 4.8, 13, 9.6, 3.4);
        ctx.fillStyle = 'rgba(180,220,255,0.08)';
        ctx.fill();
        ctx.stroke();
      });
      ctx.beginPath();
      ctx.moveTo(cx - eyeDX + 6.5, eyeY - 0.5);
      ctx.lineTo(cx + eyeDX - 6.5, eyeY - 0.5);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(cx - eyeDX - 6.5, eyeY - 0.5);
      ctx.lineTo(cx - rx + 1, eyeY + 0.5);
      ctx.moveTo(cx + eyeDX + 6.5, eyeY - 0.5);
      ctx.lineTo(cx + rx - 1, eyeY + 0.5);
      ctx.stroke();
      ctx.globalAlpha = 1;
    }

    /* nose */
    ctx.strokeStyle = 'hsla(' + skinHue + ', ' + skinSat + '%, ' + (skinL - 19) + '%, 0.6)';
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    ctx.moveTo(cx - 0.4, cy + 1);
    ctx.quadraticCurveTo(cx - 2.2, cy + 7, cx + 1.8, cy + 7.6);
    ctx.stroke();

    /* mouth */
    const mw = 5.2 + Math.max(0, p.smile) * 1.6 + r() * 1.2;
    const my = cy + ry * 0.5;
    const cornerY = my - p.smile * 2.7;
    const lipSat = 38 + p.makeup * 32;
    const lipL = 42 + (1 - p.makeup) * 14;
    const lip = 'hsl(350 ' + lipSat + '% ' + lipL + '%)';
    const lipDark = 'hsl(350 ' + lipSat + '% ' + (lipL - 11) + '%)';

    ctx.fillStyle = lip;
    ctx.beginPath();
    ctx.moveTo(cx - mw, cornerY);
    ctx.quadraticCurveTo(cx, my - 3.4, cx + mw, cornerY);
    ctx.quadraticCurveTo(cx, my + 2.4, cx - mw, cornerY);
    ctx.closePath();
    ctx.fill();
    ctx.strokeStyle = lipDark;
    ctx.lineWidth = 0.7;
    ctx.beginPath();
    ctx.moveTo(cx - mw, cornerY);
    ctx.quadraticCurveTo(cx, my - 3.4, cx + mw, cornerY);
    ctx.stroke();

    /* mustache */
    if (p.mustache > 0.03) {
      ctx.globalAlpha = Math.min(1, p.mustache);
      ctx.fillStyle = hair;
      ctx.beginPath();
      ctx.moveTo(cx, my - 4.6);
      ctx.quadraticCurveTo(cx - mw * 0.95, my - 7.6, cx - mw * 1.2, my - 3.2);
      ctx.quadraticCurveTo(cx - mw * 0.7, my - 1.6, cx, my - 3.4);
      ctx.quadraticCurveTo(cx + mw * 0.7, my - 1.6, cx + mw * 1.2, my - 3.2);
      ctx.quadraticCurveTo(cx + mw * 0.95, my - 7.6, cx, my - 4.6);
      ctx.closePath();
      ctx.fill();
      ctx.globalAlpha = 1;
    }

    /* blush */
    if (p.makeup > 0.03) {
      [-1, 1].forEach(function (s) {
        const bx = cx + s * rx * 0.62;
        const by = cy + ry * 0.22;
        const g = ctx.createRadialGradient(bx, by, 0, bx, by, 8);
        g.addColorStop(0, 'rgba(244,114,182,' + (0.34 * p.makeup) + ')');
        g.addColorStop(1, 'rgba(244,114,182,0)');
        ctx.fillStyle = g;
        ctx.beginPath(); ctx.arc(bx, by, 8, 0, Math.PI * 2); ctx.fill();
      });
    }

    /* age lines */
    const age = 1 - p.young;
    if (age > 0.35) {
      ctx.globalAlpha = (age - 0.35) * 0.55;
      ctx.strokeStyle = skinShade;
      ctx.lineWidth = 0.7;
      ctx.beginPath();
      ctx.moveTo(cx - 9, cy - ry * 0.6);
      ctx.quadraticCurveTo(cx, cy - ry * 0.66, cx + 9, cy - ry * 0.6);
      ctx.stroke();
      [-1, 1].forEach(function (s) {
        const ex = cx + s * eyeDX;
        ctx.beginPath();
        ctx.moveTo(ex + s * 7, eyeY - 1);
        ctx.lineTo(ex + s * 9.6, eyeY - 3.4);
        ctx.moveTo(ex + s * 7, eyeY + 1);
        ctx.lineTo(ex + s * 9.6, eyeY + 3);
        ctx.stroke();
      });
      ctx.globalAlpha = 1;
    }

    /* vignette */
    if (opts.bg !== false) {
      const vg = ctx.createRadialGradient(50, 47, 26, 50, 47, 76);
      vg.addColorStop(0, 'rgba(0,0,0,0)');
      vg.addColorStop(1, 'rgba(0,0,0,0.42)');
      ctx.fillStyle = vg;
      ctx.fillRect(0, 0, 100, 100);
    }

    ctx.restore();
  }

  function paramsFromSeed(seed, wild) {
    const r = mulberry32(seed);
    return {
      seed: seed,
      skin: r(),
      warm: r() * 2 - 1,
      male: wild ? r() : r() * 0.72,
      glasses: r() < (wild ? 0.22 : 0.08) ? 0.9 : 0,
      blond: Math.pow(r(), 1.7),
      young: wild ? 0.2 + r() * 0.75 : 0.5 + r() * 0.5,
      pale: r(),
      makeup: r() * (wild ? 1 : 0.75),
      mustache: r() < (wild ? 0.18 : 0.03) ? 0.9 : 0,
      smile: (r() * 2 - 1) * (wild ? 0.9 : 0.5)
    };
  }

  /* ---------------- hero face grid ---------------- */
  const heroCanvas = document.getElementById('heroFaces');
  if (heroCanvas) {
    const ctx = heroCanvas.getContext('2d');
    const cols = 6;
    const rows = 6;
    const count = cols * rows;
    let seeds = [];
    let width = 300;
    let start = performance.now();
    let visible = true;
    let lastDraw = 0;

    function resize() {
      const rect = heroCanvas.parentElement.getBoundingClientRect();
      width = Math.max(220, rect.width || 320);
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      heroCanvas.width = Math.round(width * dpr);
      heroCanvas.height = Math.round(width * dpr);
      heroCanvas.style.width = '100%';
      heroCanvas.style.height = '100%';
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      draw(performance.now());
    }

    function regenerate() {
      seeds = [];
      for (let i = 0; i < count; i++) seeds.push((Math.random() * 1e9) | 0);
      start = performance.now();
      draw(performance.now());
    }

    function draw(now) {
      const pad = width * 0.02;
      const gap = width * 0.011;
      const tile = (width - pad * 2 - gap * (cols - 1)) / cols;
      ctx.clearRect(0, 0, width, width);

      for (let i = 0; i < count; i++) {
        const c = i % cols;
        const rw = Math.floor(i / cols);
        const x = pad + c * (tile + gap);
        const y = pad + rw * (tile + gap);

        const t = reduceMotion ? 1 : clamp((now - start - i * 22) / 480, 0, 1);
        if (t <= 0) continue;
        const ease = 1 - Math.pow(1 - t, 3);

        const seed = seeds[i];
        const wild = i % 7 === 0;
        const params = paramsFromSeed(seed, wild);

        let blink = 0;
        if (!reduceMotion && seed % 3 === 0) {
          const per = 6 + (seed % 5);
          const phase = ((seed % 97) / 97) * per;
          const tt = ((now / 1000) + phase) % per;
          if (tt < 0.16) blink = Math.sin((tt / 0.16) * Math.PI);
        }
        params.blink = blink;

        ctx.save();
        ctx.globalAlpha = ease;
        ctx.translate(x + tile / 2, y + tile / 2);
        ctx.scale(0.92 + 0.08 * ease, 0.92 + 0.08 * ease);
        ctx.translate(-tile / 2, -tile / 2);

        roundRect(ctx, 0, 0, tile, tile, tile * 0.16);
        ctx.save();
        ctx.clip();
        renderFace(ctx, tile, params, { bg: true });
        ctx.restore();

        ctx.strokeStyle = 'rgba(255,255,255,0.07)';
        ctx.lineWidth = 1;
        roundRect(ctx, 0.5, 0.5, tile - 1, tile - 1, tile * 0.16);
        ctx.stroke();
        ctx.restore();
      }
    }

    function loop(now) {
      if (visible && now - lastDraw > 33) {
        lastDraw = now;
        draw(now);
      }
      requestAnimationFrame(loop);
    }

    const regenBtn = document.getElementById('regenFaces');
    if (regenBtn) regenBtn.addEventListener('click', regenerate);

    if ('ResizeObserver' in window) {
      new ResizeObserver(resize).observe(heroCanvas.parentElement);
    } else {
      window.addEventListener('resize', resize);
    }

    if ('IntersectionObserver' in window) {
      new IntersectionObserver(function (entries) {
        visible = entries[0].isIntersecting;
      }, { threshold: 0 }).observe(heroCanvas);
    }

    regenerate();
    requestAnimationFrame(loop);
  }

  /* ---------------- architecture explorer ---------------- */
  const ARCH = [
    {
      key: 'input', col: 'enc', name: 'Вход · RGB', shape: '3×64×64', group: 'enc',
      title: 'Изображение на входе', layer: 'Tensor (B, 3, 64, 64)',
      in: '—', out: '3 × 64 × 64', params: 0,
      desc: 'Лицо приводится к размеру 64×64 и масштабируется в диапазон [0, 1]. Три канала — красный, зелёный и синий. Батч из 512 таких картинок подаётся в сеть за один шаг.',
      math: 'x ∈ R^(3×64×64), x ∈ [0, 1]'
    },
    {
      key: 'c1', col: 'enc', name: 'Conv 3 → 32', shape: '32×32×32', group: 'enc',
      title: 'Свёртка 3 → 32', layer: 'Conv2d(k=4, s=2, p=1) + ELU + BatchNorm2d',
      in: '3 × 64 × 64', out: '32 × 32 × 32', params: 1568 + 64,
      desc: 'Слой смотрит на картинку окном 4×4 и сдвигается на 2 пикселя. Разрешение падает вдвое, зато появляется 32 карты признаков: сеть учится видеть края, пятна света и простые цветовые переходы.',
      math: 'H_out = ⌊(64 + 2·1 − 4) / 2⌋ + 1 = 32'
    },
    {
      key: 'c2', col: 'enc', name: 'Conv 32 → 64', shape: '64×16×16', group: 'enc',
      title: 'Свёртка 32 → 64', layer: 'Conv2d(k=4, s=2, p=1) + ELU + BatchNorm2d',
      in: '32 × 32 × 32', out: '64 × 16 × 16', params: 32832 + 128,
      desc: 'Признаки становятся сложнее: углы, контуры глаз, форма носа. Пространство сжимается до 16×16, но каждый «пиксель» теперь описывает уже довольно крупный участок лица.',
      math: 'H_out = ⌊(32 + 2 − 4) / 2⌋ + 1 = 16'
    },
    {
      key: 'c3', col: 'enc', name: 'Conv 64 → 128', shape: '128×8×8', group: 'enc',
      title: 'Свёртка 64 → 128', layer: 'Conv2d(k=4, s=2, p=1) + ELU + BatchNorm2d',
      in: '64 × 16 × 16', out: '128 × 8 × 8', params: 131200 + 256,
      desc: 'Сеть переходит от деталей к частям лица: глаза, рот, причёска, овал. Каналов становится 128, а пространство — 8×8.',
      math: 'H_out = ⌊(16 + 2 − 4) / 2⌋ + 1 = 8'
    },
    {
      key: 'c4', col: 'enc', name: 'Conv 128 → 256', shape: '256×4×4', group: 'enc',
      title: 'Свёртка 128 → 256', layer: 'Conv2d(k=4, s=2, p=1) + ELU + BatchNorm2d',
      in: '128 × 8 × 8', out: '256 × 4 × 4', params: 524544 + 512,
      desc: 'Последний свёрточный слой. На выходе 256 карт 4×4 — компактное описание лица, в котором ещё сохранена пространственная структура.',
      math: 'H_out = ⌊(8 + 2 − 4) / 2⌋ + 1 = 4'
    },
    {
      key: 'flatten', col: 'enc', name: 'Flatten', shape: '4096', group: 'enc',
      title: 'Вытягиваем в вектор', layer: 'nn.Flatten()',
      in: '256 × 4 × 4', out: '4096', params: 0,
      desc: 'Тензор разворачивается в один длинный вектор из 4096 чисел. Дальше работают обычные полносвязные слои — им нужен плоский вход.',
      math: '256 · 4 · 4 = 4096'
    },
    {
      key: 'mean', col: 'lat', name: 'Linear → μ', shape: '128', group: 'lat',
      title: 'Среднее μ', layer: 'nn.Linear(4096, 128)',
      in: '4096', out: '128', params: 524416,
      desc: 'Первый из двух «голов» кодировщика. Превращает 4096 признаков в 128 чисел — наиболее вероятные координаты лица в латентном пространстве.',
      math: 'μ = W·h + b,  W ∈ R^(128×4096)'
    },
    {
      key: 'logvar', col: 'lat', name: 'Linear → log σ²', shape: '128', group: 'lat',
      title: 'Логарифм дисперсии', layer: 'nn.Linear(4096, 128)',
      in: '4096', out: '128', params: 524416,
      desc: 'Вторая «голова» предсказывает неопределённость по каждой координате. Логарифм берут для устойчивости: дисперсия всегда положительна, а log σ² может быть любым числом.',
      math: 'log σ² = W·h + b'
    },
    {
      key: 'sample', col: 'lat', name: 'Сэмплирование z', shape: '128', group: 'lat',
      title: 'Репараметризация', layer: 'z = μ + exp(log σ² / 2) ⊙ ε',
      in: 'μ, log σ²', out: '128', params: 0,
      desc: 'Берём случайный ε из N(0, I) и сдвигаем его средним, растягивая стандартным отклонением. Градиент проходит через μ и log σ², поэтому сеть можно обучать обычным backprop.',
      math: 'ε ~ N(0, I),  σ = exp(log σ² / 2),  z = μ + σ ⊙ ε'
    },
    {
      key: 'decin', col: 'dec', name: 'Linear → 4096', shape: '4096', group: 'dec',
      title: 'Разворачиваем латент', layer: 'nn.Linear(128, 4096)',
      in: '128', out: '4096', params: 528384,
      desc: 'Декодер начинает с 128 чисел и восстанавливает 4096 признаков. Информации мало, поэтому модель вынуждена использовать общие закономерности лиц, а не запоминать конкретные фото.',
      math: 'h = W·z + b,  W ∈ R^(4096×128)'
    },
    {
      key: 'reshape', col: 'dec', name: 'Reshape', shape: '256×4×4', group: 'dec',
      title: 'Возвращаем форму', layer: 'view(-1, 256, 4, 4)',
      in: '4096', out: '256 × 4 × 4', params: 0,
      desc: 'Плоский вектор снова становится тензором с каналами и пространственными осями — так с ним могут работать транспонированные свёртки.',
      math: '4096 = 256 · 4 · 4'
    },
    {
      key: 'd1', col: 'dec', name: 'ConvT 256 → 128', shape: '128×8×8', group: 'dec',
      title: 'Обратная свёртка 256 → 128', layer: 'ConvTranspose2d(k=4, s=2, p=1) + ELU + BatchNorm2d',
      in: '256 × 4 × 4', out: '128 × 8 × 8', params: 524416 + 256,
      desc: 'Транспонированная свёртка увеличивает разрешение вдвое. Из компактного описания начинают проступать крупные черты лица.',
      math: 'H_out = (4 − 1)·2 − 2·1 + 4 = 8'
    },
    {
      key: 'd2', col: 'dec', name: 'ConvT 128 → 64', shape: '64×16×16', group: 'dec',
      title: 'Обратная свёртка 128 → 64', layer: 'ConvTranspose2d(k=4, s=2, p=1) + ELU + BatchNorm2d',
      in: '128 × 8 × 8', out: '64 × 16 × 16', params: 131136 + 128,
      desc: 'Разрешение растёт до 16×16. Сеть уточняет положение глаз, носа и рта.',
      math: 'H_out = (8 − 1)·2 − 2 + 4 = 16'
    },
    {
      key: 'd3', col: 'dec', name: 'ConvT 64 → 32', shape: '32×32×32', group: 'dec',
      title: 'Обратная свёртка 64 → 32', layer: 'ConvTranspose2d(k=4, s=2, p=1) + ELU + BatchNorm2d',
      in: '64 × 16 × 16', out: '32 × 32 × 32', params: 32800 + 64,
      desc: 'Появляются текстуры: кожа, волосы, блики. Каналов меньше, зато детализация выше.',
      math: 'H_out = (16 − 1)·2 − 2 + 4 = 32'
    },
    {
      key: 'd4', col: 'dec', name: 'ConvT 32 → 3', shape: '3×64×64', group: 'dec',
      title: 'Выходной слой', layer: 'ConvTranspose2d(k=4, s=2, p=1) + Sigmoid',
      in: '32 × 32 × 32', out: '3 × 64 × 64', params: 1539,
      desc: 'Последняя свёртка выдаёт три цветовых канала. Sigmoid ограничивает значения отрезком [0, 1] — ровно то, что ждёт функция потерь и matplotlib при показе картинки.',
      math: 'x̂ = σ(W ⊛ z + b) ∈ [0, 1]^(3×64×64)'
    }
  ];

  const archDetail = document.getElementById('archDetail');
  if (archDetail) {
    const lists = {
      enc: document.getElementById('encList'),
      lat: document.getElementById('latList'),
      dec: document.getElementById('decList')
    };

    ARCH.forEach(function (a) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'arch-block';
      btn.dataset.key = a.key;
      btn.dataset.group = a.group;
      btn.innerHTML = '<span>' + a.name + '</span><span class="shape">' + a.shape + '</span>';
      btn.addEventListener('click', function () { selectArch(a.key); });
      lists[a.col].appendChild(btn);
    });

    const total = ARCH.reduce(function (s, a) { return s + a.params; }, 0);
    const totalEl = document.getElementById('totalParams');
    if (totalEl) totalEl.textContent = total.toLocaleString('ru-RU') + ' ≈ 2,96 млн';

    function selectArch(key) {
      const a = ARCH.find(function (x) { return x.key === key; });
      if (!a) return;
      $$('.arch-block').forEach(function (b) {
        b.classList.toggle('active', b.dataset.key === key);
      });
      archDetail.innerHTML =
        '<div>' +
          '<h3>' + a.title + '</h3>' +
          '<span class="layer">' + a.layer + '</span>' +
          '<p>' + a.desc + '</p>' +
          (a.math ? '<div class="formula">' + a.math + '</div>' : '') +
        '</div>' +
        '<div class="arch-stats">' +
          '<div class="arch-stat"><span>Вход</span><b>' + a.in + '</b></div>' +
          '<div class="arch-stat"><span>Выход</span><b>' + a.out + '</b></div>' +
          '<div class="arch-stat"><span>Параметры</span><b>' + (a.params ? a.params.toLocaleString('ru-RU') : 'нет') + '</b></div>' +
        '</div>';
    }

    selectArch('mean');
  }

  /* ---------------- beta experiment ---------------- */
  const betaRange = document.getElementById('betaRange');
  if (betaRange) {
    const betaVal = document.getElementById('betaVal');
    const barA = document.getElementById('barA');
    const barB = document.getElementById('barB');
    const barANum = document.getElementById('barANum');
    const barBNum = document.getElementById('barBNum');
    const betaText = document.getElementById('betaText');

    function updateBeta() {
      const b = parseFloat(betaRange.value);
      const detail = Math.round(clamp(100 - b * 32, 30, 100));
      const smooth = Math.round(clamp(30 + b * 33, 25, 100));

      betaVal.textContent = b.toFixed(1);
      barA.style.width = detail + '%';
      barB.style.width = smooth + '%';
      barANum.textContent = detail + '%';
      barBNum.textContent = smooth + '%';

      if (b < 0.45) {
        betaText.textContent = 'KL почти не давит: детали чёткие, но латентное пространство «дырявое». Случайная точка может декодироваться в мусор.';
      } else if (b < 0.9) {
        betaText.textContent = 'Ослабленный KL: сеть цепляется за детали, но гладкость пространства страдает.';
      } else if (b <= 1.15) {
        betaText.textContent = 'Баланс из статьи: сеть достаточно точно восстанавливает лица, а латентное пространство остаётся непрерывным.';
      } else if (b <= 1.6) {
        betaText.textContent = 'Усиленный KL: пространство становится глаже, но реконструкция — мягче и размытее.';
      } else {
        betaText.textContent = 'Сильный KL: модель жертвует деталями ради почти идеально нормального латента. Лица теряют индивидуальность.';
      }
    }

    betaRange.addEventListener('input', updateBeta);
    updateBeta();
  }

  /* ---------------- loss curve ---------------- */
  const curveCanvas = document.getElementById('lossCurve');
  if (curveCanvas) {
    const ctx = curveCanvas.getContext('2d');
    let cw = 600, ch = 232, progress = reduceMotion ? 1 : 0, started = false;
    const noise = mulberry32(7);
    const samples = [];
    for (let i = 0; i <= 160; i++) {
      const t = i / 160;
      const base = 0.16 + 0.84 * Math.exp(-0.62 * t * 5);
      samples.push({ t: t, v: base + (noise() - 0.5) * 0.018 * (1 - t * 0.7) });
    }

    function drawCurve() {
      ctx.clearRect(0, 0, cw, ch);
      const padL = 44, padR = 14, padT = 18, padB = 30;
      const w = cw - padL - padR;
      const h = ch - padT - padB;

      ctx.strokeStyle = 'rgba(255,255,255,0.06)';
      ctx.lineWidth = 1;
      for (let i = 0; i <= 4; i++) {
        const y = padT + (h * i) / 4;
        ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + w, y); ctx.stroke();
      }
      for (let e = 1; e <= 5; e++) {
        const x = padL + (w * (e - 1)) / 4;
        ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, padT + h); ctx.stroke();
        ctx.fillStyle = 'rgba(255,255,255,0.32)';
        ctx.font = '10px ui-monospace, monospace';
        ctx.textAlign = 'center';
        ctx.fillText(String(e), x, ch - 10);
      }

      ctx.fillStyle = 'rgba(255,255,255,0.32)';
      ctx.font = '10px ui-monospace, monospace';
      ctx.textAlign = 'right';
      ctx.fillText('loss', padL - 8, padT + 4);
      ctx.fillText('0', padL - 8, padT + h + 3);

      const shown = Math.max(1, Math.floor(samples.length * progress));
      const pts = [];
      for (let i = 0; i < shown; i++) {
        const s = samples[i];
        pts.push({
          x: padL + s.t * w,
          y: padT + h - clamp(s.v, 0, 1.05) * h
        });
      }
      if (pts.length < 2) return;

      const fill = ctx.createLinearGradient(0, padT, 0, padT + h);
      fill.addColorStop(0, 'rgba(139,92,246,0.28)');
      fill.addColorStop(1, 'rgba(34,211,238,0.02)');
      ctx.beginPath();
      ctx.moveTo(pts[0].x, padT + h);
      pts.forEach(function (p) { ctx.lineTo(p.x, p.y); });
      ctx.lineTo(pts[pts.length - 1].x, padT + h);
      ctx.closePath();
      ctx.fillStyle = fill;
      ctx.fill();

      const stroke = ctx.createLinearGradient(padL, 0, padL + w, 0);
      stroke.addColorStop(0, '#a78bfa');
      stroke.addColorStop(0.6, '#8b5cf6');
      stroke.addColorStop(1, '#22d3ee');
      ctx.beginPath();
      pts.forEach(function (p, i) { i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y); });
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 2.4;
      ctx.lineJoin = 'round';
      ctx.lineCap = 'round';
      ctx.shadowColor = 'rgba(139,92,246,0.55)';
      ctx.shadowBlur = 14;
      ctx.stroke();
      ctx.shadowBlur = 0;
    }

    function animateCurve() {
      if (started) return;
      started = true;
      const t0 = performance.now();
      function frame(now) {
        progress = reduceMotion ? 1 : clamp((now - t0) / 1300, 0, 1);
        drawCurve();
        if (progress < 1) requestAnimationFrame(frame);
      }
      requestAnimationFrame(frame);
    }

    function resizeCurve() {
      const rect = curveCanvas.parentElement.getBoundingClientRect();
      cw = Math.max(240, rect.width || 600);
      ch = Math.max(160, rect.height || 232);
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      curveCanvas.width = Math.round(cw * dpr);
      curveCanvas.height = Math.round(ch * dpr);
      curveCanvas.style.width = '100%';
      curveCanvas.style.height = '100%';
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      drawCurve();
    }

    if ('ResizeObserver' in window) new ResizeObserver(resizeCurve).observe(curveCanvas.parentElement);
    else window.addEventListener('resize', resizeCurve);

    if ('IntersectionObserver' in window) {
      new IntersectionObserver(function (entries) {
        if (entries[0].isIntersecting) animateCurve();
      }, { threshold: 0.3 }).observe(curveCanvas);
    } else {
      animateCurve();
    }

    resizeCurve();
  }

  /* ---------------- face editor ---------------- */
  const editorCanvas = document.getElementById('editorFace');
  if (editorCanvas) {
    const ctx = editorCanvas.getContext('2d');
    const FEATURES = [
      { key: 'smile', code: 'Smiling', ru: 'Улыбка' },
      { key: 'male', code: 'Male', ru: 'Мужской пол' },
      { key: 'glasses', code: 'Eyeglasses', ru: 'Очки' },
      { key: 'blond', code: 'Blond_Hair', ru: 'Светлые волосы' },
      { key: 'young', code: 'Young', ru: 'Молодость' },
      { key: 'pale', code: 'Pale_Skin', ru: 'Бледная кожа' },
      { key: 'makeup', code: 'Heavy_Makeup', ru: 'Яркий макияж' },
      { key: 'mustache', code: 'Mustache', ru: 'Усы' }
    ];

    const values = {};
    const outputs = {};
    const inputs = {};
    FEATURES.forEach(function (f) { values[f.key] = 0; });

    const sliderBox = document.getElementById('sliders');
    FEATURES.forEach(function (f) {
      const row = document.createElement('div');
      row.className = 'slider-row';
      row.innerHTML =
        '<div class="slider-top">' +
          '<label for="sl-' + f.key + '">' + f.ru + '<span class="code">' + f.code + '</span></label>' +
          '<output id="val-' + f.key + '" for="sl-' + f.key + '">0.0</output>' +
        '</div>' +
        '<input id="sl-' + f.key + '" type="range" min="-3" max="3" step="0.1" value="0" aria-label="' + f.ru + '">';
      sliderBox.appendChild(row);

      const input = row.querySelector('input');
      const out = row.querySelector('output');
      inputs[f.key] = input;
      outputs[f.key] = out;

      input.addEventListener('input', function () {
        const v = parseFloat(input.value);
        values[f.key] = v;
        out.textContent = (v > 0 ? '+' : '') + v.toFixed(1);
        paint();
      });
    });

    const bases = [];
    for (let i = 0; i < 50; i++) {
      bases.push(i < 30 ? paramsFromSeed(101 + i * 37, false) : paramsFromSeed(50021 + i * 911, true));
    }

    let idx = 0;
    let size = 360;

    function applyDeltas(base, v) {
      const p = Object.assign({}, base);
      p.smile = clamp(base.smile + v.smile / 3, -1, 1);
      p.male = clamp(base.male + v.male / 3, 0, 1);
      p.glasses = clamp(base.glasses + v.glasses / 3, 0, 1);
      p.blond = clamp(base.blond + v.blond / 3, 0, 1);
      p.young = clamp(base.young + v.young / 3, 0, 1);
      p.pale = clamp(base.pale + v.pale / 3, 0, 1);
      p.makeup = clamp(base.makeup + v.makeup / 3, 0, 1);
      p.mustache = clamp(base.mustache + v.mustache / 3, 0, 1);
      return p;
    }

    function paint() {
      ctx.clearRect(0, 0, size, size);
      renderFace(ctx, size, applyDeltas(bases[idx], values), { bg: true });
    }

    const sourceEl = document.getElementById('faceSource');
    const counterEl = document.getElementById('faceCounter');
    const wrapEl = document.getElementById('faceWrap');

    function updateMeta() {
      const real = idx < 30;
      sourceEl.textContent = real ? 'Реальное из датасета' : 'Сгенерированное (шум)';
      sourceEl.className = 'badge ' + (real ? 'real' : 'gen');
      counterEl.textContent = 'Лицо ' + (idx + 1) + ' / ' + bases.length;
    }

    function popFace() {
      wrapEl.classList.remove('pop');
      void wrapEl.offsetWidth;
      wrapEl.classList.add('pop');
    }

    function setFace(n) {
      idx = (n + bases.length) % bases.length;
      updateMeta();
      popFace();
      paint();
    }

    document.getElementById('prevFace').addEventListener('click', function () { setFace(idx - 1); });
    document.getElementById('nextFace').addEventListener('click', function () { setFace(idx + 1); });
    document.getElementById('resetSliders').addEventListener('click', function () {
      FEATURES.forEach(function (f) {
        values[f.key] = 0;
        inputs[f.key].value = '0';
        outputs[f.key].textContent = '0.0';
      });
      paint();
    });

    function resizeEditor() {
      const rect = editorCanvas.parentElement.getBoundingClientRect();
      size = Math.max(160, rect.width || 360);
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      editorCanvas.width = Math.round(size * dpr);
      editorCanvas.height = Math.round(size * dpr);
      editorCanvas.style.width = '100%';
      editorCanvas.style.height = '100%';
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      paint();
    }

    if ('ResizeObserver' in window) new ResizeObserver(resizeEditor).observe(editorCanvas.parentElement);
    else window.addEventListener('resize', resizeEditor);

    updateMeta();
    resizeEditor();
  }

  /* ---------------- latent space map ---------------- */
  const mapCanvas = document.getElementById('latentMap');
  const latentFaceCanvas = document.getElementById('latentFace');
  if (mapCanvas && latentFaceCanvas) {
    const ctx = mapCanvas.getContext('2d');
    const fctx = latentFaceCanvas.getContext('2d');
    let mw = 520, mh = 325, fsize = 240;
    let dragging = false;
    const pos = { x: 0.18, y: -0.22 };
    const target = { x: 0.18, y: -0.22 };

    const rng = mulberry32(20240202);
    const clusters = [];
    const hues = [262, 190, 322, 214, 285];
    for (let c = 0; c < 5; c++) {
      const ang = (c / 5) * Math.PI * 2 + 0.4;
      clusters.push({
        x: Math.cos(ang) * 0.5,
        y: Math.sin(ang) * 0.42,
        sx: 0.13 + rng() * 0.1,
        sy: 0.11 + rng() * 0.1,
        hue: hues[c]
      });
    }
    const points = [];
    clusters.forEach(function (cl) {
      for (let i = 0; i < 88; i++) {
        const a = rng() * Math.PI * 2;
        const rr = Math.sqrt(rng());
        points.push({
          x: clamp(cl.x + Math.cos(a) * rr * cl.sx * 2.1, -1, 1),
          y: clamp(cl.y + Math.sin(a) * rr * cl.sy * 2.1, -1, 1),
          hue: cl.hue,
          alpha: 0.3 + rng() * 0.45,
          radius: 1.1 + rng() * 1.1
        });
      }
    });

    const PAD = 26;

    function toPx(x, y) {
      return {
        px: PAD + ((x + 1) / 2) * (mw - PAD * 2),
        py: PAD + ((1 - (y + 1) / 2)) * (mh - PAD * 2)
      };
    }

    function drawMap() {
      ctx.clearRect(0, 0, mw, mh);
      const bg = ctx.createRadialGradient(mw * 0.5, mh * 0.45, 8, mw * 0.5, mh * 0.45, Math.max(mw, mh) * 0.8);
      bg.addColorStop(0, '#101425');
      bg.addColorStop(1, '#05070d');
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, mw, mh);

      ctx.strokeStyle = 'rgba(255,255,255,0.045)';
      ctx.lineWidth = 1;
      for (let i = 1; i < 6; i++) {
        const x = PAD + ((mw - PAD * 2) * i) / 6;
        const y = PAD + ((mh - PAD * 2) * i) / 6;
        ctx.beginPath(); ctx.moveTo(x, PAD); ctx.lineTo(x, mh - PAD); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(PAD, y); ctx.lineTo(mw - PAD, y); ctx.stroke();
      }
      ctx.strokeStyle = 'rgba(255,255,255,0.09)';
      ctx.beginPath(); ctx.moveTo(mw / 2, PAD); ctx.lineTo(mw / 2, mh - PAD); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(PAD, mh / 2); ctx.lineTo(mw - PAD, mh / 2); ctx.stroke();

      points.forEach(function (p) {
        const c = toPx(p.x, p.y);
        ctx.fillStyle = 'hsla(' + p.hue + ', 80%, 70%, ' + p.alpha + ')';
        ctx.beginPath();
        ctx.arc(c.px, c.py, p.radius, 0, Math.PI * 2);
        ctx.fill();
      });

      const c0 = toPx(0, 0);
      const cp = toPx(pos.x, pos.y);

      ctx.setLineDash([4, 5]);
      ctx.strokeStyle = 'rgba(34,211,238,0.35)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(c0.px, c0.py);
      ctx.lineTo(cp.px, cp.py);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.strokeStyle = 'rgba(34,211,238,0.28)';
      ctx.beginPath();
      ctx.moveTo(cp.px - 14, cp.py); ctx.lineTo(cp.px - 5, cp.py);
      ctx.moveTo(cp.px + 5, cp.py); ctx.lineTo(cp.px + 14, cp.py);
      ctx.moveTo(cp.px, cp.py - 14); ctx.lineTo(cp.px, cp.py - 5);
      ctx.moveTo(cp.px, cp.py + 5); ctx.lineTo(cp.px, cp.py + 14);
      ctx.stroke();

      const glow = ctx.createRadialGradient(cp.px, cp.py, 0, cp.px, cp.py, 26);
      glow.addColorStop(0, 'rgba(34,211,238,0.45)');
      glow.addColorStop(1, 'rgba(34,211,238,0)');
      ctx.fillStyle = glow;
      ctx.beginPath(); ctx.arc(cp.px, cp.py, 26, 0, Math.PI * 2); ctx.fill();

      ctx.fillStyle = '#22d3ee';
      ctx.beginPath(); ctx.arc(cp.px, cp.py, 5, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = '#e9ecf5';
      ctx.lineWidth = 1.6;
      ctx.beginPath(); ctx.arc(cp.px, cp.py, 8.5, 0, Math.PI * 2); ctx.stroke();

      ctx.fillStyle = 'rgba(255,255,255,0.35)';
      ctx.font = '10px ui-monospace, monospace';
      ctx.fillText('z₁', mw - PAD - 12, mh / 2 + 14);
      ctx.fillText('z₂', mw / 2 + 8, PAD + 4);
    }

    function latentParams(x, y) {
      return {
        seed: 4242,
        skin: clamp(0.45 + 0.2 * y, 0, 1),
        warm: clamp(x * 0.7, -1, 1),
        male: sigmoid(x * 1.8),
        glasses: smoothstep(0.55, 0.95, 0.5 - 0.5 * x - 0.5 * y),
        blond: smoothstep(0.55, 0.95, 0.5 - 0.55 * x + 0.35 * y),
        young: clamp(0.5 + 0.38 * y, 0, 1),
        pale: clamp(0.5 + 0.4 * x, 0, 1),
        makeup: smoothstep(0.5, 0.95, 0.5 + 0.45 * x - 0.35 * y),
        mustache: 0,
        smile: clamp(y * 0.95, -1, 1)
      };
    }

    function drawLatentFace() {
      fctx.clearRect(0, 0, fsize, fsize);
      renderFace(fctx, fsize, latentParams(pos.x, pos.y), { bg: true });
    }

    const lxEl = document.getElementById('lx');
    const lyEl = document.getElementById('ly');

    function updateReadout() {
      lxEl.textContent = pos.x.toFixed(2).replace('-', '−');
      lyEl.textContent = pos.y.toFixed(2).replace('-', '−');
    }

    function setPos(x, y) {
      pos.x = target.x = clamp(x, -1, 1);
      pos.y = target.y = clamp(y, -1, 1);
      drawMap();
      drawLatentFace();
      updateReadout();
    }

    function pointerToNorm(e) {
      const rect = mapCanvas.getBoundingClientRect();
      const x = ((e.clientX - rect.left - PAD) / (rect.width - PAD * 2)) * 2 - 1;
      const y = 1 - ((e.clientY - rect.top - PAD) / (rect.height - PAD * 2)) * 2;
      return { x: clamp(x, -1, 1), y: clamp(y, -1, 1) };
    }

    mapCanvas.addEventListener('pointerdown', function (e) {
      dragging = true;
      if (mapCanvas.setPointerCapture) mapCanvas.setPointerCapture(e.pointerId);
      const p = pointerToNorm(e);
      setPos(p.x, p.y);
    });
    mapCanvas.addEventListener('pointermove', function (e) {
      if (!dragging) return;
      const p = pointerToNorm(e);
      setPos(p.x, p.y);
    });
    function endDrag() { dragging = false; }
    mapCanvas.addEventListener('pointerup', endDrag);
    mapCanvas.addEventListener('pointercancel', endDrag);
    mapCanvas.addEventListener('pointerleave', endDrag);

    const randomBtn = document.getElementById('randomPoint');
    if (randomBtn) {
      randomBtn.addEventListener('click', function () {
        const a = Math.random() * Math.PI * 2;
        const r = 0.25 + Math.random() * 0.65;
        target.x = clamp(Math.cos(a) * r, -1, 1);
        target.y = clamp(Math.sin(a) * r, -1, 1);
      });
    }
    const centerBtn = document.getElementById('centerPoint');
    if (centerBtn) centerBtn.addEventListener('click', function () { target.x = 0; target.y = 0; });

    function resizeMap() {
      const rect = mapCanvas.parentElement.getBoundingClientRect();
      mw = Math.max(240, rect.width || 520);
      mh = Math.max(150, rect.height || mw * 0.625);
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      mapCanvas.width = Math.round(mw * dpr);
      mapCanvas.height = Math.round(mh * dpr);
      mapCanvas.style.width = '100%';
      mapCanvas.style.height = '100%';
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      drawMap();
    }

    function resizeLatentFace() {
      const rect = latentFaceCanvas.parentElement.getBoundingClientRect();
      fsize = Math.max(120, rect.width || 240);
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      latentFaceCanvas.width = Math.round(fsize * dpr);
      latentFaceCanvas.height = Math.round(fsize * dpr);
      latentFaceCanvas.style.width = '100%';
      latentFaceCanvas.style.height = '100%';
      fctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      drawLatentFace();
    }

    if ('ResizeObserver' in window) {
      new ResizeObserver(resizeMap).observe(mapCanvas.parentElement);
      new ResizeObserver(resizeLatentFace).observe(latentFaceCanvas.parentElement);
    } else {
      window.addEventListener('resize', function () { resizeMap(); resizeLatentFace(); });
    }

    function tick() {
      const dx = target.x - pos.x;
      const dy = target.y - pos.y;
      if (Math.abs(dx) > 0.0004 || Math.abs(dy) > 0.0004) {
        pos.x += dx * 0.2;
        pos.y += dy * 0.2;
        drawMap();
        drawLatentFace();
        updateReadout();
      }
      requestAnimationFrame(tick);
    }

    resizeMap();
    resizeLatentFace();
    updateReadout();
    requestAnimationFrame(tick);
  }

  /* ---------------- code viewer ---------------- */
  const codeBody = document.getElementById('codeBody');
  if (codeBody) {
    const trainEl = document.getElementById('src-train');
    const editEl = document.getElementById('src-edit');
    const sources = {
      train: { name: 'pr_1.py', text: (trainEl ? trainEl.textContent : '').replace(/^\n+|\n+$/g, '') },
      edit: { name: 'test_1.py', text: (editEl ? editEl.textContent : '').replace(/^\n+|\n+$/g, '') }
    };
    let currentKey = 'train';

    const escapeHtml = function (s) {
      return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
    };

    const TOKEN_RE = /("""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|(#[^\n]*)|(@[A-Za-z_]\w*)|\b(class|def|return|for|in|if|else|elif|import|from|as|with|not|and|or|is|None|True|False|self|lambda|global|pass|break|continue|try|except|raise|while|yield|del|print)\b|\b(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\b|\b(nn|torch|plt|np|os|data|optim|tqdm|Image|Button|Slider|tfs_v2|torchvision|matplotlib)\b/g;

    function tokenize(line) {
      return escapeHtml(line).replace(TOKEN_RE, function (m, str, com, dec, kw, num, mod) {
        const cls = str ? 'tok-str' : com ? 'tok-com' : dec ? 'tok-dec' : kw ? 'tok-kw' : num ? 'tok-num' : 'tok-mod';
        return '<span class="' + cls + '">' + m + '</span>';
      });
    }

    function renderCode(key) {
      currentKey = key;
      const src = sources[key];
      if (!src) return;
      codeBody.innerHTML = src.text.split('\n').map(function (line, i) {
        const hl = tokenize(line);
        return '<div class="code-line"><span class="ln">' + (i + 1) + '</span><span class="lc">' + (hl || ' ') + '</span></div>';
      }).join('');
      codeBody.scrollTop = 0;

      $$('.tab').forEach(function (t) {
        t.classList.toggle('active', t.dataset.src === key);
      });
      const dl = document.getElementById('downloadCode');
      if (dl) {
        dl.setAttribute('href', src.name);
        dl.setAttribute('download', src.name);
      }
    }

    $$('.tab').forEach(function (t) {
      t.addEventListener('click', function () { renderCode(t.dataset.src); });
    });

    const copyBtn = document.getElementById('copyCode');
    if (copyBtn) {
      copyBtn.addEventListener('click', function () {
        const text = sources[currentKey].text;
        const done = function () {
          const old = copyBtn.textContent;
          copyBtn.textContent = 'Скопировано ✓';
          setTimeout(function () { copyBtn.textContent = old; }, 1600);
        };
        if (navigator.clipboard && navigator.clipboard.writeText) {
          navigator.clipboard.writeText(text).then(done).catch(function () { fallbackCopy(text, done); });
        } else {
          fallbackCopy(text, done);
        }
      });
    }

    function fallbackCopy(text, done) {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      try { document.execCommand('copy'); done(); } catch (e) { /* ignore */ }
      document.body.removeChild(ta);
    }

    renderCode('train');
  }

  /* ---------------- navigation & reveal ---------------- */
  const navLinks = $$('.nav-links a');
  const sections = $$('main section[id]');
  const progressEl = document.getElementById('navProgress');

  function onScroll() {
    const y = window.scrollY + 130;
    let current = sections.length ? sections[0].id : '';
    sections.forEach(function (s) {
      const top = s.getBoundingClientRect().top + window.scrollY;
      if (top <= y) current = s.id;
    });
    navLinks.forEach(function (a) {
      a.classList.toggle('active', a.getAttribute('href') === '#' + current);
    });
    if (progressEl) {
      const max = document.documentElement.scrollHeight - window.innerHeight;
      progressEl.style.transform = 'scaleX(' + (max > 0 ? clamp(window.scrollY / max, 0, 1) : 0) + ')';
    }
  }

  window.addEventListener('scroll', onScroll, { passive: true });
  window.addEventListener('resize', onScroll);
  onScroll();

  const revealEls = $$('.reveal');
  if (reduceMotion || !('IntersectionObserver' in window)) {
    revealEls.forEach(function (el) { el.classList.add('in'); });
  } else {
    const io = new IntersectionObserver(function (entries) {
      entries.forEach(function (en) {
        if (en.isIntersecting) {
          en.target.classList.add('in');
          io.unobserve(en.target);
        }
      });
    }, { threshold: 0.1, rootMargin: '0px 0px -36px 0px' });
    revealEls.forEach(function (el) { io.observe(el); });
  }
})();



