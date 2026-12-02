/* VAE CelebA Lab — интерактивная страница */
(function () {
  'use strict';

  /* ---------------- helpers ---------------- */
  const $ = (sel, root) => (root || document).querySelector(sel);
  const $$ = (sel, root) => Array.from((root || document).querySelectorAll(sel));
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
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

  /* ---------------- hero face grid ---------------- */
  const heroCanvas = document.getElementById('heroFaces');
  if (heroCanvas && window.VAE_DATA) {
    const ctx = heroCanvas.getContext('2d');
    const cols = 6;
    const rows = 6;
    const count = cols * rows;
    const POOL = window.VAE_DATA.hero || 72;
    const images = [];

    for (let i = 0; i < POOL; i++) {
      const im = new Image();
      im.src = 'assets/gen/g-' + String(i + 1).padStart(2, '0') + '.jpg';
      images.push(im);
    }

    let order = [];
    let width = 300;
    let start = performance.now();
    let visible = true;
    let lastDraw = 0;

    function shuffle() {
      const idx = images.map(function (_, i) { return i; });
      for (let i = idx.length - 1; i > 0; i--) {
        const j = (Math.random() * (i + 1)) | 0;
        const t = idx[i]; idx[i] = idx[j]; idx[j] = t;
      }
      order = idx.slice(0, count);
    }

    function resize() {
      const rect = heroCanvas.parentElement.getBoundingClientRect();
      width = Math.max(220, rect.width || 320);
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      heroCanvas.width = Math.round(width * dpr);
      heroCanvas.height = Math.round(width * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      draw(performance.now());
    }

    function draw(now) {
      const pad = width * 0.02;
      const gap = width * 0.011;
      const tile = (width - pad * 2 - gap * (cols - 1)) / cols;
      ctx.clearRect(0, 0, width, width);

      for (let i = 0; i < count; i++) {
        const c = i % cols;
        const rw = (i / cols) | 0;
        const x = pad + c * (tile + gap);
        const y = pad + rw * (tile + gap);

        const t = reduceMotion ? 1 : clamp((now - start - i * 22) / 520, 0, 1);
        if (t <= 0) continue;
        const ease = 1 - Math.pow(1 - t, 3);
        const scale = 0.9 + 0.1 * ease;

        ctx.save();
        ctx.globalAlpha = ease;
        ctx.translate(x + tile / 2, y + tile / 2);
        ctx.scale(scale, scale);
        ctx.translate(-tile / 2, -tile / 2);

        roundRect(ctx, 0, 0, tile, tile, tile * 0.16);
        ctx.save();
        ctx.clip();
        const im = images[order[i]];
        if (im && im.complete && im.naturalWidth) {
          ctx.drawImage(im, 0, 0, tile, tile);
        } else {
          ctx.fillStyle = '#141a2b';
          ctx.fillRect(0, 0, tile, tile);
        }
        ctx.restore();

        ctx.strokeStyle = 'rgba(255,255,255,0.09)';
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
    if (regenBtn) {
      regenBtn.addEventListener('click', function () {
        shuffle();
        start = performance.now();
        draw(performance.now());
      });
    }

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

    shuffle();
    resize();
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
  if (editorCanvas && window.VAE_DATA) {
    const ctx = editorCanvas.getContext('2d');
    const D = window.VAE_DATA;
    const FEATURES = D.features;
    const values = {};
    const inputs = {};
    const outputs = {};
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
        updateMeta();
        schedule();
      });
    });

    const bases = D.bases;
    let idx = 0;
    let size = 360;
    let showOriginal = false;
    const photoCache = {};

    function anySlider() {
      for (let i = 0; i < FEATURES.length; i++) {
        if (values[FEATURES[i].key] !== 0) return true;
      }
      return false;
    }

    function zNow() {
      const z = Float32Array.from(bases[idx].z);
      for (let i = 0; i < FEATURES.length; i++) {
        const w = values[FEATURES[i].key];
        if (!w) continue;
        const v = D.attrVecs[i];
        for (let j = 0; j < 128; j++) z[j] += w * v[j];
      }
      return z;
    }

    function drawPhoto(src) {
      const done = function (img) {
        ctx.clearRect(0, 0, size, size);
        const s = Math.max(size / img.width, size / img.height);
        const w = img.width * s;
        const h = img.height * s;
        ctx.drawImage(img, (size - w) / 2, (size - h) / 2, w, h);
      };
      const cached = photoCache[src];
      if (cached && cached.complete && cached.naturalWidth) { done(cached); return; }
      const im = new Image();
      im.onload = function () { done(im); };
      im.src = src;
      photoCache[src] = im;
    }

    function drawNow() {
      const b = bases[idx];
      if (showOriginal && b.photo) { drawPhoto(b.photo); return; }
      if (window.VAE) window.VAE.paint(ctx, zNow(), size, size);
    }

    let queued = false;
    function schedule() {
      if (queued) return;
      queued = true;
      requestAnimationFrame(function () {
        queued = false;
        drawNow();
      });
    }

    const sourceEl = document.getElementById('faceSource');
    const counterEl = document.getElementById('faceCounter');
    const wrapEl = document.getElementById('faceWrap');
    const attrsEl = document.getElementById('faceAttrs');
    const noteEl = document.getElementById('faceNote');
    const toggleEl = document.getElementById('toggleOriginal');

    function updateMeta() {
      const b = bases[idx];
      const edited = anySlider();
      let text, cls;
      if (showOriginal) {
        text = 'Оригинал из датасета';
        cls = 'real';
      } else if (b.kind === 'noise') {
        text = edited ? 'Отредактировано моделью' : 'Сгенерировано из шума';
        cls = 'gen';
      } else {
        text = edited ? 'Отредактировано моделью' : 'Реконструкция (z = μ)';
        cls = 'real';
      }
      sourceEl.textContent = text;
      sourceEl.className = 'badge ' + cls;
      counterEl.textContent = 'Лицо ' + (idx + 1) + ' / ' + bases.length;

      if (toggleEl) {
        toggleEl.disabled = b.kind !== 'real';
        toggleEl.classList.toggle('is-on', showOriginal);
        toggleEl.textContent = showOriginal ? 'К модели' : 'Оригинал';
      }

      if (attrsEl) {
        attrsEl.innerHTML = '';
        if (b.kind === 'real' && !showOriginal) {
          const on = FEATURES.filter(function (f) { return b.attrs && b.attrs[f.key]; });
          const label = document.createElement('span');
          label.className = 'chip-label';
          label.textContent = on.length ? 'В датасете:' : 'Без этих атрибутов';
          attrsEl.appendChild(label);
          on.forEach(function (f) {
            const chip = document.createElement('span');
            chip.className = 'chip on';
            chip.textContent = f.ru;
            attrsEl.appendChild(chip);
          });
        }
      }

      if (noteEl) {
        noteEl.textContent = b.kind === 'real'
          ? 'Реальное фото закодировано в μ и восстановлено декодером. Ползунки двигают z по выученным направлениям. После 5 эпох обучения декодер даёт мягкую картинку 64×64 — это нормальный результат.'
          : 'Случайный вектор z ~ N(0, I) без исходного фото — так модель придумывает новые лица.';
      }
    }

    function popFace() {
      wrapEl.classList.remove('pop');
      void wrapEl.offsetWidth;
      wrapEl.classList.add('pop');
    }

    function setFace(n) {
      idx = (n + bases.length) % bases.length;
      showOriginal = false;
      updateMeta();
      popFace();
      schedule();
    }

    document.getElementById('prevFace').addEventListener('click', function () { setFace(idx - 1); });
    document.getElementById('nextFace').addEventListener('click', function () { setFace(idx + 1); });
    document.getElementById('resetSliders').addEventListener('click', function () {
      FEATURES.forEach(function (f) {
        values[f.key] = 0;
        inputs[f.key].value = '0';
        outputs[f.key].textContent = '0.0';
      });
      showOriginal = false;
      updateMeta();
      schedule();
    });

    if (toggleEl) {
      toggleEl.addEventListener('click', function () {
        if (bases[idx].kind !== 'real') return;
        showOriginal = !showOriginal;
        updateMeta();
        schedule();
      });
    }

    function resizeEditor() {
      const rect = editorCanvas.parentElement.getBoundingClientRect();
      size = Math.max(160, rect.width || 360);
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      editorCanvas.width = Math.round(size * dpr);
      editorCanvas.height = Math.round(size * dpr);
      editorCanvas.style.width = '100%';
      editorCanvas.style.height = '100%';
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      schedule();
    }

    if ('ResizeObserver' in window) new ResizeObserver(resizeEditor).observe(editorCanvas.parentElement);
    else window.addEventListener('resize', resizeEditor);

    updateMeta();
    resizeEditor();
  }

  /* ---------------- latent space map ---------------- */
  const mapCanvas = document.getElementById('latentMap');
  const latentFaceCanvas = document.getElementById('latentFace');
  if (mapCanvas && latentFaceCanvas && window.VAE_DATA) {
    const ctx = mapCanvas.getContext('2d');
    const fctx = latentFaceCanvas.getContext('2d');
    const D = window.VAE_DATA;
    const L = D.latent;
    const N = L.n;
    const center = L.center;
    const axisX = D.attrVecs[1];  // Male
    const axisY = D.attrVecs[0];  // Smiling

    const images = [];
    let loaded = 0;
    for (let i = 0; i < N * N; i++) {
      const im = new Image();
      im.onload = function () {
        loaded++;
        if (loaded === N * N) drawMap();
      };
      im.src = 'assets/latent/l-' + String(i).padStart(3, '0') + '.jpg';
      images.push(im);
    }

    let mw = 520;
    let mh = 520;
    let fsize = 240;
    let dragging = false;
    const pos = { x: 0.12, y: -0.18 };
    const target = { x: 0.12, y: -0.18 };
    const PAD = 30;

    function toPx(x, y) {
      return {
        px: PAD + ((x + 1) / 2) * (mw - PAD * 2),
        py: PAD + ((1 - (y + 1) / 2)) * (mh - PAD * 2)
      };
    }

    function drawMap() {
      if (!mw || !mh) return;
      ctx.clearRect(0, 0, mw, mh);
      const inner = Math.min(mw, mh) - PAD * 2;
      const tile = inner / N;
      const x0 = (mw - inner) / 2;
      const y0 = (mh - inner) / 2;

      ctx.fillStyle = '#05070d';
      ctx.fillRect(0, 0, mw, mh);

      for (let i = 0; i < N * N; i++) {
        const c = i % N;
        const r = (i / N) | 0;
        const x = x0 + c * tile;
        const y = y0 + (N - 1 - r) * tile;
        const im = images[i];
        if (im.complete && im.naturalWidth) {
          ctx.drawImage(im, x, y, tile + 0.6, tile + 0.6);
        } else {
          ctx.fillStyle = '#0d1120';
          ctx.fillRect(x, y, tile, tile);
        }
      }

      ctx.fillStyle = 'rgba(5, 7, 13, 0.2)';
      ctx.fillRect(x0, y0, inner, inner);

      ctx.strokeStyle = 'rgba(255,255,255,0.07)';
      ctx.lineWidth = 1;
      const step = inner / 4;
      for (let i = 1; i < 4; i++) {
        ctx.beginPath();
        ctx.moveTo(x0 + step * i, y0);
        ctx.lineTo(x0 + step * i, y0 + inner);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(x0, y0 + step * i);
        ctx.lineTo(x0 + inner, y0 + step * i);
        ctx.stroke();
      }
      ctx.strokeStyle = 'rgba(255,255,255,0.14)';
      ctx.strokeRect(x0 + 0.5, y0 + 0.5, inner - 1, inner - 1);

      const c0 = { px: x0 + inner / 2, py: y0 + inner / 2 };
      const cp = toPx(pos.x, pos.y);

      ctx.setLineDash([4, 5]);
      ctx.strokeStyle = 'rgba(34,211,238,0.35)';
      ctx.beginPath();
      ctx.moveTo(c0.px, c0.py);
      ctx.lineTo(cp.px, cp.py);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.strokeStyle = 'rgba(34,211,238,0.3)';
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

      ctx.fillStyle = 'rgba(255,255,255,0.42)';
      ctx.font = '10px ui-monospace, monospace';
      ctx.textAlign = 'right';
      ctx.fillText('ПОЛ →', x0 + inner, y0 + inner + 18);
      ctx.textAlign = 'left';
      ctx.save();
      ctx.translate(x0 - 12, y0 + inner);
      ctx.rotate(-Math.PI / 2);
      ctx.fillText('УЛЫБКА →', 0, 0);
      ctx.restore();
    }

    function zAt(x, y) {
      const z = new Float32Array(128);
      const a = x * L.max;
      const b = y * L.max;
      for (let i = 0; i < 128; i++) {
        z[i] = center[i] + a * axisX[i] + b * axisY[i];
      }
      return z;
    }

    let faceQueued = false;
    function scheduleFace() {
      if (faceQueued) return;
      faceQueued = true;
      requestAnimationFrame(function () {
        faceQueued = false;
        if (window.VAE) window.VAE.paint(fctx, zAt(pos.x, pos.y), fsize, fsize);
      });
    }

    const lxEl = document.getElementById('lx');
    const lyEl = document.getElementById('ly');

    function updateReadout() {
      lxEl.textContent = (pos.x * L.max).toFixed(1).replace('-', '−');
      lyEl.textContent = (pos.y * L.max).toFixed(1).replace('-', '−');
    }

    function setPos(x, y) {
      pos.x = target.x = clamp(x, -1, 1);
      pos.y = target.y = clamp(y, -1, 1);
      drawMap();
      updateReadout();
      scheduleFace();
    }

    function pointerToNorm(e) {
      const rect = mapCanvas.getBoundingClientRect();
      const inner = Math.min(rect.width, rect.height) - PAD * 2;
      const x0 = (rect.width - inner) / 2;
      const y0 = (rect.height - inner) / 2;
      const x = ((e.clientX - rect.left - x0) / inner) * 2 - 1;
      const y = 1 - ((e.clientY - rect.top - y0) / inner) * 2;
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
    if (centerBtn) centerBtn.addEventListener('click', function () {
      target.x = 0;
      target.y = 0;
    });

    function resizeMap() {
      const rect = mapCanvas.parentElement.getBoundingClientRect();
      const side = Math.min(rect.width || 520, rect.height || rect.width || 520);
      mw = Math.max(240, side);
      mh = mw;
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
      scheduleFace();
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
        updateReadout();
        scheduleFace();
      }
      requestAnimationFrame(tick);
    }

    resizeMap();
    resizeLatentFace();
    updateReadout();
    scheduleFace();
    requestAnimationFrame(tick);
  }

  /* ---------------- dataset gallery ---------------- */
  const galleryEl = document.getElementById('gallery');
  if (galleryEl && window.VAE_DATA) {
    const D = window.VAE_DATA;
    const pathEl = document.getElementById('datasetPath');
    if (pathEl) pathEl.textContent = D.dataset.path;

    D.gallery.forEach(function (item) {
      const fig = document.createElement('figure');
      fig.className = 'photo-tile';

      const img = document.createElement('img');
      img.src = item.photo;
      img.alt = 'Реальное фото из CelebA';
      img.loading = 'lazy';
      fig.appendChild(img);

      const chips = document.createElement('div');
      chips.className = 'photo-chips';
      const on = D.features.filter(function (f) { return item.attrs[f.key]; });
      (on.length ? on : D.features.slice(0, 1)).slice(0, 3).forEach(function (f) {
        const chip = document.createElement('span');
        chip.className = 'chip on';
        chip.textContent = f.ru;
        chips.appendChild(chip);
      });
      fig.appendChild(chips);
      galleryEl.appendChild(fig);
    });
  }

  const compareEl = document.getElementById('compareGrid');
  if (compareEl && window.VAE_DATA) {
    window.VAE_DATA.recon.forEach(function (pair) {
      const fig = document.createElement('figure');
      fig.className = 'compare-pair';

      const box = document.createElement('div');
      box.className = 'compare-imgs';
      const a = document.createElement('img');
      a.src = pair.photo;
      a.alt = 'Оригинальное фото из CelebA';
      a.loading = 'lazy';
      const b = document.createElement('img');
      b.src = pair.recon;
      b.alt = 'Реконструкция декодера VAE';
      b.loading = 'lazy';
      box.appendChild(a);
      box.appendChild(b);

      const cap = document.createElement('figcaption');
      cap.innerHTML = '<span>Оригинал</span><span>VAE · 64×64</span>';

      fig.appendChild(box);
      fig.appendChild(cap);
      compareEl.appendChild(fig);
    });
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



