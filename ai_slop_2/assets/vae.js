/* Декодер VAE на чистом JavaScript.
   Веса выгружены из model_vae_celeba.tar скриптом prepare_assets.py,
   поэтому картинки в редакторе считает та же обученная модель. */
(function () {
  'use strict';

  const M = window.VAE_MODEL;
  if (!M) return;

  let W = null;
  const L = M.layout;
  const SHAPES = M.shapes;

  function part(name) {
    const p = L[name];
    return W.subarray(p.o, p.o + p.l);
  }

  function init() {
    if (W) return true;
    const bin = atob(M.b64);
    const n = bin.length;
    const bytes = new Uint8Array(n);
    for (let i = 0; i < n; i++) bytes[i] = bin.charCodeAt(i);
    W = new Float32Array(bytes.buffer, 0, n >> 2);
    return true;
  }

  const bufA = new Float32Array(32768);
  const bufB = new Float32Array(32768);
  const result = new Float32Array(12288);

  /* Для каждого выходного пикселя — какие входные и ядра его формируют.
     ConvTranspose2d(k=4, s=2, p=1): oy = 2*iy - 1 + ky. */
  const tapCache = {};
  function taps(inSize) {
    if (tapCache[inSize]) return tapCache[inSize];
    const outSize = inSize * 2;
    const table = new Array(outSize);
    for (let o = 0; o < outSize; o++) {
      const list = [];
      for (let k = 0; k < 4; k++) {
        const num = o + 1 - k;
        if (num % 2 === 0) {
          const i = num >> 1;
          if (i >= 0 && i < inSize) list.push(i, k);
        }
      }
      table[o] = list;
    }
    tapCache[inSize] = table;
    return table;
  }

  function linear(z, w, b, dst) {
    /* результат сразу в формате HWC: (y*4 + x)*256 + c */
    for (let o = 0; o < 4096; o++) {
      let s = b[o];
      const row = o * 128;
      for (let i = 0; i < 128; i++) s += z[i] * w[row + i];
      dst[(o & 15) * 256 + (o >> 4)] = s;
    }
  }

  const bnCache = [];
  function bnParams(l) {
    if (bnCache[l]) return bnCache[l];
    const g = part('g' + l), be = part('be' + l), m = part('m' + l), v = part('v' + l);
    const n = g.length;
    const sc = new Float32Array(n);
    const sh = new Float32Array(n);
    for (let c = 0; c < n; c++) {
      const s = g[c] / Math.sqrt(v[c] + M.eps);
      sc[c] = s;
      sh[c] = be[c] - m[c] * s;
    }
    bnCache[l] = { sc: sc, sh: sh };
    return bnCache[l];
  }

  function deconv(inp, inSize, inC, outC, w, b, bn, dst) {
    const outSize = inSize * 2;
    const hw = outSize * outSize;
    const table = taps(inSize);
    let p = 0;
    for (let oy = 0; oy < outSize; oy++) {
      const ty = table[oy];
      for (let ox = 0; ox < outSize; ox++) {
        const tx = table[ox];
        for (let o = 0; o < outC; o++) dst[p + o] = b[o];
        for (let a = 0; a < ty.length; a += 2) {
          const iy = ty[a], ky = ty[a + 1];
          for (let c = 0; c < tx.length; c += 2) {
            const ix = tx[c], kx = tx[c + 1];
            const ib = (iy * inSize + ix) * inC;
            for (let i = 0; i < inC; i++) {
              const v = inp[ib + i];
              if (v === 0) continue;
              const wb = (i * 16 + ky * 4 + kx) * outC;
              for (let o = 0; o < outC; o++) dst[p + o] += v * w[wb + o];
            }
          }
        }
        p += outC;
      }
    }

    if (bn) {
      /* ELU, затем BatchNorm — всё в HWC */
      const sc = bn.sc, sh = bn.sh;
      for (let p2 = 0; p2 < hw; p2++) {
        const base = p2 * outC;
        for (let c = 0; c < outC; c++) {
          let x = dst[base + c];
          if (x < 0) x = Math.exp(x) - 1;
          dst[base + c] = x * sc[c] + sh[c];
        }
      }
    } else {
      const total = outC * hw;
      for (let i = 0; i < total; i++) {
        dst[i] = 1 / (1 + Math.exp(-dst[i]));
      }
    }
  }

  function decode(z) {
    init();
    linear(z, part('lin_w'), part('lin_b'), bufA);
    let src = bufA, dst = bufB;
    for (let l = 0; l < 4; l++) {
      const inSize = 4 << l;
      const inC = SHAPES[l][0], outC = SHAPES[l][1];
      const bn = l < 3 ? bnParams(l) : null;
      deconv(src, inSize, inC, outC, part('w' + l), part('b' + l), bn, dst);
      const tmp = src; src = dst; dst = tmp;
    }
    /* HWC → CHW, как в PyTorch */
    for (let p = 0; p < 4096; p++) {
      const b = p * 3;
      result[p] = src[b];
      result[4096 + p] = src[b + 1];
      result[8192 + p] = src[b + 2];
    }
    return result;
  }

  const tmpCanvas = document.createElement('canvas');
  tmpCanvas.width = 64;
  tmpCanvas.height = 64;
  const tctx = tmpCanvas.getContext('2d');
  const imageData = tctx.createImageData(64, 64);

  function paint(ctx, z, w, h) {
    const d = decode(z);
    const px = imageData.data;
    for (let i = 0; i < 4096; i++) {
      const o = i * 4;
      px[o] = d[i] * 255;
      px[o + 1] = d[4096 + i] * 255;
      px[o + 2] = d[8192 + i] * 255;
      px[o + 3] = 255;
    }
    tctx.putImageData(imageData, 0, 0);
    ctx.save();
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(tmpCanvas, 0, 0, w, h);
    ctx.restore();
  }

  /* Сверка с эталоном из PyTorch (используется при проверке сайта). */
  function verify() {
    const ref = window.VAE_DATA && window.VAE_DATA.ref;
    if (!ref) return null;
    const z = Float32Array.from(ref.z);
    const got = decode(z);
    const bin = atob(ref.out);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const want = new Float32Array(bytes.buffer, 0, bytes.length >> 2);
    let max = 0, sum = 0;
    for (let i = 0; i < want.length; i++) {
      const e = Math.abs(got[i] - want[i]);
      if (e > max) max = e;
      sum += e;
    }
    return { max: max, mean: sum / want.length, n: want.length };
  }

  window.VAE = {
    ready: init,
    decode: decode,
    paint: paint,
    verify: verify
  };
})();
