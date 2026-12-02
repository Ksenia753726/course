"""Готовит ассеты для сайта из настоящей обученной модели.

Что делает:
  1. загружает model_vae_celeba.tar (ConvVAE_CelebA, hidden_dim=128);
  2. кодирует первые N лиц CelebA и считает направления 8 атрибутов;
  3. сохраняет латенты 24 реальных лиц + 8 случайных;
  4. рисует картинки: 72 сэмпла из шума, реконструкции, сетку латентного поля;
  5. выгружает веса декодера в assets/decoder.js, чтобы сайт считал лицо
     прямо в браузере (без Python и без интернета).

Запуск:
    python prepare_assets.py --ckpt model_vae_celeba.tar --data data/celeba
"""

import argparse
import base64
import csv
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms.v2 as tfs_v2
from PIL import Image

FEATURES = [
    ("smile", "Smiling", "Улыбка"),
    ("male", "Male", "Мужской пол"),
    ("glasses", "Eyeglasses", "Очки"),
    ("blond", "Blond_Hair", "Светлые волосы"),
    ("young", "Young", "Молодость"),
    ("pale", "Pale_Skin", "Бледная кожа"),
    ("makeup", "Heavy_Makeup", "Яркий макияж"),
    ("mustache", "Mustache", "Усы"),
]

NUM_REAL = 24
NUM_NOISE = 8
HERO = 72
GRID_N = 9
GRID_RANGE = 2.2


class ConvVAE_CelebA(nn.Module):
    def __init__(self, hidden_dim=128):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.ELU(inplace=True), nn.BatchNorm2d(32),
            nn.Conv2d(32, 64, 4, 2, 1), nn.ELU(inplace=True), nn.BatchNorm2d(64),
            nn.Conv2d(64, 128, 4, 2, 1), nn.ELU(inplace=True), nn.BatchNorm2d(128),
            nn.Conv2d(128, 256, 4, 2, 1), nn.ELU(inplace=True), nn.BatchNorm2d(256),
            nn.Flatten(),
        )
        self.h_mean = nn.Linear(256 * 4 * 4, hidden_dim)
        self.h_log_var = nn.Linear(256 * 4 * 4, hidden_dim)
        self.decoder_input = nn.Linear(hidden_dim, 256 * 4 * 4)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.ELU(inplace=True), nn.BatchNorm2d(128),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ELU(inplace=True), nn.BatchNorm2d(64),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ELU(inplace=True), nn.BatchNorm2d(32),
            nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid(),
        )

    def encode(self, x):
        return self.h_mean(self.encoder(x)), self.h_log_var(self.encoder(x))

    def decode(self, h):
        return self.decoder(self.decoder_input(h).view(-1, 256, 4, 4))


def read_dataset(data_root, limit):
    img_dir = os.path.join(data_root, "img_align_celeba")
    csv_path = os.path.join(data_root, "list_attr_celeba.csv")
    if not os.path.isdir(img_dir):
        nested = os.path.join(img_dir, "img_align_celeba")
        if os.path.isdir(nested):
            img_dir = nested
    if not os.path.isfile(csv_path):
        sys.exit("Не найден list_attr_celeba.csv в " + data_root)

    rows = []
    with open(csv_path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        names = [h.strip() for h in header[1:]]
        for rec in rd:
            path = os.path.join(img_dir, rec[0].strip())
            if os.path.exists(path):
                rows.append((path, [1.0 if v.strip() == "1" else 0.0 for v in rec[1:]]))
            if len(rows) >= limit:
                break
    return rows, names


def to_img(t, scale=1):
    arr = (t.detach().permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8)
    im = Image.fromarray(arr)
    if scale != 1:
        im = im.resize((im.width * scale, im.height * scale), Image.LANCZOS)
    return im


def save_jpg(im, path, quality=86):
    im.convert("RGB").save(path, "JPEG", quality=quality, optimize=True, progressive=True)


def export_decoder(model, path):
    parts = []
    layout = {}

    def add(name, arr):
        a = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
        layout[name] = {"o": sum(len(p) for p in parts), "l": int(a.size)}
        parts.append(a)

    lin = model.decoder_input
    add("lin_w", lin.weight.detach().numpy())
    add("lin_b", lin.bias.detach().numpy())

    shapes = [(256, 128), (128, 64), (64, 32), (32, 3)]
    for i, (cin, cout) in enumerate(shapes):
        conv = model.decoder[i * 3]
        w = conv.weight.detach().numpy().transpose(0, 2, 3, 1)  # (cin,4,4,cout)
        assert w.shape == (cin, 4, 4, cout), w.shape
        add(f"w{i}", w)
        add(f"b{i}", conv.bias.detach().numpy())
        if i < 3:  # у последнего слоя BatchNorm нет — только Sigmoid
            bn = model.decoder[i * 3 + 2]
            add(f"g{i}", bn.weight.detach().numpy())
            add(f"be{i}", bn.bias.detach().numpy())
            add(f"m{i}", bn.running_mean.detach().numpy())
            add(f"v{i}", bn.running_var.detach().numpy())

    blob = np.concatenate(parts)
    b64 = base64.b64encode(blob.astype("<f4").tobytes()).decode("ascii")
    meta = {
        "b64": b64,
        "layout": layout,
        "eps": 1e-5,
        "shapes": shapes,
        "params": int(blob.size),
    }
    with open(path, "w", encoding="utf-8") as f:
        f.write("window.VAE_MODEL=" + json.dumps(meta, separators=(",", ":")) + ";\n")
    return int(blob.size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="model_vae_celeba.tar")
    ap.add_argument("--data", default="data/celeba")
    ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--encode", type=int, default=15000)
    args = ap.parse_args()

    out = os.path.abspath(args.out)
    assets = os.path.join(out, "assets")
    for sub in ("gen", "faces", "latent", "gallery"):
        os.makedirs(os.path.join(assets, sub), exist_ok=True)

    model = ConvVAE_CelebA()
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu", weights_only=True))
    model.eval()
    print("модель загружена:", args.ckpt)

    rows, attr_names = read_dataset(args.data, args.encode)
    print("лиц для статистики:", len(rows))

    tf = tfs_v2.Compose([
        tfs_v2.ToImage(),
        tfs_v2.Resize((64, 64)),
        tfs_v2.ToDtype(torch.float32, scale=True),
    ])

    attrs = torch.tensor([r[1] for r in rows], dtype=torch.float32)
    latents = []
    with torch.no_grad():
        for i in range(0, len(rows), 512):
            batch = torch.stack([tf(Image.open(p).convert("RGB")) for p, _ in rows[i:i + 512]])
            latents.append(model.encode(batch)[0])
            print("  кодирование", min(i + 512, len(rows)), "/", len(rows), flush=True)
    H = torch.cat(latents)
    print("латентов:", tuple(H.shape))

    attr_vecs = []
    for key, code, ru in FEATURES:
        idx = attr_names.index(code)
        pos, neg = attrs[:, idx] == 1, attrs[:, idx] == 0
        v = H[pos].mean(0) - H[neg].mean(0)
        attr_vecs.append(v)
        print(f"  {code:13s} +{int(pos.sum()):5d} / -{int(neg.sum()):5d}  |v|={float(v.norm()):.2f}")
    attr_vecs = torch.stack(attr_vecs)
    center = H.mean(0)
    axis_male = attr_vecs[1]
    axis_smile = attr_vecs[0]

    # ---- базовые лица редактора ----
    bases = []
    for i in range(NUM_REAL):
        bases.append({
            "kind": "real",
            "z": H[i].tolist(),
            "attrs": {k: int(attrs[i, attr_names.index(c)].item()) for k, c, _ in FEATURES},
            "photo": f"assets/faces/real-{i + 1:02d}.jpg",
        })
    g = torch.Generator().manual_seed(42)
    for i in range(NUM_NOISE):
        bases.append({"kind": "noise", "z": torch.randn(128, generator=g).tolist(), "attrs": {}})

    # ---- картинки ----
    with torch.no_grad():
        for i in range(NUM_REAL):
            src = Image.open(rows[i][0]).convert("RGB")
            w = 256
            save_jpg(src.resize((w, round(src.height * w / src.width)), Image.LANCZOS),
                     os.path.join(assets, "faces", f"real-{i + 1:02d}.jpg"), 88)
            rec = to_img(model.decode(H[i:i + 1])[0], scale=4)
            save_jpg(rec, os.path.join(assets, "faces", f"recon-{i + 1:02d}.jpg"), 88)
        print("реконструкции готовы")

        g = torch.Generator().manual_seed(2024)
        hero = model.decode(torch.randn(HERO, 128, generator=g))
        for i in range(HERO):
            save_jpg(to_img(hero[i], scale=3), os.path.join(assets, "gen", f"g-{i + 1:02d}.jpg"), 88)
        print("сэмплы из шума готовы")

        for i in range(18):
            src = Image.open(rows[i][0]).convert("RGB")
            w = 240
            save_jpg(src.resize((w, round(src.height * w / src.width)), Image.LANCZOS),
                     os.path.join(assets, "gallery", f"g-{i + 1:02d}.jpg"), 86)

        latent_dir = os.path.join(assets, "latent")
        for f in os.listdir(latent_dir):
            if f.startswith("l-") and f.endswith(".jpg"):
                os.remove(os.path.join(latent_dir, f))

        coords = torch.linspace(-GRID_RANGE, GRID_RANGE, GRID_N)
        zs = torch.zeros(GRID_N * GRID_N, 128)
        k = 0
        for yi in range(GRID_N):
            for xi in range(GRID_N):
                zs[k] = center + coords[xi] * axis_male + coords[yi] * axis_smile
                k += 1
        grid = model.decode(zs)
        for i in range(GRID_N * GRID_N):
            save_jpg(to_img(grid[i], scale=2), os.path.join(assets, "latent", f"l-{i:03d}.jpg"), 82)
        print("сетка латентного поля готова")

        # эталон для проверки JS-декодера
        g = torch.Generator().manual_seed(123)
        z_ref = torch.randn(128, generator=g)
        ref = model.decode(z_ref[None])[0]

    n = export_decoder(model, os.path.join(assets, "decoder.js"))
    print("веса декодера:", n, "чисел →", os.path.getsize(os.path.join(assets, "decoder.js")) // 1024, "КБ")

    def r(v, d=5):
        return round(float(v), d)

    data = {
        "features": [{"key": k, "code": c, "ru": ru} for k, c, ru in FEATURES],
        "attrVecs": [[r(x) for x in v] for v in attr_vecs],
        "bases": [{"kind": b["kind"], "z": [r(x) for x in b["z"]], "attrs": b["attrs"],
                   **({"photo": b["photo"]} if "photo" in b else {})} for b in bases],
        "hero": HERO,
        "latent": {"n": GRID_N, "min": -GRID_RANGE, "max": GRID_RANGE,
                   "center": [r(x) for x in center.tolist()],
                   "axes": [FEATURES[1][0], FEATURES[0][0]]},
        "dataset": {"path": os.path.abspath(args.data), "images": 202599, "attrs": len(attr_names)},
        "gallery": [{"photo": f"assets/gallery/g-{i + 1:02d}.jpg",
                     "attrs": {k: int(attrs[i, attr_names.index(c)].item()) for k, c, _ in FEATURES}}
                    for i in range(18)],
        "recon": [{"photo": f"assets/faces/real-{i + 1:02d}.jpg",
                   "recon": f"assets/faces/recon-{i + 1:02d}.jpg"} for i in range(8)],
        "ref": {"z": [r(x) for x in z_ref.tolist()],
                "out": base64.b64encode(ref.numpy().astype("<f4").tobytes()).decode("ascii")},
    }
    with open(os.path.join(assets, "data.js"), "w", encoding="utf-8") as f:
        f.write("window.VAE_DATA=" + json.dumps(data, separators=(",", ":"), ensure_ascii=False) + ";\n")
    print("готово:", assets)


if __name__ == "__main__":
    main()
