import os
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider
import torch
import torch.nn as nn
import torch.utils.data as data
import torchvision.transforms.v2 as tfs_v2
from PIL import Image
from tqdm import tqdm


# 1. Архитектура модели
class ConvVAE_CelebA(nn.Module):
    def __init__(self, hidden_dim=128):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),
            nn.ELU(inplace=True),
            nn.BatchNorm2d(32),

            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.ELU(inplace=True),
            nn.BatchNorm2d(64),

            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.ELU(inplace=True),
            nn.BatchNorm2d(128),

            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.ELU(inplace=True),
            nn.BatchNorm2d(256),
            nn.Flatten()
        )

        self.h_mean = nn.Linear(256 * 4 * 4, self.hidden_dim)
        self.h_log_var = nn.Linear(256 * 4 * 4, self.hidden_dim)

        self.decoder_input = nn.Linear(self.hidden_dim, 256 * 4 * 4)

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.ELU(inplace=True),
            nn.BatchNorm2d(128),

            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ELU(inplace=True),
            nn.BatchNorm2d(64),

            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ELU(inplace=True),
            nn.BatchNorm2d(32),

            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid()
        )

    def decode(self, h):
        x = self.decoder_input(h)
        x = x.view(-1, 256, 4, 4)
        return self.decoder(x)

    def forward(self, x):
        enc = self.encoder(x)
        h_mean = self.h_mean(enc)
        h_log_var = self.h_log_var(enc)

        noise = torch.randn_like(h_mean)
        h = noise * torch.exp(h_log_var / 2) + h_mean
        x_recon = self.decode(h)
        return x_recon, h, h_mean, h_log_var


# 2. Датасет для сопоставления картинок и атрибутов
class CelebAWithAttrs(data.Dataset):
    def __init__(self, root_dir, transform=None, max_samples=15000):
        self.transform = transform
        self.samples = []

        txt_path = os.path.join(root_dir, 'list_attr_celeba.txt')
        csv_path = os.path.join(root_dir, 'list_attr_celeba.csv')
        attr_file = txt_path if os.path.exists(txt_path) else csv_path

        if not os.path.exists(attr_file):
            raise FileNotFoundError(f"Файл атрибутов не найден в {root_dir}")

        img_dir = os.path.join(root_dir, 'img_align_celeba')
        if not os.path.exists(img_dir):
            nested = os.path.join(img_dir, 'img_align_celeba')
            img_dir = nested if os.path.exists(nested) else root_dir

        with open(attr_file, 'r') as f:
            if attr_file.endswith('.csv'):
                first_line = f.readline().strip()
                header = first_line.replace(',', ' ').split()
                first_col = header.pop(0) if header[0].lower() in ['image_id', 'img_id'] else None
                self.attr_names = header
            else:
                _ = f.readline()  # Пропускаем первую строку с количеством фото
                second_line = f.readline().strip()
                self.attr_names = second_line.split()

            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.replace(',', ' ').split()
                img_name = parts.pop(0)
                img_path = os.path.join(img_dir, img_name)

                if os.path.exists(img_path):
                    vals = [1.0 if int(v) == 1 else 0.0 for v in parts]
                    self.samples.append((img_path, torch.tensor(vals, dtype=torch.float32)))

                if len(self.samples) >= max_samples:
                    break

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, attrs = self.samples[idx]
        img = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, attrs


# 3. Загрузка модели
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
hidden_dim = 128
model = ConvVAE_CelebA(hidden_dim=hidden_dim).to(device)

weights = torch.load('model_vae_celeba.tar', map_location=device)
model.load_state_dict(weights)
model.eval()

# 4. Расчет векторов признаков (разность средних: есть признак минус нет признака)
transforms = tfs_v2.Compose([
    tfs_v2.ToImage(),
    tfs_v2.Resize((64, 64)),
    tfs_v2.ToDtype(dtype=torch.float32, scale=True)
])

dataset = CelebAWithAttrs(r'.\data\celeba', transform=transforms, max_samples=15000)
loader = data.DataLoader(dataset, batch_size=512, shuffle=False, num_workers=0)

latent_vectors = []
all_attrs = []

with torch.no_grad():
    for x_batch, y_batch in tqdm(loader, desc="Вычисление векторов признаков"):
        x_batch = x_batch.to(device)
        enc = model.encoder(x_batch)
        h_mean = model.h_mean(enc)
        latent_vectors.append(h_mean.cpu())
        all_attrs.append(y_batch)

H = torch.cat(latent_vectors, dim=0)
A = torch.cat(all_attrs, dim=0)

# Выбираем самые наглядные признаки для ползунков (можно вписать любые из 40 атрибутов CelebA)
target_features = [
    'Smiling',        # Улыбка
    'Male',           # Пол (мужской/женский)
    'Eyeglasses',     # Очки
    'Blond_Hair',     # Светлые волосы
    'Young',          # Возраст
    'Pale_Skin',      # Тон кожи / освещение
    'Heavy_Makeup',   # Макияж
    'Mustache'        # Усы
]

feature_vectors = {}
for feat in target_features:
    if feat in dataset.attr_names:
        idx = dataset.attr_names.index(feat)
        pos_mask = A[:, idx] == 1.0
        neg_mask = A[:, idx] == 0.0

        # Разность средних векторов
        vec = H[pos_mask].mean(dim=0) - H[neg_mask].mean(dim=0)
        feature_vectors[feat] = vec.to(device)

# 5. Набор лиц для перелистывания (первые 30 реальных лиц из датасета + 20 случайных)
num_real = 30
num_random = 20
torch.manual_seed(42)

real_latents = H[:num_real].to(device)
random_latents = torch.randn(num_random, hidden_dim, device=device)
gallery_latents = torch.cat([real_latents, random_latents], dim=0)

current_idx = 0

# 6. Создание интерактивного окна Matplotlib
fig = plt.figure(figsize=(10, 6))
plt.subplots_adjust(left=0.05, right=0.52, top=0.88, bottom=0.18)

ax_img = fig.add_subplot(111)
ax_img.axis('off')

with torch.no_grad():
    init_img = model.decode(gallery_latents[current_idx:current_idx + 1])[0].permute(1, 2, 0).cpu().numpy()

img_display = ax_img.imshow(init_img)
title_text = ax_img.set_title(f"Лицо №1 из {len(gallery_latents)} (Реальное из датасета)", fontsize=12)

# Создаем ползунки справа от картинки
sliders = {}
slider_height = 0.04
start_y = 0.82
step_y = 0.08

for i, feat in enumerate(feature_vectors.keys()):
    ax_slider = plt.axes([0.62, start_y - i * step_y, 0.32, slider_height])
    slider = Slider(
        ax=ax_slider,
        label=feat,
        valmin=-3.0,
        valmax=3.0,
        valinit=0.0,
        valstep=0.1
    )
    sliders[feat] = slider


# Функция перерисовки лица при движении любого ползунка или смене фото
def update_image(val=None):
    base_h = gallery_latents[current_idx:current_idx + 1].clone()

    for feat, slider in sliders.items():
        if slider.val != 0.0:
            base_h = base_h + slider.val * feature_vectors[feat]

    with torch.no_grad():
        new_img = model.decode(base_h)[0].permute(1, 2, 0).cpu().numpy()

    img_display.set_data(new_img)

    source_type = "Реальное из датасета" if current_idx < num_real else "Сгенерированное (шум)"
    title_text.set_text(f"Лицо №{current_idx + 1} из {len(gallery_latents)} ({source_type})")
    fig.canvas.draw_idle()


for slider in sliders.values():
    slider.on_changed(update_image)

# Кнопки перелистывания и сброса под картинкой
ax_prev = plt.axes([0.08, 0.06, 0.12, 0.06])
ax_reset = plt.axes([0.22, 0.06, 0.14, 0.06])
ax_next = plt.axes([0.38, 0.06, 0.12, 0.06])

btn_prev = Button(ax_prev, '← Назад')
btn_reset = Button(ax_reset, 'Сброс')
btn_next = Button(ax_next, 'Вперед →')


def prev_face(event):
    global current_idx
    current_idx = (current_idx - 1) % len(gallery_latents)
    update_image()


def next_face(event):
    global current_idx
    current_idx = (current_idx + 1) % len(gallery_latents)
    update_image()


def reset_sliders(event):
    for slider in sliders.values():
        slider.reset()
    update_image()


btn_prev.on_clicked(prev_face)
btn_next.on_clicked(next_face)
btn_reset.on_clicked(reset_sliders)

plt.show()
