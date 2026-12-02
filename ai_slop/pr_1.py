import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.utils.data as data
import torchvision
import torchvision.transforms.v2 as tfs_v2
from torch import optim
from tqdm import tqdm


class ConvVAE_CelebA(nn.Module):
    def __init__(self, hidden_dim=128):
        super().__init__()
        self.hidden_dim = hidden_dim

        # Вход: (B, 3, 64, 64) -> Выход: (B, 256, 4, 4)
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

        # Вход: (B, 256, 4, 4) -> Выход: (B, 3, 64, 64)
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


class VAELoss(nn.Module):
    def forward(self, x, y, h_mean, h_log_var):
        # Суммируем ошибку по каналам, высоте и ширине (dim=[1, 2, 3])
        img_loss = torch.sum(torch.square(x - y), dim=[1, 2, 3])
        kl_loss = -0.5 * torch.sum(1 + h_log_var - torch.square(h_mean) - torch.exp(h_log_var), dim=-1)
        return torch.mean(img_loss + kl_loss)


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(device)
hidden_dim = 128
model = ConvVAE_CelebA(hidden_dim=hidden_dim).to(device)

# Для CelebA убираем .ravel() и приводим картинки к размеру 64x64
transforms = tfs_v2.Compose([
    tfs_v2.ToImage(),
    tfs_v2.Resize((64, 64)),
    tfs_v2.ToDtype(dtype=torch.float32, scale=True)
])

# Загрузка датасета CelebA
d_train = torchvision.datasets.ImageFolder(r'.\data\celeba', transform=transforms)
train_data = data.DataLoader(d_train, batch_size=512, shuffle=True, num_workers=0)

optimizer = optim.Adam(params=model.parameters(), lr=0.0005)
loss_func = VAELoss()

epochs = 5
model.train()

for _e in range(epochs):
    loss_mean = 0
    lm_count = 0

    train_tqdm = tqdm(train_data, leave=True)
    for x_train, _ in train_tqdm:
        x_train = x_train.to(device)
        predict, _, h_mean, h_log_var = model(x_train)
        loss = loss_func(predict, x_train, h_mean, h_log_var)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        lm_count += 1
        loss_mean = 1 / lm_count * loss.item() + (1 - 1 / lm_count) * loss_mean
        train_tqdm.set_description(f"Epoch [{_e+1}/{epochs}], loss_mean={loss_mean:.3f}")

torch.save(model.state_dict(), 'model_vae_celeba.tar')

# Генерация новых лиц из случайного нормального шума
model.eval()
n = 5
total = 2 * n + 1

plt.figure(figsize=(total, total))

with torch.no_grad():
    # Генерируем случайные векторы в скрытом пространстве размерности hidden_dim
    random_h = torch.randn(total * total, hidden_dim, device=device)
    generated_imgs = model.decode(random_h).cpu()

for idx in range(total * total):
    ax = plt.subplot(total, total, idx + 1)
    # Переставляем оси из (C, H, W) в (H, W, C) для отображения в matplotlib
    dec_img = generated_imgs[idx].permute(1, 2, 0).numpy()

    plt.imshow(dec_img)
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)

plt.tight_layout()
plt.show()
