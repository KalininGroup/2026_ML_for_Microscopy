"""Entrenamiento de las redes de desruido sobre la escalera de ruido.

Extraido de ``notebooks/01_denoising_y_auditoria.ipynb`` (celda 33).
Unico cambio: los globales ``ladder30_df`` / ``LADDER30_DATASET`` de la
sesion de Colab pasan a ser parametros explicitos (``df``, ``dataset_dir``),
para que la funcion sea reproducible fuera del cuaderno.
"""

import torch
from torch.utils.data import DataLoader

from .dataset import Ladder30DenoiseDataset
from .models import restoration_loss


def train_model(
    model,
    df,
    dataset_dir,
    *,
    epochs=80,
    batch_size=16,
    lr=1e-3,
    weight_decay=1e-4,
    train_split=None,
    val_split="test",
    clean_level="noise-00",
    augment=True,
    num_workers=2,
    log_every=10,
    seed=None,
):
    """Entrena ``model`` (salida residual: ``x - noise_pred``) con la loss hibrida.

    ``df`` es el manifest de la escalera (columnas ``split``, ``noise_level``,
    ``group_id``, ``file``). Por defecto se entrena con el split ``validation``
    (o ``train`` si existe) y se vigila el ``test`` cada ``log_every`` epocas,
    igual que en el cuaderno original.
    """
    if seed is not None:
        torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    if train_split is None:
        train_split = "train" if "train" in df["split"].values else "validation"
    train_ds = Ladder30DenoiseDataset(
        df, dataset_dir, split=train_split, clean_level=clean_level, augment=augment
    )
    val_ds = Ladder30DenoiseDataset(
        df, dataset_dir, split=val_split, clean_level=clean_level, augment=False
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for noisy_b, clean_b, _, _ in train_loader:
            noisy_b, clean_b = noisy_b.to(device), clean_b.to(device)
            pred = model(noisy_b)
            loss = restoration_loss(pred, clean_b)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(noisy_b)

        scheduler.step()
        train_loss /= len(train_ds)

        if epoch % log_every == 0 or epoch == 1:
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for noisy_b, clean_b, _, _ in val_loader:
                    noisy_b, clean_b = noisy_b.to(device), clean_b.to(device)
                    val_loss += restoration_loss(model(noisy_b), clean_b).item() * len(noisy_b)
            val_loss /= len(val_ds)
            print(f"Epoch {epoch:02d}/{epochs} | Train Loss: {train_loss:.5f} | Test Loss: {val_loss:.5f}")

    return model
