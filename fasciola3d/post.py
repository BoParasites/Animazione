"""Sviluppo dell'immagine: esposizione, alone, curva filmica, vignettatura, grana, sRGB."""
import cv2
import numpy as np


def aces(x):
    """Curva filmica (approssimazione di Narkowicz della ACES)."""
    return np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def finish(rgb, exposure=1.0, bloom=0.10, vignette=0.22, grain=0.012, seed=0, lift=0.0):
    H, W = rgb.shape[:2]
    x = rgb.astype(np.float32) * exposure
    if bloom > 0:
        s1 = 0.004 * W
        s2 = 0.018 * W
        b1 = cv2.GaussianBlur(x, (0, 0), s1)
        b2 = cv2.GaussianBlur(x, (0, 0), s2)
        x = x + bloom * (0.6 * b1 + 0.4 * b2)
    y = aces(x)
    if vignette > 0:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        r2 = ((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2
        y = y * (1 - vignette * np.clip(r2 / 2.0, 0, 1) ** 1.5)[:, :, None]
    if lift > 0:
        y = y + lift
    out = srgb(y)
    if grain > 0:
        rng = np.random.default_rng(seed)
        g = rng.standard_normal((H, W, 1)).astype(np.float32)
        out = out + grain * g * (0.35 + out)
    return np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8)
