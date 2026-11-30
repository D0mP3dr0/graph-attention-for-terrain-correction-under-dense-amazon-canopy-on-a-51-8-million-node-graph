"""The eight topographic features computed directly from the glo30 elevation on the grid geometry."""
from __future__ import annotations

import numpy as np

import grade_v23 as G

QUAD_N = G.QUAD_N
SLOPE_MAX = 90.0
NOMES = ["elevation", "slope", "aspect_cos", "aspect_sin",
         "curvature", "tpi", "amplitude3x3", "roughness"]


def _janela3(z: np.ndarray, fn) -> np.ndarray:
    p = np.pad(z, 1, mode="edge")
    pil = np.stack([p[i:i + z.shape[0], j:j + z.shape[1]]
                    for i in range(3) for j in range(3)])
    return fn(pil, axis=0)


def metros(bioma: str, quad: str):
    mx, my, lat = G.metros_por_celula(bioma, quad)
    return mx, my, lat


def montar(bioma: str, quad: str, z: np.ndarray, elev_std: float,
           elev_mediana: float) -> tuple:
    if z.size != QUAD_N * QUAD_N:
        raise ValueError(f"{bioma}/{quad}: {z.size} valores de elevacao, esperado "
                         f"{QUAD_N * QUAD_N}")
    zz = z.astype(np.float64).reshape(QUAD_N, QUAD_N)
    px, py, _ = metros(bioma, quad)
    es = max(float(elev_std), 1e-9)

    gy = np.gradient(zz, py, axis=0)
    gx = np.gradient(zz, axis=1) / px[:, None]
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    aspect = np.remainder(np.arctan2(-gx, gy) + 2 * np.pi, 2 * np.pi)
    gxx = np.gradient(gx, axis=1) / px[:, None]
    gyy = np.gradient(gy, py, axis=0)
    area = py * float(px.mean())
    curv = (gxx + gyy) * area / es
    del gx, gy, gxx, gyy

    media3 = _janela3(zz, np.mean)
    cols = [
        (zz - elev_mediana) / es,
        slope / SLOPE_MAX,
        np.cos(aspect),
        np.sin(aspect),
        curv,
        (zz - media3) / es,
        (_janela3(zz, np.max) - _janela3(zz, np.min)) / es,
        _janela3(zz, np.std) / es,
    ]
    X = np.stack([c.reshape(-1) for c in cols], axis=1).astype(np.float32)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0), list(NOMES)
