"""Grid topology rebuilt from arithmetic: 3600 x 3600 cells per quadrant, 8 neighbours per cell.

Provides the edges (edge_index) and edge attributes (distance and elevation difference from the glo30 lateral)
used by training, and the grid constants of the study box.
"""
from __future__ import annotations

import sys
import os
from pathlib import Path

import numpy as np

LATDIR = Path(os.environ.get("V23_LATDIR", "DATA_ROOT/SATELITES/laterais"))
GRID, QUAD_N = 7200, 3600
GRAU_M = 111_320.0
CELULA_M = (2.0 / GRID) * GRAU_M
BBOX = {
    "amazonia": [-60.0, -4.0, -58.0, -2.0],
    "cerrado": [-48.0, -16.0, -46.0, -14.0],
    "mata_atlantica": [-42.0, -20.0, -40.0, -18.0],
    "pantanal": [-58.0, -20.0, -56.0, -18.0],
}
VIZINHOS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def metros_por_celula(bioma: str, quad: str):
    lon_min, lat_min, lon_max, lat_max = BBOX[bioma]
    passo = (lat_max - lat_min) / GRID
    linha0 = 0 if quad in ("Q1", "Q2") else QUAD_N
    lat = lat_max - (linha0 + np.arange(QUAD_N) + 0.5) * passo
    my = passo * GRAU_M
    mx = my * np.cos(np.radians(lat))
    return mx.astype(np.float64), float(my), lat


def escala_metrica(bioma: str, quad: str) -> tuple[float, float]:
    mx, my, _ = metros_por_celula(bioma, quad)
    return float(mx.mean()), float(my)


def posicao_metros(bioma: str, quad: str, idx: np.ndarray) -> np.ndarray:
    mx, my = escala_metrica(bioma, quad)
    idx = np.asarray(idx, dtype=np.int64)
    lin = idx // QUAD_N
    col = idx % QUAD_N
    return np.stack([lin * my, col * mx], axis=1).astype(np.float32)


def arestas(bioma: str, quad: str, z: np.ndarray | None = None):
    if z is None:
        z = np.load(LATDIR / f"glo30_{bioma}_{quad}.npz")["DEM"].astype(np.float64)
    if z.size != QUAD_N * QUAD_N:
        raise ValueError(f"{bioma}/{quad}: elevacao com {z.size} valores, "
                         f"esperado {QUAD_N * QUAD_N}")

    mx, my, _ = metros_por_celula(bioma, quad)
    lin = np.repeat(np.arange(QUAD_N, dtype=np.int32), QUAD_N)
    col = np.tile(np.arange(QUAD_N, dtype=np.int32), QUAD_N)

    src_l, dst_l, dist_l = [], [], []
    for dl, dc in VIZINHOS:
        l2, c2 = lin + dl, col + dc
        dentro = (l2 >= 0) & (l2 < QUAD_N) & (c2 >= 0) & (c2 < QUAD_N)
        s = (lin[dentro].astype(np.int64) * QUAD_N + col[dentro])
        d = (l2[dentro].astype(np.int64) * QUAD_N + c2[dentro])
        mxm = 0.5 * (mx[lin[dentro]] + mx[l2[dentro]])
        dist = np.hypot(dc * mxm, dl * my)
        src_l.append(s); dst_l.append(d); dist_l.append(dist)
        del l2, c2, dentro, s, d, mxm, dist

    src = np.concatenate(src_l); dst = np.concatenate(dst_l)
    dist = np.concatenate(dist_l)
    del src_l, dst_l, dist_l

    edge_index = np.stack([src, dst]).astype(np.int64)
    edge_attr = np.stack([dist, z[dst] - z[src]], axis=1).astype(np.float32)
    return edge_index, edge_attr


def validar(bioma: str, quad: str, ref: Path) -> dict:
    import torch
    d = torch.load(ref, map_location="cpu", weights_only=False, mmap=True)
    et = ("dem", "adjacent_to", "dem")
    ei_ref = d[et].edge_index.numpy()
    ea_ref = d[et].edge_attr.numpy()
    n_ref = int(d["dem"].x.shape[0])
    del d

    ei, ea = arestas(bioma, quad)
    N = QUAD_N * QUAD_N
    k_ref = ei_ref[0].astype(np.int64) * N + ei_ref[1]
    k_new = ei[0] * N + ei[1]
    sr, sn = set(k_ref.tolist()), set(k_new.tolist())

    ordem_ref = {k: i for i, k in enumerate(k_ref.tolist())}
    comuns = np.array(sorted(sr & sn), dtype=np.int64)
    idx_ref = np.array([ordem_ref[k] for k in comuns.tolist()], dtype=np.int64)
    pos_new = {k: i for i, k in enumerate(k_new.tolist())}
    idx_new = np.array([pos_new[k] for k in comuns.tolist()], dtype=np.int64)

    d_ref = ea_ref[idx_ref, 0].astype(np.float64)
    d_new = ea[idx_new, 0].astype(np.float64)
    razao = d_new / np.maximum(d_ref, 1e-9)

    return {
        "nos_referencia": n_ref, "nos_reconstruidos": N,
        "arestas_referencia": int(ei_ref.shape[1]),
        "arestas_reconstruidas": int(ei.shape[1]),
        "so_na_referencia": len(sr - sn), "so_na_reconstruida": len(sn - sr),
        "comuns": int(comuns.size),
        "dist_razao_mediana": round(float(np.median(razao)), 6),
        "dist_razao_min": round(float(razao.min()), 6),
        "dist_razao_max": round(float(razao.max()), 6),
    }


def main() -> int:
    args = sys.argv[1:]
    if "--validar" in args:
        ref = Path("DATA_ROOT/graph_referencia/amazonia_v18.5_Q1_gpu.pt")
        if not ref.exists():
            print(f"  referencia ausente: {ref}")
            return 1
        print("  validando contra o quadrante de referencia preservado", flush=True)
        r = validar("amazonia", "Q1", ref)
        for k, v in r.items():
            print(f"    {k:26s} {v}")
        return 0

    for b in BBOX:
        for q in ("Q1", "Q2", "Q3", "Q4"):
            ei, ea = arestas(b, q)
            print(f"  {b}/{q}: {ei.shape[1]:,} arestas | dist mediana "
                  f"{np.median(ea[:, 0]):.2f} m | dz mediano "
                  f"{np.median(np.abs(ea[:, 1])):.3f} m", flush=True)
            del ei, ea
    return 0


if __name__ == "__main__":
    sys.exit(main())
