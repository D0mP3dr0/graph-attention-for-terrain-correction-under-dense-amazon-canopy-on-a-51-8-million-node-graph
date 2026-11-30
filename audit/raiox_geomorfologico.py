"""Geomorphological check of a surface: what elevation error alone does not show.

Admissibility (sinks, slopes beyond the angle of repose), local slope angle and slope/aspect against the lidar
anchors, computed on the dense corrected surface. Used by b2_transferencia.py to record G_raiox per run.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import os
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))

import grade_v23 as G  # noqa: E402

LATDIR = Path(os.environ.get("V23_LATDIR", "DATA_ROOT/SATELITES/laterais"))
SAIDA = RAIZ / "raiox_geomorfologico.json"
QUAD_N = G.QUAD_N
QUADS = ["Q1", "Q2", "Q3", "Q4"]

AZIMUTE_VISADA = 281.97
REPOUSO_GRAUS = 40.0
BASE_LIDAR_M = 114.0


def _spearman(a, b) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    n = int(m.sum())
    if n < 200:
        return float("nan")
    x, y = a[m].astype(np.float64), b[m].astype(np.float64)
    rx = np.empty(n); ry = np.empty(n)
    rx[np.argsort(x, kind="stable")] = np.arange(n)
    ry[np.argsort(y, kind="stable")] = np.arange(n)
    rx -= rx.mean(); ry -= ry.mean()
    d = np.sqrt((rx * rx).sum() * (ry * ry).sum())
    return float((rx * ry).sum() / d) if d > 0 else float("nan")


def derivadas(bioma: str, quad: str, z: np.ndarray):
    mx, my, _ = G.metros_por_celula(bioma, quad)
    zz = z.astype(np.float64).reshape(QUAD_N, QUAD_N)
    gy = np.gradient(zz, my, axis=0)
    gx = np.gradient(zz, axis=1) / mx[:, None]
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    aspect = np.remainder(np.arctan2(-gx, gy) + 2 * np.pi, 2 * np.pi)
    return slope, aspect


def c1_admissibilidade(bioma: str, quad: str, z: np.ndarray, slope: np.ndarray) -> dict:
    zz = z.astype(np.float32).reshape(QUAD_N, QUAD_N)
    nucleo = zz[1:-1, 1:-1]
    menor = np.zeros_like(nucleo, dtype=bool)
    for dl in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dl == 0 and dc == 0:
                continue
            viz = zz[1 + dl:QUAD_N - 1 + dl, 1 + dc:QUAD_N - 1 + dc]
            menor |= viz < nucleo
    pocos = int((~menor).sum())
    del menor, nucleo

    area_km2 = (QUAD_N * G.CELULA_M / 1000.0) ** 2
    s = slope[np.isfinite(slope)]
    return {
        "pocos": pocos, "pocos_por_km2": round(pocos / area_km2, 4),
        "area_km2": round(area_km2, 1),
        "slope_p99_9_graus": round(float(np.percentile(s, 99.9)), 3),
        "slope_max_graus": round(float(s.max()), 3),
        "fracao_acima_do_repouso": round(float((s > REPOUSO_GRAUS).mean()), 8),
        "fracao_acima_de_60g": round(float((s > 60.0).mean()), 8),
    }


def c2_angulo_local(bioma: str, quad: str, slope: np.ndarray, aspect: np.ndarray,
                    n_amostra: int = 2_000_000, semente: int = 42) -> dict:
    s1 = np.load(LATDIR / f"s1_umida_{bioma}_{quad}.npz")
    vv = s1["VV_dB"].astype(np.float32)
    theta = np.radians(s1["angulo"].astype(np.float32))
    s1.close()
    s2 = np.load(LATDIR / f"s2_{bioma}_{quad}.npz")
    ndvi = s2["ndvi"].astype(np.float32)
    s2.close()

    al = np.radians(slope.reshape(-1).astype(np.float32))
    dphi = np.radians(AZIMUTE_VISADA) - aspect.reshape(-1).astype(np.float32)
    cos_loc = (np.cos(theta) * np.cos(al)
               + np.sin(theta) * np.sin(al) * np.cos(dphi))
    cos_loc = np.clip(cos_loc, 1e-3, 1.0)
    del al, dphi, theta

    passo = max(1, vv.size // n_amostra)
    sl = slice(None, None, passo)
    vv_a, cl_a, nd_a = vv[sl], cos_loc[sl], ndvi[sl]
    ok = np.isfinite(vv_a) & np.isfinite(cl_a) & np.isfinite(nd_a)
    vv_a, cl_a, nd_a = vv_a[ok], cl_a[ok], nd_a[ok]

    cortes = np.percentile(nd_a, [25, 50, 75])
    estr = np.digitize(nd_a, cortes)
    out, resid_tot, n_tot = {}, 0.0, 0
    for k in range(4):
        m = estr == k
        if m.sum() < 5000:
            continue
        x = 10.0 * np.log10(cl_a[m])
        y = vv_a[m].astype(np.float64)
        A = np.column_stack([x, np.ones_like(x)])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        res = y - A @ coef
        r2 = 1.0 - res.var() / max(y.var(), 1e-12)
        out[f"ndvi_q{k+1}"] = {
            "n": int(m.sum()), "inclinacao_dB_por_dB": round(float(coef[0]), 4),
            "r2": round(float(r2), 5),
            "residuo_std_dB": round(float(res.std()), 4),
            "rho_vv_x_cos_local": round(_spearman(y, x), 4)}
        resid_tot += float(res.var()) * int(m.sum())
        n_tot += int(m.sum())
    out["residuo_std_ponderado_dB"] = round(float(np.sqrt(resid_tot / max(n_tot, 1))), 4)
    out["n_amostrado"] = int(n_tot)
    return out


def c3_verdade_lidar(bioma: str, quad: str, z: np.ndarray) -> dict:
    r = np.load(LATDIR / f"rotulos_{bioma}_{quad}.npz")
    if "decl_conf" not in r.files:
        r.close()
        return {"pulado": "rotulo sem `decl_conf` — regenerar com rotulos_lidar_v23.py"}
    bom = r["bom"] > 0.5
    idx = r["idx_no"][bom].astype(np.int64)
    s_med = r["declividade_graus"][bom].astype(np.float64)
    sin_a = r["decl_sin"][bom].astype(np.float64)
    cos_a = r["decl_cos"][bom].astype(np.float64)
    base = r["decl_base_m"][bom].astype(np.float64)
    conf = r["decl_conf"][bom].astype(np.float64)
    r.close()

    ok = (np.isfinite(s_med) & np.isfinite(sin_a) & np.isfinite(cos_a)
          & np.isfinite(base) & (base > 0) & np.isfinite(conf))
    idx, s_med, sin_a, cos_a, base, conf = (v[ok] for v in
                                            (idx, s_med, sin_a, cos_a, base, conf))
    if idx.size < 500:
        return {"pulado": f"apenas {idx.size} medidas utilizaveis"}

    mx, my, _ = G.metros_por_celula(bioma, quad)
    lin, col = idx // QUAD_N, idx % QUAD_N
    mxl = mx[lin]
    dcol = np.rint(0.5 * base * sin_a / mxl).astype(np.int64)
    dlin = np.rint(-0.5 * base * cos_a / my).astype(np.int64)
    l_p, c_p = lin + dlin, col + dcol
    l_m, c_m = lin - dlin, col - dcol
    dentro = ((l_p >= 0) & (l_p < QUAD_N) & (c_p >= 0) & (c_p < QUAD_N)
              & (l_m >= 0) & (l_m < QUAD_N) & (c_m >= 0) & (c_m < QUAD_N)
              & ((np.abs(dlin) + np.abs(dcol)) > 0))
    if dentro.sum() < 500:
        return {"pulado": f"apenas {int(dentro.sum())} medidas com os dois flancos dentro"}

    zz = z.astype(np.float64).reshape(QUAD_N, QUAD_N)
    sep = np.hypot((c_p - c_m)[dentro] * mxl[dentro], (l_p - l_m)[dentro] * my)
    dz = zz[l_p[dentro], c_p[dentro]] - zz[l_m[dentro], c_m[dentro]]
    s_sup = np.degrees(np.arctan(dz / np.maximum(sep, 1e-6)))
    s_ref, cf = s_med[dentro], conf[dentro]

    err = s_sup - s_ref
    out = {"n": int(dentro.sum()),
           "base_real_mediana_m": round(float(np.median(sep)), 2),
           "erro_mediano_graus": round(float(np.median(err)), 4),
           "mae_graus": round(float(np.mean(np.abs(err))), 4),
           "rho": round(_spearman(s_sup, s_ref), 4)}
    q = np.percentile(cf, [25, 50, 75])
    for k, (lo, hi, nome) in enumerate([(-np.inf, q[0], "conf_q1_pior"),
                                        (q[0], q[1], "conf_q2"),
                                        (q[1], q[2], "conf_q3"),
                                        (q[2], np.inf, "conf_q4_melhor")]):
        m = (cf > lo) & (cf <= hi)
        if m.sum() < 200:
            continue
        out[nome] = {"n": int(m.sum()),
                     "mae_graus": round(float(np.mean(np.abs(err[m]))), 4),
                     "rho": round(_spearman(s_sup[m], s_ref[m]), 4)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bioma", default="amazonia")
    ap.add_argument("--quads", nargs="*", default=QUADS)
    ap.add_argument("--z", default=None,
                    help="npz com a superficie corrigida por quadrante; sem isto, a "
                         "linha de base e o proprio GLO-30")
    ap.add_argument("--nome", default="glo30_cru")
    a = ap.parse_args()

    def log(m):
        print(m, flush=True)

    out = {"bioma": a.bioma, "superficie": a.nome, "azimute_visada": AZIMUTE_VISADA,
           "quadrantes": {}}
    t0 = time.time()
    log(f"  raio-X de `{a.nome}` sobre {a.bioma}")
    for q in a.quads:
        z = (np.load(LATDIR / f"glo30_{a.bioma}_{q}.npz")["DEM"].astype(np.float32)
             if a.z is None else np.load(a.z)[q].astype(np.float32))
        slope, aspect = derivadas(a.bioma, q, z)
        r = {}
        r["c1_admissibilidade"] = c1_admissibilidade(a.bioma, q, z, slope)
        r["c2_angulo_local"] = c2_angulo_local(a.bioma, q, slope, aspect)
        r["c3_verdade_lidar"] = c3_verdade_lidar(a.bioma, q, z)
        out["quadrantes"][q] = r
        c1, c2, c3 = r["c1_admissibilidade"], r["c2_angulo_local"], r["c3_verdade_lidar"]
        log(f"    {q}  pocos {c1['pocos']:,} ({c1['pocos_por_km2']:.2f}/km2) | "
            f"slope p99,9 {c1['slope_p99_9_graus']:.1f}g | "
            f"residuo SAR {c2['residuo_std_ponderado_dB']:.3f} dB | "
            f"decl MAE {c3.get('mae_graus', float('nan')):.2f}g "
            f"(rho {c3.get('rho', float('nan')):+.3f}, n {c3.get('n', 0):,})")
        del z, slope, aspect

    out["segundos"] = round(time.time() - t0)
    anterior = (json.loads(SAIDA.read_text(encoding="utf-8"))
                if SAIDA.exists() else {"superficies": {}})
    anterior.setdefault("superficies", {})[a.nome] = out
    SAIDA.write_text(json.dumps(anterior, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"  -> {SAIDA.name} ({out['segundos']} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
