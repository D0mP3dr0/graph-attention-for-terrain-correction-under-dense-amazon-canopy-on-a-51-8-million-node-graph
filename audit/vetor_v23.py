"""The V23 feature vector: declared once, loaded by node index and checked at every load.

carregar_v23(bioma, quad) assembles the input matrix from the lateral rasters (topography, optical, SAR, water,
surface regime) and the labels; a missing or reshaped lateral makes the load fail instead of training on zeros.
optico_e_regime() returns the regime memberships used for the class decompositions.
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

LATDIR = Path(os.environ.get("V23_LATDIR", "DATA_ROOT/SATELITES/laterais"))
ESPEC = RAIZ / "vetor_v23.json"
BIOMAS = ["amazonia", "cerrado", "mata_atlantica", "pantanal"]
QUADS = ["Q1", "Q2", "Q3", "Q4"]

BBOX = {
    "amazonia": [-60.0, -4.0, -58.0, -2.0],
    "cerrado": [-48.0, -16.0, -46.0, -14.0],
    "mata_atlantica": [-42.0, -20.0, -40.0, -18.0],
    "pantanal": [-58.0, -20.0, -56.0, -18.0],
}
GRID, QUAD_N = 7200, 3600
GRAU_M = 111_320.0
SLOPE_MAX = 90.0

CF_JAXA_DB = -83.0
RAMOS_NOVOS = [
    ("agua", [
        ("agua_jrc", "occurrence",  "agua_jrc", "agua_ocorrencia"),
        ("agua_jrc", "seasonality", "agua_jrc", "agua_sazonal"),
    ]),
    ("alos_l", [
        ("alos", "l_hh_asc",  "robusta", "l_hh_asc"),
        ("alos", "l_hv_asc",  "robusta", "l_hv_asc"),
        ("alos", "l_rvi_asc", "robusta", "l_rvi_asc"),
        ("alos", "l_n_asc",   "robusta", "l_n_asc"),
    ]),
    ("palsar2", [
        ("palsar2", "HH", "db_jaxa", "p2_hh"),
        ("palsar2", "HV", "db_jaxa", "p2_hv"),
    ]),
    ("s1_umida", [
        ("s1_umida", "VV_dB",    "escala_fixa", "c_vv_u"),
        ("s1_umida", "VH_dB",    "escala_fixa", "c_vh_u"),
        ("s1_umida", "RVI",      "escala_fixa", "c_rvi_u"),
        ("s1_umida", "sd_VV_dB", "escala_fixa", "c_sdvv_u"),
        ("s1_umida", "sd_VH_dB", "escala_fixa", "c_sdvh_u"),
        ("s1_umida", "angulo",   "escala_fixa", "c_ang_u"),
        ("s1_umida", "n_obs",    "escala_fixa", "c_nobs_u"),
    ]),
    ("s1_seca", [
        ("s1_seca", "VV_dB",    "escala_fixa", "c_vv_s"),
        ("s1_seca", "VH_dB",    "escala_fixa", "c_vh_s"),
        ("s1_seca", "RVI",      "escala_fixa", "c_rvi_s"),
        ("s1_seca", "sd_VV_dB", "escala_fixa", "c_sdvv_s"),
        ("s1_seca", "sd_VH_dB", "escala_fixa", "c_sdvh_s"),
        ("s1_seca", "angulo",   "escala_fixa", "c_ang_s"),
        ("s1_seca", "n_obs",    "escala_fixa", "c_nobs_s"),
    ]),
    ("s2_amplitude", [
        ("s2", "ndvi_p10", "escala_fixa", "o_ndvi_p10"),
        ("s2", "ndvi_p90", "escala_fixa", "o_ndvi_p90"),
        ("s2", "ndwi_p10", "escala_fixa", "o_ndwi_p10"),
        ("s2", "ndwi_p90", "escala_fixa", "o_ndwi_p90"),
        ("s2", "n_obs",    "escala_fixa", "o_nobs"),
    ]),
]
DERIVADA = None

RAMOS_BASE = [
    ("topo",   (0, 8),   ["elevation", "slope", "aspect_cos", "aspect_sin",
                          "curvature", "tpi", "amplitude3x3", "roughness"]),
    ("optico", (8, 13),  ["ndvi", "ndwi", "bsi", "bright", "shadow"]),
    ("sar_c",  (13, 18), ["vv", "vh", "rvi", "sar_diff", "sar_sum"]),
]
NOMES_REGIME = ["agua_regime", "solo_exposto", "dossel_denso", "dossel_esparso"]


def corrigir_topo(X: np.ndarray, bioma: str, quad: str, elev_std: float) -> tuple:
    lon_min, lat_min, lon_max, lat_max = BBOX[bioma]
    n = QUAD_N * QUAD_N
    if X.shape[0] != n:
        raise ValueError(f"{bioma}/{quad}: {X.shape[0]} nos, esperado {n} — a correcao "
                         f"de geometria assume a grade 3600x3600 em ordem de raster")

    passo = (lat_max - lat_min) / GRID
    linha0 = 0 if quad in ("Q1", "Q2") else QUAD_N
    lat = lat_max - (linha0 + np.arange(QUAD_N) + 0.5) * passo
    cos_lat = np.cos(np.radians(lat)).astype(np.float64)

    py = passo * GRAU_M
    px = py * cos_lat

    z = (X[:, 0].astype(np.float64) * elev_std).reshape(QUAD_N, QUAD_N)

    gy = np.gradient(z, py, axis=0)
    gx = np.gradient(z, axis=1) / px[:, None]

    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    aspect = np.remainder(np.arctan2(-gx, gy) + 2 * np.pi, 2 * np.pi)
    gxx = np.gradient(gx, axis=1) / px[:, None]
    gyy = np.gradient(gy, py, axis=0)
    curv = gxx + gyy

    Y = X.copy()
    antes_slope = float(np.nanmedian(X[:, 1])) * SLOPE_MAX
    Y[:, 1] = (slope / SLOPE_MAX).reshape(-1).astype(X.dtype)
    Y[:, 2] = np.cos(aspect).reshape(-1).astype(X.dtype)
    Y[:, 3] = np.sin(aspect).reshape(-1).astype(X.dtype)
    area = py * float(px.mean())
    Y[:, 4] = (curv * area / max(elev_std, 1e-9)).reshape(-1).astype(X.dtype)

    diag = {
        "bioma": bioma, "quad": quad,
        "lat_min": round(float(lat.min()), 3), "lat_max": round(float(lat.max()), 3),
        "cos_lat_medio": round(float(cos_lat.mean()), 5),
        "subestimacao_dz_dx_pct": round(100 * (1 - float(cos_lat.mean())), 3),
        "slope_mediana_antes_graus": round(antes_slope, 4),
        "slope_mediana_depois_graus": round(float(np.nanmedian(slope)), 4),
        "curvatura_escala_m2_por_elev_std": round(area / max(elev_std, 1e-9), 8),
        "verificado_em": "verificar_correcoes.py — grade reproduz `roughness` com erro "
                         "mediano de 0,003% a 0,010%; `elev_std` reproduz a declividade "
                         "antiga com erro de 2e-05%",
    }
    return Y, diag


def _ler_lateral(chave: str, bioma: str, quad: str) -> dict:
    arq = LATDIR / f"{chave}_{bioma}_{quad}.npz"
    if not arq.exists():
        raise FileNotFoundError(
            f"lateral ausente: {arq.name}. O vetor V23 declara o bloco `{chave}`; sem "
            f"ele o treino usaria zeros e a ablacao mediria outra coisa. Rode a tarefa "
            f"de integracao correspondente.")
    z = np.load(arq)
    return {k: z[k] for k in z.files}


JAXA_SENTINELA = 9999.0


def _para_db(v: np.ndarray) -> np.ndarray:
    d = np.asarray(v, dtype=np.float64)
    d = np.where(d == JAXA_SENTINELA, np.nan, d)
    with np.errstate(divide="ignore", invalid="ignore"):
        db = 10.0 * np.log10(np.maximum(d, 1.0) ** 2) + CF_JAXA_DB
    return np.where(np.isfinite(d) & (d > 0), db, np.nan)


def _norm_agua(v: np.ndarray, teto: float) -> np.ndarray:
    d = np.asarray(v, dtype=np.float32)
    d = np.where(d < 0, 0.0, d)
    return np.clip(d / teto, 0.0, 1.0).astype(np.float32)


_ESCALAS: dict | None = None


def escalas() -> dict:
    global _ESCALAS
    if _ESCALAS is None:
        p = Path(__file__).resolve().parent / "escalas_v23.json"
        if not p.exists():
            raise FileNotFoundError(
                "escalas_v23.json ausente. Ele congela mediana e IQR sobre os 16 "
                "quadrantes juntos, que e o que permite transferir pesos entre "
                "quadrantes e treinar um modelo unico para os quatro biomas. "
                "Rode `python escalas_v23.py`.")
        _ESCALAS = json.loads(p.read_text(encoding="utf-8"))["colunas"]
    return _ESCALAS


def _escala_elev() -> dict:
    p = Path(__file__).resolve().parent / "escalas_v23.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    if "elevacao" not in d:
        raise KeyError("escalas_v23.json sem a entrada `elevacao` — versao antiga do "
                       "arquivo. Rode `python escalas_v23.py` de novo.")
    return d["elevacao"]


def _norm_fixa(v: np.ndarray, apelido: str) -> np.ndarray:
    e = escalas().get(apelido)
    if e is None:
        raise KeyError(f"`{apelido}` nao tem escala congelada em escalas_v23.json — "
                       f"coluna nova? rode `python escalas_v23.py` de novo")
    return np.nan_to_num((v - e["mediana"]) / e["iqr"],
                         nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def chaves_de_lateral() -> list:
    vistas = []
    for _, cols in RAMOS_NOVOS:
        for chave, *_ in cols:
            if chave not in vistas:
                vistas.append(chave)
    return vistas


def montar_ramos(bioma: str, quad: str, n_nodes: int, elev_std: float) -> tuple:
    dados = {c: _ler_lateral(c, bioma, quad) for c in chaves_de_lateral()}

    def coluna(chave, banda):
        d = dados[chave]
        if banda in d:
            return d[banda].astype(np.float32)
        if len(d) == 1:
            return next(iter(d.values())).astype(np.float32)
        raise KeyError(f"{chave}_{bioma}_{quad}.npz nao tem a banda `{banda}`; "
                       f"tem {sorted(d)}")

    glo30 = (coluna("glo30", "DEM")
             if any(m == "dif_glo30" for _, cols in RAMOS_NOVOS for *_, m, _ in
                    [(c, b, m, a) for c, b, m, a in cols]) else None)
    mats, nomes, difs = {}, {}, []
    for ramo, cols in RAMOS_NOVOS:
        pilha, rot = [], []
        for chave, banda, modo, apelido in cols:
            v = coluna(chave, banda)
            if v.shape[0] != n_nodes:
                raise ValueError(f"{chave}_{bioma}_{quad}: {v.shape[0]} valores para "
                                 f"{n_nodes} nos — grade incompativel")
            if modo == "db_jaxa":
                col = _norm_fixa(_para_db(v), apelido)
            elif modo == "agua_jrc":
                col = _norm_agua(v, 100.0 if "ocorr" in apelido else 12.0)
            elif modo == "dif_glo30":
                col = np.nan_to_num((v - glo30) / max(elev_std, 1e-6),
                                    nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
                difs.append(col)
            elif modo in ("robusta", "escala_fixa"):
                col = _norm_fixa(v, apelido)
            else:
                col = np.nan_to_num(v, nan=0.0, posinf=0.0,
                                    neginf=0.0).astype(np.float32)
            pilha.append(col)
            rot.append(apelido)
        mats[ramo] = np.stack(pilha, axis=1)
        nomes[ramo] = rot

    if DERIVADA is not None and difs:
        ramo_d, nome_d = DERIVADA
        d = np.std(np.stack(difs, axis=1), axis=1).astype(np.float32)[:, None]
        mats[ramo_d] = np.concatenate([mats[ramo_d], d], axis=1)
        nomes[ramo_d] = nomes[ramo_d] + [nome_d]
    return mats, nomes


def optico_e_regime(bioma: str, quad: str, n_nodes: int) -> tuple:
    import regime as R

    s2 = _ler_lateral("s2", bioma, quad)
    faltando = [b for b in ("B2", "B3", "B4", "B8", "ndvi", "ndwi") if b not in s2]
    if faltando:
        raise KeyError(f"s2_{bioma}_{quad}.npz nao tem {faltando}; tem {sorted(s2)}")

    x = np.zeros((n_nodes, 14), dtype=np.float32)
    for i, b in enumerate(("B2", "B3", "B4", "B8", "ndvi", "ndwi"), start=8):
        v = s2[b].astype(np.float32)
        if v.shape[0] != n_nodes:
            raise ValueError(f"s2_{bioma}_{quad}: {v.shape[0]} valores para {n_nodes} "
                             f"nos — grade incompativel")
        x[:, i] = v
    del s2

    vv = np.mean([_ler_lateral(f"s1_{e}", bioma, quad)["VV_dB"] for e in ("umida", "seca")],
                 axis=0).astype(np.float32)
    vh = np.mean([_ler_lateral(f"s1_{e}", bioma, quad)["VH_dB"] for e in ("umida", "seca")],
                 axis=0).astype(np.float32)

    comp = R.composicoes(x, vv, vh)
    del x, vv, vh
    optico = np.stack([comp[k] for k in ("ndvi", "ndwi", "bsi", "bright", "shadow")],
                      axis=1).astype(np.float32)
    reg = R.regime(comp, T=1.0).astype(np.float32)
    diag = R.diagnostico(reg, comp)
    return optico, reg, diag


def carregar_v23(bioma: str, quad: str, usar_sar: bool = True,
                 bloco_por_bioma: bool = True) -> dict:
    import grade_v23 as GR
    import topo_v23 as TP
    from b1_kriging_indutivo import BLOCO, BLOCO_POR_BIOMA

    t0 = time.time()
    n_nodes = QUAD_N * QUAD_N
    esc = escalas()
    el = _escala_elev()

    z = _ler_lateral("glo30", bioma, quad)["DEM"].astype(np.float32)
    if z.shape[0] != n_nodes:
        raise ValueError(f"glo30_{bioma}_{quad}: {z.shape[0]} valores para {n_nodes} nos")
    elev_std = float(el["elev_std"])

    topo, nomes_topo = TP.montar(bioma, quad, z, elev_std, float(el["mediana"]))
    optico, reg, diag = optico_e_regime(bioma, quad, n_nodes)
    novos, nomes_novos = montar_ramos(bioma, quad, n_nodes, elev_std)

    partes, nomes, cols, k = [], [], {}, 0
    for ramo, M, rot in [("topo", topo, nomes_topo),
                         ("optico", optico, ["ndvi", "ndwi", "bsi", "bright", "shadow"])]:
        partes.append(M); nomes += rot
        cols[ramo] = (k, k + M.shape[1]); k += M.shape[1]
    for ramo, _ in RAMOS_NOVOS:
        M = novos[ramo]
        partes.append(M); nomes += nomes_novos[ramo]
        cols[ramo] = (k, k + M.shape[1]); k += M.shape[1]
    partes.append(reg); nomes += NOMES_REGIME
    cols["regime"] = (k, k + 4)

    X = np.nan_to_num(np.concatenate(partes, axis=1).astype(np.float32),
                      nan=0.0, posinf=0.0, neginf=0.0)
    del partes, topo, optico, novos
    if X.shape[1] != cols["regime"][1] or len(nomes) != X.shape[1]:
        raise ValueError(f"layout inconsistente: X tem {X.shape[1]} colunas, "
                         f"{len(nomes)} nomes, regime termina em {cols['regime'][1]}")

    r = np.load(LATDIR / f"rotulos_{bioma}_{quad}.npz")
    idx = r["idx_no"].astype(np.int64)
    y = r["y_novo"].astype(np.float32)
    ordem = np.argsort(idx, kind="stable")
    idx, y = idx[ordem], y[ordem]
    r.close()

    row, col = idx // QUAD_N, idx % QUAD_N
    blc = BLOCO_POR_BIOMA.get(bioma, BLOCO) if bloco_por_bioma else BLOCO
    bloco = ((row // blc) * (QUAD_N // blc + 1) + (col // blc)).astype(np.int32)
    pos_anc = np.stack([row, col], axis=1).astype(np.float32)
    pos_anc_m = GR.posicao_metros(bioma, quad, idx)

    edge_index, edge_attr = GR.arestas(bioma, quad, z.astype(np.float64))
    del z

    ctx_anc = {
        "slope_norm": X[idx, cols["topo"][0] + 1],
        "tpi": X[idx, cols["topo"][0] + 5],
        "ndvi": X[idx, cols["optico"][0]],
        "ndwi": X[idx, cols["optico"][0] + 1],
        "elev_norm": X[idx, cols["topo"][0]],
        "slope_deg": X[idx, cols["topo"][0] + 1] * 90.0,
        "pos_m": pos_anc_m,
        "elev_std": elev_std,
        "regime": reg[idx],
    }

    dd = {"X": X, "edge_index": edge_index, "edge_attr": edge_attr,
          "idx": idx, "y": y, "bloco": bloco,
          "pos_anc": pos_anc, "pos_anc_m": pos_anc_m, "ctx_anc": ctx_anc,
          "n_nodes": n_nodes, "elev_std": elev_std, "diag_regime": diag,
          "feat_nomes": ["v23"], "cols": cols, "nomes_col": nomes,
          "escalas_parciais": [c for c in nomes if "PROVISORIA_biomas" in esc.get(c, {})],
          "segundos": round(time.time() - t0, 1)}
    dd["qualidade"], dd["diag_rotulo"] = _rotulo_novo(dd, bioma, quad)
    dd["decl_trilha"] = _restricao_declividade(bioma, quad)
    return dd


def _restricao_declividade(bioma: str, quad: str) -> dict | None:
    arq = LATDIR / f"rotulos_{bioma}_{quad}.npz"
    if not arq.exists():
        return None
    z = np.load(arq)
    if "decl_sin" not in z.files:
        z.close()
        return None

    bom = z["bom"] > 0.5
    s = z["declividade_graus"][bom].astype(np.float64)
    sin_a = z["decl_sin"][bom].astype(np.float64)
    cos_a = z["decl_cos"][bom].astype(np.float64)
    base = z["decl_base_m"][bom].astype(np.float64)
    conf = (z["decl_conf"][bom].astype(np.float64) if "decl_conf" in z.files
            else np.ones(int(bom.sum())))
    idx = z["idx_no"][bom].astype(np.int64)
    z.close()

    ok = (np.isfinite(s) & np.isfinite(sin_a) & np.isfinite(cos_a)
          & np.isfinite(base) & (base > 0))
    if not ok.any():
        return None
    s, sin_a, cos_a, base, conf, idx = (v[ok] for v in
                                       (s, sin_a, cos_a, base, conf, idx))

    lon_min, lat_min, lon_max, lat_max = BBOX[bioma]
    passo = (lat_max - lat_min) / GRID
    lin = idx // QUAD_N
    col = idx % QUAD_N
    lin0 = 0 if quad in ("Q1", "Q2") else QUAD_N
    col0 = 0 if quad in ("Q1", "Q3") else QUAD_N
    lat = lat_max - (lin0 + lin + 0.5) * passo
    m_por_celula_y = passo * GRAU_M
    m_por_celula_x = m_por_celula_y * np.cos(np.radians(lat))

    dx = (base / 2.0) * sin_a / m_por_celula_x
    dy = -(base / 2.0) * cos_a / m_por_celula_y

    def _no(sinal: int):
        l = np.rint(lin + sinal * dy).astype(np.int64)
        c = np.rint(col + sinal * dx).astype(np.int64)
        dentro = (l >= 0) & (l < QUAD_N) & (c >= 0) & (c < QUAD_N)
        return l * QUAD_N + c, dentro

    i_mais, d1 = _no(+1)
    i_menos, d2 = _no(-1)
    val = d1 & d2 & (i_mais != i_menos)
    if not val.any():
        return None

    lm, cm = i_mais[val] // QUAD_N, i_mais[val] % QUAD_N
    ln, cn = i_menos[val] // QUAD_N, i_menos[val] % QUAD_N
    dxm = (cm - cn) * m_por_celula_x[val]
    dym = (lm - ln) * m_por_celula_y
    sep = np.hypot(dxm, dym)

    dz_alvo = np.tan(np.radians(s[val])) * sep

    glo = np.load(LATDIR / f"glo30_{bioma}_{quad}.npz")["DEM"].astype(np.float64)
    dsm_dif = glo[i_mais[val]] - glo[i_menos[val]]
    alvo_dp = dsm_dif - dz_alvo

    return {"i_mais": i_mais[val], "i_menos": i_menos[val],
            "alvo_dp_m": alvo_dp.astype(np.float32),
            "dsm_dif_m": dsm_dif.astype(np.float32),
            "dz_alvo_m": dz_alvo.astype(np.float32),
            "s_graus": s[val].astype(np.float32),
            "sep_m": sep.astype(np.float32),
            "base_nominal_m": base[val].astype(np.float32),
            "confianca": conf[val].astype(np.float32),
            "n": int(val.sum()), "n_descartado_por_geometria": int((~val).sum()),
            "sep_mediana_m": round(float(np.median(sep)), 1),
            "base_nominal_mediana_m": round(float(np.median(base[val])), 1),
            "frac_negativa": round(float((s[val] < 0).mean()), 4)}


def _rotulo_novo(dd: dict, bioma: str, quad: str) -> tuple:
    arq = LATDIR / f"rotulos_{bioma}_{quad}.npz"
    if not arq.exists():
        raise FileNotFoundError(
            f"{arq.name} ausente — rode `rotulos_lidar`. Treinar sem ele seria repetir "
            f"o baseline com features novas, que nao e o que o V23 se propos.")
    z = np.load(arq)
    idx_r = z["idx_no"].astype(np.int64)

    n = dd["n_nodes"]
    y_map = np.full(n, np.nan, dtype=np.float32)
    p_map = np.zeros(n, dtype=np.float32)
    y_map[idx_r] = z["y_novo"]
    p_map[idx_r] = np.where(z["bom"] > 0.5, np.maximum(z["peso"], 1e-3), 0.0)

    idx = dd["idx"]
    y_nova = y_map[idx]
    tem = np.isfinite(y_nova)
    y_ant = dd["y"].copy()
    dd["y"] = np.where(tem, y_nova, y_ant).astype(np.float32)
    qual = p_map[idx].astype(np.float32)

    diag = {
        "n_ancoras": int(len(idx)),
        "n_com_rotulo_novo": int(tem.sum()),
        "frac_com_rotulo_novo": float(tem.mean()),
        "n_aprovadas": int((qual > 0).sum()),
        "frac_aprovadas": float((qual > 0).mean()),
        "delta_mediano_rotulo_m": float(np.nanmedian(np.abs(y_nova[tem] - y_ant[tem])))
        if tem.any() else None,
        "nota": "onde nao ha rotulo novo o antigo permanece; nenhuma ancora sai do "
                "conjunto, so do treino",
    }
    return qual, diag


def aplicar_qualidade(lab: np.ndarray, qual: np.ndarray) -> tuple:
    ruim = qual <= 0.0
    antes = {r: int((lab == r).sum()) for r in (0, 1, 2, 3)}
    lab = lab.copy()
    lab[ruim & (lab >= 0)] = -1
    depois = {r: int((lab == r).sum()) for r in (0, 1, 2, 3)}

    if depois[0] < 1000:
        raise RuntimeError(
            f"filtro de qualidade deixou {depois[0]} ancoras de treino — abaixo do "
            f"minimo utilizavel. Revise o criterio em rotulos_lidar_v23.py antes de "
            f"aceitar este numero.")
    if depois[3] < 200:
        raise RuntimeError(
            f"filtro de qualidade deixou {depois[3]} ancoras na reserva. Avaliar "
            f"generalizacao com menos que isso nao sustenta intervalo de confianca.")
    return lab, {
        "removidas": {"treino": antes[0] - depois[0], "validacao": antes[1] - depois[1],
                      "teste": antes[2] - depois[2], "reserva": antes[3] - depois[3]},
        "restam": {"treino": depois[0], "validacao": depois[1],
                   "teste": depois[2], "reserva": depois[3]},
        "frac_reserva_mantida": depois[3] / max(antes[3], 1),
        "aplicado_a": "todos os conjuntos, inclusive teste e reserva",
    }


def inspecionar() -> dict:
    esp = {"ramos": [r for r, *_ in RAMOS_BASE] + [r for r, _ in RAMOS_NOVOS]
           + ["regime"], "blocos": [], "quadrantes": {}, "faltando": []}
    for ramo, _, rot in RAMOS_BASE:
        esp["blocos"].append({"ramo": ramo, "origem": "grafo v18.5 + Sentinel-1",
                              "nomes": rot})
    for ramo, cols in RAMOS_NOVOS:
        esp["blocos"].append({"ramo": ramo,
                              "laterais": sorted({c for c, *_ in cols}),
                              "normalizacao": sorted({m for _, _, m, _ in cols}),
                              "nomes": [a for *_, a in cols]})
    esp["derivadas"] = ([] if DERIVADA is None else
                        [{"nome": DERIVADA[1], "ramo": DERIVADA[0]}])
    for b in BIOMAS:
        for q in QUADS:
            faltam = [c for c in chaves_de_lateral()
                      if not (LATDIR / f"{c}_{b}_{q}.npz").exists()]
            if not (LATDIR / f"rotulos_{b}_{q}.npz").exists():
                faltam.append("rotulos")
            esp["quadrantes"][f"{b}_{q}"] = {"faltando": faltam, "pronto": not faltam}
            esp["faltando"] += [{"bloco": c, "quadrante": f"{b}_{q}"} for c in faltam]
    esp["rotulo"] = _proveniencia_rotulo()
    esp["pronto"] = not esp["faltando"] and esp["rotulo"]["completo"]
    return esp


def _proveniencia_rotulo() -> dict:
    import numpy as np
    from fila_aquisicao_alvos import SAIDA

    fontes, faltam_arq = set(), []
    for b in BIOMAS:
        for q in QUADS:
            arq = LATDIR / f"rotulos_{b}_{q}.npz"
            if not arq.exists():
                faltam_arq.append(f"{b}_{q}")
                continue
            f = np.load(arq)["fonte"].astype(np.int64)
            if (f & 1).any():
                fontes.add("GEDI")
            if (f & 2).any():
                fontes.add("ATL08")

    no_disco = set()
    if any((SAIDA / f"gedi02_a_{b}.parquet").exists()
           or (SAIDA / f"gedi_{b}.parquet").exists() for b in BIOMAS):
        no_disco.add("GEDI")
    if any((SAIDA / f"atl08_{b}.parquet").exists() for b in BIOMAS):
        no_disco.add("ATL08")

    ignoradas = sorted(no_disco - fontes)
    return {"fontes_usadas": sorted(fontes), "fontes_no_disco": sorted(no_disco),
            "ignoradas": ignoradas, "quadrantes_sem_rotulo": faltam_arq,
            "completo": not ignoradas and not faltam_arq,
            "nota": (f"ha {', '.join(ignoradas)} no disco que o rotulo nao usou — "
                     f"rode `rotulos_lidar` de novo") if ignoradas else "ok"}


def dimensao_declarada() -> int:
    k = sum(b - a for ramo, (a, b), _ in RAMOS_BASE if ramo != "sar_c")
    for _, cols in RAMOS_NOVOS:
        k += len(cols)
    return k + 4


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--congelar", action="store_true")
    ap.add_argument("--conferir", action="store_true")
    a = ap.parse_args()

    esp = inspecionar()
    esp["d_base_declarado"] = dimensao_declarada()
    esp["d_in_com_obs"] = esp["d_base_declarado"] + 2
    prontos = sum(1 for v in esp["quadrantes"].values() if v["pronto"])
    print(f"\n  vetor V23: {esp['d_base_declarado']} colunas base "
          f"(+2 de observacao = {esp['d_in_com_obs']})")
    print(f"  quadrantes prontos: {prontos}/16")
    if esp["faltando"]:
        from collections import Counter
        c = Counter(x["bloco"] for x in esp["faltando"])
        print("  blocos incompletos: " +
              ", ".join(f"{k} ({v}/16)" for k, v in sorted(c.items())))

    rot = esp["rotulo"]
    print(f"  rotulo: fontes {rot['fontes_usadas'] or 'nenhuma'} | {rot['nota']}")

    if a.congelar:
        if not esp["pronto"]:
            if esp["faltando"]:
                print("\n  NAO congelado: ha lateral faltando. Congelar um vetor "
                      "incompleto e assinar um contrato que o disco nao cumpre.\n")
            else:
                print(f"\n  NAO congelado: {rot['nota']}\n")
            return 1
        ESPEC.write_text(json.dumps(esp, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n  congelado em {ESPEC.name}\n")
        return 0

    if a.conferir:
        if not ESPEC.exists():
            print("\n  sem especificacao congelada; rode --congelar\n")
            return 1
        antes = json.loads(ESPEC.read_text(encoding="utf-8"))
        if antes.get("d_base_declarado") != esp["d_base_declarado"]:
            print(f"\n  DIVERGENCIA: congelado com {antes.get('d_base_declarado')} "
                  f"colunas, o codigo agora declara {esp['d_base_declarado']}\n")
            return 1
        print("\n  especificacao confere com o disco\n")
        return 0
    print()
    return 0 if esp["pronto"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
