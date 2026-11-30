"""Metrics of the V23 system.

Part I reproduces the definitions of the earlier evaluation (MAE, RMSE, percentiles, skill against a constant
predictor, per-regime and per-geomorphology breakdowns); Part II adds spatial-dependence and admissibility
families.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-12
EPS_V22 = 1e-6


SLOPE_STEEP = 0.33
SLOPE_GENTLE = 0.05
SLOPE_PHYS_ALTA = 0.40
SLOPE_PHYS_BAIXA = 0.10
NDWI_AGUA = 0.3
NDVI_DENSA = 0.6
NDVI_ABERTO_LO, NDVI_ABERTO_HI = -0.1, 0.2
NDVI_NUA = 0.2
NDVI_VEG = 0.5
TPI_PICO_EXTREMO, TPI_PICO_MOD = 0.5, 0.2
TPI_VALE_EXTREMO, TPI_VALE_MOD = -0.5, -0.2


def _p90(ae: np.ndarray) -> float:
    return float(np.percentile(ae, 90)) if ae.size else 0.0


def _mae(ae: np.ndarray) -> float:
    return float(ae.mean()) if ae.size else 0.0


def erro_escalar(y: np.ndarray, p: np.ndarray) -> dict:
    if len(y) == 0:
        return {}
    e = p - y
    ae = np.abs(e)
    mediana = float(np.median(e))
    return {
        "n": int(len(e)),
        "mae": float(ae.mean()),
        "rmse": float(np.sqrt((e ** 2).mean())),
        "p90": _p90(ae),
        "p95": float(np.percentile(ae, 95)),
        "p99": float(np.percentile(ae, 99)),
        "bias_me": float(e.mean()),
        "erro_mediano": float(np.median(ae)),
        "erro_max": float(ae.max()),
        "std_erro": float(e.std()),
        "nmad": float(1.4826 * np.median(np.abs(e - mediana))),
        "r2": float(1.0 - (e ** 2).mean() / (np.var(y) + EPS)),
        "acuracia_1m": float((ae <= 1.0).mean()),
        "acuracia_2m": float((ae <= 2.0).mean()),
        "acuracia_5m": float((ae <= 5.0).mean()),
    }


def extrapolacao_v22(y_anc: np.ndarray, p_anc: np.ndarray,
                     y_nao: np.ndarray, p_nao: np.ndarray,
                     anc_fora_da_amostra: bool = False) -> dict:
    if len(y_anc) == 0 or len(y_nao) == 0:
        return {}
    ae_a, ae_n = np.abs(p_anc - y_anc), np.abs(p_nao - y_nao)
    anchor_mae, non_anchor_mae = _mae(ae_a), _mae(ae_n)
    chave = "gap_ratio" if anc_fora_da_amostra else "gap_ratio_ancora_in_sample"
    return {
        "anchor_mae": anchor_mae,
        "non_anchor_mae": non_anchor_mae,
        chave: float(non_anchor_mae / (anchor_mae + EPS_V22)),
        "ancora_fora_da_amostra": bool(anc_fora_da_amostra),
        "comparavel_ao_v22": bool(anc_fora_da_amostra),
        "anchor_rmse": float(np.sqrt(((p_anc - y_anc) ** 2).mean())),
        "non_anchor_rmse": float(np.sqrt(((p_nao - y_nao) ** 2).mean())),
        "p90_with_lidar": _p90(ae_a),
        "p90_no_lidar": _p90(ae_n),
        "n_anchor_nodes": int(len(y_anc)),
        "n_non_anchor_nodes": int(len(y_nao)),
    }


def decaimento_distancia(y: np.ndarray, p: np.ndarray, dist_m: np.ndarray,
                         perto_m: float = 150.0, longe_m: float = 600.0) -> dict:
    ae = np.abs(p - y)
    out: dict = {}

    perto, longe = dist_m <= perto_m, dist_m >= longe_m
    out["limiar_absoluto"] = {
        "perto_m": perto_m, "longe_m": longe_m,
        "n_near": int(perto.sum()), "n_far": int(longe.sum())}
    if perto.sum() >= 30 and longe.sum() >= 30:
        mn, mf = _mae(ae[perto]), _mae(ae[longe])
        out["limiar_absoluto"].update(
            mae_near_anchor=mn, mae_far_anchor=mf,
            distance_decay_ratio=float(mf / (mn + EPS_V22)),
            p90_near_anchor=_p90(ae[perto]), p90_far_anchor=_p90(ae[longe]))
    else:
        out["limiar_absoluto"]["vazio_porque"] = (
            f"populacao insuficiente em um dos lados (minimo 30). Distancia mediana "
            f"da amostra: {float(np.median(dist_m)):.0f} m")

    if dist_m.size >= 200:
        q1, q3 = np.percentile(dist_m, [25, 75])
        pq, lq = dist_m <= q1, dist_m >= q3
        if pq.sum() >= 30 and lq.sum() >= 30:
            mn, mf = _mae(ae[pq]), _mae(ae[lq])
            out["por_quartil"] = {
                "corte_q1_m": float(q1), "corte_q3_m": float(q3),
                "mae_quartil_perto": mn, "mae_quartil_longe": mf,
                "razao_longe_perto": float(mf / (mn + EPS_V22)),
                "p90_quartil_perto": _p90(ae[pq]), "p90_quartil_longe": _p90(ae[lq]),
                "n_perto": int(pq.sum()), "n_longe": int(lq.sum()),
                "dist_mediana_m": float(np.median(dist_m))}
    return out


N_MIN_ESTRATO = 50


def _estrato(y, p, m, nome: str, out: dict) -> None:
    n = int(m.sum())
    if n < N_MIN_ESTRATO:
        out[nome] = {"n": n, "insuficiente": True,
                     "motivo": f"populacao {n} < {N_MIN_ESTRATO}"}
        return
    e = erro_escalar(y[m], p[m])
    e["fracao"] = float(m.mean())
    out[nome] = e


def estratos_geomorfologicos(y: np.ndarray, p: np.ndarray, f: dict,
                             elev_std: float | None = None) -> dict:
    out: dict = {}
    if "tpi" not in f:
        return out
    t = f["tpi"]
    if elev_std:
        tpi_m = t * float(elev_std)
        out["tpi_m_p1_p50_p99"] = [float(np.percentile(tpi_m, 1)),
                                   float(np.median(tpi_m)),
                                   float(np.percentile(tpi_m, 99))]
        _estrato(y, p, tpi_m > 2.0, "crista_forte_2m", out)
        _estrato(y, p, (tpi_m > 0.5) & (tpi_m <= 2.0), "crista_suave_05_2m", out)
        _estrato(y, p, np.abs(tpi_m) <= 0.5, "plano_05m", out)
        _estrato(y, p, (tpi_m < -0.5) & (tpi_m >= -2.0), "vale_suave_05_2m", out)
        _estrato(y, p, tpi_m < -2.0, "vale_forte_2m", out)
    q = np.percentile(t, [10, 30, 70, 90])
    _estrato(y, p, t <= q[0], "quantil_vale_d1", out)
    _estrato(y, p, (t > q[0]) & (t <= q[1]), "quantil_d1_d3", out)
    _estrato(y, p, (t > q[1]) & (t <= q[2]), "quantil_plano_d3_d7", out)
    _estrato(y, p, (t > q[2]) & (t <= q[3]), "quantil_d7_d9", out)
    _estrato(y, p, t > q[3], "quantil_crista_d9", out)
    return out


def estratos_corretos(y: np.ndarray, p: np.ndarray, f: dict,
                      regime: np.ndarray | None = None) -> dict:
    out: dict = {}
    if "slope_norm" in f:
        sd = f["slope_norm"] * 90.0
        _estrato(y, p, sd < 5.0, "slope_0_5deg", out)
        _estrato(y, p, (sd >= 5.0) & (sd < 15.0), "slope_5_15deg", out)
        _estrato(y, p, (sd >= 15.0) & (sd < 30.0), "slope_15_30deg", out)
        _estrato(y, p, sd >= 30.0, "slope_30_90deg", out)
    if "ndvi" in f:
        v = f["ndvi"]
        _estrato(y, p, v > 0.6, "ndvi_densa", out)
        _estrato(y, p, (v >= 0.2) & (v <= 0.6), "ndvi_intermediaria", out)
        _estrato(y, p, v < 0.2, "ndvi_rala", out)
    if regime is not None and regime.shape[1] >= 1:
        dom = regime.argmax(axis=1)
        _estrato(y, p, dom == 0, "agua_regime", out)
    if "ndwi" in f:
        _estrato(y, p, f["ndwi"] > 0.3, "agua_ndwi_030_legado", out)
        _estrato(y, p, f["ndwi"] > 0.0, "agua_ndwi_000", out)
    return out


def p90_estratificado_v22(y: np.ndarray, p: np.ndarray, f: dict) -> dict:
    ae = np.abs(p - y)
    out: dict = {}

    def add(nome: str, m: np.ndarray) -> None:
        n = int(m.sum())
        out[f"{nome}__n"] = n
        if n >= 30:
            out[nome] = _p90(ae[m])
            out[f"{nome}__mae"] = _mae(ae[m])
        else:
            out[f"{nome}__vazio_no_v22_seria_0.0"] = True

    if "slope_norm" in f:
        s = f["slope_norm"]
        add("p90_steep_slope", s > SLOPE_STEEP)
        add("p90_gentle_slope", s < SLOPE_GENTLE)
    if "ndvi" in f:
        v = f["ndvi"]
        add("p90_dense_veg", v > NDVI_DENSA)
        add("p90_clearing", (v > NDVI_ABERTO_LO) & (v < NDVI_ABERTO_HI))
    if "ndwi" in f:
        add("p90_water", f["ndwi"] > NDWI_AGUA)
    if "tpi" in f:
        t = f["tpi"]
        add("p90_peak_extreme", t > TPI_PICO_EXTREMO)
        add("p90_peak_moderate", (t > TPI_PICO_MOD) & (t <= TPI_PICO_EXTREMO))
        add("p90_valley_extreme", t < TPI_VALE_EXTREMO)
        add("p90_valley_moderate", (t >= TPI_VALE_EXTREMO) & (t < TPI_VALE_MOD))
    return out


def fisica_v22(y: np.ndarray, p: np.ndarray, f: dict) -> dict:
    ae = np.abs(p - y)
    out: dict = {}
    terreno = agua = geo = None

    out["_diagnostico"] = {}
    for nome, chave, cond in (
            ("agua", "ndwi", (f.get("ndwi") > NDWI_AGUA) if "ndwi" in f else None),
            ("terreno_alta", "slope_norm",
             (f.get("slope_norm") > SLOPE_PHYS_ALTA) if "slope_norm" in f else None),
            ("terreno_baixa", "slope_norm",
             (f.get("slope_norm") < SLOPE_PHYS_BAIXA) if "slope_norm" in f else None)):
        if cond is None:
            out["_diagnostico"][nome] = f"contexto sem `{chave}`"
        else:
            out["_diagnostico"][nome] = {"n": int(cond.sum()),
                                         "frac": round(float(cond.mean()), 6)}

    if "ndwi" in f:
        m = f["ndwi"] > NDWI_AGUA
        if m.sum() > 10:
            agua = float(p[m].std())
            out["physics_water_flow"] = agua
            out["water_flattening_loss"] = float(p[m].max() - p[m].min())
            out["water_nodes_count"] = int(m.sum())
            out["water_elev_std"] = float(y[m].std())
    if "slope_norm" in f:
        s = f["slope_norm"]
        alta, baixa = s > SLOPE_PHYS_ALTA, s < SLOPE_PHYS_BAIXA
        if alta.sum() > 10 and baixa.sum() > 10:
            terreno = _mae(ae[alta]) - _mae(ae[baixa])
            out["physics_terrain"] = terreno
            out["steep_slope_loss"] = _mae(ae[alta])
    if "tpi" in f:
        t = f["tpi"]
        pico, vale, plano = t > 0.3, t < -0.3, np.abs(t) < 0.1
        if pico.sum() > 10 and vale.sum() > 10 and plano.sum() > 10:
            geo = float(max(_mae(ae[pico]), _mae(ae[vale])) - _mae(ae[plano]))
            out["physics_geomorph"] = geo
    if terreno is not None and agua is not None and geo is not None:
        out["physics_consistency_legado_v22"] = float(0.3 * terreno + 0.3 * agua + 0.4 * geo)
        out["nota_composto"] = ("soma ponderada de grandezas heterogeneas; usar os "
                               "componentes, nao o composto")
    return out


def fisica_agua_correta(y: np.ndarray, p: np.ndarray, f: dict,
                        regime: np.ndarray | None = None) -> dict:
    out: dict = {}
    mascaras = {}
    if regime is not None:
        mascaras["regime"] = regime.argmax(axis=1) == 0
    if "ndwi" in f:
        mascaras["ndwi_000"] = f["ndwi"] > 0.0
    for nome, m in mascaras.items():
        n = int(m.sum())
        if n < N_MIN_ESTRATO:
            out[f"agua_{nome}"] = {"n": n, "insuficiente": True}
            continue
        sp, sy = float(p[m].std()), float(y[m].std())
        out[f"agua_{nome}"] = {
            "n": n,
            "std_predicao_m": sp,
            "std_alvo_m": sy,
            "excesso_variabilidade_m": sp - sy,
            "razao_std": float(sp / (sy + EPS)),
            "amplitude_predicao_m": float(p[m].max() - p[m].min()),
            "mae": _mae(np.abs(p[m] - y[m])),
            "leitura": ("modelo achata mais que a realidade" if sp < sy else
                        "modelo deixa a agua mais rugosa que a realidade"),
        }
    return out


def espectral_v22(y: np.ndarray, p: np.ndarray, f: dict) -> dict:
    ae = np.abs(p - y)
    out: dict = {}
    if "ndvi" in f:
        v = f["ndvi"]
        veg, nua = v > NDVI_VEG, v < NDVI_NUA
        if veg.sum() > 10 and nua.sum() > 10:
            ev, en = _mae(ae[veg]), _mae(ae[nua])
            out["spectral_gating_loss"] = float(abs(ev - en))
            out["gating_efficiency"] = float(en / (ev + EPS_V22))
        adapt = np.abs(v) > 0.3
        if adapt.sum() > 10:
            out["spectral_adaptive_loss"] = _mae(ae[adapt])
        if v.std() > EPS:
            out["corr_ndvi_error"] = float(np.corrcoef(ae, v)[0, 1])
    if "ndwi" in f and f["ndwi"].std() > EPS:
        out["corr_ndwi_error"] = float(np.corrcoef(ae, f["ndwi"])[0, 1])
    if "slope_norm" in f and f["slope_norm"].std() > EPS:
        out["corr_slope_error"] = float(np.corrcoef(ae, f["slope_norm"])[0, 1])
    return out


CLASSES_REGIME = ("agua", "solo_exposto", "dossel_denso", "dossel_esparso")
FAIXAS_DIST = [0, 100, 250, 500, 1000, 2500, 5000, 10000, 20000, np.inf]
FAIXAS_SLOPE_DEG = [0, 5, 15, 30, 90]

BORDAS_LAG = [0, 30, 60, 100, 150, 220, 320, 450, 650, 900, 1300, 1800, 2400, 3000]


def por_faixa(y, p, valor, faixas, rotulo, minimo=N_MIN_ESTRATO) -> dict:
    out = {}
    for i in range(len(faixas) - 1):
        lo, hi = faixas[i], faixas[i + 1]
        sel = (valor >= lo) & (valor < hi)
        if sel.sum() >= minimo:
            sufixo = f"{lo:g}_{hi:g}" if np.isfinite(hi) else f"{lo:g}_inf"
            out[f"{rotulo}_{sufixo}"] = erro_escalar(y[sel], p[sel])
    return out


def por_regime(y: np.ndarray, p: np.ndarray, reg: np.ndarray) -> dict:
    if reg is None or len(reg) == 0:
        return {}
    dom = reg.argmax(axis=1)
    por: dict = {}
    for k, nome in enumerate(CLASSES_REGIME):
        sel = dom == k
        if sel.sum() >= 30:
            m = erro_escalar(y[sel], p[sel])
            m["fracao"] = float(sel.mean())
            m["pertinencia_media"] = float(reg[sel, k].mean())
            por[nome] = m
    saida = {"classes": por}
    maes = [v["mae"] for v in por.values()]
    if len(maes) >= 2:
        saida["razao_pior_melhor"] = float(max(maes) / (min(maes) + EPS))
        saida["leitura"] = ("o erro DEPENDE do regime de superficie"
                            if max(maes) / (min(maes) + EPS) > 1.3 else
                            "o erro e aproximadamente invariante ao regime")
    if reg.shape[1] >= 3:
        ae = np.abs(p - y)
        if reg[:, 2].std() > EPS:
            saida["corr_erro_pertinencia_dossel"] = float(
                np.corrcoef(ae, reg[:, 2])[0, 1])
    return saida


def variograma_residuo(res: np.ndarray, pos_m: np.ndarray, n_pares: int = 400_000,
                       bordas: list | None = None, semente: int = 0) -> dict:
    bordas = bordas or BORDAS_LAG
    n = len(res)
    if n < 1000:
        return {}
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(semente)
    arvore = cKDTree(pos_m)
    lag_max = float(bordas[-1])
    i = rng.integers(0, n, n_pares)
    raio = rng.uniform(0.0, lag_max, n_pares)
    ang = rng.uniform(0.0, 2 * np.pi, n_pares)
    alvo = pos_m[i] + np.stack([raio * np.cos(ang), raio * np.sin(ang)], axis=1)
    _, j = arvore.query(alvo, k=1, workers=-1)
    ok = (i != j) & (j < n)
    i, j = i[ok], j[ok]
    d = np.linalg.norm(pos_m[i] - pos_m[j], axis=1)
    g = 0.5 * (res[i] - res[j]) ** 2

    lags, semi, cont = [], [], []
    for k in range(len(bordas) - 1):
        sel = (d >= bordas[k]) & (d < bordas[k + 1])
        if sel.sum() >= 100:
            lags.append(float((bordas[k] + bordas[k + 1]) / 2))
            semi.append(float(g[sel].mean()))
            cont.append(int(sel.sum()))
    if len(semi) < 4:
        return {}

    patamar = float(np.percentile(semi, 90))
    nugget = float(semi[0])
    razao = float(nugget / (patamar + EPS))
    alcance = float(lags[-1])
    for L, s in zip(lags, semi):
        if s >= 0.95 * patamar:
            alcance = float(L)
            break
    grau = ("dependencia espacial forte" if razao < 0.25 else
            "dependencia espacial moderada" if razao < 0.75 else
            "dependencia espacial fraca")
    saturou = bool(semi[-1] <= 1.05 * patamar)
    return {
        "lags_m": lags, "semivariancia": semi, "n_pares_por_lag": cont,
        "nugget": nugget, "patamar": patamar, "razao_nugget_patamar": razao,
        "alcance_m": alcance, "saturou_dentro_da_janela": saturou,
        "grau_dependencia": grau,
        "lag_menor_m": float(lags[0]),
        "leitura": (f"{grau}; ha estrutura no residuo a extrair" if razao < 0.75
                    else f"{grau}; residuo predominantemente ruido")
        + ("" if saturou else f" (patamar nao estabilizou em {lag_max:.0f} m)"),
    }


def moran_i(res: np.ndarray, pos_m: np.ndarray, k: int = 8,
            amostra: int = 60_000, semente: int = 0) -> dict:
    from scipy.spatial import cKDTree
    n = len(res)
    if n < 500:
        return {}
    rng = np.random.default_rng(semente)
    idx = rng.choice(n, min(amostra, n), replace=False)
    r = res[idx] - res[idx].mean()
    _, viz = cKDTree(pos_m[idx]).query(pos_m[idx], k=k + 1, workers=-1)
    viz = viz[:, 1:]
    m = len(r)
    I = float((r[:, None] * r[viz]).sum() / (k * ((r ** 2).sum() + EPS)))
    return {"moran_i": I, "esperado_sob_aleatoriedade": float(-1.0 / (m - 1)),
            "n_amostra": int(m), "k_vizinhos": int(k),
            "leitura": ("residuo agrupado: estrutura espacial remanescente"
                        if I > 0.1 else "residuo proximo de aleatorio")}


def calibracao(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray,
               z: float = 1.96) -> dict:
    if sigma is None or len(y) == 0:
        return {}
    largura = 2.0 * z * sigma
    dentro = np.abs(y - mu) <= z * sigma
    ae = np.abs(mu - y)
    corr = float(np.corrcoef(ae, sigma)[0, 1]) if sigma.std() > EPS else float("nan")
    return {
        "picp": float(dentro.mean()),
        "picp_alvo": float(2 * 0.975 - 1),
        "sharpness_media": float(largura.mean()),
        "sharpness_mediana": float(np.median(largura)),
        "sigma_medio": float(sigma.mean()),
        "corr_erro_incerteza": corr,
        "nll_gaussiana": float(0.5 * np.mean(
            np.log(2 * np.pi * sigma ** 2 + EPS) + ((y - mu) ** 2) / (sigma ** 2 + EPS))),
        "leitura_calibracao": ("bem calibrado" if 0.90 <= dentro.mean() <= 0.97
                               else "subconfiante" if dentro.mean() > 0.97
                               else "superconfiante"),
        "leitura_utilidade": ("incerteza informativa" if corr == corr and corr > 0.2
                              else "incerteza pouco informativa"),
    }


def holm_bh(pvals: dict) -> dict:
    if not pvals:
        return {}
    itens = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(itens)
    out: dict = {}
    corrente = 0.0
    for i, (k, pv) in enumerate(itens):
        corrente = max(corrente, (m - i) * pv)
        out[k] = {"p_bruto": float(pv), "p_holm": float(min(corrente, 1.0))}
    corrente = 1.0
    for i in range(m - 1, -1, -1):
        k, pv = itens[i]
        corrente = min(corrente, m * pv / (i + 1))
        out[k]["p_bh"] = float(min(corrente, 1.0))
    for k in out:
        out[k]["significativo_holm_005"] = bool(out[k]["p_holm"] < 0.05)
        out[k]["significativo_bh_005"] = bool(out[k]["p_bh"] < 0.05)
    return out


def fidelidade_do_campo(y: np.ndarray, p: np.ndarray) -> dict:
    y = np.asarray(y, np.float64)
    p = np.asarray(p, np.float64)
    m = np.isfinite(y) & np.isfinite(p)
    if m.sum() < 100:
        return {"n": int(m.sum()), "vazio_porque": "menos de 100 pares finitos"}
    y, p = y[m], p[m]
    dy, dp = float(np.std(y)), float(np.std(p))
    ae = np.abs(p - y)
    const = float(np.mean(np.abs(y - np.median(y))))
    r = float(np.corrcoef(p, y)[0, 1]) if dy > 0 and dp > 0 else float("nan")
    return {
        "n": int(y.size),
        "desvio_predicao": round(dp, 5), "desvio_alvo": round(dy, 5),
        "razao_dispersao": round(dp / dy, 5) if dy > 0 else None,
        "correlacao_pred_alvo": round(r, 5),
        "mae_constante_trivial": round(const, 5),
        "skill_vs_constante": round(1.0 - float(np.mean(ae)) / const, 5)
        if const > 0 else None,
        "inclinacao_alvo_sobre_pred": round(float(np.polyfit(p, y, 1)[0]), 5)
        if dp > 1e-9 else None,
        "vies_mediano": round(float(np.median(p - y)), 5),
    }


def residuo_das_restricoes(p: np.ndarray, ctx: dict) -> dict:
    out: dict = {}
    reg = ctx.get("regime")
    if reg is not None and reg.ndim == 2 and reg.shape[1] >= 2:
        m_solo = np.asarray(reg[:, 1], np.float64)
        den = float(m_solo.sum())
        if den > 0:
            out["solo_exposto"] = {
                "residuo_ponderado_m": round(
                    float((m_solo * np.abs(p)).sum() / den), 5),
                "massa_do_estrato": round(den / max(m_solo.size, 1), 6)}
        m_agua = np.asarray(reg[:, 0], np.float64)
        dena = float(m_agua.sum())
        if dena > 0:
            out["agua"] = {
                "desvio_predicao_ponderado_m": round(
                    float(np.sqrt((m_agua * (p - np.average(p, weights=m_agua)) ** 2)
                                  .sum() / dena)), 5),
                "massa_do_estrato": round(dena / max(m_agua.size, 1), 6)}
    return out


def suite_completa(y: np.ndarray, p: np.ndarray, ctx: dict,
                   sigma: np.ndarray | None = None,
                   ancora: dict | None = None,
                   custo: dict | None = None,
                   variograma: bool = True) -> dict:
    f = {k: ctx[k] for k in ("slope_norm", "ndvi", "ndwi", "tpi") if k in ctx}
    reg = ctx.get("regime")
    out: dict = {
        "A_erro": erro_escalar(y, p),
        "B_estratos": estratos_corretos(y, p, f, regime=reg),
        "B_geomorfologia": estratos_geomorfologicos(y, p, f, ctx.get("elev_std")),
        "B_fisica_agua": fisica_agua_correta(y, p, f, regime=reg),
        "L_legado_v22_p90": p90_estratificado_v22(y, p, f),
        "L_legado_v22_fisica": fisica_v22(y, p, f),
        "I_v22_espectral": espectral_v22(y, p, f),
        "C_fidelidade": fidelidade_do_campo(y, p),
        "C_residuo_restricoes": residuo_das_restricoes(p, ctx),
    }
    if ancora:
        out["I_v22_extrapolacao"] = extrapolacao_v22(
            ancora["y_anc"], ancora["p_anc"], ancora["y_nao"], ancora["p_nao"])
    if "dist_ancora_m" in ctx:
        out["II_decaimento_distancia"] = decaimento_distancia(y, p, ctx["dist_ancora_m"])
        out["II_por_distancia"] = por_faixa(y, p, ctx["dist_ancora_m"], FAIXAS_DIST, "d")
    if "slope_deg" in ctx:
        out["II_por_declividade"] = por_faixa(
            y, p, ctx["slope_deg"], FAIXAS_SLOPE_DEG, "s")
    if "regime" in ctx:
        out["II_por_regime"] = por_regime(y, p, ctx["regime"])
    if variograma and "pos_m" in ctx:
        res = p - y
        out["II_estrutura_residuo"] = {
            "variograma": variograma_residuo(res, ctx["pos_m"]),
            "moran": moran_i(res, ctx["pos_m"]),
        }
    if sigma is not None:
        out["II_incerteza"] = calibracao(y, p, sigma)
    if custo:
        out["F_custo"] = custo
    return out
