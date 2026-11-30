"""V23-B2: training on the growing window of quadrants with a spatial reserve never seen in training.

Builds the disjoint union of the four quadrant graphs (8-connected lattice), trains a GATv2 or a pointwise MLP
with neighbourhood sampling over the growing window Q1 -> Q1+Q2 -> ... -> Q1..Q4, with the label loss, the
smoothness and slope terms and the per-class physical penalties (canopy sign hinge, water planarity, bare-soil
shrinkage), evaluates on the per-quadrant reserves and the in-distribution test, writes the dense predictions and
checkpoints, and records everything in results/<saida>.json.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
import metricas_v23 as MET  # noqa: E402
from grade_v23 import CELULA_M  # noqa: E402

LATDIR_V23 = Path(os.environ.get("V23_LATDIR", "DATA_ROOT/SATELITES/laterais"))
from b1_kriging_indutivo import (  # noqa: E402
    BATCH, BLOCO, BLOCO_POR_BIOMA, DEV, GRID, HIDDEN, MC_PASSES, QDIR, RESULTS,
    carregar, construir, log, mem_guard,
)

PREDS_B2 = Path(os.environ.get("V23_RAIZ", "DATA_ROOT/V23")) / "predicoes_b2"
CKPT_B2 = Path(os.environ.get("V23_RAIZ", "DATA_ROOT/V23")) / "checkpoints_b2"

MEIO = GRID // 2
BUFFER_CEL = 67

MAX_NORM = 1.0
USA_AMP = False
USA_CURRICULO = False
SEM_ESTADO_OPT = False
COM_RAIOX = True
PAINEL = True
AMP_DTYPE = torch.bfloat16

BATCH_V23 = 6144
RESERVA_POR_QUAD = {
    "Q1": ("NO", (0, MEIO, 0, MEIO)),
    "Q2": ("NE", (0, MEIO, MEIO, GRID)),
    "Q3": ("SO", (MEIO, GRID, 0, MEIO)),
    "Q4": ("SE", (MEIO, GRID, MEIO, GRID)),
}
SEP_MIN_RESERVAS_CEL = 1800
ORDEM_QUAD = ["Q1", "Q2", "Q3", "Q4"]

CICLO_ESPACIAL = ["Q1", "Q2", "Q4", "Q3"]
LOTE_BLOCADO = False
FRAC_ANCORAS_TREINO = 1.0

TAG = ""


def com_tag(modo: str) -> str:
    return f"{modo}_{TAG}" if TAG else modo
ETAPAS_EPOCAS = [45, 25, 18, 14]
ETAPAS_LR = [1e-3, 5e-4, 3e-4, 2e-4]

def paciencia_da_etapa(teto: int) -> int:
    return max(6, teto // 3)

OFFSET_QUAD = {"Q1": (0, 0), "Q2": (0, 1), "Q3": (1, 0), "Q4": (1, 1)}


def verificar_contiguidade(ordem: list) -> dict:
    prefixos = {}
    for k in range(1, len(ordem) + 1):
        pref = ordem[:k]
        vistos, pilha = {pref[0]}, [pref[0]]
        while pilha:
            q = pilha.pop()
            r, c = OFFSET_QUAD[q]
            for outro in pref:
                if outro in vistos:
                    continue
                r2, c2 = OFFSET_QUAD[outro]
                if abs(r - r2) + abs(c - c2) == 1:
                    vistos.add(outro)
                    pilha.append(outro)
        prefixos[k] = {"janela": list(pref), "conexo": len(vistos) == len(pref)}
        if len(vistos) != len(pref):
            soltos = [q for q in pref if q not in vistos]
            raise ValueError(
                f"ordem de ampliacao invalida: na etapa {k} a janela {pref} nao e conexa "
                f"por aresta — {soltos} so toca(m) o resto num canto. Reordene para que "
                f"cada quadrante que entra divida uma borda com os que ja estao.")
    return {"ordem": list(ordem), "prefixos": prefixos,
            "criterio": "adjacencia de aresta (Manhattan 1) na grade 2x2 de quadrantes"}

COL_TOPO, COL_OPTICO, COL_SAR, COL_REGIME = (0, 8), (8, 13), (13, 18), (18, 22)


def _cols(dd: dict) -> dict:
    return dd.get("cols") or {"topo": COL_TOPO, "optico": COL_OPTICO,
                              "sar": COL_SAR, "regime": COL_REGIME}


def _nomes(dd: dict) -> list:
    return dd.get("nomes_col") or (NOMES_TOPO + NOMES_OPTICO + NOMES_SAR + NOMES_REGIME)
NOMES_TOPO = ["elevation", "slope", "aspect_cos", "aspect_sin",
              "curvature", "tpi", "amplitude3x3", "roughness"]
NOMES_OPTICO = ["ndvi", "ndwi", "bsi", "bright", "shadow"]
NOMES_SAR = ["vv", "vh", "rvi", "sar_diff", "sar_sum"]
NOMES_REGIME = ["agua", "solo_exposto", "dossel_denso", "dossel_esparso"]

INTERACOES = [
    ("roughness", "rvi", "rugosidade que pode ser dossel"),
    ("roughness", "um_menos_rvi", "rugosidade que sobra como terreno"),
    ("tri", "rvi", "amplitude local que pode ser dossel"),
    ("tpi", "ndwi", "depressao que acumula agua"),
    ("curvature", "ndwi", "concavidade com agua"),
    ("slope", "shadow", "geometria contra iluminacao solar"),
    ("vv", "ndwi", "espelhamento especular em lamina de agua"),
    ("ndvi", "rvi", "concordancia optico-radar de dossel"),
]

APELIDOS_V23 = {
    "rvi_m":          (("c_rvi_u", "c_rvi_s"), lambda a, b: 0.5 * (a + b)),
    "vv_m":           (("c_vv_u", "c_vv_s"), lambda a, b: 0.5 * (a + b)),
    "sd_vv_m":        (("c_sdvv_u", "c_sdvv_s"), lambda a, b: 0.5 * (a + b)),
    "um_menos_rvi_m": (("rvi_m",), lambda a: 1.0 - a),
    "ndwi_amp":       (("o_ndwi_p90", "o_ndwi_p10"), lambda a, b: a - b),
}

INTERACOES_V23 = [
    ("roughness", "rvi_m", "rugosidade que pode ser dossel"),
    ("roughness", "um_menos_rvi_m", "rugosidade que sobra como terreno"),
    ("amplitude3x3", "rvi_m", "amplitude local que pode ser dossel"),
    ("tpi", "ndwi", "depressao que acumula agua"),
    ("curvature", "ndwi", "concavidade com agua"),
    ("slope", "shadow", "geometria contra iluminacao solar"),
    ("vv_m", "ndwi", "espelhamento especular em lamina de agua"),
    ("ndvi", "rvi_m", "concordancia optico-radar de dossel"),
    ("roughness", "l_rvi_asc", "rugosidade que pode ser dossel, sem saturacao de banda C"),
    ("amplitude3x3", "l_rvi_asc", "amplitude local contra volume em banda L"),
    ("ndvi", "l_rvi_asc", "concordancia optico-radar onde o optico satura e a L nao"),
    ("agua_ocorrencia", "l_hh_asc", "lamina de agua contra espelhamento em banda L"),
    ("sd_vv_m", "ndwi_amp", "alaga: amplitude no radar concordando com amplitude no optico"),
    ("c_ang_u", "slope", "angulo de visada contra inclinacao do terreno"),
]

PRIOR_PORTA = np.array([[0.3,   1.0,   0.6,   0.8],
                        [1.0,   0.4,   0.4,   0.6],
                        [0.4,   0.6,   1.0,   1.0],
                        [0.7,   0.6,   0.8,   0.9]],
                       dtype=np.float32)
RAMOS_PRIOR = ["topo", "optico", "sar", "inter"]

HERANCA_PRIOR = {
    "topo": "topo",
    "optico": "optico",
    "agua": "optico",
    "alos_l": "sar",
    "palsar2": "sar",
    "s1_umida": "sar",
    "s1_seca": "sar",
    "s2_amplitude": "optico",
    "inter": "inter",
    "sar": "sar",
}


def prior_do_ramo(nome: str) -> np.ndarray:
    fam = HERANCA_PRIOR.get(nome)
    if fam is None:
        raise KeyError(f"ramo `{nome}` sem prior declarado em HERANCA_PRIOR. Um ramo "
                       f"sem prior entraria na porta com peso arbitrario.")
    return PRIOR_PORTA[:, RAMOS_PRIOR.index(fam)].copy()

FASES = [
    ("rotulo",       10, ()),
    ("solo_dossel",   5, ("solo", "dossel")),
    ("agua",          5, ("solo", "dossel", "agua")),
    ("declividade",   5, ("solo", "dossel", "agua", "decl")),
    ("consolidacao",  5, ("solo", "dossel", "agua", "decl")),
]

PESOS_ALVO = {"solo": 0.28, "agua": 0.38, "dossel": 137.0, "decl": 0.083}
PESO_DOSSEL = 137.0
PESO_SUAVE = 0.0
BOOST_ATL08 = 0.0
VIZ_EXATA = False
TETO_VRAM_GB = 0.0
SUAVIZAR_X = 0
VAZIO_KM = 0.0
INTERNAL_REDACTED_TRANSECT_CENTROIDS = ()


def pesos_da_epoca(ep: int, com_curriculo: bool, alvos: dict) -> dict:
    if not com_curriculo:
        return dict(alvos)
    ini = 0
    for nome, n_ep, ativas in FASES:
        if ep < ini + n_ep:
            k = (ep - ini + 1) / float(n_ep)
            antes = set()
            for nm, ne, at in FASES:
                if nm == nome:
                    break
                antes |= set(at)
            novas = set(ativas) - antes
            fora = {}
            for c, alvo in alvos.items():
                if c not in ativas:
                    fora[c] = 0.0
                elif c in novas and nome != "consolidacao":
                    fora[c] = alvo * k
                else:
                    fora[c] = alvo
            fora["_fase"] = nome
            return fora
        ini += n_ep
    return dict(alvos)


EPOCAS_ESCADA = {"Q1": 80, "Q2": 40, "Q3": 40, "Q4": 40}

PACIENCIA = 12

MIN_EPOCAS_APOS_CURRICULO = 5
LR_ESCADA = {"Q1": 1e-3, "Q2": 2e-4, "Q3": 2e-4, "Q4": 2e-4}
LR_MIN = 1e-6
DECAIMENTO = 0.01


def dist_chebyshev_ao_retangulo(row: np.ndarray, col: np.ndarray,
                                caixa: tuple) -> np.ndarray:
    r0, r1, c0, c1 = caixa
    dr = np.maximum(np.maximum(r0 - row, row - (r1 - 1)), 0)
    dc = np.maximum(np.maximum(c0 - col, col - (c1 - 1)), 0)
    return np.maximum(dr, dc)


def zerar_blocos(dd: dict, sem_sar: bool, sem_regime: bool) -> dict:
    X, c = dd["X"], _cols(dd)
    if X.shape[1] < c["regime"][1]:
        raise ValueError("ablacao de sensor exige o layout com SAR e regime")
    if sem_sar:
        radar = [k for k in c if k != "regime" and HERANCA_PRIOR.get(k) == "sar"]
        if not radar:
            raise ValueError("nenhum bloco de radar no layout; `--sem-sar` nao se aplica")
        for k in radar:
            X[:, c[k][0]:c[k][1]] = 0.0
        log(f"    zerados os blocos de radar: {', '.join(radar)}")
    if sem_regime:
        X[:, c["regime"][0]:c["regime"][1]] = 0.0
    dd["X"] = X
    log(f"    zerado: {'SAR(5) ' if sem_sar else ''}{'regime(4)' if sem_regime else ''}")
    return dd


def adicionar_interacoes(dd: dict) -> dict:
    X, c = dd["X"], _cols(dd)
    if X.shape[1] < c["regime"][1]:
        raise ValueError(
            f"interacoes exigem o bloco de regime (esperado >={c['regime'][1]} colunas, "
            f"veio {X.shape[1]}). Sem SAR nao ha regime e a ablacao nao se aplica.")
    nomes = _nomes(dd)
    col = {n: X[:, i] for i, n in enumerate(nomes[:X.shape[1]])}

    v23 = bool(dd.get("cols")) and "s1_umida" in dd["cols"]
    if v23:
        for nome, (fontes, fn) in APELIDOS_V23.items():
            if all(f in col for f in fontes):
                col[nome] = fn(*[col[f] for f in fontes])
        lista = INTERACOES_V23
    else:
        col["um_menos_rvi"] = 1.0 - col["rvi"]
        lista = INTERACOES

    faltam = sorted({n for par in lista for n in par[:2] if n not in col})
    if faltam:
        raise ValueError(
            f"interacoes do vetor {'V23' if v23 else 'v22'} pedem colunas que ele nao "
            f"tem: {faltam}. Um produto que se omite em silencio some da ablacao sem "
            f"deixar rastro — por isso isto falha em vez de pular.")

    usadas = list(lista)
    novas = np.stack([col[a] * col[b] for a, b, _ in usadas], axis=1)
    novas = np.nan_to_num(novas, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    dd["X"] = np.concatenate([X, novas], axis=1)
    dd["col_interacoes"] = (X.shape[1], dd["X"].shape[1])
    dd["n_interacoes"] = len(usadas)
    dd["nomes_interacoes"] = [f"{a}x{b}" for a, b, _ in usadas]
    if dd.get("nomes_col"):
        dd["nomes_col"] = list(dd["nomes_col"]) + dd["nomes_interacoes"]
    dd["feat_nomes"] = dd.get("feat_nomes", []) + [f"inter{len(usadas)}"]
    log(f"    interacoes: +{novas.shape[1]} colunas "
        f"({' | '.join(dd['nomes_interacoes'])})")
    return dd


class PortaRegime(nn.Module):

    def __init__(self, grupos: dict, col_regime: tuple, h: int = HIDDEN):
        super().__init__()
        self.grupos = {k: v for k, v in grupos.items() if k != "obs"}
        self.col_obs = grupos["obs"]
        self.col_regime = col_regime
        self.enc = nn.ModuleDict({k: nn.Linear(v[1] - v[0], h)
                                  for k, v in self.grupos.items()})
        self.enc_obs = nn.Linear(grupos["obs"][1] - grupos["obs"][0], h)
        self.A = nn.Parameter(torch.tensor(
            np.stack([prior_do_ramo(k) for k in self.grupos], axis=1)))
        self.ordem_ramos = list(self.grupos)

    def forward(self, x):
        m = x[:, self.col_regime[0]:self.col_regime[1]]
        w = torch.relu(m @ self.A)
        h = self.enc_obs(x[:, self.col_obs[0]:self.col_obs[1]])
        for j, k in enumerate(self.ordem_ramos):
            a, b = self.grupos[k]
            h = h + w[:, j:j + 1] * self.enc[k](x[:, a:b])
        return h


class GATv2Portao(nn.Module):

    def __init__(self, grupos: dict, col_regime: tuple, camadas: int,
                 h: int = HIDDEN, heads: int = 8):
        super().__init__()
        from torch_geometric.nn import GATv2Conv
        assert h % heads == 0
        self.porta = PortaRegime(grupos, col_regime, h)
        self.convs = nn.ModuleList(
            [GATv2Conv(h, h // heads, heads=heads, concat=True) for _ in range(camadas)])
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(h, 1)

    def forward(self, x, edge_index):
        x = self.drop(torch.relu(self.porta(x)))
        for conv in self.convs:
            x = self.drop(torch.relu(conv(x, edge_index)))
        return self.head(x).squeeze(-1)


def layout_grupos(d_in: int, com_interacoes: bool,
                  cols: dict | None = None,
                  n_inter: int | None = None) -> tuple[dict, tuple]:
    c = cols or {"topo": COL_TOPO, "optico": COL_OPTICO,
                 "sar": COL_SAR, "regime": COL_REGIME}
    g = {k: v for k, v in sorted(c.items(), key=lambda x: x[1][0]) if k != "regime"}
    fim = c["regime"][1]
    if com_interacoes:
        g["inter"] = (fim, fim + (n_inter if n_inter is not None else len(INTERACOES)))
        fim = g["inter"][1]
    g["obs"] = (fim, fim + 2)
    if g["obs"][1] != d_in:
        raise ValueError(f"layout de colunas inconsistente: esperado d_in={g['obs'][1]}, "
                         f"veio {d_in}. Grupos: {g}")
    return g, c["regime"]


def verificar_layout(bioma: str, quads: list) -> dict:
    OFFSET = {"Q1": (0, 0), "Q2": (0, 1), "Q3": (1, 0), "Q4": (1, 1)}
    caixas = {}
    for q in quads:
        if q not in OFFSET or q not in RESERVA_POR_QUAD:
            continue
        qr, qc = OFFSET[q]
        r0, c0 = qr * (GRID // 2), qc * (GRID // 2)
        _, (a, b, c, e) = RESERVA_POR_QUAD[q]
        caixas[q] = (r0 + a, r0 + b, c0 + c, c0 + e)

    pares, pior, pior_par = {}, None, None
    ks = list(caixas)
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            A, B = caixas[ks[i]], caixas[ks[j]]
            gap = max(max(A[0] - B[1], B[0] - A[1]), max(A[2] - B[3], B[2] - A[3]))
            pares[f"{ks[i]}x{ks[j]}"] = int(gap)
            if pior is None or gap < pior:
                pior, pior_par = int(gap), f"{ks[i]}x{ks[j]}"

    diag = {"caixas_globais": {k: list(v) for k, v in caixas.items()},
            "gap_por_par_celulas": pares,
            "separacao_minima_celulas": pior,
            "separacao_minima_m": (pior * CELULA_M) if pior is not None else None,
            "par_mais_proximo": pior_par,
            "exigido_celulas": SEP_MIN_RESERVAS_CEL}
    if pior is not None and len(caixas) > 1 and pior < SEP_MIN_RESERVAS_CEL:
        raise AssertionError(
            f"{bioma}: reservas proximas demais — {pior_par} separadas por {pior} "
            f"celulas ({pior*30} m), minimo exigido {SEP_MIN_RESERVAS_CEL} "
            f"({SEP_MIN_RESERVAS_CEL*30} m). Caixas globais: {caixas}")
    log(f"  layout das reservas: separacao minima {pior} celulas "
        f"({(pior or 0)*30/1000:.0f} km) no par {pior_par}")
    return diag


def particao_com_reserva(dd: dict, quad: str, seed: int,
                         bloco_cel: int) -> tuple[np.ndarray, dict]:
    idx = dd["idx"]
    row, col = idx // GRID, idx % GRID
    nome, caixa = RESERVA_POR_QUAD[quad]
    d = dist_chebyshev_ao_retangulo(row, col, caixa)

    lab = np.full(len(idx), -1, dtype=np.int8)
    lab[d == 0] = 3
    treino_ok = d >= BUFFER_CEL

    rng = np.random.default_rng(seed)
    bl = dd["bloco"]
    ub = np.unique(bl[treino_ok])
    r = rng.random(len(ub))
    mp = dict(zip(ub.tolist(),
                  np.where(r < 0.60, 0, np.where(r < 0.80, 1, 2)).tolist()))
    for i in np.nonzero(treino_ok)[0]:
        lab[i] = mp[bl[i]]

    n_antes = int((lab == 0).sum())
    if FRAC_ANCORAS_TREINO < 1.0:
        obs = np.nonzero(lab == 0)[0]
        u = np.random.default_rng(seed + 90000).random(len(obs))
        lab[obs[u >= FRAC_ANCORAS_TREINO]] = -1

    diag = {
        "quadrante": quad, "reserva_quina": nome, "reserva_caixa_celulas": list(caixa),
        "buffer_celulas": BUFFER_CEL, "buffer_m": round(BUFFER_CEL * CELULA_M),
        "bloco_celulas": int(bloco_cel), "bloco_m": round(bloco_cel * CELULA_M),
        "n_observada": int((lab == 0).sum()), "n_val": int((lab == 1).sum()),
        "n_teste_em_dist": int((lab == 2).sum()), "n_reserva": int((lab == 3).sum()),
        "n_descartada_no_buffer": int((lab == -1).sum()),
        "frac_area_reserva": 0.25,
        "frac_ancoras_na_reserva": float((lab == 3).mean()),
        "frac_ancoras_treino_pedida": float(FRAC_ANCORAS_TREINO),
        "n_observada_antes_da_subamostragem": n_antes,
        "frac_ancoras_treino_realizada": (
            float((lab == 0).sum()) / n_antes if n_antes else None),
    }
    return lab, diag


def verificar_garantias(lab: np.ndarray, obs_val: np.ndarray, obs_flg: np.ndarray,
                        idx: np.ndarray, dd: dict, quad: str) -> dict:
    m_res = lab == 3
    n_res = int(m_res.sum())
    if n_res == 0:
        raise ValueError(f"{quad}: reserva vazia; a geometria esta errada")

    ir = idx[m_res]
    vaz_val = int((obs_val[ir] != 0).sum())
    vaz_flg = int((obs_flg[ir] != 0).sum())
    if vaz_val or vaz_flg:
        raise AssertionError(
            f"{quad}: G2 VIOLADA — {vaz_val} valores e {vaz_flg} flags nao nulos no "
            f"canal de observacao sobre nos da reserva")

    from scipy.spatial import cKDTree
    pos = dd["pos_anc"]
    m_tr = np.isin(lab, (0, 1, 2))
    dmin_cel = float(cKDTree(pos[m_tr]).query(pos[m_res], k=1, p=np.inf)[0].min())
    if dmin_cel < BUFFER_CEL - 1e-6:
        raise AssertionError(
            f"{quad}: buffer violado — reserva a {dmin_cel:.0f} celulas "
            f"({dmin_cel * CELULA_M:.0f} m) do treino, minimo exigido "
            f"{BUFFER_CEL} celulas ({BUFFER_CEL * CELULA_M:.0f} m)")

    return {"n_reserva": n_res, "canal_obs_zerado_na_reserva": True,
            "dist_chebyshev_min_reserva_treino_celulas": dmin_cel,
            "dist_chebyshev_min_reserva_treino_m": dmin_cel * CELULA_M,
            "buffer_exigido_m": BUFFER_CEL * CELULA_M}


def preparar_tensores(dd: dict, lab: np.ndarray, quad: str,
                      sem_obs: bool = False) -> dict:
    N, idx, y = dd["n_nodes"], dd["idx"], dd["y"]
    m_obs = lab == 0

    obs_val = np.zeros(N, dtype=np.float32)
    obs_flg = np.zeros(N, dtype=np.float32)
    esc = float(np.abs(y[m_obs]).mean()) or 1.0
    if not sem_obs:
        obs_val[idx[m_obs]] = y[m_obs] / esc
        obs_flg[idx[m_obs]] = 1.0

    garantias = verificar_garantias(lab, obs_val, obs_flg, idx, dd, quad)
    garantias["escala_obs_de_treino"] = esc

    X = torch.from_numpy(np.concatenate(
        [dd["X"], obs_val[:, None], obs_flg[:, None]], axis=1))
    yfull = torch.zeros(N, dtype=torch.float32)
    yfull[idx] = torch.from_numpy(y)

    wfull = torch.zeros(N, dtype=torch.float32)
    qual = dd.get("qualidade")
    if qual is not None:
        wfull[idx] = torch.from_numpy(np.asarray(qual, dtype=np.float32))
        garantias["peso_rotulo"] = {
            "origem": "dd['qualidade'] — 1/(1 + dispersao_solo/4)",
            "mediana_nas_ancoras": round(float(np.median(qual[qual > 0])), 4)
            if (qual > 0).any() else None,
            "min": round(float(qual[qual > 0].min()), 5) if (qual > 0).any() else None,
        }
    else:
        wfull[idx] = 1.0
        garantias["peso_rotulo"] = {"origem": "ausente — todas as ancoras com peso 1"}

    if BOOST_ATL08 > 0 and dd.get("fonte_anc") is not None:
        f = np.asarray(dd["fonte_anc"])
        wfull[idx] = torch.from_numpy(
            np.where(f >= 2, float(BOOST_ATL08), 1.0).astype(np.float32))
        garantias["peso_rotulo"] = {
            "origem": f"boost por fonte — ATL08 x{BOOST_ATL08:g}, GEDI x1",
            "n_atl08": int((f >= 2).sum()), "n_gedi": int((f == 1).sum())}

    from torch_geometric.data import Data
    ei = dd["edge_index"]
    if not torch.is_tensor(ei):
        ei = torch.from_numpy(np.ascontiguousarray(ei)).long()
    data = Data(x=X, edge_index=ei.contiguous(), y=yfull, w=wfull)
    del obs_val, obs_flg
    return {"data": data, "d_in": X.shape[1], "garantias": garantias}


def mascara(N: int, idx: np.ndarray, sel: np.ndarray) -> torch.Tensor:
    m = torch.zeros(N, dtype=torch.bool)
    m[idx[sel]] = True
    return m


def fan_out(camadas: int) -> list:
    if VIZ_EXATA:
        return [-1] * max(camadas, 1)
    return [-1] if camadas == 0 else (
        [8] * camadas if camadas <= 2 else [8, 8] + [4] * (camadas - 2))


_AMOSTRADOR: dict = {"data": None, "viz": None, "am": None, "indisponivel": False}


def carregador(data, viz: list, input_nodes, shuffle: bool):
    from torch_geometric.loader import NeighborLoader
    comum = dict(num_neighbors=viz, input_nodes=input_nodes, batch_size=BATCH,
                 shuffle=shuffle, num_workers=0)
    if _AMOSTRADOR["indisponivel"]:
        return NeighborLoader(data, **comum)
    if _AMOSTRADOR["data"] is not data or _AMOSTRADOR["viz"] != list(viz):
        _AMOSTRADOR.update(data=None, viz=None, am=None)
        try:
            from torch_geometric.sampler import NeighborSampler
            t0 = time.time()
            am = NeighborSampler(data, num_neighbors=viz)
            log(f"    amostrador montado em {time.time()-t0:.1f} s "
                f"({data.edge_index.shape[1]:,} arestas, fan_out {viz})")
            _AMOSTRADOR.update(data=data, viz=list(viz), am=am)
        except Exception as e:                       # noqa: BLE001 — ver docstring
            _AMOSTRADOR["indisponivel"] = True
            log(f"    amostrador compartilhado indisponivel ({type(e).__name__}: "
                f"{str(e)[:80]}); cada loader monta o seu")
            return NeighborLoader(data, **comum)
    return NeighborLoader(data, neighbor_sampler=_AMOSTRADOR["am"], **comum)


def limpar_amostradores() -> None:
    _AMOSTRADOR.update(data=None, viz=None, am=None)


def inferir(modelo, loader, n_alvo: int) -> np.ndarray:
    modelo.eval()
    out = []
    with torch.no_grad():
        for bt in loader:
            bt = bt.to(DEV)
            out.append(modelo(bt.x, bt.edge_index)[:bt.batch_size].cpu().numpy())
    return np.concatenate(out)[:n_alvo]


PESO_SOLO = 0.0
PESO_AGUA = 0.0
PONDERAR = True
PESO_DECL = 1.0


def l1_ponderada(p, y, w, lossf):
    if w is None:
        return lossf(p, y)
    s = w.sum()
    if s <= 0:
        return lossf(p, y)
    return (w * (p - y).abs()).sum() / s


def perda_fisica(p_todos, bt, elev_std: float, col_reg: tuple,
                 peso_solo: float, peso_agua: float, peso_dossel: float = 0.0):
    a, _ = col_reg
    m_agua = bt.x[:, a].clamp(0.0, 1.0)
    m_solo = bt.x[:, a + 1].clamp(0.0, 1.0)
    termo = p_todos.new_zeros(())
    diag = {}
    ativo = False

    den = m_solo.sum()
    if den > 0:
        if peso_solo > 0:
            l_solo = (m_solo * p_todos.abs()).sum() / den
            termo = termo + peso_solo * l_solo
            ativo = True
        else:
            with torch.no_grad():
                l_solo = (m_solo * p_todos.detach().abs()).sum() / den
        diag["solo"] = float(l_solo.detach())
        diag["solo_cobertura"] = float(den.detach() / max(m_solo.numel(), 1))

    m_dossel = bt.x[:, a + 2].clamp(0.0, 1.0)
    den = m_dossel.sum()
    if den > 0:
        if peso_dossel > 0:
            l_dossel = (m_dossel * torch.relu(-p_todos)).sum() / den
            termo = termo + peso_dossel * l_dossel
            ativo = True
        else:
            with torch.no_grad():
                l_dossel = (m_dossel * torch.relu(-p_todos.detach())).sum() / den
        diag["dossel"] = float(l_dossel.detach())
        diag["dossel_frac_negativo"] = float(
            ((p_todos.detach() < 0).float() * m_dossel).sum() / den)

    i, j = bt.edge_index
    w = m_agua[i] * m_agua[j]
    den = w.sum()
    if den > 0:
        dz_dsm = (bt.x[i, 0] - bt.x[j, 0]) * elev_std
        if peso_agua > 0:
            dz_corr = dz_dsm - (p_todos[i] - p_todos[j])
            l_agua = (w * dz_corr.abs()).sum() / den
            termo = termo + peso_agua * l_agua
            ativo = True
        else:
            with torch.no_grad():
                pd = p_todos.detach()
                l_agua = (w * (dz_dsm - (pd[i] - pd[j])).abs()).sum() / den
        diag["agua"] = float(l_agua.detach())
        diag["agua_cobertura"] = float(den.detach() / max(w.numel(), 1))

    return (termo if ativo else None), diag


def perda_suavidade(p_todos, bt):
    src, dst = bt.edge_index[0], bt.edge_index[1]
    return (p_todos[src] - p_todos[dst]).abs().mean()


def perda_declividade(p_todos, bt, decl: dict, mapa: torch.Tensor):
    n_id = bt.n_id
    mapa[n_id] = torch.arange(n_id.numel(), device=n_id.device)
    try:
        pos_mais = mapa[decl["i_mais"]]
        pos_menos = mapa[decl["i_menos"]]
        val = (pos_mais >= 0) & (pos_menos >= 0)
        n = int(val.sum())
        if n == 0:
            return None, 0
        dp = p_todos[pos_mais[val]] - p_todos[pos_menos[val]]
        return (dp - decl["alvo_dp"][val]).abs().mean(), n
    finally:
        mapa[n_id] = -1


def treinar_quadrante(modelo, prep: dict, dd: dict, lab: np.ndarray, quad: str,
                      estado_opt: dict | None, epocas: int, lr: float,
                      col_reg: tuple | None = None,
                      peso_solo: float = 0.0, peso_agua: float = 0.0,
                      com_curriculo: bool = False,
                      paciencia: int | None = None,
                      grupos: list | None = None) -> dict:
    data, N, idx = prep["data"], dd["n_nodes"], dd["idx"]
    viz = fan_out(modelo._camadas_b2)

    def loader(sel, shuffle):
        return carregador(data, viz, mascara(N, idx, sel), shuffle)

    sem_decaimento, com_decaimento = [], []
    for nome, par in modelo.named_parameters():
        if not par.requires_grad:
            continue
        (sem_decaimento if (par.ndim <= 1 or nome.endswith(".A") or nome == "porta.A")
         else com_decaimento).append(par)
    opt = torch.optim.AdamW(
        [{"params": com_decaimento, "weight_decay": DECAIMENTO},
         {"params": sem_decaimento, "weight_decay": 0.0}], lr=lr)
    if estado_opt is not None:
        try:
            opt.load_state_dict(estado_opt)
            for g in opt.param_groups:
                g["lr"] = lr
            herdou_opt = True
        except ValueError:
            herdou_opt = False
    else:
        herdou_opt = False
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epocas, eta_min=LR_MIN)
    lossf = nn.L1Loss()

    ld_tr = None if grupos else loader(lab == 0, True)
    lds_gr = [(nome, loader(sel, True)) for nome, sel in grupos] if grupos else []

    def lotes_treino():
        if not grupos:
            yield from ld_tr
            return
        its = [iter(ld) for _, ld in lds_gr]
        while its:
            vivos = []
            for it in its:
                try:
                    lote = next(it)
                except StopIteration:
                    continue
                yield lote
                vivos.append(it)
            its = vivos

    ld_va = loader(lab == 1, False)
    if grupos:
        log(f"    lotes BLOCADOS em rodizio: "
            + " -> ".join(f"{n}({int(s.sum()):,})" for n, s in grupos))
    melhor, melhor_est, curva = float("inf"), None, []
    t0 = time.time()
    fis_diag = {}
    usa_fisica = col_reg is not None and (peso_solo > 0 or peso_agua > 0)
    if com_curriculo:
        log(f"    curriculo de {len(FASES)} fases: "
            + " -> ".join(f"{n}({e})" for n, e, _ in FASES))

    decl = None
    mapa_no = None
    decl_diag = {}
    r = dd.get("decl_trilha")
    if r is not None and r.get("n", 0) > 0:
        decl = {"i_mais": torch.as_tensor(r["i_mais"], dtype=torch.long, device=DEV),
                "i_menos": torch.as_tensor(r["i_menos"], dtype=torch.long, device=DEV),
                "alvo_dp": torch.as_tensor(r["alvo_dp_m"], dtype=torch.float32,
                                           device=DEV)}
        mapa_no = torch.full((dd["n_nodes"],), -1, dtype=torch.long, device=DEV)
        decl_diag = {"restricoes": int(r["n"]), "sep_mediana_m": r.get("sep_mediana_m"),
                     "frac_negativa": r.get("frac_negativa"), "peso": PESO_DECL}
    calib: list = []
    n_pulados = 0
    MELHORA_MINIMA = 0.01
    pac = PACIENCIA if paciencia is None else int(paciencia)
    sem_melhora, melhor_ep, epocas_usadas = 0, 0, epocas
    melhor_abs = float("inf")
    for ep in range(epocas):
        modelo.train()
        acc = {"rotulo": 0.0, "solo": 0.0, "agua": 0.0, "dossel": 0.0, "decl": 0.0,
               "suave": 0.0}
        cnt = {"rotulo": 0, "solo": 0, "agua": 0, "dossel": 0, "decl": 0, "suave": 0}
        alvos_ep = {"solo": peso_solo, "agua": peso_agua, "dossel": PESO_DOSSEL,
                    "decl": PESO_DECL, "suave": PESO_SUAVE}
        w_ep = (pesos_da_epoca(ep, True, alvos_ep) if com_curriculo
                else {**alvos_ep,
                      "_fase": "pos_curriculo" if USA_CURRICULO else "sem_curriculo"})
        p_solo_ep, p_agua_ep = w_ep["solo"], w_ep["agua"]
        p_dossel_ep, p_decl_ep = w_ep["dossel"], w_ep["decl"]
        p_suave_ep = w_ep.get("suave", PESO_SUAVE)
        n_lote_ep = 0
        for bt in lotes_treino():
            bt = bt.to(DEV)
            n_lote_ep += 1
            if TETO_VRAM_GB > 0 and n_lote_ep % 10 == 0:
                pico_ag = torch.cuda.max_memory_allocated() / 2 ** 30
                if pico_ag > TETO_VRAM_GB:
                    raise RuntimeError(
                        f"VRAM de pico {pico_ag:.2f} GB passou do teto "
                        f"{TETO_VRAM_GB:g} GB no lote {n_lote_ep} da epoca {ep}. "
                        f"Reduza --batch (receita medida: k=8 -> 3072) ou a "
                        f"profundidade.")
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=USA_AMP):
                p_todos = modelo(bt.x, bt.edge_index)
                perda = l1_ponderada(p_todos[:bt.batch_size], bt.y[:bt.batch_size],
                                     bt.w[:bt.batch_size] if PONDERAR else None, lossf)
                acc["rotulo"] += float(perda.detach()); cnt["rotulo"] += 1
                if col_reg is not None:
                    extra, d = perda_fisica(p_todos, bt, dd["elev_std"], col_reg,
                                            p_solo_ep, p_agua_ep, p_dossel_ep)
                    if extra is not None:
                        perda = perda + extra
                        fis_diag = d
                    for k in ("solo", "agua", "dossel"):
                        if k in d:
                            acc[k] += d[k]; cnt[k] += 1
                if p_suave_ep > 0:
                    ts = perda_suavidade(p_todos, bt)
                    perda = perda + p_suave_ep * ts
                else:
                    with torch.no_grad():
                        ts = perda_suavidade(p_todos.detach(), bt)
                acc["suave"] += float(ts.detach()); cnt["suave"] += 1
                if decl is not None:
                    td, nd = perda_declividade(p_todos, bt, decl, mapa_no)
                    if td is not None:
                        acc["decl"] += float(td.detach()); cnt["decl"] += 1
                        if p_decl_ep > 0:
                            perda = perda + p_decl_ep * td
                        decl_diag["ultimo_lote"] = {
                            "pares": nd, "erro_m": round(float(td.detach()), 4)}
            if not torch.isfinite(perda):
                n_pulados += 1
                if n_pulados <= 3:
                    log(f"    AVISO epoca {ep}: perda nao finita, lote pulado "
                        f"({n_pulados}o)")
                continue
            perda.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), MAX_NORM)
            opt.step()
        sched.step()

        med = {k: (acc[k] / cnt[k]) if cnt[k] else None for k in acc}
        razao = {k: (round(0.10 * med["rotulo"] / med[k], 3)
                     if med.get(k) and med[k] > 1e-9 and med.get("rotulo") else None)
                 for k in ("solo", "agua", "dossel", "decl", "suave")}
        calib.append({"epoca": ep, "fase": w_ep.get("_fase"),
                      "pesos": {**{k: round(w_ep[k], 4)
                                   for k in ("solo", "agua", "dossel", "decl")},
                                "suave": round(p_suave_ep, 4)},
                      **{k: (round(v, 5) if v is not None else None)
                         for k, v in med.items()},
                      "peso_para_10pct": razao})
        if com_curriculo and (ep == 0 or w_ep.get("_fase") !=
                              calib[-2].get("fase") if len(calib) > 1 else True):
            log(f"    fase `{w_ep.get('_fase')}` a partir da epoca {ep} | "
                f"solo {w_ep['solo']:.2f} agua {w_ep['agua']:.2f} "
                f"decl {w_ep['decl']:.3f}")
        modelo.eval()
        tot = n = tot_w = som_w = 0.0
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=AMP_DTYPE,
                                                 enabled=USA_AMP):
            for bt in ld_va:
                bt = bt.to(DEV)
                p = modelo(bt.x, bt.edge_index)[:bt.batch_size].float()
                e = (p - bt.y[:bt.batch_size]).abs()
                tot += float(e.sum())
                n += bt.batch_size
                if PONDERAR:
                    w = bt.w[:bt.batch_size]
                    tot_w += float((w * e).sum())
                    som_w += float(w.sum())
        va = tot / max(n, 1)
        va_sel = (tot_w / som_w) if (PONDERAR and som_w > 0) else va
        curva.append(round(va, 4))
        if va_sel < melhor_abs:
            melhor_abs = va_sel
            melhor_ep = ep
            melhor_est = {k: v.detach().cpu().clone()
                          for k, v in modelo.state_dict().items()}
        if va_sel < melhor - MELHORA_MINIMA:
            melhor = va_sel
            sem_melhora = 0
        else:
            sem_melhora += 1

        if PAINEL:
            fase = w_ep.get("_fase", "-")
            marca = "  <- melhor" if sem_melhora == 0 else (
                f"  ({sem_melhora}/{pac} sem melhora)" if sem_melhora else "")
            log(f"")
            log(f"  [{quad} | {fase}] Ep {ep+1}/{epocas} | val {va:.4f} m | "
                f"melhor {melhor:.4f} m{marca}")
            log(f"  {'termo':<16} {'valor':>9} {'peso':>8} {'contrib':>9} "
                f"{'p/ 10%':>8}")
            log("  " + "-" * 54)
            pesos_ep = {"rotulo": 1.0, "solo": p_solo_ep, "agua": p_agua_ep,
                        "dossel": p_dossel_ep, "decl": p_decl_ep,
                        "suave": p_suave_ep}
            for termo in ("rotulo", "solo", "agua", "dossel", "decl", "suave"):
                v = med.get(termo)
                if v is None:
                    log(f"  {termo:<16} {'---':>9} {'---':>8} {'---':>9} {'---':>8}")
                    continue
                w = pesos_ep[termo]
                contrib = w * v
                alvo10 = razao.get(termo)
                log(f"  {termo:<16} {v:>9.4f} {w:>8.3f} {contrib:>9.4f} "
                    f"{(f'{alvo10:.3f}' if alvo10 else '---'):>8}")
            log("  " + "-" * 54)
            log(f"  LR: {sched.get_last_lr()[0]:.2e} | lotes pulados: {n_pulados} | "
                f"{'bf16' if USA_AMP else 'fp32'}")


        piso = ((sum(e for _, e, _ in FASES) if com_curriculo else 0)
                + MIN_EPOCAS_APOS_CURRICULO)
        if ep + 1 >= piso and sem_melhora >= pac:
            log(f"    parada antecipada na epoca {ep+1}/{epocas}: {pac} epocas "
                f"sem melhorar (melhor foi a {melhor_ep+1}, val {melhor:.4f})")
            epocas_usadas = ep + 1
            break
    else:
        epocas_usadas = epocas
    if melhor_est:
        modelo.load_state_dict(melhor_est)

    est_opt = {k: v for k, v in opt.state_dict().items()}
    hist = {"quadrante": quad, "epocas_teto": epocas,
            "epocas_usadas": epocas_usadas, "melhor_epoca": melhor_ep + 1,
            "parou_antes": epocas_usadas < epocas, "paciencia": pac,
            "lr_inicial": lr,
            "lr_final": float(sched.get_last_lr()[0]),
            "val_mae_melhor": melhor_abs,
            "val_mae_limiar_paciencia": melhor,
            "val_mae_e_ponderado": bool(PONDERAR),
            "curva_val_mae": curva,
            "otimizador_herdado": herdou_opt, "treino_s": round(time.time() - t0, 1),
            "fisica": {"ativa": usa_fisica, "peso_solo": peso_solo,
                       "peso_agua": peso_agua, "ultimo_lote": fis_diag},
            "declividade_trilha": decl_diag or {"ativa": False},
            "calibragem_por_epoca": calib,
            "lotes_pulados_nao_finitos": n_pulados,
            "composicao_do_lote": ("blocado" if grupos else "misto"),
            "grupos_do_lote": ([n for n, _ in grupos] if grupos else None),
            "precisao": "bfloat16" if USA_AMP else "float32"}
    del ld_tr, ld_va, lds_gr, melhor_est
    return {"estado_opt": est_opt, "hist": hist}


def avaliar(modelo, prep: dict, dd: dict, lab: np.ndarray, rotulo: int,
            escopo: str, com_sigma: bool, pred: np.ndarray | None = None) -> dict:
    from scipy.spatial import cKDTree
    data, N, idx, y = prep["data"], dd["n_nodes"], dd["idx"], dd["y"]
    sel = lab == rotulo
    n = int(sel.sum())
    if n == 0:
        return {"erro": "subconjunto vazio"}
    ld = None
    if pred is None:
        viz = fan_out(modelo._camadas_b2)
        ld = carregador(data, viz, mascara(N, idx, sel), False)
        t0 = time.time()
        p = inferir(modelo, ld, n)
        t_inf = time.time() - t0
    else:
        p, t_inf = pred, 0.0

    pm = dd["pos_anc_m"]
    dist = cKDTree(pm[lab == 0]).query(pm[sel], k=1)[0]
    ctx = {k: (v[sel] if isinstance(v, np.ndarray) else v)
           for k, v in dd["ctx_anc"].items() if v is not None}
    ctx["dist_ancora_m"] = dist

    sigma = None
    if com_sigma and MC_PASSES > 0 and ld is not None:
        modelo.train()
        acum = np.zeros((MC_PASSES, n), dtype=np.float32)
        with torch.no_grad():
            for t in range(MC_PASSES):
                acum[t] = inferir(modelo, ld, n)
        sigma = acum.std(axis=0)
        modelo.eval()
        del acum

    m = MET.suite_completa(y[sel], p, ctx, sigma=sigma, ancora=None,
                           custo={"inferencia_s": round(t_inf, 2),
                                  "us_por_no_inferencia": round(1e6 * t_inf / n, 2)})
    m["test_mae"] = m["A_erro"]["mae"]
    m["n"] = n
    m["dist_mediana_m"] = float(np.median(dist))

    c_triv = float(y[lab == 0].mean())
    mae_triv = float(np.abs(y[sel] - c_triv).mean())
    m["comparabilidade"] = {
        "constante_trivial_de_treino_m": c_triv,
        "mae_trivial_m": mae_triv,
        "razao_contra_trivial": m["test_mae"] / max(mae_triv, 1e-9),
        "skill": 1.0 - m["test_mae"] / max(mae_triv, 1e-9),
        "std_alvo_no_subconjunto_m": float(y[sel].std()),
        "nota": "test_mae so e comparavel entre bracos sobre o MESMO subconjunto; "
                "entre subconjuntos de geografia distinta use skill",
    }
    PREDS_B2.mkdir(parents=True, exist_ok=True)
    idx_saida = dd.get("idx_local")
    idx_saida = idx[sel] if idx_saida is None else np.asarray(idx_saida)[sel]
    np.savez_compressed(PREDS_B2 / f"{escopo}.npz",
                        p=p.astype(np.float32), y=y[sel].astype(np.float32),
                        dist=dist.astype(np.float32), idx=idx_saida,
                        idx_grafo=idx[sel],
                        sigma=(sigma if sigma is not None else np.zeros(0, np.float32)))
    del ld
    return m


def _carregar_vetor(vetor: str, bioma: str, quad: str, usar_sar: bool,
                    bloco_por_bioma: bool) -> dict:
    if vetor == "v22":
        return carregar(bioma, quad, usar_sar=usar_sar,
                        bloco_por_bioma=bloco_por_bioma)
    if vetor == "v23":
        from vetor_v23 import carregar_v23
        return carregar_v23(bioma, quad, usar_sar=usar_sar,
                            bloco_por_bioma=bloco_por_bioma)
    raise ValueError(f"vetor desconhecido: {vetor} (use v22 ou v23)")


def _mascarar_vazio(lab: np.ndarray, dd: dict, quad: str) -> np.ndarray:
    passo = 2.0 / 7200.0
    l0 = 0 if quad in ("Q1", "Q2") else 3600
    c0 = 0 if quad in ("Q1", "Q3") else 3600
    lin = dd["idx"] // 3600 + l0
    col = dd["idx"] % 3600 + c0
    perto = np.zeros(len(lab), dtype=bool)
    for lon, lat in INTERNAL_REDACTED_TRANSECT_CENTROIDS:
        rc = (-2.0 - lat) / passo
        cc = (lon + 60.0) / passo
        d2 = ((lin - rc) * 30.72) ** 2 + ((col - cc) * 30.87) ** 2
        perto |= d2 <= (VAZIO_KM * 1000.0) ** 2
    alvo = perto & (lab >= 0) & (lab <= 3)
    novo = lab.copy()
    novo[alvo] = 4
    log(f"    vazio sintetico R={VAZIO_KM:g} km: {int(alvo.sum()):,} ancoras "
        f"mascaradas -> classe 4 (de {int((lab >= 0).sum()):,} vivas)")
    return novo


def preparar_peca(bioma: str, quad: str, seed: int, bloco_cel: int, vetor: str,
                  usar_sar: bool, bloco_por_bioma: bool, sem_sar: bool, sem_reg: bool,
                  com_inter: bool, sem_obs: bool) -> tuple:
    dd = _carregar_vetor(vetor, bioma, quad, usar_sar, bloco_por_bioma)
    if SUAVIZAR_X > 0:
        from scipy.ndimage import uniform_filter
        t = 2 * SUAVIZAR_X + 1
        Xs = dd["X"]
        for c in range(Xs.shape[1]):
            Xs[:, c] = uniform_filter(Xs[:, c].reshape(3600, 3600), size=t,
                                      mode="nearest").ravel()
        log(f"    features SUAVIZADAS: janela {t}x{t} (~±{31 * SUAVIZAR_X} m) — "
            f"outro braco")
    if sem_sar or sem_reg:
        dd = zerar_blocos(dd, sem_sar=True, sem_regime=sem_reg)
    if com_inter:
        dd = adicionar_interacoes(dd)
    lab, diag = particao_com_reserva(dd, quad, seed, bloco_cel)
    if "qualidade" in dd:
        from vetor_v23 import aplicar_qualidade
        lab, d_qual = aplicar_qualidade(lab, dd["qualidade"])
        diag["qualidade_rotulo"] = {**d_qual, **dd.get("diag_rotulo", {})}
        rm, rs = d_qual["removidas"], d_qual["restam"]
        log(f"    qualidade: -{rm['treino']:,} treino, -{rm['validacao']:,} val, "
            f"-{rm['teste']:,} teste, -{rm['reserva']:,} reserva | restam "
            f"{rs['treino']:,}/{rs['validacao']:,}/{rs['teste']:,}/{rs['reserva']:,}")
    if VAZIO_KM > 0:
        lab = _mascarar_vazio(lab, dd, quad)
    if BOOST_ATL08 > 0:
        z = np.load(LATDIR_V23 / f"rotulos_{bioma}_{quad}.npz")
        fmap = np.zeros(3600 * 3600, dtype=np.int8)
        fmap[z["idx_no"].astype(np.int64)] = z["fonte"].astype(np.int8)
        z.close()
        dd["fonte_anc"] = fmap[dd["idx"]]
    prep = preparar_tensores(dd, lab, quad, sem_obs=sem_obs)
    return dd, lab, prep, diag


def falta_lateral(bioma: str, quad: str, vetor: str) -> list:
    if vetor == "v22":
        return ([] if (QDIR / f"{bioma}_v18.5_{quad}_gpu.pt").exists()
                else ["grafo .pt do v22"])
    return [c for c in ("glo30", "rotulos", "s2", "s1_umida", "s1_seca")
            if not (LATDIR_V23 / f"{c}_{bioma}_{quad}.npz").exists()]


def rodar_bioma(bioma: str, seed: int, arm: str, transferir: bool,
                usar_sar: bool, bloco_por_bioma: bool, vetor: str = "v22") -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    bloco_cel = BLOCO_POR_BIOMA.get(bioma, BLOCO) if bloco_por_bioma else BLOCO
    modo = com_tag("transferencia" if transferir else "isolado")
    com_inter = "_inter" in arm
    com_porta = "_gate" in arm
    sem_obs = "_semobs" in arm
    sem_sar = "_semsar" in arm
    sem_reg = "_semsarreg" in arm
    arm_base = (arm.replace("_inter", "").replace("_gate", "").replace("_semobs", "")
                .replace("_semsarreg", "").replace("_semsar", ""))
    if com_porta and not arm_base.startswith("gatv2_"):
        raise ValueError(f"porta de regime so implementada sobre gatv2_N; veio {arm}")
    log(f"===== {bioma} | seed {seed} | {arm} | {modo} "
        f"{'| interacoes' if com_inter else ''}{'| porta de regime' if com_porta else ''}"
        f"{'| SEM canal de observacao' if sem_obs else ''}"
        f" =====")

    out = {"bioma": bioma, "seed": seed, "braco": arm, "modo": modo, "vetor": vetor,
           "ordem_quadrantes": ORDEM_QUAD, "epocas": EPOCAS_ESCADA,
           "lr": LR_ESCADA, "quadrantes": {}, "esquecimento": {},
           "layout_reservas": verificar_layout(bioma, ORDEM_QUAD),
           "ablacao": {"interacoes": com_inter, "porta_regime": com_porta,
                       "sem_canal_observacao": sem_obs,
                       "sem_sar": sem_sar, "sem_regime": sem_reg}}

    estado_pesos: dict | None = None
    estado_opt: dict | None = None
    d_in_ref: int | None = None
    labs: dict = {}

    for quad in ORDEM_QUAD:
        falta = falta_lateral(bioma, quad, vetor)
        if falta:
            log(f"  {quad}: {falta} ausente, pulando")
            continue
        mem_guard(f"pre-carga {bioma}_{quad}")
        dd, lab, prep, diag = preparar_peca(bioma, quad, seed, bloco_cel, vetor,
                                            usar_sar, bloco_por_bioma, sem_sar, sem_reg,
                                            com_inter, sem_obs)
        labs[quad] = lab

        if d_in_ref is None:
            d_in_ref = prep["d_in"]
        elif prep["d_in"] != d_in_ref:
            raise ValueError(
                f"{bioma}_{quad}: d_in={prep['d_in']} difere do Q1 ({d_in_ref}). "
                f"Transferencia impossivel — provavel ausencia de SAR em um quadrante.")

        if com_porta:
            grupos, col_reg = layout_grupos(prep["d_in"], com_inter,
                                            dd.get("cols"), dd.get("n_interacoes"))
            camadas = int(arm_base.split("_")[1])
            modelo = GATv2Portao(grupos, col_reg, camadas)
        else:
            modelo, camadas = construir(arm_base, prep["d_in"])
        modelo._camadas_b2 = camadas
        modelo = modelo.to(DEV)
        herdou_pesos = False
        if transferir and estado_pesos is not None:
            modelo.load_state_dict(estado_pesos, strict=False)
            herdou_pesos = True
            log(f"  {quad}: TRANSFER — pesos herdados do quadrante anterior")

        r = treinar_quadrante(modelo, prep, dd, lab, quad,
                              (estado_opt if (transferir and not SEM_ESTADO_OPT)
                               else None),
                              EPOCAS_ESCADA[quad], LR_ESCADA[quad],
                              col_reg=_cols(dd)["regime"],
                              peso_solo=PESO_SOLO, peso_agua=PESO_AGUA,
                              com_curriculo=(USA_CURRICULO and quad == "Q1"))
        r["hist"]["pesos_herdados"] = herdou_pesos

        from b1_kriging_indutivo import idw as _idw
        pos, yv = dd["pos_anc"], dd["y"]
        m_obs_a = lab == 0
        suf = "" if vetor == "v22" else f"_{vetor}"
        esc_base = f"{bioma}_{quad}_seed{seed}_{arm}{suf}_{modo}"
        ref_idw = {}
        for rot, nome_sub in ((3, "reserva"), (2, "teste_em_dist"), (4, "vazio")):
            sel_r = lab == rot
            if sel_r.sum() == 0:
                continue
            p_idw = _idw(pos[m_obs_a], yv[m_obs_a], pos[sel_r])
            ref_idw[nome_sub] = avaliar(None, prep, dd, lab, rot,
                                        f"{esc_base}_idw_{nome_sub}",
                                        com_sigma=False, pred=p_idw)
        log(f"  {quad}: IDW reserva MAE={ref_idw['reserva']['test_mae']:.3f} m "
            f"(skill {ref_idw['reserva']['comparabilidade']['skill']:+.3f}) | "
            f"IDW em-dist MAE={ref_idw['teste_em_dist']['test_mae']:.3f} m "
            f"(skill {ref_idw['teste_em_dist']['comparabilidade']['skill']:+.3f})")

        res_imediata = avaliar(modelo, prep, dd, lab, 3,
                               f"{esc_base}_reserva_imediata", com_sigma=True)
        res_em_dist = avaliar(modelo, prep, dd, lab, 2,
                              f"{esc_base}_teste_em_dist", com_sigma=False)

        out["quadrantes"][quad] = {
            "particao": diag, "garantias": prep["garantias"], "treino": r["hist"],
            "reserva_imediata": res_imediata, "teste_em_distribuicao": res_em_dist,
            "referencia_idw": ref_idw,
        }
        if com_porta:
            A = modelo.porta.A.detach().cpu().numpy()
            ramos = modelo.porta.ordem_ramos
            prior = np.stack([prior_do_ramo(k) for k in ramos], axis=1)
            out["quadrantes"][quad]["porta_regime"] = {
                "ramos": ramos, "regimes": NOMES_REGIME,
                "prior_herdado_de": {k: HERANCA_PRIOR[k] for k in ramos},
                "aprendida": A.tolist(), "prior_fisico": prior.tolist(),
                "desvio_do_prior": (A - prior).tolist(),
                "desvio_abs_medio": float(np.abs(A - prior).mean()),
                "nota": "quanto a porta se afasta do prior fisico e resultado: mede se "
                        "o dado concorda com a fisica de regime medida em 2026-07-30",
            }
            log("    porta aprendida (linha=regime, coluna=" + "/".join(ramos) + "):")
            for i, rn in enumerate(NOMES_REGIME):
                log(f"      {rn:15s} " + "  ".join(
                    f"{A[i, j]:+.3f}({A[i, j]-prior[i, j]:+.3f})"
                    for j in range(len(ramos))))
        log(f"  {quad}: reserva MAE={res_imediata['test_mae']:.3f} m | "
            f"em-dist MAE={res_em_dist['test_mae']:.3f} m | "
            f"val={r['hist']['val_mae_melhor']:.4f} | {r['hist']['treino_s']:.0f}s")

        estado_pesos = {k: v.detach().cpu().clone()
                        for k, v in modelo.state_dict().items()}
        estado_opt = r["estado_opt"]

        CKPT_B2.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": estado_pesos, "arm": arm, "camadas": camadas,
                    "vetor": vetor,
                    "d_in": prep["d_in"], "bioma": bioma, "quadrante": quad,
                    "seed": seed, "modo": modo, "bloco_celulas": bloco_cel,
                    "usar_sar": usar_sar, "bloco_por_bioma": bloco_por_bioma,
                    "escala_obs": prep["garantias"]["escala_obs_de_treino"],
                    "val_mae": r["hist"]["val_mae_melhor"],
                    "reserva_mae": res_imediata["test_mae"],
                    "ordem_quadrantes": ORDEM_QUAD,
                    "reserva_por_quad": {k: v[0] for k, v in RESERVA_POR_QUAD.items()}},
                   CKPT_B2 / f"{bioma}_seed{seed}_{arm}{suf}_{modo}_ate{quad}.pt")

        if torch.cuda.is_available():
            pico = torch.cuda.max_memory_allocated() / 2 ** 30
            reserv = torch.cuda.max_memory_reserved() / 2 ** 30
            livre, tot = (x / 2 ** 30 for x in torch.cuda.mem_get_info())
            out["quadrantes"][quad]["vram_pico_gb"] = round(float(pico), 3)
            out["quadrantes"][quad]["vram_reservada_gb"] = round(float(reserv), 3)
            log(f"    VRAM: pico {pico:.2f} GB alocado, {reserv:.2f} GB reservado | "
                f"livre {livre:.1f} de {tot:.1f} GB | folga {100*(1-reserv/tot):.0f}%")
            torch.cuda.reset_peak_memory_stats()

        del modelo, prep, r
        for k in list(dd.keys()):
            dd[k] = None
        del dd
        mem_guard(f"pos-{bioma}_{quad}")

    if not out["quadrantes"]:
        return {"erro": "nenhum quadrante disponivel"}

    log("  --- passe final: modelo do fim da cadeia em todas as reservas ---")
    suf_f = "" if vetor == "v22" else f"_{vetor}"
    for quad in [q for q in ORDEM_QUAD if q in out["quadrantes"]]:
        mem_guard(f"pre-final {bioma}_{quad}")
        dd = _carregar_vetor(vetor, bioma, quad, usar_sar, bloco_por_bioma)
        if sem_sar or sem_reg:
            dd = zerar_blocos(dd, sem_sar=True, sem_regime=sem_reg)
        if com_inter:
            dd = adicionar_interacoes(dd)
        lab = labs[quad]
        prep = preparar_tensores(dd, lab, quad, sem_obs=sem_obs)
        if com_porta:
            grupos, col_reg = layout_grupos(prep["d_in"], com_inter,
                                            dd.get("cols"), dd.get("n_interacoes"))
            modelo = GATv2Portao(grupos, col_reg, int(arm_base.split("_")[1]))
            camadas = int(arm_base.split("_")[1])
        else:
            modelo, camadas = construir(arm_base, prep["d_in"])
        modelo._camadas_b2 = camadas
        modelo = modelo.to(DEV)
        modelo.load_state_dict(estado_pesos, strict=False)
        fin = avaliar(modelo, prep, dd, lab, 3,
                      f"{bioma}_{quad}_seed{seed}_{arm}{suf_f}_{modo}_reserva_final",
                      com_sigma=False)
        r_ime = out["quadrantes"][quad]["reserva_imediata"]
        ime = r_ime["test_mae"]
        out["quadrantes"][quad]["reserva_final"] = fin
        out["esquecimento"][quad] = {
            "mae_imediato_m": ime, "mae_final_m": fin["test_mae"],
            "delta_m": fin["test_mae"] - ime,
            "delta_pct": 100.0 * (fin["test_mae"] - ime) / max(ime, 1e-9),
            "skill_imediato": r_ime["comparabilidade"]["skill"],
            "skill_final": fin["comparabilidade"]["skill"],
        }
        log(f"  {quad}: reserva final MAE={fin['test_mae']:.3f} m "
            f"(imediato {ime:.3f} m, delta {fin['test_mae'] - ime:+.3f} m)")
        del modelo, prep
        for k in list(dd.keys()):
            dd[k] = None
        del dd
        mem_guard(f"pos-final {bioma}_{quad}")

    qs = list(out["esquecimento"].keys())
    maes = [out["esquecimento"][q]["mae_final_m"] for q in qs]
    skills = [out["quadrantes"][q]["reserva_final"]["comparabilidade"]["skill"]
              for q in qs]
    ns = [out["quadrantes"][q]["reserva_final"]["n"] for q in qs]
    out["reserva_uniao"] = {
        "mae_media_simples_m": float(np.mean(maes)),
        "mae_media_ponderada_por_n_m": float(np.average(maes, weights=ns)),
        "skill_media_ponderada_por_n": float(np.average(skills, weights=ns)),
        "n_total": int(sum(ns)),
        "nota": "media de MAEs por quadrante; a ponderada por n e a comparavel a um "
                "MAE calculado sobre a uniao dos nos. As quatro reservas tem "
                "variabilidade de alvo distinta, portanto a media de skill e a "
                "agregacao defensavel e a de MAE e apenas descritiva.",
    }

    limpar_amostradores()

    if COM_RAIOX:
        try:
            out["G_raiox"] = _raiox_da_corrida(bioma, out, log)
        except Exception as e:
            log(f"  raio-X falhou: {type(e).__name__}: {str(e)[:140]}")
            out["G_raiox"] = {"erro": f"{type(e).__name__}: {str(e)[:200]}"}
    return out


class Uniao:

    def __init__(self, n_quads: int):
        self.n_quads = n_quads
        self.X = self.EI = self.Y = self.W = None
        self.n_por = self.e_por = 0
        self.k_no = self.k_ar = 0
        self.elev_std = None
        self.d_in = None
        self.ordem: list = []
        self.idx: list = []
        self.lab: list = []
        self.quad_de: list = []
        self.pos_m: list = []
        self.y: list = []
        self.ctx: dict = {}
        self.ctx_escalar: dict = {}
        self.dm, self.dn, self.dalvo = [], [], []
        self.garantias: dict = {}
        self.particao: dict = {}
        self.cols = None
        self.n_inter = None

    def adicionar(self, quad: str, dd: dict, lab: np.ndarray, prep: dict,
                  diag: dict) -> None:
        d = prep["data"]
        n, e = int(dd["n_nodes"]), int(d.edge_index.shape[1])
        if self.X is None:
            self.n_por, self.e_por, self.d_in = n, e, int(prep["d_in"])
            self.elev_std = float(dd["elev_std"])
            self.cols, self.n_inter = dd.get("cols"), dd.get("n_interacoes")
            self.X = torch.empty((n * self.n_quads, self.d_in), dtype=d.x.dtype)
            self.EI = torch.empty((2, e * self.n_quads), dtype=torch.long)
            self.Y = torch.zeros(n * self.n_quads, dtype=torch.float32)
            self.W = torch.zeros(n * self.n_quads, dtype=torch.float32)
        else:
            if (n, e) != (self.n_por, self.e_por):
                raise ValueError(
                    f"{quad}: {n:,} nos e {e:,} arestas contra {self.n_por:,} e "
                    f"{self.e_por:,} do primeiro quadrante. A grade e aritmetica e "
                    f"deveria ser identica; divergencia aqui e defeito de geometria.")
            if int(prep["d_in"]) != self.d_in:
                raise ValueError(
                    f"{quad}: d_in={prep['d_in']} contra {self.d_in} do primeiro. "
                    f"Unir vetores de largura diferente nao e uniao, e mistura.")
            if abs(float(dd["elev_std"]) - self.elev_std) > 1e-6:
                raise ValueError(
                    f"{quad}: elev_std={dd['elev_std']} contra {self.elev_std}. As "
                    f"escalas deveriam estar congeladas por bioma — veja escalas_v23.json.")

        off = self.k_no
        self.X[off:off + n] = d.x
        self.Y[off:off + n] = d.y
        self.W[off:off + n] = d.w
        torch.add(d.edge_index, off, out=self.EI[:, self.k_ar:self.k_ar + e])
        self.k_no += n
        self.k_ar += e

        self.ordem.append(quad)
        self.idx.append(np.asarray(dd["idx"], dtype=np.int64) + off)
        self.lab.append(np.asarray(lab))
        self.quad_de.append(np.full(len(lab), quad, dtype=object))
        self.pos_m.append(dd["pos_anc_m"])
        self.y.append(np.asarray(dd["y"], dtype=np.float32))
        for k, v in (dd.get("ctx_anc") or {}).items():
            if isinstance(v, np.ndarray):
                self.ctx.setdefault(k, []).append(v)
            elif k not in self.ctx_escalar:
                self.ctx_escalar[k] = v
        r = dd.get("decl_trilha")
        if r is not None and r.get("n", 0) > 0:
            self.dm.append(np.asarray(r["i_mais"], dtype=np.int64) + off)
            self.dn.append(np.asarray(r["i_menos"], dtype=np.int64) + off)
            self.dalvo.append(np.asarray(r["alvo_dp_m"], dtype=np.float32))
        self.garantias[quad] = prep["garantias"]
        self.particao[quad] = diag

    def fechar(self) -> tuple:
        from torch_geometric.data import Data
        if self.X is None:
            raise ValueError("uniao vazia: nenhum quadrante foi adicionado")
        if self.k_no != self.X.shape[0] or self.k_ar != self.EI.shape[1]:
            raise ValueError(
                f"uniao incompleta: {self.k_no:,}/{self.X.shape[0]:,} nos e "
                f"{self.k_ar:,}/{self.EI.shape[1]:,} arestas preenchidos")
        lab_u = np.concatenate(self.lab)
        quad_de = np.concatenate(self.quad_de)
        ddu = {
            "n_nodes": int(self.k_no),
            "idx": np.concatenate(self.idx),
            "idx_local": np.concatenate(self.idx) % self.n_por,
            "y": np.concatenate(self.y),
            "pos_anc_m": np.concatenate(self.pos_m, axis=0),
            "ctx_anc": {**self.ctx_escalar,
                        **{k: np.concatenate(v) for k, v in self.ctx.items()}},
            "elev_std": self.elev_std,
            "cols": self.cols,
            "n_interacoes": self.n_inter,
            "decl_trilha": None,
        }
        if self.dm:
            ddu["decl_trilha"] = {"n": int(sum(len(a) for a in self.dm)),
                                  "i_mais": np.concatenate(self.dm),
                                  "i_menos": np.concatenate(self.dn),
                                  "alvo_dp_m": np.concatenate(self.dalvo)}
        prepu = {"data": Data(x=self.X, edge_index=self.EI.contiguous(),
                              y=self.Y, w=self.W),
                 "d_in": self.d_in,
                 "particao": self.particao,
                 "garantias": {"por_quadrante": self.garantias,
                               **self.conferir_isolamento(lab_u, ddu["idx"], quad_de)}}
        return ddu, prepu, lab_u, quad_de

    def conferir_isolamento(self, lab_u, idx_u, quad_de) -> dict:
        bloco_o = self.EI[0] // self.n_por
        bloco_d = self.EI[1] // self.n_por
        cruzam = int((bloco_o != bloco_d).sum())
        if cruzam:
            raise AssertionError(
                f"G5 VIOLADA — {cruzam:,} arestas atravessam a fronteira entre "
                f"quadrantes. A uniao e disjunta por construcao; a costura de bordas e "
                f"mudanca separada, com auditoria de vazamento propria.")
        fora = int(((self.EI < 0) | (self.EI >= self.k_no)).sum())
        if fora:
            raise AssertionError(f"G5 VIOLADA — {fora:,} indices de aresta fora da uniao")
        n_res = {q: int(((quad_de == q) & (lab_u == 3)).sum()) for q in self.ordem}
        vazias = [q for q, v in n_res.items() if v == 0]
        if vazias:
            raise AssertionError(f"reserva vazia na uniao: {vazias}")
        return {"G5_arestas_entre_quadrantes": cruzam,
                "G5_nos_por_quadrante": self.n_por,
                "G5_arestas_por_quadrante": self.e_por,
                "n_reserva_por_quadrante": n_res,
                "nota": "uniao disjunta: o subgrafo de cada quadrante e isomorfo ao "
                        "grafo dele sozinho, logo as garantias por quadrante bastam"}


def rodar_bioma_ampliacao(bioma: str, seed: int, arm: str, usar_sar: bool,
                          bloco_por_bioma: bool, vetor: str = "v23") -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    bloco_cel = BLOCO_POR_BIOMA.get(bioma, BLOCO) if bloco_por_bioma else BLOCO
    modo = com_tag("ampliacao_blocado" if LOTE_BLOCADO else "ampliacao")
    com_inter = "_inter" in arm
    com_porta = "_gate" in arm
    sem_obs = "_semobs" in arm
    sem_sar = "_semsar" in arm
    sem_reg = "_semsarreg" in arm
    arm_base = (arm.replace("_inter", "").replace("_gate", "").replace("_semobs", "")
                .replace("_semsarreg", "").replace("_semsar", ""))
    if com_porta and not arm_base.startswith("gatv2_"):
        raise ValueError(f"porta de regime so implementada sobre gatv2_N; veio {arm}")
    suf = "" if vetor == "v22" else f"_{vetor}"

    ordem = [q for q in ORDEM_QUAD if not falta_lateral(bioma, q, vetor)]
    pulados = [q for q in ORDEM_QUAD if q not in ordem]
    if not ordem:
        return {"erro": "nenhum quadrante disponivel"}
    if pulados:
        log(f"  quadrantes sem lateral, fora da janela: {pulados}")
    contig = verificar_contiguidade(ordem)

    log(f"===== {bioma} | seed {seed} | {arm} | JANELA CRESCENTE "
        f"{' -> '.join('+'.join(ordem[:k+1]) for k in range(len(ordem)))} =====")

    out = {"bioma": bioma, "seed": seed, "braco": arm, "modo": modo, "vetor": vetor,
           "ordem_quadrantes": list(ordem), "quadrantes": {}, "esquecimento": {},
           "etapas": [], "trajetoria_reserva": {},
           "composicao_do_lote": "blocado" if LOTE_BLOCADO else "misto",
           "ciclo_espacial": (CICLO_ESPACIAL if LOTE_BLOCADO else None),
           "epocas": {f"etapa{k+1}": ETAPAS_EPOCAS[k] for k in range(len(ordem))},
           "lr": {f"etapa{k+1}": ETAPAS_LR[k] for k in range(len(ordem))},
           "layout_reservas": verificar_layout(bioma, ordem),
           "contiguidade": contig,
           "ablacao": {"interacoes": com_inter, "porta_regime": com_porta,
                       "sem_canal_observacao": sem_obs,
                       "sem_sar": sem_sar, "sem_regime": sem_reg}}

    u = Uniao(len(ordem))
    ref_idw: dict = {}
    for quad in ordem:
        mem_guard(f"pre-carga {bioma}_{quad}")
        dd, lab, prep, diag = preparar_peca(bioma, quad, seed, bloco_cel, vetor,
                                            usar_sar, bloco_por_bioma, sem_sar, sem_reg,
                                            com_inter, sem_obs)
        from b1_kriging_indutivo import idw as _idw
        pos, yv = dd["pos_anc_m"], dd["y"]
        m_obs_a = lab == 0
        esc_base = f"{bioma}_{quad}_seed{seed}_{arm}{suf}_{modo}"
        ref_idw[quad] = {}
        for rot, nome_sub in ((3, "reserva"), (2, "teste_em_dist"), (4, "vazio")):
            sel_r = lab == rot
            if sel_r.sum() == 0:
                continue
            p_idw = _idw(pos[m_obs_a], yv[m_obs_a], pos[sel_r])
            ref_idw[quad][nome_sub] = avaliar(None, prep, dd, lab, rot,
                                              f"{esc_base}_idw_{nome_sub}",
                                              com_sigma=False, pred=p_idw)
        u.adicionar(quad, dd, lab, prep, diag)
        del prep
        for k in list(dd.keys()):
            dd[k] = None
        del dd, lab
        mem_guard(f"uniao apos {quad}")

    ddu, prepu, lab_u, quad_de = u.fechar()
    n_uni, e_uni = ddu["n_nodes"], prepu["data"].edge_index.shape[1]
    log(f"  uniao: {len(ordem)} quadrantes, {n_uni:,} nos, {e_uni:,} arestas, "
        f"{len(lab_u):,} ancoras | G5 conferida: 0 arestas entre quadrantes")
    del u
    mem_guard("uniao fechada")

    if com_porta:
        grupos, col_reg_p = layout_grupos(prepu["d_in"], com_inter, ddu.get("cols"),
                                          ddu.get("n_interacoes"))
        camadas = int(arm_base.split("_")[1])
        modelo = GATv2Portao(grupos, col_reg_p, camadas)
    else:
        modelo, camadas = construir(arm_base, prepu["d_in"])
    modelo._camadas_b2 = camadas
    modelo = modelo.to(DEV)
    col_reg = _cols(ddu)["regime"]

    def avaliar_quad(q: str, rotulo: int, escopo: str, com_sigma: bool) -> dict:
        lab_q = np.where(quad_de == q, lab_u, np.int8(-1))
        return avaliar(modelo, prepu, ddu, lab_q, rotulo, escopo, com_sigma=com_sigma)

    estado_opt: dict | None = None
    for k, quad in enumerate(ordem):
        janela = ordem[:k + 1]
        rotulo_etapa = f"etapa {k+1}: {'+'.join(janela)}"
        lab_janela = np.where(np.isin(quad_de, janela), lab_u, np.int8(-1))
        n_tr = int((lab_janela == 0).sum())
        n_va = int((lab_janela == 1).sum())
        grupos = None
        if LOTE_BLOCADO:
            ciclo = ([q for q in CICLO_ESPACIAL if q in janela]
                     + [q for q in janela if q not in CICLO_ESPACIAL])
            if sorted(ciclo) != sorted(janela):
                raise ValueError(f"rodizio {ciclo} nao cobre a janela {janela}")
            grupos = [(q, (lab_janela == 0) & (quad_de == q)) for q in ciclo]
        log(f"  --- {rotulo_etapa} | {n_tr:,} ancoras de treino, {n_va:,} de validacao "
            f"| teto {ETAPAS_EPOCAS[k]} epocas, paciencia "
            f"{paciencia_da_etapa(ETAPAS_EPOCAS[k])}, lr {ETAPAS_LR[k]:.0e} ---")

        r = treinar_quadrante(modelo, prepu, ddu, lab_janela, rotulo_etapa,
                              (estado_opt if not SEM_ESTADO_OPT else None),
                              ETAPAS_EPOCAS[k], ETAPAS_LR[k], col_reg=col_reg,
                              peso_solo=PESO_SOLO, peso_agua=PESO_AGUA,
                              com_curriculo=(USA_CURRICULO and k == 0),
                              paciencia=paciencia_da_etapa(ETAPAS_EPOCAS[k]),
                              grupos=grupos)
        estado_opt = r["estado_opt"]
        r["hist"]["janela"] = list(janela)
        r["hist"]["etapa"] = k + 1
        r["hist"]["n_ancoras_treino"] = n_tr
        r["hist"]["n_ancoras_validacao"] = n_va

        esc_base = f"{bioma}_{quad}_seed{seed}_{arm}{suf}_{modo}"
        res_ime = avaliar_quad(quad, 3, f"{esc_base}_reserva_imediata", True)
        res_dist = avaliar_quad(quad, 2, f"{esc_base}_teste_em_dist", False)
        out["quadrantes"][quad] = {
            "particao": prepu["particao"][quad],
            "garantias": prepu["garantias"]["por_quadrante"][quad],
            "treino": r["hist"], "reserva_imediata": res_ime,
            "teste_em_distribuicao": res_dist,
            "referencia_idw": ref_idw.get(quad, {}),
        }

        traj = {}
        for q in janela:
            if q == quad:
                traj[q] = {"mae_m": res_ime["test_mae"],
                           "skill": res_ime["comparabilidade"]["skill"]}
                continue
            esc_t = (f"{bioma}_{q}_seed{seed}_{arm}{suf}_{modo}"
                     f"_trajetoria_etapa{k+1}")
            m = avaliar_quad(q, 3, esc_t, False)
            traj[q] = {"mae_m": m["test_mae"], "skill": m["comparabilidade"]["skill"]}
        out["trajetoria_reserva"][f"etapa{k+1}"] = traj
        log("    reservas apos a etapa: " + " | ".join(
            f"{q} {v['mae_m']:.3f} m (skill {v['skill']:+.3f})" for q, v in traj.items()))

        out["etapas"].append({
            "etapa": k + 1, "entrou": quad, "janela": list(janela),
            "epocas_teto": ETAPAS_EPOCAS[k], "epocas_usadas": r["hist"]["epocas_usadas"],
            "parou_antes": r["hist"]["parou_antes"], "lr": ETAPAS_LR[k],
            "val_mae_melhor": r["hist"]["val_mae_melhor"],
            "n_ancoras_treino": n_tr, "n_ancoras_validacao": n_va,
            "treino_s": r["hist"]["treino_s"]})

        if com_porta:
            A = modelo.porta.A.detach().cpu().numpy()
            ramos = modelo.porta.ordem_ramos
            prior = np.stack([prior_do_ramo(kk) for kk in ramos], axis=1)
            out["quadrantes"][quad]["porta_regime"] = {
                "ramos": ramos, "regimes": NOMES_REGIME,
                "prior_herdado_de": {kk: HERANCA_PRIOR[kk] for kk in ramos},
                "aprendida": A.tolist(), "prior_fisico": prior.tolist(),
                "desvio_do_prior": (A - prior).tolist(),
                "desvio_abs_medio": float(np.abs(A - prior).mean())}

        CKPT_B2.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": {kk: v.detach().cpu().clone()
                                   for kk, v in modelo.state_dict().items()},
                    "arm": arm, "camadas": camadas, "vetor": vetor,
                    "d_in": prepu["d_in"], "bioma": bioma, "quadrante": quad,
                    "seed": seed, "modo": modo, "bloco_celulas": bloco_cel,
                    "usar_sar": usar_sar, "bloco_por_bioma": bloco_por_bioma,
                    "escala_obs": prepu["garantias"]["por_quadrante"][quad][
                        "escala_obs_de_treino"],
                    "val_mae": r["hist"]["val_mae_melhor"],
                    "reserva_mae": res_ime["test_mae"],
                    "etapa": k + 1, "janela": list(janela),
                    "ordem_quadrantes": list(ordem),
                    "reserva_por_quad": {kk: v[0] for kk, v in RESERVA_POR_QUAD.items()}},
                   CKPT_B2 / f"{bioma}_seed{seed}_{arm}{suf}_{modo}_ate{quad}.pt")

        if torch.cuda.is_available():
            pico = torch.cuda.max_memory_allocated() / 2 ** 30
            reserv = torch.cuda.max_memory_reserved() / 2 ** 30
            out["quadrantes"][quad]["vram_pico_gb"] = round(float(pico), 3)
            out["quadrantes"][quad]["vram_reservada_gb"] = round(float(reserv), 3)
            log(f"    VRAM: pico {pico:.2f} GB alocado, {reserv:.2f} GB reservado")
            if TETO_VRAM_GB > 0 and pico > TETO_VRAM_GB:
                raise RuntimeError(
                    f"VRAM de pico {pico:.2f} GB passou do teto {TETO_VRAM_GB:g} GB. "
                    f"No Windows o driver NAO da OOM: ele derrama para a RAM e a "
                    f"corrida fica ~30x mais lenta em silencio (medido em "
                    f"2026-08-12). Reduza --batch ou a profundidade.")
            torch.cuda.reset_peak_memory_stats()
        del r
        mem_guard(f"pos-etapa{k+1}")

    log("  --- passe final: modelo da ultima etapa em todas as reservas ---")
    out["nota_esquecimento"] = (
        "delta_m = final - imediato. Na AMPLIACAO `imediato` e o fim da etapa de entrada, "
        "nao um modelo convergido naquele quadrante: delta negativo e o esperado e mede "
        "ajuda das etapas seguintes, NAO ausencia de esquecimento. Para comparar com a "
        "cadeia use `reserva_final` e `trajetoria_reserva`.")
    for quad in ordem:
        esc = f"{bioma}_{quad}_seed{seed}_{arm}{suf}_{modo}_reserva_final"
        fin = avaliar_quad(quad, 3, esc, False)
        ime = out["quadrantes"][quad]["reserva_imediata"]["test_mae"]
        out["quadrantes"][quad]["reserva_final"] = fin
        out["esquecimento"][quad] = {
            "mae_imediato_m": ime, "mae_final_m": fin["test_mae"],
            "delta_m": fin["test_mae"] - ime,
            "delta_pct": 100.0 * (fin["test_mae"] - ime) / max(ime, 1e-9),
            "skill_imediato": (out["quadrantes"][quad]["reserva_imediata"]
                               ["comparabilidade"]["skill"]),
            "skill_final": fin["comparabilidade"]["skill"]}
        log(f"  {quad}: reserva final MAE={fin['test_mae']:.3f} m "
            f"(imediato {ime:.3f} m, delta {fin['test_mae'] - ime:+.3f} m)")

    if VAZIO_KM > 0:
        out["vazio"] = {}
        for quad in ordem:
            if int(((quad_de == quad) & (lab_u == 4)).sum()) == 0:
                continue
            v = avaliar_quad(quad, 4,
                             f"{bioma}_{quad}_seed{seed}_{arm}{suf}_{modo}_vazio",
                             False)
            out["vazio"][quad] = v
            log(f"  {quad}: VAZIO (R={VAZIO_KM:g} km) MAE={v['test_mae']:.3f} m "
                f"(n={v['n']:,})")

    qs = list(out["esquecimento"].keys())
    maes = [out["esquecimento"][q]["mae_final_m"] for q in qs]
    skills = [out["quadrantes"][q]["reserva_final"]["comparabilidade"]["skill"]
              for q in qs]
    ns = [out["quadrantes"][q]["reserva_final"]["n"] for q in qs]
    out["reserva_uniao"] = {
        "mae_media_simples_m": float(np.mean(maes)),
        "mae_media_ponderada_por_n_m": float(np.average(maes, weights=ns)),
        "skill_media_ponderada_por_n": float(np.average(skills, weights=ns)),
        "n_total": int(sum(ns)),
        "nota": "media de MAEs por quadrante; a ponderada por n e a comparavel a um MAE "
                "calculado sobre a uniao dos nos. As quatro reservas tem variabilidade de "
                "alvo distinta, portanto a media de skill e a agregacao defensavel e a de "
                "MAE e apenas descritiva."}

    del modelo, prepu, ddu
    limpar_amostradores()
    mem_guard("pos-ampliacao")

    if COM_RAIOX:
        try:
            out["G_raiox"] = _raiox_da_corrida(bioma, out, log)
        except Exception as e:
            log(f"  raio-X falhou: {type(e).__name__}: {str(e)[:140]}")
            out["G_raiox"] = {"erro": f"{type(e).__name__}: {str(e)[:200]}"}
    return out


_REGIME_CACHE: dict = {}


def _pertinencia_dossel(bioma: str, quad: str, n_nodes: int):
    ch = (bioma, quad)
    if ch not in _REGIME_CACHE:
        import vetor_v23 as V
        i = V.NOMES_REGIME.index("dossel_denso")
        _, reg, _ = V.optico_e_regime(bioma, quad, n_nodes)
        _REGIME_CACHE[ch] = np.clip(reg[:, i].astype(np.float32), 0.0, 1.0)
        del reg
    return _REGIME_CACHE[ch]


def _delta_sob_dossel(bioma: str, quad: str, delta: np.ndarray) -> dict:
    try:
        pert = _pertinencia_dossel(bioma, quad, delta.size)
    except Exception as e:                                    # noqa: BLE001
        return {"erro": f"{type(e).__name__}: {str(e)[:120]}"}
    m = pert >= 0.5
    neg = delta < 0
    r = {"frac_dossel_denso": round(float(m.mean()), 5),
         "frac_neg_todas_celulas": round(float(neg.mean()), 6),
         "frac_neg_no_dossel": round(float(neg[m].mean()), 6) if m.any() else None,
         "termo_da_perda_m": round(float((pert * np.maximum(-delta, 0.0)).sum()
                                         / max(pert.sum(), 1e-9)), 8)}
    nd = neg & m
    if nd.any():
        v = -delta[nd]
        r.update(n_violacoes_dossel=int(nd.sum()),
                 violacao_mediana_m=round(float(np.median(v)), 6),
                 violacao_p95_m=round(float(np.percentile(v, 95)), 5),
                 violacao_max_m=round(float(v.max()), 4),
                 frac_violacoes_acima_10cm=round(float((v > 0.1).mean()), 5),
                 frac_violacoes_acima_1m=round(float((v > 1.0).mean()), 5))
    return r


def _raiox_da_corrida(bioma: str, out: dict, log) -> dict:
    import raiox_geomorfologico as RX
    import superficie_v23 as SP

    qs = [q for q in ORDEM_QUAD if q in out["quadrantes"]]
    if not qs:
        return {"pulado": "nenhum quadrante"}
    ult = qs[-1]
    ck_path = (CKPT_B2 / f"{bioma}_seed{out['seed']}_{out['braco']}"
               f"{'' if out['vetor'] == 'v22' else '_' + out['vetor']}"
               f"_{out['modo']}_ate{ult}.pt")
    if not ck_path.exists():
        return {"pulado": f"checkpoint ausente: {ck_path.name}"}
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    log(f"  raio-X: {ck_path.name}")

    fam = {}
    for q in qs:
        delta = SP.inferir_quadrante(bioma, q, ck, log)
        dsm = np.load(LATDIR_V23 / f"glo30_{bioma}_{q}.npz")["DEM"].astype(np.float32)
        z = (dsm - delta).astype(np.float32)
        slope, aspect = RX.derivadas(bioma, q, z)
        fam[q] = {
            "E_admissibilidade": RX.c1_admissibilidade(bioma, q, z, slope),
            "E_angulo_local": RX.c2_angulo_local(bioma, q, slope, aspect),
            "D_derivadas_vs_lidar": RX.c3_verdade_lidar(bioma, q, z),
            "frac_delta_negativo": round(float((delta < 0).mean()), 6),
            "delta_mediano_m": round(float(np.median(delta)), 4),
            "F_dossel": _delta_sob_dossel(bioma, q, delta),
        }
        del delta, dsm, z, slope, aspect
        gc.collect()
    return fam


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--biomes", nargs="+", default=["amazonia"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--arms", nargs="+", default=["gatv2_2"])
    ap.add_argument("--regime", choices=["cadeia", "ampliacao", "isolado"], default=None,
                    help="como os quadrantes entram na perda. Padrao: cadeia (ou isolado "
                         "com --sem-transferencia). Os tres compartilham particao, "
                         "reservas e seeds.")
    ap.add_argument("--sem-transferencia", action="store_true",
                    help="apelido de --regime isolado, mantido para as filas ja escritas: "
                         "cada quadrante treina do zero, mesmas reservas e mesmas seeds.")
    ap.add_argument("--tag", default="",
                    help="etiqueta anexada ao `modo` em todo nome de artefato "
                         "(checkpoint, predicao, escopo do JSON). OBRIGATORIA em "
                         "varredura: sem ela, dois pontos que so diferem num peso da "
                         "perda gravam no mesmo checkpoint e o ultimo apaga os demais — "
                         "inclusive os de experimentos anteriores no mesmo regime.")
    ap.add_argument("--lotes", choices=["misto", "blocado"], default="misto",
                    help="so vale com --regime ampliacao. `misto`: o lote sorteia "
                         "sementes de todos os quadrantes da janela. `blocado`: cada lote "
                         "vem de um quadrante, em rodizio pelo ciclo espacial. Separa o "
                         "que hoje anda junto — o quadrante ficar na perda (que impede o "
                         "esquecimento) e o lote cruzar quadrantes (suspeito de deixar o "
                         "campo rugoso: 3 a 4x menos pocos removidos que a cadeia).")
    ap.add_argument("--sem-sar", action="store_true")
    ap.add_argument("--bloco-por-bioma", action="store_true", default=True)
    ap.add_argument("--quads", nargs="+", default=None,
                    help="subconjunto da cadeia, em ordem (padrao Q1 Q2 Q3 Q4)")
    ap.add_argument("--smoke", action="store_true",
                    help="2 epocas por quadrante: valida o caminho, nao o resultado")
    ap.add_argument("--retomar", action="store_true",
                    help="pula (bioma,seed,braco) ja presentes no JSON de saida. "
                         "Necessario porque uma etapa morta por teto de tempo perde "
                         "tudo o que ja tinha rodado se a fila reiniciar do zero.")
    ap.add_argument("--peso-declividade", type=float, default=None,
                    help="peso da restricao de derivada direcional da trilha LiDAR. "
                         "0 desliga, para o braco de ablacao")
    ap.add_argument("--sem-ponderacao", action="store_true",
                    help="braco de ablacao: perda L1 simples, sem o peso de incerteza do "
                         "rotulo. Reproduz bit a bit o comportamento anterior a 2026-08-05")
    ap.add_argument("--peso-solo", type=float, default=None,
                    help="peso da restricao `Delta = 0` em solo exposto. 0 desliga e o "
                         "treino fica identico ao anterior")
    ap.add_argument("--peso-dossel", type=float, default=None,
                    help="peso da restricao `Delta >= 0` sob dossel denso. O chao nao "
                         "pode estar acima da superficie que o radar viu; medido no POC "
                         "de 2026-08-07, o modelo violava isso em 24%% das celulas do Q3.")
    ap.add_argument("--peso-agua", type=float, default=None,
                    help="peso da restricao `z' constante` em lamina de agua. 0 desliga")
    ap.add_argument("--boost-atl08", type=float, default=None,
                    help="peso K das ancoras ATL08 na perda (GEDI fica em 1). Liga a "
                         "ponderacao. Testa se dar voz ao instrumento minoritario move "
                         "o modelo na faixa 20-30 m onde ele reproduz o vies do GEDI; "
                         "juiz = ancoras ATL08 da reserva, nunca treinadas.")
    ap.add_argument("--suavizar-features", type=int, default=None,
                    help="radius in cells of the spatial mean of X "
                         "(ex.: 2 = janela 5x5 ~ ±62 m); braco distinto")
    ap.add_argument("--vizinhanca-exata", action="store_true",
                    help="usa a vizinhanca COMPLETA por salto ([-1]*k) em vez do "
                         "fan_out amostrado — correto no reticulado e sem "
                         "confundir alcance com orcamento de amostragem")
    ap.add_argument("--teto-vram", type=float, default=None,
                    help="aborta se o pico de VRAM passar deste valor em GB "
                         "(evita transbordo silencioso para RAM no Windows)")
    ap.add_argument("--vazio-km", type=float, default=None,
                    help="masks anchors within R km of the reserved transect "
                         "centroids (class 4, population `vazio`)")
    ap.add_argument("--peso-suavidade", type=float, default=None,
                    help="peso da variacao total de Delta sobre as arestas "
                         "(`media(|p_i - p_j|)`). 0 (padrao) desliga e apenas mede. E o "
                         "termo do quarto teste: a energia de alta frequencia de Delta "
                         "prediz poço (rho +0,52 a +0,68) e a cauda >2 m dos poços "
                         "criados e o custo real do regime vencedor.")
    ap.add_argument("--lr-seguintes", type=float, default=None,
                    help="lr de Q2, Q3 e Q4. Padrao 2e-4, herdado do GNN_RF. O Q1 nao "
                         "muda: ele aprende do zero e e outro regime.")
    ap.add_argument("--epocas-seguintes", type=int, default=None,
                    help="epocas de Q2, Q3 e Q4. Padrao 15.")
    ap.add_argument("--sem-estado-otimizador", action="store_true",
                    help="os PESOS atravessam, o estado do Adam NAO. Isola quanto do "
                         "efeito de transferencia vem do momento acumulado e quanto vem "
                         "da representacao aprendida — sao coisas diferentes e hoje "
                         "atravessam juntas.")
    ap.add_argument("--sem-painel", action="store_true",
                    help="desliga o painel por epoca e volta a uma linha por quadrante. "
                         "Util em varredura, onde 80 painéis por corrida poluem o log.")
    ap.add_argument("--sem-raiox", action="store_true",
                    help="pula o raio-X geomorfologico. Ele custa ~20 s por quadrante "
                         "de inferencia sobre 12,96 milhoes de nos, e e a UNICA "
                         "avaliacao que nao depende de ancora — desligar so faz sentido "
                         "em varredura de hiperparametro.")
    ap.add_argument("--curriculo", choices=["auto", "on", "off"], default="auto",
                    help="curriculo de 5 fases no Q1: rotulo -> solo -> agua -> "
                         "declividade -> consolidacao, cada peso em rampa dentro da fase "
                         "que o introduz. `auto` = LIGADO no v23, desligado no v22. "
                         "Desligado, os pesos valem cheios desde a primeira epoca — que e "
                         "o braco de ablacao do proprio curriculo.")
    ap.add_argument("--bf16", choices=["auto", "on", "off"], default="auto",
                    help="precisao mista em bfloat16. `auto` = LIGADA para o vetor v23 "
                         "com CUDA, DESLIGADA para o v22 — o baseline congelado tem de "
                         "continuar reproduzivel bit a bit, e mudar a numerica dele "
                         "junto com o vetor tornaria impossivel atribuir a diferenca.")
    ap.add_argument("--batch", type=int, default=None,
                    help="nos-alvo por lote do NeighborLoader. Nao muda o resultado em "
                         "expectativa — a perda e media, entao o gradiente de um lote "
                         "menor tem a mesma esperanca —, muda VRAM de pico e tempo. "
                         "Padrao: o BATCH de b1_kriging_indutivo.")
    ap.add_argument("--fator-epocas", type=int, default=1,
                    help="multiplica os tetos de ETAPAS_EPOCAS. Existe para "
                         "casar PASSOS DE GRADIENTE sem mexer no lote: com o "
                         "lote /4 e as epocas fixas, o orcamento de otimizacao "
                         "quadruplica sem que nada compense. "
                         "`--batch 6144 --fator-epocas 4` tem aproximadamente "
                         "os passos de `--batch 1536`. Serve tambem a curva de "
                         "eficiencia amostral: com 1/f das ancoras de treino, "
                         "`--fator-epocas f` devolve o mesmo numero de passos.")
    ap.add_argument("--fator-fases", type=int, default=1,
                    help="multiplica as epocas de cada fase do curriculo de "
                         "fisica (FASES) pelo fator. Existe porque, "
                         "em 2026-08-16, o D1 escalou so os tetos e a "
                         "rampa ficou em 30 epocas, mudando a fracao da etapa "
                         "1 sob fisica plena de 2/3 para 1/6 — uma segunda "
                         "diferenca de tratamento. `--fator-epocas 4 "
                         "--fator-fases 4` restaura as fracoes do orcamento "
                         "x1 e atribui o excedente D1-1536.")
    ap.add_argument("--frac-ancoras-treino", type=float, default=1.0,
                    help="subamostra as ancoras OBSERVADAS de treino (rotulo 0) "
                         "para esta fracao, por semente. Val, teste e reserva "
                         "ficam INTACTOS, entao a populacao de avaliacao nao "
                         "muda e as curvas sao comparaveis. Existe para medir "
                         "se a agregacao de vizinhanca SUBSTITUI dado: se a "
                         "vantagem do grafo cresce quando o dado encolhe, a "
                         "contribuicao do grafo esta demonstrada. Combinar com "
                         "`--fator-epocas` para casar passos entre fracoes.")
    ap.add_argument("--saida", default="b2_transferencia")
    ap.add_argument("--vetor", choices=["v22", "v23"], default="v22",
                    help="v22 = as 22 colunas do baseline congelado (padrao, nao muda "
                         "nada do que ja rodou). v23 = vetor novo (banda L do ALOS, "
                         "DEMs independentes, agua) com rotulo filtrado por qualidade.")
    a = ap.parse_args()

    if a.fator_epocas != 1:
        if a.fator_epocas < 1:
            raise SystemExit("--fator-epocas tem de ser >= 1")
        ETAPAS_EPOCAS[:] = [t * a.fator_epocas for t in ETAPAS_EPOCAS]
        log(f"TETOS DE EPOCA x{a.fator_epocas}: {ETAPAS_EPOCAS} | paciencia "
            f"{[paciencia_da_etapa(t) for t in ETAPAS_EPOCAS]} "
            f"(orcamento de otimizacao, NAO lote)")

    if a.fator_fases != 1:
        if a.fator_fases < 1:
            raise SystemExit("--fator-fases tem de ser >= 1")
        FASES[:] = [(nome, n_ep * a.fator_fases, ativas)
                    for nome, n_ep, ativas in FASES]
        log(f"RAMPA DE FASES x{a.fator_fases}: "
            + " -> ".join(f"{n}({e})" for n, e, _ in FASES)
            + f" | soma {sum(e for _, e, _ in FASES)} epocas "
            f"(o termo `suave` continua entrando so DEPOIS da rampa)")

    if a.frac_ancoras_treino != 1.0:
        if not 0.0 < a.frac_ancoras_treino <= 1.0:
            raise SystemExit("--frac-ancoras-treino tem de estar em (0, 1]")
        global FRAC_ANCORAS_TREINO
        FRAC_ANCORAS_TREINO = float(a.frac_ancoras_treino)
        log(f"SUBAMOSTRAGEM DE ANCORAS DE TREINO: {FRAC_ANCORAS_TREINO:.0%} "
            f"(val, teste e reserva INTACTOS; fracoes aninhadas)")

    if a.quads:
        faltam = [q for q in a.quads if q not in RESERVA_POR_QUAD]
        if faltam:
            raise SystemExit(f"quadrante sem reserva definida: {faltam}")
        ORDEM_QUAD[:] = a.quads

    regime = a.regime or ("isolado" if a.sem_transferencia else "cadeia")
    if a.regime and a.sem_transferencia and a.regime != "isolado":
        raise SystemExit(
            f"--regime {a.regime} contradiz --sem-transferencia, que e apelido de "
            f"--regime isolado. Passe um dos dois.")
    global TAG
    TAG = a.tag.strip().strip("_")
    if TAG:
        if not TAG.replace("_", "").isalnum():
            raise SystemExit(f"--tag deve ser alfanumerica; veio {a.tag!r}")
        log(f"etiqueta de corrida: '{TAG}' — entra em checkpoint, predicao e escopo")

    global LOTE_BLOCADO
    LOTE_BLOCADO = a.lotes == "blocado"
    if LOTE_BLOCADO and regime != "ampliacao":
        raise SystemExit(
            f"--lotes blocado so tem sentido com --regime ampliacao; veio {regime}. "
            f"Na cadeia e no isolado o lote ja e de um quadrante so, por construcao.")

    if regime == "ampliacao":
        verificar_contiguidade(ORDEM_QUAD)
        if len(ETAPAS_EPOCAS) < len(ORDEM_QUAD):
            raise SystemExit(
                f"ETAPAS_EPOCAS tem {len(ETAPAS_EPOCAS)} entradas para "
                f"{len(ORDEM_QUAD)} quadrantes")
        log(f"regime: JANELA CRESCENTE — "
            + " -> ".join("+".join(ORDEM_QUAD[:k + 1])
                          for k in range(len(ORDEM_QUAD))))
        if LOTE_BLOCADO:
            log(f"  lote BLOCADO, rodizio em {[q for q in CICLO_ESPACIAL if q in ORDEM_QUAD]}"
                f" (ciclo hamiltoniano: toda transicao cruza borda compartilhada)")
        else:
            log("  lote MISTO: sementes de todos os quadrantes da janela no mesmo lote")
        tetos = ETAPAS_EPOCAS[:len(ORDEM_QUAD)]
        log(f"  tetos por etapa {tetos} | paciencia "
            f"{[paciencia_da_etapa(t) for t in tetos]} | "
            f"lr {ETAPAS_LR[:len(ORDEM_QUAD)]}")
        log(f"  custo maximo {sum((k + 1) * t for k, t in enumerate(tetos))} "
            f"quadrante-epocas (a cadeia usa "
            f"{sum(EPOCAS_ESCADA[q] for q in ORDEM_QUAD)}); a parada antecipada reduz")
    else:
        log(f"regime: {regime}")

    if a.smoke:
        for q in EPOCAS_ESCADA:
            EPOCAS_ESCADA[q] = 2
        ETAPAS_EPOCAS[:] = [2] * len(ETAPAS_EPOCAS)
        log("MODO SMOKE: 2 epocas por etapa — numeros NAO citaveis")

    if a.lr_seguintes is not None:
        for q in ("Q2", "Q3", "Q4"):
            LR_ESCADA[q] = a.lr_seguintes
        log(f"escada de lr: Q1 {LR_ESCADA['Q1']:.0e} | Q2-Q4 {a.lr_seguintes:.0e}")
    if a.epocas_seguintes is not None:
        for q in ("Q2", "Q3", "Q4"):
            EPOCAS_ESCADA[q] = a.epocas_seguintes
        log(f"escada de epocas: Q1 {EPOCAS_ESCADA['Q1']} | Q2-Q4 {a.epocas_seguintes}")

    global SEM_ESTADO_OPT
    SEM_ESTADO_OPT = a.sem_estado_otimizador
    if SEM_ESTADO_OPT:
        log("estado do otimizador NAO atravessa entre quadrantes; so os pesos")

    global COM_RAIOX, PAINEL
    COM_RAIOX = not a.sem_raiox
    PAINEL = not a.sem_painel

    global USA_CURRICULO
    USA_CURRICULO = (a.vetor == "v23") if a.curriculo == "auto" else (a.curriculo == "on")

    global USA_AMP
    if a.bf16 == "auto":
        USA_AMP = torch.cuda.is_available() and a.vetor == "v23"
    else:
        USA_AMP = (a.bf16 == "on") and torch.cuda.is_available()
    log(f"precisao: {'bfloat16 (autocast, sem GradScaler)' if USA_AMP else 'float32'} "
        f"| recorte de gradiente {MAX_NORM}")

    global BATCH
    if a.batch:
        BATCH = a.batch
        log(f"BATCH sobrescrito para {BATCH} nos-alvo por lote")
    elif a.vetor == "v23":
        BATCH = BATCH_V23
        log(f"BATCH do vetor V23: {BATCH} nos-alvo por lote (dimensionado por varredura)")

    global PESO_SOLO, PESO_AGUA, PONDERAR, PESO_DECL
    pad = (PESOS_ALVO if a.vetor == "v23"
           else {"solo": 0.0, "agua": 0.0, "dossel": 0.0, "decl": 1.0})
    PESO_SOLO = pad["solo"] if a.peso_solo is None else a.peso_solo
    PESO_AGUA = pad["agua"] if a.peso_agua is None else a.peso_agua
    global PESO_DOSSEL
    PESO_DOSSEL = pad["dossel"] if a.peso_dossel is None else a.peso_dossel
    global PESO_SUAVE
    PESO_SUAVE = 0.35 if a.peso_suavidade is None else a.peso_suavidade
    if PESO_SUAVE:
        log(f"suavidade de Delta ATIVA: peso {PESO_SUAVE} — outro braco, nao comparavel "
            f"a corridas sem ela")
    a.peso_declividade = (pad["decl"] if a.peso_declividade is None
                          else a.peso_declividade)
    PONDERAR = (not a.sem_ponderacao) and a.vetor != "v23"
    global VIZ_EXATA, TETO_VRAM_GB
    VIZ_EXATA = bool(a.vizinhanca_exata)
    TETO_VRAM_GB = 0.0 if a.teto_vram is None else a.teto_vram
    if VIZ_EXATA:
        log("vizinhanca EXATA por salto ([-1]*k): reticulado 8-conexo, bola de k "
            "saltos limitada por (2k+1)^2 — sem amostragem, sem confundimento")
    if TETO_VRAM_GB > 0:
        log(f"teto de VRAM: {TETO_VRAM_GB:g} GB (aborta em vez de transbordar)")
    global SUAVIZAR_X, VAZIO_KM
    SUAVIZAR_X = 0 if a.suavizar_features is None else a.suavizar_features
    VAZIO_KM = 0.0 if a.vazio_km is None else a.vazio_km
    if VAZIO_KM > 0:
        log(f"SYNTHETIC VOID E1: anchors within {VAZIO_KM:g} km of the reserved transects "
            f"saem do treino/val/teste/reserva e viram populacao `vazio`")
    global BOOST_ATL08
    BOOST_ATL08 = 4.0 if a.boost_atl08 is None else a.boost_atl08
    if BOOST_ATL08 > 0:
        PONDERAR = True
        log(f"BOOST ATL08 x{BOOST_ATL08:g}: ancora ICESat-2 pesa {BOOST_ATL08:g}, GEDI "
            f"pesa 1 — outro braco, ponderacao LIGADA")
    PESO_DECL = a.peso_declividade
    log(f"perda de rotulo: {'L1 PONDERADO pela incerteza' if PONDERAR else 'L1 simples'}")
    log(f"restricao de declividade de trilha: "
        f"{'peso ' + str(PESO_DECL) if PESO_DECL > 0 else 'DESLIGADA'}")
    if PESO_SOLO or PESO_AGUA:
        log(f"RESTRICOES FISICAS ATIVAS: solo={PESO_SOLO} agua={PESO_AGUA} — o resultado "
            f"NAO e comparavel a corrida sem elas; e outro braco")

    RESULTS.mkdir(parents=True, exist_ok=True)
    alvo = RESULTS / f"{a.saida}.json"
    feito: dict = {}
    if a.retomar and alvo.exists():
        try:
            feito = json.loads(alvo.read_text(encoding="utf-8"))
            prontos = [k for k, v in feito.items()
                       if isinstance(v, dict) and "quadrantes" in v and v["quadrantes"]]
            log(f"retomada: {len(prontos)} escopos ja concluidos serao pulados")
        except Exception as e:
            log(f"retomada: nao consegui ler {alvo.name} ({e}); comecando do zero")
            feito = {}
    preservados = {k: v for k, v in feito.items()
                   if k not in ("config", "geometria_reserva")}
    if preservados:
        log(f"retomada: {len(preservados)} escopos do arquivo anterior serao "
            f"preservados mesmo fora deste --arms")
    out: dict = dict(preservados)
    out["config"] = vars(a)
    out["config_historico"] = (feito.get("config_historico", [])
                               + [{"em": time.strftime("%Y-%m-%dT%H:%M"), **vars(a)}])
    out["geometria_reserva"] = {
        "unidade": "sub-quadrante contiguo de 1800x1800 celulas (54x54 km)",
        "fracao": 0.25, "layout": {k: v[0] for k, v in RESERVA_POR_QUAD.items()},
        "buffer_celulas": BUFFER_CEL, "buffer_m": round(BUFFER_CEL * CELULA_M),
        "determinismo": "layout literal em codigo, nao sorteado",
        "referencia": "SplitManifest de train_mining_stgnn_v20.py:709-779"}
    for b in a.biomes:
        for s in a.seeds:
            for arm in a.arms:
                ck = f"{b}_seed{s}_{arm}_" + com_tag({
                    "cadeia": "transf", "isolado": "isolado",
                    "ampliacao": "ampliacao_blocado" if LOTE_BLOCADO else "ampliacao",
                }[regime])
                if a.vetor != "v22":
                    ck += f"_{a.vetor}"
                anterior = feito.get(ck)
                if (a.retomar and isinstance(anterior, dict)
                        and anterior.get("quadrantes")):
                    log(f"{ck}: ja concluido, pulando")
                    out[ck] = anterior
                    alvo.write_text(json.dumps(out, indent=2, default=float),
                                    encoding="utf-8")
                    continue
                try:
                    if regime == "ampliacao":
                        out[ck] = rodar_bioma_ampliacao(
                            b, s, arm, usar_sar=not a.sem_sar,
                            bloco_por_bioma=a.bloco_por_bioma, vetor=a.vetor)
                    else:
                        out[ck] = rodar_bioma(b, s, arm, regime == "cadeia",
                                              usar_sar=not a.sem_sar,
                                              bloco_por_bioma=a.bloco_por_bioma,
                                              vetor=a.vetor)
                except (MemoryError, ValueError, AssertionError) as e:
                    log(f"{ck}: ABORTADO — {e}")
                    out[ck] = {"erro": str(e), "tipo": type(e).__name__}
                alvo.write_text(json.dumps(out, indent=2, default=float),
                                encoding="utf-8")
                gc.collect()
    log("===== B2 CONCLUIDO =====")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
