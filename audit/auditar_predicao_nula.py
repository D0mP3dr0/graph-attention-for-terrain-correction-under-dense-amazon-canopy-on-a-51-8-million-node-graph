# -*- coding: utf-8 -*-
"""S6: in which regime classes is the model correction null in MAE?

Pre-registered criterion: |MAE(p, y) - MAE(0, y)| / MAE(0, y) < 1e-3 in a cell (quadrant x run x class); per
class, NULA if it holds in every cell with n >= 30, NAO_NULA if in none, MISTA otherwise. T1: dense canopy must
fail NULA everywhere; T2: the recomputed MAE must match the recorded training metrics. Reads the saved reserve
predictions (predicoes_b2/). Writes auditar_predicao_nula.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))
import proveniencia as PROV          # noqa: E402
import vetor_v23                     # noqa: E402

PREDS = RAIZ / "predicoes_b2"
CLASSES = ("agua", "solo_exposto", "dossel_denso", "dossel_esparso")
N_NODES_QUAD = 3600 * 3600
OFFSET_QUAD = {"Q1": 0, "Q2": 1, "Q3": 2, "Q4": 3}
SPLIT = "reserva_final"
TAG = "b4s035"
QUADS = ("Q1", "Q2", "Q3", "Q4")
SEEDS = (7, 31, 42, 123, 2024)
COMBOS = tuple((fam, s) for fam in ("gatv2", "mlp") for s in SEEDS)
RESULTS_POR_FAMILIA = {
    "gatv2": RAIZ / "results" / "ofat_suavfina_b4s035.json",
    "mlp": RAIZ / "results" / "baseline_mlp_b4s035.json",
}
TOL_REL_NULA = 1e-3
TOL_REL_T2 = 1e-3
PISO_N = 30
CAMPOS_NUM = ("mean_abs_p", "std_p", "min_p", "max_p", "mae_modelo",
              "mae_nulo", "dif_rel", "t2_dif_rel_vs_gravado")


def log(m=""):
    print(m, flush=True)


def achar_npz(quad: str, familia: str, seed: int) -> Path:
    cand = sorted(PREDS.glob(f"amazonia_{quad}_seed{seed}_*{TAG}_{SPLIT}.npz"))
    cand = [c for c in cand if (familia in c.name) and ("idw" not in c.name)]
    if len(cand) != 1:
        todos = [c.name for c in sorted(
            PREDS.glob(f"amazonia_{quad}_seed{seed}_*{SPLIT}.npz"))]
        raise FileNotFoundError(
            f"esperava 1 npz para {quad} {familia} seed{seed} tag {TAG}; "
            f"achei {len(cand)}: {[c.name for c in cand]}; candidatos no "
            f"split: {todos}")
    return cand[0]


def ii_gravado(familia: str, quad: str, seed: int) -> dict:
    arq = RESULTS_POR_FAMILIA[familia]
    dados = json.loads(arq.read_text(encoding="utf-8"))
    runs = [k for k, v in dados.items()
            if isinstance(v, dict) and f"seed{seed}" in k
            and "quadrantes" in v and quad in v.get("quadrantes", {})]
    if len(runs) != 1:
        raise RuntimeError(
            f"{arq.name}: esperava 1 run com seed{seed} e {quad}; achei "
            f"{len(runs)}: {runs[:6]}")
    no = dados[runs[0]]["quadrantes"][quad].get(SPLIT, {})
    ii = no.get("II_por_regime", {}).get("classes")
    if not ii:
        raise RuntimeError(f"{arq.name}/{runs[0]}: sem II_por_regime.classes "
                           f"em {quad}/{SPLIT}")
    return ii


def celula_vazia(n: int, motivo: str) -> dict:
    cel = {"n": n, "avaliada": False, "motivo": motivo, "nula": None}
    for c in CAMPOS_NUM:
        cel[c] = None
    return cel


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", default="auditar_predicao_nula.json")
    a = ap.parse_args()

    fontes = [RAIZ / "regime.py", RAIZ / "vetor_v23.py"]
    fontes += list(RESULTS_POR_FAMILIA.values())
    resultado = {"criterio": {
        "NULA": ("|MAE(p,y) - MAE(0,y)| / MAE(0,y) < "
                 f"{TOL_REL_NULA} na celula (quadrante x run x classe); "
                 "veredito por classe: NULA se vale em todas as celulas com "
                 f"n >= {PISO_N}, NAO_NULA se em nenhuma, MISTA caso "
                 "contrario. Pre-registrado em 2026-08-31, antes da primeira "
                 "execucao; inalterado na v2."),
        "o_que_NAO_testa": ("a forma forte 'a rede emite zero' — mean_abs_p, "
                            "std_p, min_p, max_p sao descritivos e nao "
                            "decidem nada (C14)"),
        "T1": ("dossel_denso TEM de reprovar NULA em toda celula, senao "
               "ABORTA (testemunha viva no escopo onde o modelo aprende; "
               "UNICA guarda contra artefato degenerado nas classes nulas, "
               "porque T2 nao discrimina p==0 de p~0 — C17)"),
        "T2": ("MAE do modelo bate com II_por_regime gravado (tol rel 1e-3) "
               "e a comparacao existe nos dois sentidos (classe recomputada "
               "sem par no gravado ABORTA; classe do gravado que sumiu do "
               "recompute ABORTA; abaixo do piso e registrada — C16). T2 NAO "
               "substitui T1: em classe nula T2 nao discrimina (C17)"),
        "esquema_celula": ("todo item de `classes` tem avaliada: bool; abaixo "
                           "do piso os numericos e `nula` sao null (C15)"),
        "populacao": f"amazonia {QUADS}, split {SPLIT}, combos {COMBOS}",
    }, "celulas": {}}

    discordantes: dict[str, list] = {nome: [] for nome in CLASSES}
    conformes: dict[str, list] = {nome: [] for nome in CLASSES}

    for quad in QUADS:
        log(f"== {quad}: regime recomputado ({N_NODES_QUAD:,} nos) ==")
        _, reg, diag = vetor_v23.optico_e_regime("amazonia", quad, N_NODES_QUAD)
        dom = reg.argmax(axis=1).astype(np.int8)
        del reg
        resultado["celulas"][quad] = {
            "fracao_por_classe_QUADRANTE_INTEIRO": diag["fracao_por_classe"],
            "nota_fracao": ("fracao sobre o quadrante inteiro via "
                            "optico_e_regime; NAO e a composicao da reserva"),
            "runs": {}}

        for familia, seed in COMBOS:
            arq = achar_npz(quad, familia, seed)
            fontes.append(arq)
            z = np.load(arq)
            idx_local = z["idx"]
            base = OFFSET_QUAD[quad] * N_NODES_QUAD
            if not np.array_equal(z["idx_grafo"], idx_local + base):
                raise RuntimeError(
                    f"{arq.name}: idx_grafo != idx + {base} — convencao de "
                    f"indexacao mudou; join invalido, nenhum veredito emitido")
            if idx_local.max() >= N_NODES_QUAD or idx_local.min() < 0:
                raise RuntimeError(
                    f"{arq.name}: idx local fora de [0,{N_NODES_QUAD})")
            if len(np.unique(idx_local)) != len(idx_local):
                raise RuntimeError(f"{arq.name}: idx local com duplicata")
            p = z["p"].astype(np.float32)
            y = z["y"].astype(np.float32)
            dom_run = dom[idx_local]

            gravado = ii_gravado(familia, quad, seed)
            rotulo_run = f"{familia}_seed{seed}"
            bloco_run = {"arquivo": arq.name, "n_nos": int(len(idx_local)),
                         "classes": {}, "classes_so_no_gravado": {}}
            t2_comparadas = []
            abaixo_piso = {}
            for k, nome in enumerate(CLASSES):
                sel = dom_run == k
                n = int(sel.sum())
                if n < PISO_N:
                    if n > 0:
                        abaixo_piso[nome] = n
                        bloco_run["classes"][nome] = celula_vazia(
                            n, f"ABAIXO_DO_PISO (n<{PISO_N})")
                    else:
                        bloco_run["classes"][nome] = celula_vazia(
                            0, "AUSENTE_NA_RESERVA (n=0)")
                    continue
                ps, ys = p[sel], y[sel]
                mae_modelo = float(np.abs(ps - ys).mean())
                mae_nulo = float(np.abs(ys).mean())
                dif_rel = abs(mae_modelo - mae_nulo) / max(mae_nulo, 1e-9)
                cel = {
                    "n": n,
                    "avaliada": True,
                    "motivo": None,
                    "mean_abs_p": float(np.abs(ps).mean()),
                    "std_p": float(ps.std()),
                    "min_p": float(ps.min()),
                    "max_p": float(ps.max()),
                    "mae_modelo": mae_modelo,
                    "mae_nulo": mae_nulo,
                    "dif_rel": dif_rel,
                    "nula": bool(dif_rel < TOL_REL_NULA),
                }
                if nome not in gravado:
                    raise RuntimeError(
                        f"T2 NAO PODE SER AVALIADA em {quad} {rotulo_run} "
                        f"classe {nome}: sem par no II_por_regime gravado; "
                        f"nenhum veredito emitido")
                g = float(gravado[nome]["mae"])
                rel_t2 = abs(mae_modelo - g) / max(abs(g), 1e-9)
                cel["t2_dif_rel_vs_gravado"] = rel_t2
                if rel_t2 > TOL_REL_T2:
                    raise RuntimeError(
                        f"T2 FALHOU em {quad} {rotulo_run} classe {nome}: "
                        f"recomputado {mae_modelo:.6f} vs gravado {g:.6f} "
                        f"(rel {rel_t2:.2e} > {TOL_REL_T2}); nenhum veredito "
                        f"emitido")
                t2_comparadas.append(nome)
                bloco_run["classes"][nome] = cel
                (conformes if cel["nula"] else
                 discordantes)[nome].append(f"{quad}/{rotulo_run}")
                log(f"  {rotulo_run} {nome}: n={n} mae_modelo="
                    f"{mae_modelo:.4f} mae_nulo={mae_nulo:.4f} "
                    f"dif_rel={dif_rel:.2e} nula={cel['nula']}")
            if not t2_comparadas:
                raise RuntimeError(
                    f"T2 NAO PODE SER AVALIADA em {quad} {rotulo_run}: "
                    f"nenhuma classe comparada; nenhum veredito emitido")
            for nome in sorted(set(gravado) - set(t2_comparadas)):
                if nome in abaixo_piso:
                    bloco_run["classes_so_no_gravado"][nome] = (
                        f"abaixo_do_piso (n={abaixo_piso[nome]})")
                else:
                    raise RuntimeError(
                        f"T2 FALHOU em {quad} {rotulo_run}: classe {nome!r} "
                        f"existe no II_por_regime gravado (n="
                        f"{gravado[nome].get('n')}) e SUMIU do recompute "
                        f"(n=0) — regime recomputado nao e o do treino; "
                        f"nenhum veredito emitido")

            ddc = bloco_run["classes"].get("dossel_denso")
            if not ddc or not ddc["avaliada"]:
                raise RuntimeError(
                    f"T1 FALHOU em {quad} {rotulo_run}: dossel_denso sem "
                    f"populacao avaliavel; nenhum veredito emitido")
            if ddc["nula"]:
                raise RuntimeError(
                    f"T1 FALHOU em {quad} {rotulo_run}: dossel_denso parece "
                    f"NULA (dif_rel {ddc['dif_rel']:.2e}) — join quebrado ou "
                    f"arquivo degenerado; nenhum veredito emitido")
            resultado["celulas"][quad]["runs"][rotulo_run] = bloco_run
        del dom

    resultado["veredito"] = {}
    for nome in CLASSES:
        cn, cd = conformes[nome], discordantes[nome]
        if not cn and not cd:
            v = "SEM_POPULACAO"
        elif cn and not cd:
            v = "NULA"
        elif cd and not cn:
            v = "NAO_NULA"
        else:
            v = "MISTA"
        resultado["veredito"][nome] = {
            "veredito": v,
            "celulas_nula": sorted(cn),
            "celulas_nao_nula": sorted(cd),
            "n_celulas_avaliadas": len(cn) + len(cd),
            "unanime": (None if v == "SEM_POPULACAO" else not (cn and cd)),
        }
    resultado["consequencia_paper"] = (
        "Classe com veredito NULA tem MAE igual ao do preditor nulo dentro "
        "da tolerancia em toda celula: o numero mede |y|, nao o modelo. "
        "Classe MISTA e reportada com o rotulo MISTA e a cota superior de "
        "dif_rel medida (nunca como NULA sem qualificacao). Este artefato "
        "NAO sustenta 'a rede emite exatamente zero' (C14). No paper ACDSA "
        "as classes NULA/MISTA sao populacao nao-diagnostica com este "
        "artefato como fonte; a decomposicao por regime cita apenas as "
        "classes NAO_NULA. Nenhuma atribuicao de mecanismo a porta de regime "
        "(refutada pelo registro das runs: ablacao.porta_regime = False).")

    PROV.gravar(RAIZ / a.saida, resultado, fontes_lidas=fontes,
                script=__file__)
    log(f"gravado: {a.saida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
