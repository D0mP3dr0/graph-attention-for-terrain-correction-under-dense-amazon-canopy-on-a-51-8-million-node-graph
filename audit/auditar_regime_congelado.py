# -*- coding: utf-8 -*-
"""S2: why water and bare-soil MAE is invariant to seed, lambda and model family on the reserves.

Recomputes the regime classes on the saved reserve predictions and classifies each quadrant by tier: H1 bitwise
identical predictions, H2 identical aggregate MAE, or a post hoc suppression tier. The citable
non-diagnosticity statement comes from S6, not from this record. Writes auditar_regime_congelado.json.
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
QUADS = ("Q2", "Q3")
COMBOS = (("gatv2", 42), ("gatv2", 7), ("mlp", 42))
RESULTS_POR_FAMILIA = {
    "gatv2": RAIZ / "results" / "ofat_suavfina_b4s035.json",
    "mlp": RAIZ / "results" / "baseline_mlp_b4s035.json",
}
TOL_REL_T2 = 1e-3
TOL_REL_H2 = 1e-3
LIMIAR_SUPRIMIDO = 0.01

TIER_H1 = "H1"
TIER_H2 = "H2"
TIER_SUPRIMIDO = "SUPRIMIDO_POST_HOC"
TIER_INDET = "INDETERMINADO"
TIER_SEM_PAR = "SEM_POPULACAO_EM_ALGUM_PAR"
TIER_SEM_MAE = "SEM_MAE_EM_ALGUM_RUN"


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


def mae_por_classe(y, p, dom):
    out, abaixo = {}, {}
    for k, nome in enumerate(CLASSES):
        sel = dom == k
        n = int(sel.sum())
        if n >= 30:
            out[nome] = {"n": n, "mae": float(np.abs(p[sel] - y[sel]).mean())}
        elif n > 0:
            abaixo[nome] = n
    return out, abaixo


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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", default="auditar_regime_congelado.json")
    a = ap.parse_args()

    fontes = [RAIZ / "regime.py", RAIZ / "vetor_v23.py"]
    fontes += list(RESULTS_POR_FAMILIA.values())
    resultado = {"criterio": {
        "H1": "p bitwise identico entre runs nos nos da classe -> deterministico",
        "H2": ("p difere mas MAE agregado coincide entre os runs do par "
               f"(dif rel < {TOL_REL_H2}) -> coincidencia de agregacao; "
               "tolerancia declarada em 31/08 (v2), antes da re-execucao. "
               "H2 NAO conclui nao-diagnosticidade."),
        "SUPRIMIDO_post_hoc": (
            "razao_resposta_vs_dossel_denso < "
            f"{LIMIAR_SUPRIMIDO} em todos os pares -> correcao efetivamente "
            "anulada na classe. LIMIAR DEFINIDO APOS A PRIMEIRA EXECUCAO "
            "(30/08), com os dados na tela; descritivo, NAO pre-registrado. "
            "Frase citavel sai de auditar_predicao_nula (S6), nao daqui."),
        "T1": "dossel_denso TEM de variar entre sementes, senao ABORTA",
        "T2": ("MAE recomputado bate com II_por_regime gravado (tol rel 1e-3); "
               "a comparacao tem de existir nos dois sentidos: classe "
               "recomputada sem par no gravado ABORTA (C1); classe do gravado "
               "que sumiu do recompute ABORTA, abaixo do piso e registrada "
               "(C16)"),
        "residuo": "nenhum criterio fechou -> INDETERMINADO (julgar caso a caso)",
        "tiers_por_quadrante": [TIER_H1, TIER_H2, TIER_SUPRIMIDO, TIER_INDET,
                                TIER_SEM_PAR, TIER_SEM_MAE],
        "veredito_global": (
            "NAO-DIAGNOSTICA_PRE_REGISTRADO se H1 em todos os quadrantes; "
            "NAO-DIAGNOSTICA_POR_TIER_POST_HOC se cada quadrante tem H1 ou "
            "SUPRIMIDO_POST_HOC (e nao todos H1); senao VER_POR_QUADRANTE. "
            "Calculado sobre `tiers`, nunca sobre `texto` (C12)."),
        "populacao": f"amazonia {QUADS}, split {SPLIT}, combos {COMBOS}",
    }, "quadrantes": {}}

    for quad in QUADS:
        log(f"== {quad}: regime recomputado ({N_NODES_QUAD:,} nos) ==")
        _, reg, diag = vetor_v23.optico_e_regime("amazonia", quad, N_NODES_QUAD)
        dom = reg.argmax(axis=1).astype(np.int8)
        del reg
        bloco = {"diagnostico_regime": {
            "fracao_por_classe": diag["fracao_por_classe"],
            "confianca_media": diag["confianca_media"]}, "runs": {}, "pares": {}}

        dados_runs = {}
        for familia, seed in COMBOS:
            arq = achar_npz(quad, familia, seed)
            fontes.append(arq)
            z = np.load(arq)
            idx_local = z["idx"]
            idx_uniao = z["idx_grafo"]
            base = OFFSET_QUAD[quad] * N_NODES_QUAD
            if not np.array_equal(idx_uniao, idx_local + base):
                raise RuntimeError(
                    f"{arq.name}: idx_grafo != idx + {base} — a convencao de "
                    f"indexacao mudou; join invalido, nenhum veredito emitido")
            if idx_local.max() >= N_NODES_QUAD or idx_local.min() < 0:
                raise RuntimeError(
                    f"{arq.name}: idx local fora de [0,{N_NODES_QUAD})")
            if len(np.unique(idx_local)) != len(idx_local):
                raise RuntimeError(
                    f"{arq.name}: idx local com duplicata — o join por "
                    f"intersecao uniquificaria em silencio; ABORTA")
            d = {"arquivo": arq.name, "n_nos": int(len(idx_local)),
                 "p": z["p"].astype(np.float32), "y": z["y"].astype(np.float32),
                 "idx_local": idx_local, "dom": dom[idx_local]}
            mc, abaixo_piso = mae_por_classe(d["y"], d["p"], d["dom"])
            d["mae_por_classe"] = mc

            gravado = ii_gravado(familia, quad, seed)
            t2 = {}
            for nome, m in mc.items():
                if nome in gravado:
                    g = float(gravado[nome]["mae"])
                    rel = abs(m["mae"] - g) / max(abs(g), 1e-9)
                    t2[nome] = {"recomputado": m["mae"], "gravado": g,
                                "dif_rel": rel}
                    if rel > TOL_REL_T2:
                        raise RuntimeError(
                            f"T2 FALHOU em {quad} {familia} seed{seed} "
                            f"classe {nome}: recomputado {m['mae']:.6f} vs "
                            f"gravado {g:.6f} (rel {rel:.2e} > {TOL_REL_T2}) "
                            f"— o regime recomputado NAO e o do treino; "
                            f"nenhum veredito emitido")
            faltando = sorted(set(mc) - set(gravado))
            if faltando or not t2:
                raise RuntimeError(
                    f"T2 NAO PODE SER AVALIADA em {quad} {familia} seed{seed}: "
                    f"classes recomputadas sem par no gravado: {faltando}; "
                    f"comparadas: {sorted(t2)} — vocabulario de classes "
                    f"divergente; nenhum veredito emitido")
            so_no_gravado = {}
            for nome in sorted(set(gravado) - set(mc)):
                if nome in abaixo_piso:
                    so_no_gravado[nome] = f"abaixo_do_piso (n={abaixo_piso[nome]})"
                else:
                    raise RuntimeError(
                        f"T2 FALHOU em {quad} {familia} seed{seed}: classe "
                        f"{nome!r} existe no II_por_regime gravado (n="
                        f"{gravado[nome].get('n')}) e SUMIU do recompute "
                        f"(n=0) — regime recomputado nao e o do treino; "
                        f"nenhum veredito emitido")
            d["t2_sanidade"] = t2
            dados_runs[(familia, seed)] = d
            bloco["runs"][f"{familia}_seed{seed}"] = {
                "arquivo": d["arquivo"], "n_nos": d["n_nos"],
                "mae_por_classe": mc,
                "classes_abaixo_do_piso": abaixo_piso,
                "classes_so_no_gravado": so_no_gravado,
                "t2_sanidade": t2}
            log(f"  {familia} seed{seed}: {d['n_nos']:,} nos | " +
                " | ".join(f"{k} {v['mae']:.4f}" for k, v in mc.items()))

        pares = {"semente_gatv2_42_vs_7": (("gatv2", 42), ("gatv2", 7)),
                 "familia_gatv2_vs_mlp_seed42": (("gatv2", 42), ("mlp", 42))}
        for rotulo, (ka, kb) in pares.items():
            da, db = dados_runs[ka], dados_runs[kb]
            comum, ia, ib = np.intersect1d(da["idx_local"], db["idx_local"],
                                           return_indices=True)
            if len(comum) < 1000:
                raise RuntimeError(f"{quad}/{rotulo}: so {len(comum)} nos em "
                                   f"comum — populacoes nao casam")
            if not np.array_equal(da["dom"][ia], db["dom"][ib]):
                raise RuntimeError(
                    f"{quad}/{rotulo}: dom diverge entre os runs no mesmo idx "
                    f"— join quebrado; nenhum veredito emitido")
            if not np.array_equal(da["y"][ia], db["y"][ib]):
                raise RuntimeError(
                    f"{quad}/{rotulo}: y diverge entre os runs no mesmo idx "
                    f"— alvos diferentes na mesma celula; nenhum veredito "
                    f"emitido")
            pa, pb = da["p"][ia], db["p"][ib]
            dom_c = da["dom"][ia]
            comp = {"n_comum": int(len(comum))}
            for k, nome in enumerate(CLASSES):
                sel = dom_c == k
                if sel.sum() < 30:
                    continue
                dp = np.abs(pa[sel] - pb[sel])
                comp[nome] = {
                    "n": int(sel.sum()),
                    "max_dp_m": float(dp.max()),
                    "mean_dp_m": float(dp.mean()),
                    "frac_identica_bitwise": float((dp == 0.0).mean()),
                }

            dd = comp.get("dossel_denso")
            if dd is None:
                raise RuntimeError(f"{quad}/{rotulo}: sem dossel_denso no par — "
                                   f"populacao inesperada; ABORTA")
            if dd["max_dp_m"] == 0.0:
                raise RuntimeError(
                    f"T1 FALHOU em {quad}/{rotulo}: dossel_denso com p identico "
                    f"entre runs — join quebrado ou arquivos duplicados; "
                    f"nenhum veredito emitido")

            ref = comp["dossel_denso"]["mean_dp_m"]
            for nome in CLASSES:
                if nome in comp:
                    comp[nome]["razao_resposta_vs_dossel_denso"] = float(
                        comp[nome]["mean_dp_m"] / ref)

            for nome in CLASSES:
                if nome in comp and nome in da["mae_por_classe"] \
                        and nome in db["mae_por_classe"]:
                    ma = da["mae_por_classe"][nome]["mae"]
                    mb = db["mae_por_classe"][nome]["mae"]
                    comp[nome]["mae_run_a"] = ma
                    comp[nome]["mae_run_b"] = mb
                    comp[nome]["dif_rel_mae_entre_runs"] = float(
                        abs(ma - mb) / max(abs(ma), 1e-9))
            bloco["pares"][rotulo] = comp
            log(f"  par {rotulo}: " + " | ".join(
                f"{k} max_dp {v['max_dp_m']:.4g} frac_id {v['frac_identica_bitwise']:.3f}"
                for k, v in comp.items() if isinstance(v, dict)))

        veredito = {}
        for nome in ("agua", "solo_exposto"):
            ausentes = [r for r, c in bloco["pares"].items() if nome not in c]
            if ausentes:
                veredito[nome] = {"tiers": [TIER_SEM_PAR],
                                  "texto": ("classe ausente (n<30) nos pares: "
                                            + ", ".join(ausentes))}
                continue
            vs = [bloco["pares"][r][nome] for r in bloco["pares"]]
            if any("dif_rel_mae_entre_runs" not in v for v in vs):
                veredito[nome] = {"tiers": [TIER_SEM_MAE],
                                  "texto": ("a classe nao passou o piso n>=30 "
                                            "em algum run do par")}
                continue
            if all(v["frac_identica_bitwise"] == 1.0 for v in vs):
                veredito[nome] = {"tiers": [TIER_H1],
                                  "texto": ("DETERMINISTICO (H1): p bitwise "
                                            "identico entre sementes e entre "
                                            "familias")}
                continue
            tiers, textos = [], []
            if all(v["dif_rel_mae_entre_runs"] < TOL_REL_H2 for v in vs):
                tiers.append(TIER_H2)
                textos.append(
                    "H2: p nao identico mas MAE agregado coincide entre runs "
                    f"(dif rel < {TOL_REL_H2}) em todos os pares")
            if all(v["razao_resposta_vs_dossel_denso"] < LIMIAR_SUPRIMIDO
                   for v in vs):
                tiers.append(TIER_SUPRIMIDO)
                textos.append(
                    "SUPRIMIDO (post-hoc): resposta ao modelo <1% da de "
                    "dossel_denso em todos os pares")
            if not tiers:
                tiers, textos = [TIER_INDET], [
                    "INDETERMINADO: nenhum criterio fechou; julgar caso a caso"]
            veredito[nome] = {"tiers": tiers, "texto": "; ".join(textos)}
        bloco["veredito_quadrante"] = veredito
        resultado["quadrantes"][quad] = bloco
        del dados_runs, dom

    resultado["veredito"] = {}
    for nome in ("agua", "solo_exposto"):
        por_q = {q: resultado["quadrantes"][q]["veredito_quadrante"][nome]
                 for q in QUADS}
        tiers_q = {q: set(v["tiers"]) for q, v in por_q.items()}
        todos_h1 = all(TIER_H1 in t for t in tiers_q.values())
        todos_nao_diag = all((TIER_H1 in t) or (TIER_SUPRIMIDO in t)
                             for t in tiers_q.values())
        if todos_h1:
            rotulo, acionador = "NAO-DIAGNOSTICA_PRE_REGISTRADO", TIER_H1
        elif todos_nao_diag:
            rotulo, acionador = "NAO-DIAGNOSTICA_POR_TIER_POST_HOC", TIER_SUPRIMIDO
        else:
            rotulo, acionador = "VER_POR_QUADRANTE", None
        resultado["veredito"][nome] = {
            "veredito": rotulo,
            "tier_acionador": acionador,
            "por_quadrante": por_q,
            "unanime": len({tuple(sorted(t)) for t in tiers_q.values()}) == 1,
        }
    resultado["consequencia_paper"] = (
        "Este artefato diagnostica a INVARIANCIA (H1/H2/SUPRIMIDO) e nomeia "
        "o que NAO e o mecanismo. A frase citavel de nao-diagnosticidade de "
        "agua/solo_exposto NAO sai daqui: um veredito "
        "NAO-DIAGNOSTICA_POR_TIER_POST_HOC repousa num limiar escolhido com "
        "os dados na tela. Ela sai de auditar_predicao_nula (S6), com "
        "criterio fisico pre-registrado (MAE do modelo vs MAE do preditor "
        "nulo). A decomposicao por regime do paper ACDSA reporta "
        "dossel_denso x dossel_esparso e cita o S6 para a exclusao. Nenhuma "
        "atribuicao a porta de regime (refutada: ablacao.porta_regime = "
        "False nas runs auditadas).")

    PROV.gravar(RAIZ / a.saida, resultado, fontes_lidas=fontes,
                script=__file__)
    log(f"gravado: {a.saida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
