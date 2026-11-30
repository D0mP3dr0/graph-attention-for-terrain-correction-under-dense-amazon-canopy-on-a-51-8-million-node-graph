"""Single-cell D8 sinks deeper than 2 m created by the correction at the four smoothness weights of Table I.

Per seed: sum over the four quadrants of created sinks times the fraction deeper than 2 m, from the poco_*.json
records; reports the mean over 5 seeds, the cut against lambda = 0, the paired skill drop, and applies the
declared rule of comparar_ofat_suavidade.py (which had no solution). Writes auditar_pocos_lambda.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))
import proveniencia as PROV  # noqa: E402

QUADS = ["Q1", "Q2", "Q3", "Q4"]
SEEDS = [7, 31, 42, 123, 2024]
TOL_SKILL = 0.010
BRUTOS = {"fina": RAIZ / "poco_suavidade_fina_ba4.json", "s035": RAIZ / "poco_ponto_s035.json"}
REGISTRADOS = [RAIZ / "comparar_ponto_s035.json", RAIZ / "comparar_suavidade_fina_ba4.json"]
REGRA_ORIGINAL = RAIZ / "comparar_ofat_suavidade.py"
PESOS = {0.0: ("fina", "ampliacao_ba4", "results/ofat_boost_ba4.json", "ba4"),
         0.25: ("fina", "ampliacao_b4s025", "results/ofat_suavfina_b4s025.json", "b4s025"),
         0.35: ("s035", "ampliacao_b4s035", "results/ofat_suavfina_b4s035.json", "b4s035"),
         0.5: ("fina", "ampliacao_b4s05", "results/ofat_suavfina_b4s05.json", "b4s05")}


def produto_das_medias(bruto: dict, braco: str) -> float:
    r, p = bruto["resumo_por_braco"][braco], bruto["profundidade_criados"][braco]
    return float(sum(r[q]["criados"] * p[q]["frac_acima_2m"] for q in QUADS))


def por_semente(bruto: dict, braco: str) -> np.ndarray:
    c = bruto["corridas"]
    return np.array([sum(c[f"{braco}_seed{s}"][q]["criados"]
                         * c[f"{braco}_seed{s}"][q]["prof_criados_no_modelo"]["total"]["frac_acima_2m"]
                         for q in QUADS) for s in SEEDS])


def skill_por_semente(arq: str, modo: str) -> np.ndarray:
    d = json.loads((RAIZ / arq).read_text(encoding="utf-8"))
    return np.array([d[f"amazonia_seed{s}_gatv2_2_semobs_ampliacao_{modo}_v23"]["reserva_uniao"]
                     ["skill_media_ponderada_por_n"] for s in SEEDS])


def ic95(x: np.ndarray) -> list:
    return list(stats.t.interval(0.95, x.size - 1, x.mean(), stats.sem(x)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", default="auditar_pocos_lambda.json")
    a = ap.parse_args()
    if "TOL_SKILL = 0.010" not in REGRA_ORIGINAL.read_text(encoding="utf-8"):
        raise RuntimeError("guarda-corpo de skill da regra original nao encontrado")
    b = {k: json.loads(p.read_text(encoding="utf-8")) for k, p in BRUTOS.items()}
    if abs(produto_das_medias(b["fina"], "ampliacao_ba4") - produto_das_medias(b["s035"], "ampliacao_ba4")) > 1e-6:
        raise RuntimeError("GUARDA: lambda 0 difere entre brutos")

    prod = {lam: produto_das_medias(b[k], braco) for lam, (k, braco, _, _) in PESOS.items()}
    reg = {}
    for p in REGISTRADOS:
        for k, v in json.loads(p.read_text(encoding="utf-8"))["por_peso"].items():
            reg.setdefault(float(k), v["criados_2m_soma"])
    for lam, v in prod.items():
        if abs(reg[lam] - v) > 1e-6:
            raise RuntimeError(f"GUARDA: lambda {lam}: {v} != registrado {reg[lam]}")

    sem = {lam: por_semente(b[k], braco) for lam, (k, braco, _, _) in PESOS.items()}
    sk = {lam: skill_por_semente(arq, modo) for lam, (_, _, arq, modo) in PESOS.items()}
    linhas = {}
    for lam in PESOS:
        corte = 1 - sem[lam] / sem[0.0]
        queda = sk[0.0] - sk[lam]
        linhas[str(lam)] = {
            "sumidouros_2m_media_sementes": float(sem[lam].mean()),
            "sumidouros_2m_produto_das_medias": prod[lam],
            "sumidouros_2m_por_semente": dict(zip(map(str, SEEDS), sem[lam].tolist())),
            "corte_vs_lambda0_media_sementes": float(corte.mean()) if lam else 0.0,
            "corte_vs_lambda0_produto_das_medias": 1 - prod[lam] / prod[0.0],
            "corte_por_semente": dict(zip(map(str, SEEDS), corte.tolist())),
            "n_sementes_corte_ge_50pct": int((corte >= 0.5).sum()),
            "skill_media": float(sk[lam].mean()),
            "queda_skill_vs_lambda0_media": float(queda.mean()),
            "queda_skill_vs_lambda0_ic95_pareado": ic95(queda) if lam else [0.0, 0.0],
            "dentro_do_guarda_corpo_skill": bool(queda.mean() <= TOL_SKILL),
        }
    cand = [lam for lam in PESOS if lam > 0 and linhas[str(lam)]["corte_vs_lambda0_produto_das_medias"] >= 0.5
            and linhas[str(lam)]["dentro_do_guarda_corpo_skill"]]
    peso_regra = min(cand) if cand else None
    registrado = json.loads(REGISTRADOS[0].read_text(encoding="utf-8"))["recomendacao"]["peso"]
    if peso_regra != registrado:
        raise RuntimeError(f"GUARDA: regra literal deu {peso_regra}, comparar_ponto_s035 registrou {registrado}")

    PROV.gravar(RAIZ / a.saida, {
        "pergunta": "Quantos sumidouros D8 > 2 m a correcao cria em cada peso de suavidade (grafo, x1), e o que a "
                    "regra declarada escolhe?",
        "unidade": ("sumidouros D8 de uma celula criados pela correcao, profundidade (min dos 8 vizinhos - z) > 2 m, "
                    "soma dos 4 quadrantes; media das 5 sementes"),
        "por_peso": linhas,
        "regra_declarada": {"texto": ("menor peso que corta os sumidouros criados > 2 m pela metade com perda de "
                                      f"skill na reserva <= {TOL_SKILL}"),
                            "fonte": "comparar_ofat_suavidade.py:116-128 (09/08/2026)",
                            "peso_escolhido": peso_regra,
                            "veredito": "sem solucao" if peso_regra is None else "com solucao"},
        "decisao_adotada": {"peso": 0.35,
                            "como": ("interpolado depois de ver 0,25 e 0,5; menor peso testado que corta pela "
                                     "metade, aceitando perda de skill acima do guarda-corpo"),
                            "fonte": "lancar_ponto_s035.cmd; comparar_ponto_s035.json (recomendacao.peso = null)"},
    }, fontes_lidas=list(BRUTOS.values()) + REGISTRADOS + [REGRA_ORIGINAL]
       + [RAIZ / v[2] for v in PESOS.values()], script=__file__)
    for lam, r in linhas.items():
        print(f"  lambda {lam:<4}: {r['sumidouros_2m_media_sementes']:,.0f} (produto {r['sumidouros_2m_produto_das_medias']:,.0f})"
              f"  corte {100 * r['corte_vs_lambda0_media_sementes']:.1f}% [{r['n_sementes_corte_ge_50pct']}/5 >= 50%]"
              f"  queda skill {r['queda_skill_vs_lambda0_media']:.4f} IC95 [{r['queda_skill_vs_lambda0_ic95_pareado'][0]:.4f}, "
              f"{r['queda_skill_vs_lambda0_ic95_pareado'][1]:.4f}]")
    print(f"  regra declarada -> {peso_regra}  (adotado: 0.35 por decisao)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
