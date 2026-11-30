"""Two one-sided tests (TOST) for the graph - MLP contrast of the adopted recipe.

Confirmatory: aggregate reserve skill, seed-paired, margin +-0.010 of skill, the skill tolerance of the lambda rule
(TOL_SKILL in comparar_ofat_suavidade.py, fixed before the comparison; the script checks it is written there);
equivalence iff the 90% CI lies within the margin. Descriptive: 90% CI of the per-class MAE contrast (dense and
sparse canopy). No retraining. Writes auditar_equivalencia_tost.json.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import json
import numpy as np
from scipy import stats

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))
import proveniencia as PROV  # noqa: E402

FONTE_CLASSES = RAIZ / "auditar_regime_reserva.json"
FONTE_SKILL = RAIZ / "auditar_tradeoff_suavidade_x1.json"
PRE_REGISTRO = RAIZ / "comparar_ofat_suavidade.py"
CLASSES = ("dossel_denso", "dossel_esparso")
LAMBDA_ADOTADO = 0.35
MARGEM_PRE_SKILL = 0.010
ALFA = 0.05
MARGENS_REF_M = (0.05, 0.10)


def tost(d: np.ndarray, margem: float) -> dict:
    n = d.size
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
    p_inf = 1.0 - stats.t.cdf((m + margem) / se, n - 1)
    p_sup = stats.t.cdf((m - margem) / se, n - 1)
    p = max(p_inf, p_sup)
    return {"margem": margem, "p_inferior": float(p_inf), "p_superior": float(p_sup),
            "p_tost": float(p), "equivalente_a_alfa_005": bool(p < ALFA)}


def resumo(d: np.ndarray) -> dict:
    n = d.size
    media, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(n))
    t90, t95 = stats.t.ppf(1 - ALFA, n - 1), stats.t.ppf(1 - ALFA / 2, n - 1)
    return {"n": n, "media": media, "ep": se,
            "ic90": [media - t90 * se, media + t90 * se], "ic95": [media - t95 * se, media + t95 * se]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", default="auditar_equivalencia_tost.json")
    a = ap.parse_args()

    if "TOL_SKILL = 0.010" not in PRE_REGISTRO.read_text(encoding="utf-8"):
        raise RuntimeError("TOL_SKILL = 0.010 nao encontrado em comparar_ofat_suavidade.py")

    pts = {p["familia"]: p for p in json.loads(FONTE_SKILL.read_text(encoding="utf-8"))["pontos"]
           if p["teto"] == "x1" and float(p["lambda"]) == LAMBDA_ADOTADO}
    g, m = pts["gatv2"], pts["mlp"]
    if g["sementes"] != m["sementes"]:
        raise RuntimeError("sementes diferentes entre familias no ponto adotado")
    d_skill = np.array(g["skill_por_semente"]) - np.array(m["skill_por_semente"])
    confirmatorio = {
        "contraste": "skill grafo - skill MLP, pareado por semente, uniao das reservas",
        "configuracao": f"lambda = {LAMBDA_ADOTADO}, teto x1", "sementes": g["sementes"],
        "diferencas_por_semente": dict(zip(map(str, g["sementes"]), d_skill.tolist())),
        **resumo(d_skill),
        "margem_fixada_antes_skill": MARGEM_PRE_SKILL,
        "fonte_da_margem": f"{PRE_REGISTRO.name}: TOL_SKILL, tolerancia de skill da regra do lambda (commit de 09/08/2026)",
        "tost": tost(d_skill, MARGEM_PRE_SKILL),
    }

    fonte = json.loads(FONTE_CLASSES.read_text(encoding="utf-8"))
    classes = {}
    for cl in CLASSES:
        b = fonte["classes_diagnosticas"][cl]
        gm, mm = b["mae_uniao_gatv2"]["por_semente"], b["mae_uniao_mlp"]["por_semente"]
        sementes = sorted(gm, key=int)
        if sementes != sorted(mm, key=int):
            raise RuntimeError(f"{cl}: sementes diferentes entre familias")
        d = np.array([gm[s] - mm[s] for s in sementes])
        r = resumo(d)
        carimbado = b["contraste_pareado_gatv2_menos_mlp_m"]
        if abs(carimbado["media"] - r["media"]) > 1e-9 or any(
                abs(x - y) > 1e-9 for x, y in zip(carimbado["ic95"], r["ic95"])):
            raise RuntimeError(f"{cl}: contraste nao reproduz a fonte")
        margem_min = float(max(abs(r["ic90"][0]), abs(r["ic90"][1])))
        mae_g = float(b["mae_uniao_gatv2"]["media"])
        classes[cl] = {
            "n_nos_uniao": b["n_nos_uniao"], "sementes": sementes,
            "diferencas_por_semente_m": dict(zip(sementes, d.tolist())),
            **{f"{k}_m" if k not in ("n",) else k: v for k, v in r.items()},
            "limite_superior_ic90_m": r["ic90"][1],
            "menor_margem_sustentada_m": margem_min,
            "menor_margem_sustentada_pct_mae_grafo": 100.0 * margem_min / mae_g,
            "mae_grafo_m": mae_g,
            "tost_margens_referencia_m": [tost(d, mg) for mg in MARGENS_REF_M],
            "natureza": "descritivo: resolucao do IC 90%, nao criterio de equivalencia",
        }

    PROV.gravar(RAIZ / a.saida, {
        "pergunta": "O grafo e equivalente ao controle pontual na receita adotada, e com que resolucao por classe?",
        "metodo": ("TOST com t de Student, n-1 = 4 g.l., alfa = 0,05; equivalencia a margem delta sse o IC 90% "
                   "do contraste pareado esta contido em (-delta, +delta); unidade de inferencia = semente, "
                   "condicional as reservas fixas desta regiao"),
        "confirmatorio_skill": confirmatorio,
        "descritivo_por_classe": classes,
    }, fontes_lidas=[FONTE_SKILL, FONTE_CLASSES, PRE_REGISTRO], script=__file__)

    c = confirmatorio
    print(f"skill: media {c['media']:+.5f}  IC90 [{c['ic90'][0]:+.5f}, {c['ic90'][1]:+.5f}]  "
          f"margem fixada antes {MARGEM_PRE_SKILL}  p_TOST {c['tost']['p_tost']:.4f}  "
          f"-> {'EQUIVALENTE' if c['tost']['equivalente_a_alfa_005'] else 'nao equivalente'}")
    for cl, r in classes.items():
        print(f"{cl}: media {r['media_m']:+.4f} m  IC90 [{r['ic90_m'][0]:+.4f}, {r['ic90_m'][1]:+.4f}]  "
              f"menor margem {r['menor_margem_sustentada_m']:.4f} m ({r['menor_margem_sustentada_pct_mae_grafo']:.2f}%)  "
              + "  ".join(f"p({t['margem']:.2f} m)={t['p_tost']:.4f}" for t in r["tost_margens_referencia_m"]))


if __name__ == "__main__":
    main()
