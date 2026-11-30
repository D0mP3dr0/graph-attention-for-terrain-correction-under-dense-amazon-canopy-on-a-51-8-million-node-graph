"""Judgement of the smoothness-weight sweep by admissibility and by the created/removed sink decomposition.

Same protocol as comparar_ofat_dossel.py, criterion declared before: decide by the created sinks deeper than
2 m, with the skill guard rail of 0.010 against the zero point. Sinks come from poco_herdado_ou_criado.py.
The fine sweep of the paper was run with
  --pontos 0:ofat_boost_ba4.json:ampliacao_ba4 0.25:ofat_suavfina_b4s025.json:ampliacao_b4s025 ...
  --poco poco_suavidade_fina_ba4.json
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent
RESULTS = RAIZ / "results"
SAIDA = RAIZ / "comparar_ofat_suavidade.json"
QUADS = ["Q1", "Q2", "Q3", "Q4"]
SEEDS = [42, 123, 7, 2024, 31]
PONTOS = {0: ("ofat_dossel_pd137.json", "ampliacao_pd137"),
          1: ("ofat_suavidade_sv1.json", "ampliacao_sv1"),
          4: ("ofat_suavidade_sv4.json", "ampliacao_sv4"),
          16: ("ofat_suavidade_sv16.json", "ampliacao_sv16")}
TOL_SKILL = 0.010


def log(m=""):
    print(m, flush=True)


def main() -> int:
    global PONTOS, SAIDA
    ap = argparse.ArgumentParser()
    ap.add_argument("--pontos", nargs="*", default=None,
                    help="peso:arquivo_results:modo — o menor peso e o ponto zero")
    ap.add_argument("--poco", default="poco_herdado_ou_criado.json")
    ap.add_argument("--saida", default=None)
    a = ap.parse_args()
    if a.pontos:
        PONTOS = {}
        for e in a.pontos:
            p, arq, modo = e.split(":")
            PONTOS[float(p)] = (arq, modo)
    if a.saida:
        SAIDA = RAIZ / a.saida
    dados = {}
    for p, (arq, _) in PONTOS.items():
        f = RESULTS / arq
        if not f.exists():
            log(f"  AUSENTE: {arq}")
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        dados[p] = [v for k, v in d.items()
                    if isinstance(v, dict) and v.get("reserva_uniao")]
    if not dados:
        return 1

    poco = {}
    fp = RAIZ / a.poco
    if fp.exists():
        pj = json.loads(fp.read_text(encoding="utf-8"))
        poco = pj.get("resumo_por_braco", {})
        prof = pj.get("profundidade_criados", {})
    else:
        prof = {}

    out = {"tolerancia_skill": TOL_SKILL, "por_peso": {}}
    log("=" * 78)
    log("OFAT DA SUAVIDADE — skill (guarda-corpo), poços criados e cauda >2 m (decidem)")
    log("=" * 78)
    log(f"  {'peso':>5s}{'skill':>10s}{'dp':>8s}{'d vs p0':>9s}"
        f"{'criados/quad':>14s}{'criados >2m':>13s}{'negD dossel Q3':>16s}")
    base = None
    for p in sorted(dados):
        sk = [v["reserva_uniao"]["skill_media_ponderada_por_n"] for v in dados[p]]
        m, dp = st.mean(sk), (st.stdev(sk) if len(sk) > 1 else None)
        if base is None:
            base = m
        modo = PONTOS[p][1]
        criados = c2m = None
        if modo in poco:
            criados = float(np.mean([poco[modo][q]["criados"] for q in QUADS
                                     if q in poco[modo]]))
            if modo in prof:
                c2m = float(np.sum([poco[modo][q]["criados"]
                                    * prof[modo][q]["frac_acima_2m"]
                                    for q in QUADS if q in prof[modo]]))
        neg = [((v.get("G_raiox") or {}).get("Q3", {}).get("F_dossel") or {})
               .get("frac_neg_no_dossel") for v in dados[p]]
        neg = [x for x in neg if x is not None]
        nq3 = float(np.mean(neg)) if neg else None
        out["por_peso"][str(p)] = {
            "skill": m, "skill_dp": dp, "skill_delta_vs_p0": m - base,
            "dentro_guarda_corpo": (m - base) > -TOL_SKILL,
            "criados_media_quad": criados, "criados_2m_soma": c2m,
            "frac_neg_dossel_q3": nq3}
        log(f"  {p:>5g}{m:>+10.4f}{(dp or 0):>8.4f}{m-base:>+9.4f}"
            f"{(criados if criados is not None else float('nan')):>14,.0f}"
            f"{(c2m if c2m is not None else float('nan')):>13,.0f}"
            f"{(100*nq3 if nq3 is not None else float('nan')):>15.2f}%")

    p0 = str(sorted(dados)[0])
    ref = out["por_peso"].get(p0, {}).get("criados_2m_soma")
    cand = [p for p in sorted(dados) if p > 0
            and out["por_peso"][str(p)]["dentro_guarda_corpo"]
            and out["por_peso"][str(p)].get("criados_2m_soma") is not None
            and ref and out["por_peso"][str(p)]["criados_2m_soma"] < 0.5 * ref]
    out["recomendacao"] = {
        "regra": "menor peso que corta os criados >2m pela metade dentro do "
                 "guarda-corpo de skill",
        "peso": cand[0] if cand else None, "candidatos": cand}
    log("\n  " + ("RECOMENDADO: peso %s" % cand[0] if cand
                  else "NENHUM peso satisfaz a regra — ler a tabela"))
    SAIDA.write_text(json.dumps(out, indent=2, ensure_ascii=False, default=float),
                     encoding="utf-8")
    log(f"  -> {SAIDA.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
