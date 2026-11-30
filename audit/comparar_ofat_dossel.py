"""Choice of the canopy penalty weight from a one-factor sweep, judged by admissibility and not by MAE.

Decides by the fraction of dense-canopy cells with Delta < 0 and the severity of the violation; the aggregate
skill may not drop more than 0.010 against weight 0 (guard rail declared before the sweep). Writes
comparar_ofat_dossel.json.
"""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
RESULTS = RAIZ / "results"
SAIDA = RAIZ / "comparar_ofat_dossel.json"
QUADS = ["Q1", "Q2", "Q3", "Q4"]
SEEDS = [42, 123, 7, 2024, 31]
PESOS = [0, 137, 549, 2196]
TOLERANCIA_SKILL = 0.010


def log(m=""):
    print(m, flush=True)


def _fam(d, *n):
    for x in n:
        if isinstance(d, dict) and x in d:
            return d[x]
    return {}


def main() -> int:
    dados, faltando = {}, []
    for p in PESOS:
        arq = RESULTS / f"ofat_dossel_pd{p}.json"
        if not arq.exists():
            faltando.append(p)
            continue
        d = json.loads(arq.read_text(encoding="utf-8"))
        dados[p] = {}
        for s in SEEDS:
            for k in d:
                if (k.startswith(f"amazonia_seed{s}_") and isinstance(d[k], dict)
                        and d[k].get("reserva_uniao")):
                    dados[p][s] = d[k]
    if faltando:
        log(f"  pesos sem resultado: {faltando}")
    if not dados:
        log("  nada a comparar")
        return 1

    out = {"pesos": sorted(dados), "sementes": SEEDS,
           "tolerancia_skill": TOLERANCIA_SKILL,
           "criterio": "decide por frac_neg_no_dossel e severidade; guarda-corpo de "
                       "skill; pocos e slope observados",
           "por_peso": {}}

    def med(p, f):
        xs = [f(dados[p][s]) for s in dados[p]]
        xs = [x for x in xs if x is not None]
        return (st.mean(xs), st.stdev(xs) if len(xs) > 1 else None) if xs else (None, None)

    def rxq(r, q, fam, campo):
        return _fam((r.get("G_raiox") or {}).get(q, {}), fam).get(campo)

    def fdossel(r, q, campo):
        return ((r.get("G_raiox") or {}).get(q, {}).get("F_dossel") or {}).get(campo)

    log("=" * 78)
    log("SKILL AGREGADO (guarda-corpo) e VIOLACAO SOB DOSSEL (criterio)")
    log("=" * 78)
    log(f"  {'peso':>6s}{'skill':>10s}{'dp':>8s}{'d vs p0':>9s}"
        + "".join(f"{'negD ' + q:>10s}" for q in QUADS))
    base_skill = None
    for p in sorted(dados):
        m, dp = med(p, lambda r: r["reserva_uniao"]["skill_media_ponderada_por_n"])
        if base_skill is None:
            base_skill = m
        linha = (f"  {p:>6d}{m:>+10.4f}"
                 + (f"{dp:>8.4f}" if dp else f"{'-':>8s}")
                 + f"{m - base_skill:>+9.4f}")
        neg = {}
        for q in QUADS:
            v, _ = med(p, lambda r, q=q: fdossel(r, q, "frac_neg_no_dossel"))
            neg[q] = v
            linha += f"{100*v:>9.2f}%" if v is not None else f"{'-':>10s}"
        log(linha)
        out["por_peso"][str(p)] = {
            "skill": m, "skill_dp": dp, "skill_delta_vs_p0": m - base_skill,
            "frac_neg_no_dossel": neg,
            "dentro_do_guarda_corpo": (m - base_skill) > -TOLERANCIA_SKILL}

    log(f"\n  SEVERIDADE da violacao — fracao das violacoes acima de 10 cm e de 1 m")
    log(f"  {'peso':>6s}" + "".join(f"{q + ' >10cm':>12s}{q + ' >1m':>10s}"
                                    for q in QUADS))
    for p in sorted(dados):
        linha = f"  {p:>6d}"
        sev = {}
        for q in QUADS:
            a, _ = med(p, lambda r, q=q: fdossel(r, q, "frac_violacoes_acima_10cm"))
            b, _ = med(p, lambda r, q=q: fdossel(r, q, "frac_violacoes_acima_1m"))
            sev[q] = {"acima_10cm": a, "acima_1m": b}
            linha += (f"{100*a:>11.2f}%" if a is not None else f"{'-':>12s}")
            linha += (f"{100*b:>9.2f}%" if b is not None else f"{'-':>10s}")
        log(linha)
        out["por_peso"][str(p)]["severidade"] = sev

    for titulo, fam, campo, fmt in (
            ("POCOS POR KM2 (observado)", "E_admissibilidade", "pocos_por_km2", "{:>10.1f}"),
            ("SLOPE p99,9 (observado)", "E_admissibilidade", "slope_p99_9_graus",
             "{:>10.2f}"),
            ("MAE DECLIVIDADE vs LiDAR", "D_derivadas_vs_lidar", "mae_graus",
             "{:>10.3f}")):
        log(f"\n  {titulo}")
        log(f"  {'peso':>6s}" + "".join(f"{q:>10s}" for q in QUADS))
        for p in sorted(dados):
            linha = f"  {p:>6d}"
            vals = {}
            for q in QUADS:
                v, _ = med(p, lambda r, q=q, f=fam, c=campo: rxq(r, q, f, c))
                vals[q] = v
                linha += fmt.format(v) if v is not None else f"{'-':>10s}"
            log(linha)
            out["por_peso"][str(p)][campo] = vals

    def severa(p):
        xs = [out["por_peso"][str(p)]["severidade"][q]["acima_1m"] for q in QUADS
              if out["por_peso"][str(p)]["severidade"][q]["acima_1m"] is not None]
        return max(xs) if xs else None

    cand = [p for p in sorted(dados)
            if out["por_peso"][str(p)]["dentro_do_guarda_corpo"]
            and severa(p) is not None and severa(p) < 0.01]
    out["recomendacao"] = {
        "peso": cand[0] if cand else None,
        "regra": "menor peso com <1% das violacoes acima de 1 m e skill dentro da "
                 "tolerancia de 0,010 contra o peso 0",
        "candidatos": cand,
        "severidade_maxima_por_peso": {str(p): severa(p) for p in sorted(dados)}}
    log("\n" + "=" * 78)
    if cand:
        log(f"  RECOMENDADO: peso {cand[0]} — menor que zera a violacao severa dentro "
            f"do guarda-corpo")
    else:
        log("  NENHUM peso satisfaz os dois criterios. Ler a tabela antes de escolher: "
            "ou a violacao severa nao cede, ou ceder custa skill acima da tolerancia.")

    SAIDA.write_text(json.dumps(out, indent=2, ensure_ascii=False, default=float),
                     encoding="utf-8")
    log(f"  -> {SAIDA.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
