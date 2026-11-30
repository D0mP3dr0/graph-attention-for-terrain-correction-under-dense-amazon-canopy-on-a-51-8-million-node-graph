"""Single-cell D8 sinks of a corrected surface, split into removed, kept and created relative to the input DSM.

A sink is a cell with no strictly lower neighbour among its 8 neighbours; depth = minimum of the neighbours - z.
Only created sinks are new artifacts of the correction. Reads the dense corrected surfaces (superficies/) and the
water mask; writes poco_*.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))

SUP = RAIZ / "superficies"
LATDIR = Path("DATA_ROOT/SATELITES/laterais")
SAIDA = RAIZ / "poco_herdado_ou_criado.json"
QUADS = ["Q1", "Q2", "Q3", "Q4"]
N = 3600
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODOS = ["ampliacao", "ampliacao_blocado", "transferencia", "isolado"]
SEEDS = [42, 123, 7, 2024, 31]
AGUA_MIN = 5.0


def log(m=""):
    print(m, flush=True)


def profundidade(z: torch.Tensor) -> torch.Tensor:
    nucleo = z[1:-1, 1:-1]
    menor = None
    for dl in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dl == 0 and dc == 0:
                continue
            viz = z[1 + dl:N - 1 + dl, 1 + dc:N - 1 + dc]
            menor = viz if menor is None else torch.minimum(menor, viz)
    return menor - nucleo


def _perfil_prof(p: torch.Tensor, m: torch.Tensor, agua) -> dict:
    if int(m.sum()) == 0:
        return {}
    def _q(v):
        if v.numel() == 0:
            return None
        qs = torch.quantile(v.float(),
                            torch.tensor([0.5, 0.9, 0.99], device=v.device))
        return {"n": int(v.numel()),
                "mediana_m": round(float(qs[0]), 4),
                "p90_m": round(float(qs[1]), 4),
                "p99_m": round(float(qs[2]), 4),
                "frac_acima_0m5": round(float((v > 0.5).float().mean()), 5),
                "frac_acima_2m": round(float((v > 2.0).float().mean()), 5)}
    def _amostra(v, teto=8_000_000):
        return v if v.numel() <= teto else v[::(v.numel() // teto + 1)]
    r = {"total": _q(_amostra(p[m]))}
    if agua is not None:
        r["em_agua"] = _q(_amostra(p[m & agua]))
        r["fora_de_agua"] = _q(_amostra(p[m & (~agua)]))
    return r


def mascara_poco(z: torch.Tensor) -> torch.Tensor:
    nucleo = z[1:-1, 1:-1]
    menor = torch.zeros_like(nucleo, dtype=torch.bool)
    for dl in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dl == 0 and dc == 0:
                continue
            viz = z[1 + dl:N - 1 + dl, 1 + dc:N - 1 + dc]
            menor |= viz < nucleo
    return ~menor


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bioma", default="amazonia")
    ap.add_argument("--modos", nargs="*", default=MODOS)
    ap.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    ap.add_argument("--quads", nargs="*", default=QUADS)
    ap.add_argument("--saida", default=None,
                    help="arquivo de saida; o padrao sobrescreve o JSON canonico — "
                         "varreduras paralelas devem nomear o seu")
    a = ap.parse_args()
    saida = Path(a.saida) if a.saida else SAIDA

    log(f"  dispositivo: {DEV}")
    from grade_v23 import CELULA_M
    area_km2 = (N * CELULA_M / 1000.0) ** 2
    out = {"bioma": a.bioma, "area_km2": round(area_km2, 1),
           "agua_min_occurrence": AGUA_MIN, "dispositivo": str(DEV),
           "cru": {}, "corridas": {}}
    t0 = time.time()

    for q in a.quads:
        dsm = np.load(LATDIR / f"glo30_{a.bioma}_{q}.npz")["DEM"].astype(np.float32)
        zc = torch.from_numpy(dsm.reshape(N, N)).to(DEV)
        poco_cru = mascara_poco(zc)
        prof_cru = profundidade(zc)

        pa = LATDIR / f"agua_jrc_{a.bioma}_{q}.npz"
        agua = None
        if pa.exists():
            za = np.load(pa)
            banda = "occurrence" if "occurrence" in za.files else za.files[0]
            oc = za[banda].astype(np.float32).reshape(N, N)
            za.close()
            sem_obs = oc <= -100
            agua = torch.from_numpy((oc >= AGUA_MIN) & (~sem_obs)).to(DEV)[1:-1, 1:-1]
            frac_sem_obs = float(sem_obs.mean())
        else:
            frac_sem_obs = None

        n_cru = int(poco_cru.sum())
        out["cru"][q] = {
            "pocos": n_cru, "pocos_por_km2": round(n_cru / area_km2, 4),
            "frac_agua_na_caixa": (float(agua.float().mean()) if agua is not None
                                   else None),
            "frac_sem_observacao_agua": frac_sem_obs,
            "frac_pocos_do_cru_sobre_agua": (float(agua[poco_cru].float().mean())
                                             if agua is not None and n_cru else None)}
        log(f"  {q}: cru {n_cru:,} poços ({n_cru/area_km2:.2f}/km2)"
            + (f" | agua {100*out['cru'][q]['frac_agua_na_caixa']:.2f}% da caixa, "
               f"{100*out['cru'][q]['frac_pocos_do_cru_sobre_agua']:.2f}% dos poços"
               if agua is not None else ""))

        for modo in a.modos:
            for s in a.seeds:
                p = SUP / f"delta_{a.bioma}_{modo}_seed{s}.npz"
                if not p.exists():
                    continue
                z = np.load(p)
                if q not in z.files:
                    z.close()
                    continue
                delta = z[q]
                z.close()
                zz = torch.from_numpy((dsm - delta).reshape(N, N)).to(DEV)
                poco_mod = mascara_poco(zz)

                removido = poco_cru & (~poco_mod)
                mantido = poco_cru & poco_mod
                criado = (~poco_cru) & poco_mod
                n_rem, n_man, n_cri = (int(removido.sum()), int(mantido.sum()),
                                       int(criado.sum()))
                r = {"pocos_total": n_man + n_cri,
                     "pocos_por_km2": round((n_man + n_cri) / area_km2, 4),
                     "removidos": n_rem, "mantidos": n_man, "criados": n_cri,
                     "frac_do_cru_removida": round(n_rem / max(n_cru, 1), 5),
                     "frac_dos_finais_que_e_criada":
                         round(n_cri / max(n_man + n_cri, 1), 5)}
                if agua is not None:
                    fa = float(agua.float().mean())
                    for nome, m in (("criados", criado), ("mantidos", mantido),
                                    ("removidos", removido)):
                        nn = int(m.sum())
                        if nn == 0:
                            continue
                        sobre = float(agua[m].float().mean())
                        r[f"frac_{nome}_sobre_agua"] = round(sobre, 5)
                        r[f"enriq_{nome}_em_agua"] = round(sobre / max(fa, 1e-9), 3)

                prof_mod = profundidade(zz)
                r["prof_removidos_no_cru"] = _perfil_prof(prof_cru, removido, agua)
                r["prof_mantidos_no_cru"] = _perfil_prof(prof_cru, mantido, agua)
                r["prof_criados_no_modelo"] = _perfil_prof(prof_mod, criado, agua)
                del prof_mod
                out["corridas"].setdefault(f"{modo}_seed{s}", {})[q] = r
                del zz, poco_mod, removido, mantido, criado, delta
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        del dsm, zc, poco_cru, prof_cru, agua
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    log("\n  DECOMPOSICAO DOS POÇOS (media entre sementes)")
    log("  enriq = fracao sobre agua / fracao de agua na caixa. 1,0 = cai onde calharia")
    log("  por acaso (nao e agua); muito acima de 1 = e corpo d'agua, logo RELEVO.")
    log(f"  {'braco':20s}{'quad':5s}{'removido':>10s}{'mantidos':>10s}{'criados':>9s}"
        f"{'%fin criado':>12s}{'enriq remov':>12s}{'enriq mant':>11s}{'enriq criad':>12s}")
    resumo = {}
    campos = ("frac_do_cru_removida", "mantidos", "criados",
              "frac_dos_finais_que_e_criada", "enriq_removidos_em_agua",
              "enriq_mantidos_em_agua", "enriq_criados_em_agua")
    for modo in a.modos:
        for q in a.quads:
            vs = [out["corridas"][f"{modo}_seed{s}"][q] for s in a.seeds
                  if f"{modo}_seed{s}" in out["corridas"]
                  and q in out["corridas"][f"{modo}_seed{s}"]]
            if not vs:
                continue
            m = {k: float(np.mean([v[k] for v in vs if k in v]))
                 for k in campos if any(k in v for v in vs)}
            resumo.setdefault(modo, {})[q] = m
            nan = float("nan")
            log(f"  {modo:20s}{q:5s}{100*m['frac_do_cru_removida']:>9.1f}%"
                f"{m['mantidos']:>10,.0f}{m['criados']:>9,.0f}"
                f"{100*m['frac_dos_finais_que_e_criada']:>11.1f}%"
                f"{m.get('enriq_removidos_em_agua', nan):>12.2f}"
                f"{m.get('enriq_mantidos_em_agua', nan):>11.2f}"
                f"{m.get('enriq_criados_em_agua', nan):>12.2f}")
    out["resumo_por_braco"] = resumo

    log("\n  QUEM REMOVE MAIS, E O QUE REMOVE (media dos quadrantes)")
    log(f"  {'braco':20s}{'% do cru removido':>19s}{'enriq do removido em agua':>27s}")
    for modo in a.modos:
        if modo not in resumo:
            continue
        rs = [resumo[modo][q]["frac_do_cru_removida"] for q in resumo[modo]]
        es = [resumo[modo][q].get("enriq_removidos_em_agua") for q in resumo[modo]]
        es = [e for e in es if e is not None]
        log(f"  {modo:20s}{100*float(np.mean(rs)):>18.1f}%"
            f"{(float(np.mean(es)) if es else float('nan')):>27.2f}")
    log("  Enriquecimento alto no REMOVIDO nao decide nada sozinho: ver a profundidade.")

    log("\n  PROFUNDIDADE DOS POÇOS REMOVIDOS, no DEM cru (media entre sementes)")
    log("  'acima de 0,5 m' = depressao geomorfologica; abaixo = ruido do sensor.")
    log(f"  {'braco':20s}{'quad':5s}{'mediana':>10s}{'p90':>9s}"
        f"{'>0,5m tot':>11s}{'>0,5m agua':>12s}{'>0,5m seco':>12s}{'>2m tot':>10s}")
    prof_res = {}
    for modo in a.modos:
        for q in a.quads:
            vs = [out["corridas"][f"{modo}_seed{s}"][q] for s in a.seeds
                  if f"{modo}_seed{s}" in out["corridas"]
                  and q in out["corridas"][f"{modo}_seed{s}"]]
            vs = [v.get("prof_removidos_no_cru") for v in vs]
            vs = [v for v in vs if v and v.get("total")]
            if not vs:
                continue

            def mm(grupo, campo):
                xs = [v[grupo][campo] for v in vs
                      if v.get(grupo) and v[grupo].get(campo) is not None]
                return float(np.mean(xs)) if xs else float("nan")

            m = {"mediana_m": mm("total", "mediana_m"), "p90_m": mm("total", "p90_m"),
                 "frac_acima_0m5": mm("total", "frac_acima_0m5"),
                 "frac_acima_0m5_agua": mm("em_agua", "frac_acima_0m5"),
                 "frac_acima_0m5_seco": mm("fora_de_agua", "frac_acima_0m5"),
                 "frac_acima_2m": mm("total", "frac_acima_2m")}
            prof_res.setdefault(modo, {})[q] = m
            log(f"  {modo:20s}{q:5s}{m['mediana_m']:>10.3f}{m['p90_m']:>9.3f}"
                f"{100*m['frac_acima_0m5']:>10.1f}%{100*m['frac_acima_0m5_agua']:>11.1f}%"
                f"{100*m['frac_acima_0m5_seco']:>11.1f}%{100*m['frac_acima_2m']:>9.2f}%")
    out["profundidade_removidos"] = prof_res

    log("\n  PROFUNDIDADE DOS POÇOS CRIADOS, na superficie do modelo")
    prof_cri = {}
    for modo in a.modos:
        for q in a.quads:
            vs = [out["corridas"][f"{modo}_seed{s}"][q] for s in a.seeds
                  if f"{modo}_seed{s}" in out["corridas"]
                  and q in out["corridas"][f"{modo}_seed{s}"]]
            vs = [v.get("prof_criados_no_modelo") for v in vs]
            vs = [v for v in vs if v and v.get("total")]
            if not vs:
                continue
            m = {c: float(np.mean([v["total"][c] for v in vs
                                   if v["total"].get(c) is not None]))
                 for c in ("mediana_m", "p90_m", "frac_acima_0m5", "frac_acima_2m")}
            prof_cri.setdefault(modo, {})[q] = m
            log(f"  {modo:20s}{q:5s}{m['mediana_m']:>10.3f}{m['p90_m']:>9.3f}"
                f"{100*m['frac_acima_0m5']:>10.1f}%{'':>11s}{'':>11s}"
                f"{100*m['frac_acima_2m']:>9.2f}%")
    out["profundidade_criados"] = prof_cri

    saida.write_text(json.dumps(out, indent=2, ensure_ascii=False, default=float),
                     encoding="utf-8")
    log(f"\n  -> {saida.name} ({time.time()-t0:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
