# -*- coding: utf-8 -*-
"""S5: subset of the smoothness trade-off to the 8 points with the nominal epoch cap (x1).

Derivation, not re-measurement: filters `pontos` of the parent record auditar_tradeoff_suavidade.json (not
distributed, it covers a wider sweep) to cap == x1, adds the coverage of the admissibility witness per point,
carries both violation thresholds (> 1 m and > 10 cm) and the budget use, and records the sha256 of the subset.
Writes auditar_tradeoff_suavidade_x1.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))
import proveniencia as PROV          # noqa: E402

MAE_ARTEFATO = RAIZ / "auditar_tradeoff_suavidade.json"
CELULAS = 20


def log(m=""):
    print(m, flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", default="auditar_tradeoff_suavidade_x1.json")
    a = ap.parse_args()

    mae = json.loads(MAE_ARTEFATO.read_text(encoding="utf-8"))
    pontos = [p for p in mae["pontos"] if p.get("teto") == "x1"]

    if len(pontos) != 8:
        raise RuntimeError(f"G1: esperava 8 pontos x1, achei {len(pontos)}")
    fam_lam = sorted((p["familia"], p["lambda"]) for p in pontos)
    if len(set(fam_lam)) != 8:
        raise RuntimeError(f"G1: pontos x1 nao sao 2 familias x 4 lambdas "
                           f"distintos: {fam_lam}")

    recorte = []
    for p in pontos:
        arq = str(p.get("arquivo", ""))
        nome = Path(arq).name
        if nome.startswith(("d8_", "d1_")):
            raise RuntimeError(f"G2: x1 point from a source outside the scope: "
                               f"{arq} — recorte abortado")
        zero = p["quadrantes_zero_por_testemunha_total"]
        med = p["quadrantes_com_medicao_total"]
        if zero + med != CELULAS:
            raise RuntimeError(f"G3: {p['familia']} lambda={p['lambda']}: "
                               f"zero({zero}) + medicao({med}) != {CELULAS}")
        q = dict(p)
        q["cobertura_testemunha"] = med / CELULAS
        q["nota_cobertura"] = (
            "fracao das 20 celulas (quadrante x semente) com testemunha de "
            "admissibilidade efetivamente gravada; violacao 'zero' fora dessa "
            "cobertura e ausencia de medicao, nao conformidade fisica (R1)")
        recorte.append(q)

    ld = mae.get("leituras_declaradas", {})
    ld_x1 = {"_natureza": ld.get("_natureza")}
    vals = ld.get("valores", {})
    ld_x1["valores"] = {k: v for k, v in vals.items() if k.startswith("x1_")}

    corpo_pontos = json.dumps(recorte, sort_keys=True, ensure_ascii=False,
                              default=float)
    saida = {
        "derivado_de": {
            "artefato": MAE_ARTEFATO.name,
            "sha256_pontos_do_artefato_mae": mae.get("sha256_pontos"),
            "contra_auditoria_do_artefato_mae": mae.get("contra_auditoria"),
        },
        "regra": ("subset to the points with cap == x1 (scope of this paper); "
                  "no number re-measured; "
                  "cobertura_testemunha is a declared arithmetic derivation"),
        "limiar_da_leitura_m": mae.get("limiar_da_leitura_m"),
        "nota_limiar": mae.get("nota_limiar"),
        "receita": mae.get("receita"),
        "leituras_declaradas_x1": ld_x1,
        "pontos": recorte,
        "sha256_pontos_recorte": hashlib.sha256(
            corpo_pontos.encode("utf-8")).hexdigest(),
    }

    PROV.gravar(RAIZ / a.saida, saida, fontes_lidas=[MAE_ARTEFATO],
                script=__file__)
    log(f"8 pontos x1 | fontes: "
        f"{sorted(set(Path(str(p['arquivo'])).name for p in recorte))}")
    log("cobertura da testemunha por ponto:")
    for p in sorted(recorte, key=lambda r: (r['familia'], r['lambda'])):
        log(f"  {p['familia']:5s} lambda={p['lambda']:<4} "
            f"cobertura {p['cobertura_testemunha']:.2f} | "
            f"viol>1m {p['violacoes_acima_1m_media']:.1f} | "
            f"viol>10cm {p['violacoes_acima_10cm_media']:.1f} | "
            f"skill {p['skill_media']:.4f}")
    log(f"gravado: {a.saida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
