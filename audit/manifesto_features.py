"""Authoritative manifest of the model input channels, built from an actual load.

Calls vetor_v23.carregar_v23 (the same path as training) and records name, family and column range of every
channel actually present in X, plus the two observation channels added by B2; the total is checked against the
d_in of the checkpoints (46). Writes manifesto_features_46.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))

import proveniencia as PROV  # noqa: E402
import vetor_v23 as V  # noqa: E402

SAIDA = RAIZ / "manifesto_features_46.json"
D_IN_CHECKPOINT = 46


def main() -> int:
    t0 = time.time()
    print("  carregando amazonia_Q1 pelo caminho REAL do treino ...", flush=True)
    lidos: list[Path] = []
    _np_load = np.load

    def _load_registrando(arq, *a, **k):
        try:
            p = Path(arq)
            if p.exists() and p not in lidos:
                lidos.append(p)
        except TypeError:
            pass
        return _np_load(arq, *a, **k)

    np.load = _load_registrando
    try:
        dd = V.carregar_v23("amazonia", "Q1")
    finally:
        np.load = _np_load
    nomes, cols = dd["nomes_col"], dd["cols"]
    largura = dd["x"].shape[1] if "x" in dd else len(nomes)
    decl = V.dimensao_declarada()

    famililas = {}
    for ramo, (a, b) in cols.items():
        famililas[ramo] = {"colunas": [a, b], "n": b - a,
                           "nomes": nomes[a:b]}
    total = sum(v["n"] for v in famililas.values())
    ok_largura = (total == largura == decl)
    ok_din = (largura + 2 == D_IN_CHECKPOINT)

    print(f"  X real: {largura} colunas | declarado: {decl} | "
          f"somatorio das familias: {total}")
    for ramo, v in famililas.items():
        print(f"    {ramo:10s} {v['colunas'][0]:>3d}-{v['colunas'][1]:<3d} "
              f"({v['n']:2d}): {', '.join(v['nomes'])}")
    print(f"    observacao (B2, fora do vetor): obs_val, obs_flg (2)")
    print(f"  d_in do modelo: {largura} + 2 = {largura + 2} "
          f"({'confere' if ok_din else 'NAO CONFERE'} com checkpoint "
          f"{D_IN_CHECKPOINT})")

    print(f"  arquivos lidos pelo caminho real do treino: {len(lidos)} (hash no carimbo)")
    PROV.gravar(SAIDA, {
        "gerado_em": time.strftime("%Y-%m-%d %H:%M"),
        "fonte": "carregar_v23('amazonia','Q1') — o caminho real do treino; np.load interceptado: fontes_lidas = todo arquivo aberto",
        "largura_X": largura,
        "dimensao_declarada": decl,
        "consistente": bool(ok_largura),
        "familias": famililas,
        "observacao_b2": {"colunas": [largura, largura + 2], "n": 2,
                          "nomes": ["obs_val", "obs_flg"],
                          "nota": "acrescentadas pelo B2 (kriging indutivo); "
                                  "escala medida so nas observadas de treino"},
        "d_in_modelo": largura + 2,
        "d_in_checkpoint": D_IN_CHECKPOINT,
        "confere_checkpoint": bool(ok_din),
        "versao_anterior": "manifesto_features_46_v1_sem_fontes_2026-08-13.json (preservada; _fontes vazio)"},
        fontes_lidas=lidos, script=__file__)
    print(f"  -> {SAIDA.name} ({time.time()-t0:.0f} s)")
    return 0 if (ok_largura and ok_din) else 1


if __name__ == "__main__":
    raise SystemExit(main())
