"""Deterministic edge count of the lattice graph (the 414.5M edges of the paper).

Two independent routes must agree: the closed formula of the directed 8-connected m x n lattice per quadrant
(no edge between quadrants) and the actual count from grade_v23.arestas('amazonia', 'Q1'), the generator used in
training. Mean degree is 2E/V per quadrant (7.9967, the deficit is the border). Writes contagem_arestas.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))
SAIDA = RAIZ / "contagem_arestas.json"
M = N = 3600
QUADS = 4


def formula(m: int, n: int) -> int:
    return 2 * (m * (n - 1) + (m - 1) * n + 2 * (m - 1) * (n - 1))


def main() -> int:
    t0 = time.time()
    por_quad = formula(M, N)
    uniao = QUADS * por_quad
    nos_quad = M * N
    nos_uniao = QUADS * nos_quad
    print(f"  formula: {por_quad:,} arestas dirigidas por quadrante "
          f"({M}x{N}); uniao dos {QUADS}: {uniao:,}")

    import grade_v23 as GR
    ei = GR.arestas("amazonia", "Q1")
    real = int(ei[0].shape[1] if isinstance(ei, tuple) else ei.shape[1])
    ok = (real == por_quad)
    print(f"  gerador real (Q1): {real:,} — "
          f"{'confere' if ok else 'NAO CONFERE'} com a formula")

    grau = uniao / nos_uniao
    print(f"  nos: {nos_uniao:,} | grau medio 2E/V por no: {grau:.4f} "
          f"(deficit de borda; nao e 8,00)")

    SAIDA.write_text(json.dumps({
        "gerado_em": time.strftime("%Y-%m-%d %H:%M"),
        "reticulado": f"{M}x{N} 8-conexo, {QUADS} quadrantes, sem aresta "
                      "entre quadrantes (G5)",
        "arestas_por_quadrante_formula": por_quad,
        "arestas_por_quadrante_gerador": real,
        "formula_confere_gerador": bool(ok),
        "arestas_uniao": uniao,
        "nos_uniao": nos_uniao,
        "grau_medio": grau},
        indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  -> {SAIDA.name} ({time.time()-t0:.0f} s)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
