"""Geometry of the spatial reserves (protocol section of the paper).

For every quadrant and seed of the adopted runs, reads the median distance from an evaluation anchor to the
nearest training anchor (reserve and in-distribution test) and reports the range of those medians over the
quadrant-seed pairs, with the buffer in cells. Writes auditar_geometria_reserva.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))
import proveniencia as PROV   # noqa: E402

QUADS = ("Q1", "Q2", "Q3", "Q4")


def log(m=""):
    print(m, flush=True)


def faixa(vals: list[float]) -> dict:
    v = sorted(vals)
    n = len(v)
    mediana = v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2
    return {"n": n, "min": v[0], "max": v[-1], "mediana": mediana}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/ofat_boost_ba4.json")
    ap.add_argument("--sementes", type=int, default=5,
                    help="G3: quantas sementes DEVEM existir (o artigo cita 4 x este numero)")
    ap.add_argument("--testemunha", default="results/noite_mlp_boost4_suave0.json",
                    help="G4: run de OUTRO braco; a geometria e da particao, tem de coincidir")
    ap.add_argument("--saida", default="auditar_geometria_reserva.json")
    a = ap.parse_args()
    p_run = RAIZ / a.run
    p_geo = RAIZ / "geometria_celula.json"
    run = json.loads(p_run.read_text(encoding="utf-8"))
    geo = json.loads(p_geo.read_text(encoding="utf-8"))

    blocos = {b["seed"]: b for b in run.values()
              if isinstance(b, dict) and "quadrantes" in b and "seed" in b}
    if not blocos:
        raise RuntimeError("nenhum bloco de run com quadrantes/seed")
    sementes = sorted(blocos)

    d_res, d_ind, buffers, buffers_cel, n_res_por_q = [], [], set(), set(), {q: set() for q in QUADS}
    por_quadrante = {q: {"reserva_km": [], "em_distribuicao_km": []} for q in QUADS}
    for s in sementes:
        for q in QUADS:
            bq = blocos[s]["quadrantes"][q]
            g = bq["garantias"]
            buffers.add(round(float(g["dist_chebyshev_min_reserva_treino_m"]), 6))
            buffers_cel.add(float(g["dist_chebyshev_min_reserva_treino_celulas"]))
            n_res_por_q[q].add(int(g["n_reserva"]))
            r = float(bq["reserva_final"]["dist_mediana_m"]) / 1000.0
            i = float(bq["teste_em_distribuicao"]["dist_mediana_m"]) / 1000.0
            d_res.append(r); d_ind.append(i)
            por_quadrante[q]["reserva_km"].append(r)
            por_quadrante[q]["em_distribuicao_km"].append(i)

    if len(buffers) != 1 or len(buffers_cel) != 1:
        raise RuntimeError(f"G1 FALHOU: buffer nao e unico ({sorted(buffers)} m / {sorted(buffers_cel)} cel)")
    buffer_m = next(iter(buffers)); buffer_cel = next(iter(buffers_cel))
    for q in QUADS:
        if len(n_res_por_q[q]) != 1:
            raise RuntimeError(f"G2 FALHOU: n_reserva de {q} difere entre sementes ({sorted(n_res_por_q[q])})")
    n_uniao = sum(next(iter(n_res_por_q[q])) for q in QUADS)
    declarado = {int(b["reserva_uniao"]["n_total"]) for b in blocos.values() if "reserva_uniao" in b}
    if not declarado:
        raise RuntimeError("G2 FALHOU: nenhum bloco traz reserva_uniao.n_total para confrontar a soma")
    if len(declarado) != 1:
        raise RuntimeError(f"G2 FALHOU: reserva_uniao.n_total difere entre blocos ({sorted(declarado)})")
    if n_uniao != next(iter(declarado)):
        raise RuntimeError(f"G2 FALHOU: soma dos quadrantes {n_uniao} != reserva_uniao.n_total {declarado}")
    if len(sementes) != a.sementes:
        raise RuntimeError(f"G3 FALHOU: {len(sementes)} sementes no run ({sementes}), "
                           f"esperado {a.sementes} — o numero citado no artigo depende disto")
    if len(d_res) != 4 * a.sementes:
        raise RuntimeError(f"G3 FALHOU: {len(d_res)} combinacoes, esperado {4 * a.sementes}")

    p_test = RAIZ / a.testemunha
    if not p_test.exists():
        raise RuntimeError(f"G4 FALHOU: testemunha ausente ({p_test})")
    run_t = json.loads(p_test.read_text(encoding="utf-8"))
    blocos_t = {b["seed"]: b for b in run_t.values()
                if isinstance(b, dict) and "quadrantes" in b and "seed" in b}
    if sorted(blocos_t) != sementes:
        raise RuntimeError(f"G4 FALHOU: sementes da testemunha {sorted(blocos_t)} != {sementes}")
    for s in sementes:
        for q in QUADS:
            gt = blocos_t[s]["quadrantes"][q]["garantias"]
            if int(gt["n_reserva"]) != next(iter(n_res_por_q[q])):
                raise RuntimeError(f"G4 FALHOU: n_reserva de {q} difere entre bracos")
            if round(float(gt["dist_chebyshev_min_reserva_treino_m"]), 6) != buffer_m:
                raise RuntimeError(f"G4 FALHOU: buffer de {q} difere entre bracos")
            dt = float(blocos_t[s]["quadrantes"][q]["reserva_final"]["dist_mediana_m"]) / 1000.0
            if abs(dt - por_quadrante[q]["reserva_km"][sementes.index(s)]) > 1e-9:
                raise RuntimeError(f"G4 FALHOU: dist_mediana de {q}/{s} difere entre bracos "
                                   f"({dt:.6f} vs {por_quadrante[q]['reserva_km'][sementes.index(s)]:.6f} km)")
    log(f"  testemunha {p_test.name}: buffer, n_reserva e distancias identicos nas {len(sementes)} sementes")

    k2 = float(geo["alcances_gnn"]["k2_m"])
    buffer_m_geo = float(geo["conversoes_texto"]["buffer_67_celulas_km"]) * 1000.0
    razao_celulas = buffer_cel / 2.0
    razao_metros_mistas = buffer_m / k2
    f_res, f_ind = faixa(d_res), faixa(d_ind)
    log(f"  {len(sementes)} sementes x 4 quadrantes = {len(d_res)} combinacoes")
    log(f"  reserva: mediana por quadrante-semente de {f_res['min']:.2f} a {f_res['max']:.2f} km "
        f"(mediana das medianas {f_res['mediana']:.2f})")
    log(f"  em-distribuicao: de {f_ind['min']:.3f} a {f_ind['max']:.3f} km "
        f"(mediana {f_ind['mediana']:.3f})")
    log(f"  buffer {buffer_cel:.0f} celulas = {razao_celulas:.1f}x o alcance de 2 saltos (2 celulas)")
    log(f"  em metros: {buffer_m:.1f} m (run, Chebyshev x constante esferica) | "
        f"{buffer_m_geo:.1f} m (geometria_celula) | alcance euclidiano 2 saltos {k2:.2f} m")
    log(f"  reserva uniao: {n_uniao:,} ancoras")

    PROV.gravar(RAIZ / a.saida, {
        "estimando": {
            "dist_reserva_km": "faixa (min,max) das MEDIANAS por quadrante-semente da distancia de uma ancora "
                               "de avaliacao a ancora de treino mais proxima; 4 quadrantes x N sementes",
            "dist_em_distribuicao_km": "idem para o teste em-distribuicao",
            "nota": "NAO e a faixa das distancias brutas; a unidade do agregado e o par (quadrante, semente)"},
        "sementes": sementes, "n_combinacoes": len(d_res),
        "dist_reserva_km": f_res, "dist_em_distribuicao_km": f_ind,
        "por_quadrante": {q: {"reserva_km": faixa(por_quadrante[q]["reserva_km"]),
                              "em_distribuicao_km": faixa(por_quadrante[q]["em_distribuicao_km"])}
                          for q in QUADS},
        "buffer_celulas": buffer_cel,
        "razao_buffer_sobre_alcance_em_celulas": razao_celulas,
        "buffer_m_run": buffer_m,
        "buffer_m_geometria_celula": buffer_m_geo,
        "alcance_2_saltos_m_euclidiano": k2,
        "razao_em_metros_METRICAS_MISTAS": razao_metros_mistas,
        "nota_metrica": "o buffer e Chebyshev em celulas; k2_m e euclidiano maximo (2 x diagonal). "
                        "So a razao em CELULAS e comparavel; as duas leituras em metros diferem "
                        "porque o run usa a constante esferica e geometria_celula usa o passo "
                        "geodesico. Nao escrever '67 celulas, ou 2072 m' como identidade.",
        "n_reserva_uniao": n_uniao,
        "n_reserva_por_quadrante": {q: next(iter(n_res_por_q[q])) for q in QUADS},
        "guardas": {"G1_buffer_unico": True, "G2_n_reserva_estavel_e_soma_confere": True,
                    "G3_n_sementes_esperado": a.sementes,
                    "G4_testemunha_outro_braco": str(p_test)},
        "motivo": "coerencia_rascunho_completo_2026-08-20 achou os intervalos de III-A sem script "
                  "carimbado (leitura manual de uma semente)",
    }, fontes_lidas=[p_run, p_geo, p_test], script=__file__)
    log(f"  -> {a.saida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
