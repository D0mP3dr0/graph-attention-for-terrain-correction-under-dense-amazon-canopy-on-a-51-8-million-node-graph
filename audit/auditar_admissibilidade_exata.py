"""Exact recount of the physical admissibility of the 8 configurations of Table I.

From the dense field of the predicted correction Delta (superficies/), counts dense-canopy cells (membership
>= 0.5) whose corrected ground lies above the input surface by more than 1 m and 10 cm, for every
configuration, seed and quadrant (coverage 20/20 by construction), and checks the counts against the
admissibility witness recorded during training. Writes auditar_admissibilidade_exata.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))
import proveniencia as PROV  # noqa: E402

SUP = RAIZ / "superficies"
CKPT = RAIZ / "checkpoints_b2"
FONTE_X1 = RAIZ / "auditar_tradeoff_suavidade_x1.json"
QUADS = ["Q1", "Q2", "Q3", "Q4"]
SEEDS = [7, 31, 42, 123, 2024]
PERT_MIN = 0.5
LIMIARES = {"1m": 1.0, "10cm": 0.1}
GRID, MEIO = 3600, 1800
RESERVA = {"Q1": (0, MEIO, 0, MEIO), "Q2": (0, MEIO, MEIO, GRID),
           "Q3": (MEIO, GRID, 0, MEIO), "Q4": (MEIO, GRID, MEIO, GRID)}
CONFIGS = {
    ("gatv2", 0.0): ("ba4", "results/ofat_boost_ba4.json", "gatv2_2_semobs", "ampliacao_ba4"),
    ("gatv2", 0.25): ("b4s025", "results/ofat_suavfina_b4s025.json", "gatv2_2_semobs", "ampliacao_b4s025"),
    ("gatv2", 0.35): ("b4s035", "results/ofat_suavfina_b4s035.json", "gatv2_2_semobs", "ampliacao_b4s035"),
    ("gatv2", 0.5): ("b4s05", "results/ofat_suavfina_b4s05.json", "gatv2_2_semobs", "ampliacao_b4s05"),
    ("mlp", 0.0): ("e2zero_mlp_semobs", "results/noite_mlp_boost4_suave0.json", "mlp_semobs", "ampliacao_e2zero"),
    ("mlp", 0.25): ("mlps025_mlp_semobs", "results/ofat_mlp_sv025.json", "mlp_semobs", "ampliacao_mlps025"),
    ("mlp", 0.35): ("b4s035_mlp_semobs", "results/baseline_mlp_b4s035.json", "mlp_semobs", "ampliacao_b4s035"),
    ("mlp", 0.5): ("mlps05_mlp_semobs", "results/ofat_mlp_sv05.json", "mlp_semobs", "ampliacao_mlps05"),
}
TOL_N_VIOL = 1


def testemunhas_do_treino(arq: str, braco: str, modo: str) -> dict:
    d = json.loads((RAIZ / arq).read_text(encoding="utf-8"))
    esc = {v["seed"]: v for v in d.values() if isinstance(v, dict) and "G_raiox" in v}
    if sorted(esc) != sorted(SEEDS):
        raise RuntimeError(f"{arq}: sementes {sorted(esc)}")
    for s, v in esc.items():
        if (v["braco"], v["modo"], v["vetor"]) != (braco, modo, "v23"):
            raise RuntimeError(f"{arq} s{s}: escopo {v['braco']}/{v['modo']}/{v['vetor']}")
    return {s: esc[s]["G_raiox"] for s in SEEDS}


def log(m=""):
    print(m, flush=True)


def campo_delta(tag: str, s: int, gerar: bool) -> Path:
    p = SUP / f"delta_amazonia_ampliacao_{tag}_seed{s}.npz"
    if p.exists():
        return p
    if not gerar or not tag.startswith("e2zero"):
        raise FileNotFoundError(p)
    import torch
    import superficie_v23 as S
    ck_path = CKPT / f"amazonia_seed{s}_mlp_semobs_v23_ampliacao_e2zero_ateQ4.pt"
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    campos = {q: S.inferir_quadrante("amazonia", q, ck, log).astype(np.float32) for q in QUADS}
    np.savez_compressed(p, **campos)
    p.with_suffix(".json").write_text(json.dumps(
        {"checkpoint": str(ck_path.relative_to(RAIZ)), "sha256_checkpoint": PROV.sha256(ck_path),
         "gerado_por": Path(__file__).name, "conteudo": "Delta (m) por no, ordem raster 3600x3600, Q1..Q4"},
        indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"  gerado {p.name}")
    return p


def contar(v: np.ndarray) -> dict:
    out = {f"acima_{k}": int((v > t).sum()) for k, t in LIMIARES.items()}
    out["n_negativas_no_dossel"] = int(v.size)
    out["violacao_max_m"] = float(v.max()) if v.size else 0.0
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", default="auditar_admissibilidade_exata.json")
    ap.add_argument("--sem-inferencia", action="store_true")
    a = ap.parse_args()

    import vetor_v23 as V
    i_d = V.NOMES_REGIME.index("dossel_denso")
    fonte_x1 = json.loads(FONTE_X1.read_text(encoding="utf-8"))
    logados = {(p["familia"], float(p["lambda"])): p for p in fonte_x1["pontos"] if p["teto"] == "x1"}
    for cfg, (tag, arq, braco, modo) in CONFIGS.items():
        if logados[cfg]["arquivo"] != arq:
            raise RuntimeError(f"{cfg}: results {arq} != arquivo do recorte x1 {logados[cfg]['arquivo']}")

    caminhos = {cfg: {s: campo_delta(tag, s, not a.sem_inferencia) for s in SEEDS}
                for cfg, (tag, *_r) in CONFIGS.items()}
    for (fam, lam), (tag, arq, braco, modo) in CONFIGS.items():
        for s in SEEDS:
            ck = Path(json.loads(caminhos[(fam, lam)][s].with_suffix(".json").read_text(encoding="utf-8"))
                      ["checkpoint"].replace("\\", "/")).name
            if ck != f"amazonia_seed{s}_{braco}_v23_{modo}_ateQ4.pt":
                raise RuntimeError(f"{fam} {lam} s{s}: campo vem de {ck}")
    treino = {cfg: testemunhas_do_treino(arq, braco, modo) for cfg, (_, arq, braco, modo) in CONFIGS.items()}
    conferencia = {"celulas": 0, "chaves_coerentes": 0, "n_violacoes_iguais": 0, "desvios": [],
                   "quadrantes_sem_chave_com_zero_negativas": []}

    t0 = time.time()
    res = {cfg: {s: {} for s in SEEDS} for cfg in CONFIGS}
    n_dossel = {}
    for q in QUADS:
        _, reg, _ = V.optico_e_regime("amazonia", q, GRID * GRID)
        dossel = np.clip(reg[:, i_d].astype(np.float32), 0, 1) >= PERT_MIN
        del reg
        r0, r1, c0, c1 = RESERVA[q]
        m_res = np.zeros((GRID, GRID), bool)
        m_res[r0:r1, c0:c1] = True
        m_res = m_res.ravel()
        n_dossel[q] = {"dominio": int(dossel.sum()), "reserva": int((dossel & m_res).sum())}
        log(f"  {q}: dossel denso {n_dossel[q]['dominio']} nos ({n_dossel[q]['reserva']} na reserva)")
        for cfg in CONFIGS:
            for s in SEEDS:
                with np.load(caminhos[cfg][s]) as z:
                    d = z[q].astype(np.float32)
                nd = (d < 0) & dossel
                res[cfg][s][q] = {"dominio": contar(-d[nd]), "reserva": contar(-d[nd & m_res])}
                fd = treino[cfg][s][q]["F_dossel"]
                n_nd = int(nd.sum())
                conferencia["celulas"] += 1
                if ("n_violacoes_dossel" in fd) != (n_nd > 0):
                    raise RuntimeError(f"GUARDA: {cfg} s{s} {q}: chave gravada x {n_nd} negativas no dossel")
                conferencia["chaves_coerentes"] += 1
                if "n_violacoes_dossel" in fd:
                    dif = n_nd - int(fd["n_violacoes_dossel"])
                    if abs(dif) > TOL_N_VIOL:
                        raise RuntimeError(f"GUARDA: {cfg} s{s} {q}: {n_nd} x treino {fd['n_violacoes_dossel']}")
                    if dif == 0:
                        conferencia["n_violacoes_iguais"] += 1
                    else:
                        conferencia["desvios"].append({"cfg": f"{cfg[0]} {cfg[1]}", "semente": s, "quad": q,
                                                       "recontado": n_nd, "treino": int(fd["n_violacoes_dossel"])})
                else:
                    conferencia["quadrantes_sem_chave_com_zero_negativas"].append(f"{cfg[0]} {cfg[1]} s{s} {q}")
                del d, nd
        del dossel, m_res

    linhas = []
    for (fam, lam), (tag, arq, _b, _m) in CONFIGS.items():
        por_semente = {u: {k: [sum(res[(fam, lam)][s][q][u][f"acima_{k}"] for q in QUADS) for s in SEEDS]
                           for k in LIMIARES} for u in ("dominio", "reserva")}
        replicas_reserva = {k: [res[(fam, lam)][s][q]["reserva"][f"acima_{k}"] for s in SEEDS for q in QUADS]
                            for k in LIMIARES}
        pior = max(res[(fam, lam)][s][q]["dominio"]["violacao_max_m"] for s in SEEDS for q in QUADS)
        esperado = logados[(fam, lam)]["violacoes_acima_1m_por_semente"]
        sem_log = logados[(fam, lam)]
        if por_semente["dominio"]["1m"] != list(esperado):
            raise RuntimeError(f"GUARDA: {fam} {lam}: recontagem {por_semente['dominio']['1m']} != logado {esperado}")
        linhas.append({
            "familia": fam, "lambda": lam, "tag": tag, "results": arq,
            "sementes": SEEDS,
            "por_semente_dominio": por_semente["dominio"],
            "media_por_semente_dominio": {k: float(np.mean(v)) for k, v in por_semente["dominio"].items()},
            "por_replica_reserva": replicas_reserva,
            "media_por_replica_reserva": {k: float(np.mean(v)) for k, v in replicas_reserva.items()},
            "violacao_max_m_pior": pior,
            "cobertura_medida": "20/20 (5 sementes x 4 quadrantes)",
            "logado_x1": {"violacoes_acima_1m_media": sem_log["violacoes_acima_1m_media"],
                          "violacoes_acima_10cm_media": sem_log["violacoes_acima_10cm_media"],
                          "cobertura_testemunha": sem_log["cobertura_testemunha"]},
            "detalhe": {str(s): res[(fam, lam)][s] for s in SEEDS},
        })
        m = linhas[-1]
        log(f"  {fam:5s} lambda={lam:<4}  dominio/semente: >1m {m['media_por_semente_dominio']['1m']:.1f}  "
            f">10cm {m['media_por_semente_dominio']['10cm']:.1f}  | reserva/replica: >1m "
            f"{m['media_por_replica_reserva']['1m']:.2f} >10cm {m['media_por_replica_reserva']['10cm']:.2f}  "
            f"| pior {pior:.4f} m  (logado 10cm {sem_log['violacoes_acima_10cm_media']}, cob {sem_log['cobertura_testemunha']})")

    _por_cfg = {f"{f} {l}": 20 - round(20 * logados[(f, l)]["cobertura_testemunha"]) for (f, l) in CONFIGS}
    _contados = {k: sum(1 for x in conferencia["quadrantes_sem_chave_com_zero_negativas"] if x.startswith(k + " s"))
                 for k in _por_cfg}
    if _por_cfg != _contados:
        raise RuntimeError(f"GUARDA: quadrantes sem chave {_contados} != implicados pela cobertura {_por_cfg}")
    fontes = [FONTE_X1] + [p for cfg in caminhos for p in caminhos[cfg].values()]
    fontes += [CKPT / f"amazonia_seed{s}_mlp_semobs_v23_ampliacao_e2zero_ateQ4.pt" for s in SEEDS]
    PROV.gravar(RAIZ / a.saida, {
        "pergunta": ("Quantas celulas de dossel denso tem o chao corrigido acima da superficie de entrada, por "
                     "familia e peso de suavidade, com medicao em todas as 20 replicas?"),
        "definicao": {"dossel_denso": f"pertinencia dossel_denso >= {PERT_MIN} (vetor_v23.optico_e_regime)",
                      "violacao": "Delta < 0 com -Delta acima do limiar", "limiares_m": LIMIARES,
                      "unidade_dominio": "soma dos 4 quadrantes inteiros do modelo final (ateQ4) de uma semente",
                      "unidade_reserva": "uma semente num quadrante, restrito a reserva 1800x1800"},
        "conferencia_contra_o_treino": conferencia,
        "achado_sobre_a_cobertura_anterior": {
            "leitura": ("cobertura_testemunha < 1 no artefato de origem marcava quadrantes sem nenhuma celula de "
                        "dossel denso com Delta < 0 (medicao igual a zero), nao ausencia de medicao"),
            "quadrantes_sem_chave": len(conferencia["quadrantes_sem_chave_com_zero_negativas"]),
            "todos_com_zero_negativas_no_dossel": True,
            "quadrantes_sem_chave_por_cfg": {
                f"{f} {l}": 20 - round(20 * logados[(f, l)]["cobertura_testemunha"]) for (f, l) in CONFIGS},
        },
        "n_nos_dossel_denso": n_dossel,
        "configuracoes": linhas,
        "segundos": round(time.time() - t0, 1),
    }, fontes_lidas=fontes, script=__file__)
    log(f"  -> {a.saida} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
