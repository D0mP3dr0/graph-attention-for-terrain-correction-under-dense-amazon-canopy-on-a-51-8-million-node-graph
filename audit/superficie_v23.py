"""Dense corrected surface z' on every node of a quadrant.

Runs a trained checkpoint over all nodes (not only the anchors) and writes the dense correction field Delta to
superficies/, the input of the admissibility and sink audits.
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

import b2_transferencia as B2  # noqa: E402
import grade_v23 as G  # noqa: E402
import vetor_v23 as V  # noqa: E402
from b1_kriging_indutivo import construir  # noqa: E402

SAIDA = RAIZ / "superficies"
QUADS = ["Q1", "Q2", "Q3", "Q4"]


def inferir_quadrante(bioma: str, quad: str, ck: dict, log) -> np.ndarray:
    from torch_geometric.data import Data
    from torch_geometric.loader import NeighborLoader

    dd = V.carregar_v23(bioma, quad)
    arm = ck["arm"]
    if "_inter" in arm:
        dd = B2.adicionar_interacoes(dd)
    sem_obs = "_semobs" in arm
    lab, _ = B2.particao_com_reserva(dd, quad, int(ck["seed"]),
                                     int(ck["bloco_celulas"]))
    if "qualidade" in dd:
        lab, _ = V.aplicar_qualidade(lab, dd["qualidade"])
    prep = B2.preparar_tensores(dd, lab, quad, sem_obs=sem_obs)
    d_in = prep["d_in"]
    if d_in != ck["d_in"]:
        raise ValueError(
            f"{bioma}/{quad}: vetor montado tem d_in={d_in}, checkpoint tem "
            f"{ck['d_in']}. Sao vetores diferentes — comparar as saidas seria comparar "
            f"dois modelos, nao duas superficies.")

    arm_base = (arm.replace("_inter", "").replace("_gate", "")
                .replace("_semobs", "").replace("_semsarreg", "").replace("_semsar", ""))
    if "_gate" in arm:
        grupos, col_reg = B2.layout_grupos(d_in, "_inter" in arm, B2._cols(dd),
                                           dd.get("n_interacoes"))
        camadas = int(arm_base.split("_")[1])
        modelo = B2.GATv2Portao(grupos, col_reg, camadas)
        modelo._camadas_b2 = camadas
    else:
        modelo, camadas = construir(arm_base, d_in)
        modelo._camadas_b2 = camadas
    modelo.load_state_dict(ck["state_dict"])
    modelo = modelo.to(B2.DEV).eval()

    data: Data = prep["data"]
    n = dd["n_nodes"]
    viz = B2.fan_out(modelo._camadas_b2)
    ld = NeighborLoader(data, num_neighbors=viz, batch_size=B2.BATCH,
                        input_nodes=torch.arange(n), shuffle=False, num_workers=0)
    out = np.empty(n, dtype=np.float32)
    k, t0 = 0, time.time()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=B2.AMP_DTYPE,
                                             enabled=B2.USA_AMP):
        for bt in ld:
            bt = bt.to(B2.DEV)
            p = modelo(bt.x, bt.edge_index)[:bt.batch_size].float().cpu().numpy()
            out[k:k + p.size] = p
            k += p.size
            if k % (B2.BATCH * 200) < B2.BATCH:
                log(f"      {k:,}/{n:,} nos ({time.time()-t0:.0f} s)")
    if k != n:
        raise RuntimeError(f"{quad}: inferidos {k:,} de {n:,} nos")
    log(f"    {quad}: {n:,} nos em {time.time()-t0:.0f} s | "
        f"Delta mediano {np.median(out):.3f} m, p5..p95 "
        f"{np.percentile(out,5):.2f}..{np.percentile(out,95):.2f}")
    del dd, prep, data, ld, modelo
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bioma", default="amazonia")
    ap.add_argument("--quads", nargs="*", default=QUADS)
    ap.add_argument("--nome", default=None)
    a = ap.parse_args()

    def log(m):
        print(m, flush=True)

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    nome = a.nome or Path(a.ckpt).stem
    log(f"  checkpoint {Path(a.ckpt).name}")
    log(f"    braco={ck.get('arm')} camadas={ck.get('camadas')} d_in={ck.get('d_in')} "
        f"bioma={ck.get('bioma')}")

    SAIDA.mkdir(parents=True, exist_ok=True)
    campos, diag = {}, {}
    for q in a.quads:
        delta = inferir_quadrante(a.bioma, q, ck, log)
        dsm = np.load(V.LATDIR / f"glo30_{a.bioma}_{q}.npz")["DEM"].astype(np.float32)
        z = (dsm - delta).astype(np.float32)
        campos[q] = z
        diag[q] = {"delta_mediano_m": round(float(np.median(delta)), 4),
                   "delta_p5_m": round(float(np.percentile(delta, 5)), 4),
                   "delta_p95_m": round(float(np.percentile(delta, 95)), 4),
                   "delta_desvio_m": round(float(np.std(delta)), 4),
                   "z_min_m": round(float(z.min()), 3),
                   "z_max_m": round(float(z.max()), 3),
                   "frac_delta_negativo": round(float((delta < 0).mean()), 6)}
        del delta, dsm

    alvo = SAIDA / f"{nome}_{a.bioma}.npz"
    np.savez_compressed(alvo, **campos)
    (SAIDA / f"{nome}_{a.bioma}.json").write_text(
        json.dumps({"checkpoint": str(a.ckpt), "bioma": a.bioma,
                    "braco": ck.get("arm"), "quadrantes": diag},
                   indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"  -> {alvo}")
    log(f"  agora: python raiox_geomorfologico.py --bioma {a.bioma} "
        f"--z {alvo} --nome {nome}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
