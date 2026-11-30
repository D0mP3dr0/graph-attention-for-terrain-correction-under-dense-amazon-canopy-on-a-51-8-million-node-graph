"""V23-B1: evaluation on unobserved nodes (inductive kriging) and the shared model classes.

Anchors are split into observed (residual enters as an input channel) and masked (channel zeroed, evaluated by
MAE). Defines the GATv2, SAGE and MLP models, graph loading and construction, and the shared training
constants used by b2_transferencia.py.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
import grade_v23 as GRADE  # noqa: E402
import metricas_v23 as MET  # noqa: E402
import regime as R  # noqa: E402

QDIR = Path(os.environ.get("V23_GRAFOS", "DATA_ROOT/graph_data"))
S1DIR = Path("DATA_ROOT/SATELITES/sentinel1/nodes_full")
ROOT = Path(os.environ.get("V23_RAIZ", "DATA_ROOT/V23"))
RESULTS = ROOT / "results"
PREDS = ROOT / "predicoes"

GRID = 3600
BLOCO = 33

BLOCO_POR_BIOMA = {
    "amazonia": 52,
    "pantanal": 37,
    "cerrado": 33,
    "mata_atlantica": 33,
}
HIDDEN, EPOCHS, BATCH, LR = 256, 30, 24576, 1e-3
K_IDW = 8
MC_PASSES = 10
SALVAR_PRED = True
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


MIN_RAM_LIVRE_GB = float(os.environ.get("V23_MIN_RAM_GB", "16"))


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def mem_guard(fase: str, abortar: bool = True) -> dict:
    import psutil
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    vm = psutil.virtual_memory()
    rss = psutil.Process().memory_info().rss / 1024 ** 3
    livre = vm.available / 1024 ** 3
    vram = (torch.cuda.memory_allocated() / 1024 ** 3) if torch.cuda.is_available() else 0.0
    log(f"[MEM] {fase} | RSS={rss:.1f} GB | RAM livre={livre:.1f} GB "
        f"({vm.percent:.0f}% usada) | VRAM={vram:.1f} GB")
    if abortar and livre < MIN_RAM_LIVRE_GB:
        raise MemoryError(
            f"RAM livre ({livre:.1f} GB) abaixo do piso de {MIN_RAM_LIVRE_GB:.0f} GB "
            f"na fase '{fase}'. Abortando antes de paginar. "
            f"Ajuste com a variavel V23_MIN_RAM_GB.")
    return {"rss_gb": rss, "ram_livre_gb": livre, "vram_gb": vram}


def carregar(b: str, q: str, usar_sar: bool, bloco_por_bioma: bool = False) -> dict:
    t0 = time.time()
    d = torch.load(QDIR / f"{b}_v18.5_{q}_gpu.pt", map_location="cpu",
                   weights_only=False, mmap=True)
    dem = d["dem"]
    et = ("dem", "adjacent_to", "dem")

    ei_head = d[et].edge_index[:, :2_000_000]
    x0 = dem.x[:, 0]
    dn = x0[ei_head[1]] - x0[ei_head[0]]
    m = dn.abs() > 1e-3
    elev_std = float(np.median((d[et].edge_attr[:2_000_000, 1][m] / dn[m]).numpy()))

    anc = (dem.x[:, 14] > 0.5).numpy()
    idx = np.nonzero(anc)[0].astype(np.int64)
    y = ((dem.x[idx, 0] - dem.x[idx, 15]) * elev_std).numpy().astype(np.float32)

    x_np = dem.x.numpy()
    n_nodes = x_np.shape[0]

    blocos = [x_np[:, 0:8]]
    nomes = ["topo8"]
    regime_arr = None
    s1p = S1DIR / f"s1_full_{b}_{q}.npz"
    if usar_sar and s1p.exists():
        z = np.load(s1p)
        comp = R.composicoes(x_np, z["vv"].astype(np.float32), z["vh"].astype(np.float32))
        reg = R.regime(comp, T=1.0)
        regime_arr = reg
        diag = R.diagnostico(reg, comp)
        blocos.append(np.stack([comp[k] for k in
                                ("ndvi", "ndwi", "bsi", "bright", "shadow",
                                 "vv", "vh", "rvi", "sar_diff", "sar_sum")], axis=1))
        blocos.append(reg)
        nomes += ["comp10", "regime4"]
        del z, comp
    else:
        diag = None
        regime_arr = None
        blocos.append(x_np[:, 8:14])
        nomes.append("espectral6")

    X = np.concatenate(blocos, axis=1).astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    edge_index = d[et].edge_index.contiguous()

    row, col = idx // GRID, idx % GRID
    blc = BLOCO_POR_BIOMA.get(b, BLOCO) if bloco_por_bioma else BLOCO
    bloco = ((row // blc) * (GRID // blc + 1) + (col // blc)).astype(np.int32)
    pos_anc = np.stack([row, col], axis=1).astype(np.float32)
    pos_anc_m = GRADE.posicao_metros(b, q, idx)

    ctx_anc = {
        "slope_norm": x_np[idx, 1].astype(np.float32),
        "tpi": x_np[idx, 5].astype(np.float32),
        "ndvi": x_np[idx, 12].astype(np.float32),
        "ndwi": x_np[idx, 13].astype(np.float32),
        "elev_norm": x_np[idx, 0].astype(np.float32),
        "slope_deg": (x_np[idx, 1] * 90.0).astype(np.float32),
        "pos_m": pos_anc_m,
        "elev_std": float(elev_std),
        "regime": regime_arr[idx].astype(np.float32) if regime_arr is not None else None,
    }
    if ctx_anc["regime"] is None:
        ctx_anc.pop("regime")

    del d, dem, x_np, blocos, regime_arr
    gc.collect()
    log(f"  {b}_{q}: {n_nodes:,} nos | {len(idx):,} ancoras | feats={X.shape[1]} "
        f"({'+'.join(nomes)}) | elev_std={elev_std:.2f} ({time.time()-t0:.0f}s)")
    return {"X": X, "edge_index": edge_index, "idx": idx, "y": y, "bloco": bloco,
            "pos_anc": pos_anc, "pos_anc_m": pos_anc_m,
            "ctx_anc": ctx_anc, "n_nodes": n_nodes,
            "elev_std": elev_std, "diag_regime": diag, "feat_nomes": nomes}


def split_blocado(bloco: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ub = np.unique(bloco)
    r = rng.random(len(ub))
    lab = np.where(r < 0.60, 0, np.where(r < 0.80, 1, 2))
    mp = dict(zip(ub.tolist(), lab.tolist()))
    return np.array([mp[x] for x in bloco], dtype=np.int8)


class MLP(nn.Module):
    def __init__(self, d_in, blocos=4, h=HIDDEN):
        super().__init__()
        c, dd = [], d_in
        for _ in range(blocos):
            c += [nn.Linear(dd, h), nn.ReLU(), nn.Dropout(0.1)]
            dd = h
        c.append(nn.Linear(dd, 1))
        self.net = nn.Sequential(*c)

    def forward(self, x, edge_index=None):
        return self.net(x).squeeze(-1)


class SAGE(nn.Module):
    def __init__(self, d_in, camadas, h=HIDDEN):
        super().__init__()
        from torch_geometric.nn import SAGEConv
        self.convs = nn.ModuleList()
        dd = d_in
        for _ in range(camadas):
            self.convs.append(SAGEConv(dd, h))
            dd = h
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(h, 1)

    def forward(self, x, edge_index):
        for conv in self.convs:
            x = self.drop(torch.relu(conv(x, edge_index)))
        return self.head(x).squeeze(-1)


class GATv2(nn.Module):

    def __init__(self, d_in, camadas, h=HIDDEN, heads=8):
        super().__init__()
        from torch_geometric.nn import GATv2Conv
        assert h % heads == 0, "hidden precisa ser divisivel pelo numero de cabecas"
        self.convs = nn.ModuleList()
        dd = d_in
        for _ in range(camadas):
            self.convs.append(GATv2Conv(dd, h // heads, heads=heads, concat=True))
            dd = h
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(h, 1)

    def forward(self, x, edge_index):
        for conv in self.convs:
            x = self.drop(torch.relu(conv(x, edge_index)))
        return self.head(x).squeeze(-1)


def construir(arm: str, d_in: int):
    if arm == "mlp":
        return MLP(d_in), 0
    if arm.startswith("gatv2_"):
        k = int(arm.split("_")[1])
        return GATv2(d_in, k), k
    if arm.startswith("sage"):
        k = int(arm.replace("sage", ""))
        return SAGE(d_in, k), k
    raise ValueError(f"braco desconhecido: {arm}")


def idw(pos_obs, y_obs, pos_alvo, k=K_IDW) -> np.ndarray:
    from scipy.spatial import cKDTree
    tree = cKDTree(pos_obs)
    dist, ind = tree.query(pos_alvo, k=min(k, len(pos_obs)), workers=-1)
    if dist.ndim == 1:
        dist, ind = dist[:, None], ind[:, None]
    w = 1.0 / (dist**2 + 1e-6)
    return (w * y_obs[ind]).sum(1) / w.sum(1)


def idw_loo(pos_obs, y_obs, k=K_IDW) -> np.ndarray:
    from scipy.spatial import cKDTree
    tree = cKDTree(pos_obs)
    kk = min(k + 1, len(pos_obs))
    dist, ind = tree.query(pos_obs, k=kk, workers=-1)
    if dist.ndim == 1:
        dist, ind = dist[:, None], ind[:, None]
    dist, ind = dist[:, 1:], ind[:, 1:]
    w = 1.0 / (dist**2 + 1e-6)
    return (w * y_obs[ind]).sum(1) / w.sum(1)


def rodar_quadrante(dd: dict, seed: int, arms: list, escopo: str = "escopo") -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    lab = split_blocado(dd["bloco"], seed)
    idx, y = dd["idx"], dd["y"]
    m_obs, m_val, m_te = lab == 0, lab == 1, lab == 2
    if m_obs.sum() < 100 or m_te.sum() < 100:
        return {"erro": "particao insuficiente"}

    from scipy.spatial import cKDTree
    pm = dd["pos_anc_m"]
    dist_te = cKDTree(pm[m_obs]).query(pm[m_te], k=1)[0]

    res = {"n_obs": int(m_obs.sum()), "n_val": int(m_val.sum()), "n_teste": int(m_te.sum()),
           "dist_mediana_m": float(np.median(dist_te))}

    def fatiar(ctx: dict, m: np.ndarray) -> dict:
        return {k: (v[m] if isinstance(v, np.ndarray) else v)
                for k, v in ctx.items() if v is not None}

    ctx_te = fatiar(dd["ctx_anc"], m_te)
    ctx_te["dist_ancora_m"] = dist_te

    def metricar(p_te: np.ndarray, p_obs: np.ndarray | None = None,
                 sigma: np.ndarray | None = None, custo: dict | None = None) -> dict:
        anc = None
        if p_obs is not None:
            anc = {"y_anc": y[m_obs], "p_anc": p_obs, "y_nao": y[m_te], "p_nao": p_te}
        m = MET.suite_completa(y[m_te], p_te, ctx_te, sigma=sigma,
                               ancora=anc, custo=custo)
        m["test_mae"] = m["A_erro"]["mae"]
        return m

    if "idw" in arms:
        p_te = idw(dd["pos_anc"][m_obs], y[m_obs], dd["pos_anc"][m_te])
        p_obs = idw_loo(dd["pos_anc"][m_obs], y[m_obs])
        res["idw"] = metricar(p_te, p_obs)

    N = dd["n_nodes"]
    obs_val = np.zeros(N, dtype=np.float32)
    obs_flg = np.zeros(N, dtype=np.float32)
    esc = float(np.abs(y[m_obs]).mean()) or 1.0
    obs_val[idx[m_obs]] = y[m_obs] / esc
    obs_flg[idx[m_obs]] = 1.0
    X = torch.from_numpy(np.concatenate(
        [dd["X"], obs_val[:, None], obs_flg[:, None]], axis=1))

    yfull = torch.zeros(N, dtype=torch.float32)
    yfull[idx] = torch.from_numpy(y)

    from torch_geometric.data import Data
    from torch_geometric.loader import NeighborLoader
    data = Data(x=X, edge_index=dd["edge_index"], y=yfull)

    def mask(sel):
        m = torch.zeros(N, dtype=torch.bool)
        m[idx[sel]] = True
        return m

    for arm in arms:
        if arm == "idw":
            continue
        t0 = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        modelo, camadas = construir(arm, X.shape[1])
        modelo = modelo.to(DEV)
        viz = [-1] if camadas == 0 else (
            [8] * camadas if camadas <= 2 else [8, 8] + [4] * (camadas - 2))
        opt = torch.optim.AdamW(modelo.parameters(), lr=LR)
        lossf = nn.L1Loss()

        def loader(sel, shuffle):
            return NeighborLoader(data, num_neighbors=viz, batch_size=BATCH,
                                  input_nodes=mask(sel), shuffle=shuffle, num_workers=0)

        ld_tr, ld_va, ld_te = loader(m_obs, True), loader(m_val, False), loader(m_te, False)
        melhor, melhor_est = float("inf"), None
        for ep in range(EPOCHS):
            modelo.train()
            for bt in ld_tr:
                bt = bt.to(DEV)
                opt.zero_grad()
                p = modelo(bt.x, bt.edge_index)[:bt.batch_size]
                loss = lossf(p, bt.y[:bt.batch_size])
                loss.backward()
                opt.step()
            modelo.eval()
            tot = n = 0.0
            with torch.no_grad():
                for bt in ld_va:
                    bt = bt.to(DEV)
                    p = modelo(bt.x, bt.edge_index)[:bt.batch_size]
                    tot += float((p - bt.y[:bt.batch_size]).abs().sum())
                    n += bt.batch_size
            va = tot / max(n, 1)
            if va < melhor:
                melhor = va
                melhor_est = {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}

        if melhor_est:
            modelo.load_state_dict(melhor_est)
        modelo.eval()
        t_treino = time.time() - t0
        t_inf0 = time.time()
        preds, alvos = [], []
        with torch.no_grad():
            for bt in ld_te:
                bt = bt.to(DEV)
                p = modelo(bt.x, bt.edge_index)[:bt.batch_size]
                preds.append(p.cpu().numpy())
                alvos.append(bt.y[:bt.batch_size].cpu().numpy())
        t_inferencia = time.time() - t_inf0
        p_te = np.concatenate(preds)[:m_te.sum()]

        ld_obs = loader(m_obs, False)
        p_obs_l = []
        with torch.no_grad():
            for bt in ld_obs:
                bt = bt.to(DEV)
                p_obs_l.append(modelo(bt.x, bt.edge_index)[:bt.batch_size].cpu().numpy())
        p_obs = np.concatenate(p_obs_l)[:m_obs.sum()]

        sigma = None
        if MC_PASSES > 0:
            modelo.train()
            acum = np.zeros((MC_PASSES, len(p_te)), dtype=np.float32)
            with torch.no_grad():
                for t in range(MC_PASSES):
                    parc = []
                    for bt in loader(m_te, False):
                        bt = bt.to(DEV)
                        parc.append(modelo(bt.x, bt.edge_index)[:bt.batch_size].cpu().numpy())
                    acum[t] = np.concatenate(parc)[:len(p_te)]
            sigma = acum.std(axis=0)
            modelo.eval()

        vram = float(torch.cuda.max_memory_allocated() / 1024 ** 3) if torch.cuda.is_available() else 0.0
        n_par = sum(x.numel() for x in modelo.parameters())
        custo = {"seg": round(time.time() - t0),
                 "treino_s": round(t_treino, 1),
                 "inferencia_s": round(t_inferencia, 2),
                 "us_por_no_inferencia": round(1e6 * t_inferencia / max(len(p_te), 1), 2),
                 "vram_pico_gb": round(vram, 3),
                 "params_milhoes": round(n_par / 1e6, 4),
                 "mc_passes": MC_PASSES}
        res[arm] = metricar(p_te, p_obs, sigma=sigma, custo=custo)
        res[arm]["val_mae"] = melhor
        if SALVAR_PRED:
            PREDS.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                PREDS / f"{escopo}_seed{seed}_{arm}.npz",
                p_te=p_te.astype(np.float32), y_te=y[m_te].astype(np.float32),
                sigma=(sigma if sigma is not None else np.zeros(0, np.float32)),
                dist_te=dist_te.astype(np.float32), idx_te=idx[m_te],
                p_obs=p_obs.astype(np.float32), y_obs=y[m_obs].astype(np.float32),
                idx_obs=idx[m_obs])

        ex = res[arm].get("I_v22_extrapolacao", {})
        gr = ex.get("gap_ratio", ex.get("gap_ratio_ancora_in_sample", float("nan")))
        log(f"    seed{seed} {arm:6s}: MAE={res[arm]['test_mae']:.3f} m "
            f"gap={gr:.3f} p90={res[arm]['A_erro']['p90']:.2f} ({custo['seg']}s)")
        del modelo, melhor_est, ld_tr, ld_va, ld_te, ld_obs, preds, alvos, p_obs_l
        if sigma is not None:
            del acum
        mem_guard(f"pos-{arm}")

    del X, data, yfull, obs_val, obs_flg
    mem_guard("pos-quadrante-seed")
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--biomes", nargs="+", default=["mata_atlantica"])
    ap.add_argument("--quads", nargs="+", default=["Q1"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--arms", nargs="+", default=["idw", "mlp", "sage2"])
    ap.add_argument("--sem-sar", action="store_true")
    ap.add_argument("--bloco-por-bioma", action="store_true",
                    help="dimensiona o bloco do split pelo alcance de correlacao do "
                         "alvo (amazonia 52, pantanal 37, demais 33 celulas)")
    ap.add_argument("--saida", default="b1_kriging")
    a = ap.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    out: dict = {"config": vars(a)}
    for b in a.biomes:
        for q in a.quads:
            if not (QDIR / f"{b}_v18.5_{q}_gpu.pt").exists():
                log(f"{b}_{q}: grafo ausente, pulando")
                continue
            mem_guard(f"pre-carga {b}_{q}")
            dd = carregar(b, q, usar_sar=not a.sem_sar,
                          bloco_por_bioma=a.bloco_por_bioma)
            ck = f"{b}_{q}"
            out[ck] = {"feat_nomes": dd["feat_nomes"], "regime": dd["diag_regime"]}
            for s in a.seeds:
                out[ck][f"seed{s}"] = rodar_quadrante(dd, s, a.arms, ck)
                (RESULTS / f"{a.saida}.json").write_text(
                    json.dumps(out, indent=2, default=float), encoding="utf-8")
            for k in list(dd.keys()):
                dd[k] = None
            del dd
            mem_guard(f"pos-descarte {b}_{q}")
    log("===== B1 CONCLUIDO =====")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
