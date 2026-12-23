"""
Réseau de pricing et ses deux entraînements : sur les valeurs seules, ou sur les valeurs et leurs dérivées.

L'entraînement différentiel suit Huge & Savine (2020) : les labels peuvent être très bruités, un seul chemin par
option, car chaque chemin fournit aussi les 8 dérivées du payoff. Gamma n'est jamais appris.
"""

from __future__ import annotations

import multiprocessing as mp
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from heston import HIGH, LOW, STRIKE, sample_parameters
from monte_carlo import path_labels

KINDS = ("valeur", "diff")
MAX_GRAD_NORM = 1.0  # un pic de gradient isolé peut bloquer la sortie positive à zéro


class PricingNet(nn.Module):
    """MLP SiLU : 8 paramètres de `heston.NAMES` vers le prix pour un strike de 100, positif par construction."""

    def __init__(self, y_mean: float, y_std: float, beta: float = 5.0, width: int = 256, depth: int = 3) -> None:
        super().__init__()
        low, high = torch.tensor(LOW), torch.tensor(HIGH)
        self.register_buffer("center", 0.5 * (low + high))
        self.register_buffer("scale", (high - low) / 12**0.5)  # écart-type d'une loi uniforme
        self.register_buffer("y_mean", torch.tensor(float(y_mean)))
        self.register_buffer("y_std", torch.tensor(float(y_std)))
        self.register_buffer("beta", torch.tensor(float(beta)))  # raideur de la sortie positive près de zéro
        layers: List[nn.Module] = []
        size = len(LOW)
        for _ in range(depth):
            layers += [nn.Linear(size, width), nn.SiLU()]
            size = width
        self.net = nn.Sequential(*layers, nn.Linear(size, 1))

    def forward(self, p: torch.Tensor) -> torch.Tensor:
        raw = self.net((p - self.center) / self.scale).squeeze(-1)
        return F.softplus(self.beta * (raw * self.y_std + self.y_mean)) / self.beta


def predict(model: nn.Module, p: torch.Tensor, gamma: bool = False, batch_size: int = 100_000) -> Dict[str, torch.Tensor]:
    """Prix, 8 dérivées `dy`, Delta et, si demandé, Gamma. Tout vient du réseau par autodifférentiation."""
    pieces = []
    for block in p.split(batch_size):
        leaf = block.detach().requires_grad_(True)
        price = model(leaf)
        dy = torch.autograd.grad(price.sum(), leaf, create_graph=gamma)[0]
        spot = STRIKE * torch.exp(block[:, 0])
        out = {"price": price.detach(), "dy": dy.detach(), "delta": dy[:, 0].detach() / spot}
        if gamma:
            d2x = torch.autograd.grad(dy[:, 0].sum(), leaf)[0][:, 0]
            out["gamma"] = (d2x - dy[:, 0].detach()) / spot**2
        pieces.append(out)
    return {key: torch.cat([piece[key] for piece in pieces]) for key in pieces[0]}


@dataclass(frozen=True)
class Job:
    """Un entraînement complet, génération des labels comprise."""

    kind: str
    control: str
    seed: int
    n_options: int
    n_paths: int
    n_updates: int
    lr: float = 5e-3
    lam: float = 0.1
    beta: float = 5.0
    batch_size: int = 4_096


def build_labels(job: Job, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Paramètres, labels et dérivées éventuelles. Chaque graine a ses propres options et ses propres chemins."""
    if job.kind not in KINDS:
        raise ValueError(f"Entraînement inconnu : {job.kind}")
    p = sample_parameters(job.n_options, torch.Generator(device).manual_seed(10_000 + job.seed), device)
    y, dy = path_labels(p, job.n_paths, 20_000 + job.seed, derivatives=job.kind == "diff", control=job.control, chunk_paths=500_000)
    return p, y, dy


def run_job(
    job: Job, validation: Dict[str, torch.Tensor], device: torch.device, n_evals: int = 100
) -> Tuple[PricingNet, Dict[str, Any]]:
    """
    Génère les labels, entraîne, et garde le réseau dont l'erreur de prix en validation est la plus faible.

    Perte = MSE du prix / variance + lam * moyenne, sur les 8 dérivées, de MSE / carré moyen des labels. Une dérivée
    très bruitée pèse donc moins, sans réglage dérivée par dérivée.
    """
    t0 = time.perf_counter()
    p, y, dy = build_labels(job, device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    y_mean, y_var = float(y.mean()), float(y.var())
    dy_weight = None if dy is None else 1.0 / dy.pow(2).mean(0).clamp_min(1e-12)
    _synchronize(device)
    label_time = time.perf_counter() - t0

    torch.manual_seed(job.seed)
    model = PricingNet(y_mean, y_var**0.5, job.beta).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=job.lr, fused=device.type == "cuda")
    warmup = max(1, job.n_updates // 20)
    schedule = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        [
            torch.optim.lr_scheduler.LinearLR(optimizer, 0.05, 1.0, warmup),
            torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, max(1, job.n_updates - warmup), eta_min=job.lr * 1e-3),
        ],
        milestones=[warmup],
    )
    generator = torch.Generator(device).manual_seed(30_000 + job.seed)
    batch = min(job.batch_size, job.n_options)
    every = max(1, job.n_updates // n_evals)
    history: Dict[str, Any] = {"steps": [], "val_rmse": [], "label_time_s": label_time}
    best, best_state = float("inf"), {}
    t0 = time.perf_counter()
    for step in range(1, job.n_updates + 1):
        index = torch.randint(job.n_options, (batch,), device=device, generator=generator)
        x = p[index]
        if dy is None:
            loss = F.mse_loss(model(x), y[index]) / y_var
        else:
            x.requires_grad_(True)
            price = model(x)
            grad = torch.autograd.grad(price.sum(), x, create_graph=True)[0]
            loss = F.mse_loss(price, y[index]) / y_var
            loss = loss + job.lam * ((grad - dy[index]).pow(2).mean(0) * dy_weight).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
        optimizer.step()
        schedule.step()
        if step % every == 0 or step == job.n_updates:
            with torch.no_grad():
                rmse = float((model(validation["p"]) - validation["price"]).pow(2).mean().sqrt())
            history["steps"].append(step)
            history["val_rmse"].append(rmse)
            if rmse < best:
                best, best_state = rmse, {k: v.clone() for k, v in model.state_dict().items()}
    _synchronize(device)
    history["train_time_s"] = time.perf_counter() - t0
    model.load_state_dict(best_state)
    model.eval()
    scale = validation["dy"].pow(2).mean(0).sqrt()
    dy_rmse = (predict(model, validation["p"])["dy"] - validation["dy"]).pow(2).mean(0).sqrt()
    history["val_price_rmse"] = best
    history["collapsed"] = not rmse < 3 * best  # l'erreur finale trahit une panne que `best_state` masquerait
    history["val_dy_rel"] = (dy_rmse / scale).tolist()
    return model, history


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


_worker: Dict[str, Any] = {}


def _init_worker(validation: Dict[str, Any], devices: "mp.Queue[str]") -> None:
    device = torch.device(devices.get())
    _worker.update(device=device, validation={k: torch.as_tensor(v, device=device) for k, v in validation.items()})


def _run_in_worker(job: Job) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    model, history = run_job(job, _worker["validation"], _worker["device"])
    torch.cuda.empty_cache()
    return {k: v.cpu().numpy() for k, v in model.state_dict().items()}, history


def run_jobs(
    jobs: Sequence[Job], validation: Dict[str, torch.Tensor], workers_per_gpu: int = 2
) -> List[Tuple[PricingNet, Dict[str, Any]]]:
    """Répartit les entraînements sur tous les GPU (en série sur CPU). L'ordre de `jobs` est conservé."""
    if not torch.cuda.is_available():
        return [run_job(job, validation, torch.device("cpu")) for job in jobs]
    ctx = mp.get_context("spawn")
    names = [f"cuda:{i}" for i in range(torch.cuda.device_count())] * workers_per_gpu
    devices = ctx.Queue()
    for name in names:
        devices.put(name)
    arrays = {k: v.cpu().numpy() for k, v in validation.items()}
    torch.cuda.empty_cache()  # rend aux processus fils la mémoire gardée en réserve
    results = []
    with ctx.Pool(min(len(names), len(jobs)), _init_worker, (arrays, devices)) as pool:
        for i, (state, history) in enumerate(pool.imap(_run_in_worker, jobs), 1):
            model = PricingNet(0.0, 1.0)
            model.load_state_dict({k: torch.as_tensor(v) for k, v in state.items()})
            results.append((model.to(validation["p"].device).eval(), history))
            print(f"  [{i}/{len(jobs)}] {_describe(jobs[i - 1])} : {history['val_price_rmse']:.4f} €", flush=True)
    return results


def _describe(job: Job) -> str:
    return f"{job.kind:6s} {job.control:11s} {job.n_options:>10,} options x {job.n_paths:>6,} chemins, graine {job.seed}"
