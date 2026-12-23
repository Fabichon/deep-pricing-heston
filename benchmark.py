"""
Comparaison du réseau avec ses deux concurrents : le Monte Carlo contrôlé, à précision égale, et la borne inférieure
par Fourier. Tous les temps partent d'un tableau NumPy et y reviennent, transferts compris.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import torch

from fourier import asian_lower_bound
from heston import STRIKE, sample_parameters
from model import predict
from monte_carlo import monte_carlo

PATH_GRID = (100, 200, 500, 1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000, 200_000)


def rmse(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).pow(2).mean().sqrt())


def median_seconds(fn: Callable[[], Any], device: torch.device, n_runs: int = 5) -> float:
    """Temps médian de `fn`, après un tour de chauffe."""

    def timed() -> float:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        fn()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter() - t0

    timed()
    return float(np.median([timed() for _ in range(n_runs)]))


def _errors(out: Dict[str, torch.Tensor], reference: Dict[str, torch.Tensor], keys: Sequence[str]) -> Dict[str, float]:
    """RMSE du prix, et RMSE de chaque dérivée rapportée à son amplitude (`dy0` à `dy7`)."""
    errors = {}
    for key in keys:
        if key == "price":
            errors[key] = rmse(out["price"], reference["price"])
        else:
            j = int(key[2:])
            errors[key] = rmse(out["dy"][:, j], reference["dy"][:, j]) / float(reference["dy"][:, j].pow(2).mean().sqrt())
    return errors


def find_equivalent_paths(
    p: torch.Tensor,
    reference: Dict[str, torch.Tensor],
    targets: Dict[str, float],
    path_grid: Sequence[int] = PATH_GRID,
    seeds: Sequence[int] = (1, 2, 3),
) -> Dict[str, Any]:
    """
    Nombre de chemins avec lequel le Monte Carlo atteint toutes les erreurs de `targets`.

    Entre deux points de la grille, l'erreur décroît en 1/sqrt(n) : on affine au lieu d'arrondir au point supérieur,
    ce qui avantagerait le réseau. Plusieurs graines lissent le hasard. None si la précision n'est jamais atteinte.
    """
    derivatives = any(key != "price" for key in targets)
    curve: List[Dict[str, float]] = []
    equivalent: Optional[int] = None
    for n_paths in path_grid:
        runs = [_errors(monte_carlo(p, n_paths, 500 + s, derivatives=derivatives), reference, list(targets)) for s in seeds]
        errors = {key: math.sqrt(sum(run[key] ** 2 for run in runs) / len(runs)) for key in targets}
        curve.append({"n_paths": n_paths, **errors})
        if equivalent is None and all(errors[key] <= targets[key] for key in targets):
            ratio = max((errors[key] / targets[key]) ** 2 for key in targets)
            equivalent = max(path_grid[0], math.ceil(n_paths * ratio))
    return {"n_paths": equivalent, "curve": curve}


def break_even_options(fixed_cost_s: float, other_s: float, nn_s: float) -> Optional[int]:
    """Nombre d'options à partir duquel le réseau amortit son coût fixe. None s'il n'est pas plus rapide."""
    return math.ceil(fixed_cost_s / (other_s - nn_s)) if other_s > nn_s else None


def run_benchmark(
    model: torch.nn.Module,
    p: torch.Tensor,
    reference: Dict[str, torch.Tensor],
    fixed_cost_s: float,
    search_cost_s: float,
    n_timed: int = 1_000_000,
    n_timed_mc: int = 1_000,
    path_grid: Sequence[int] = PATH_GRID,
) -> Dict[str, Any]:
    """Erreurs et temps des trois méthodes, pour le prix seul puis pour le prix et ses 8 dérivées."""
    device = p.device
    nn_out = predict(model, p)
    bound = asian_lower_bound_batched(p)
    spot = STRIKE * torch.exp(p[:, 0].double())
    delta = reference["delta"]
    errors = {
        "nn": {"price": rmse(nn_out["price"], reference["price"]), "delta": rmse(nn_out["delta"], delta)},
        "bound": {"price": rmse(bound["price"], reference["price"]), "delta": rmse(bound["dx"] / spot, delta)},
        "monte_carlo": {
            "price": float(reference["price_se"].pow(2).mean().sqrt()),
            "delta": float((reference["dy_se"][:, 0] / spot).pow(2).mean().sqrt()),
        },
    }
    generator = torch.Generator(device).manual_seed(4_242)
    many = sample_parameters(n_timed, generator, device).cpu().numpy()
    few = sample_parameters(n_timed_mc, generator, device).cpu().numpy()
    load = lambda array: torch.as_tensor(array, device=device)

    @torch.no_grad()
    def nn_price() -> np.ndarray:
        return model(load(many)).cpu().numpy()

    def nn_all() -> np.ndarray:
        out = predict(model, load(many))
        return torch.cat([out["price"][:, None], out["dy"]], 1).cpu().numpy()

    bound_s = median_seconds(lambda: asian_lower_bound_batched(load(few))["price"].cpu().numpy(), device, 3) / n_timed_mc
    comparisons: Dict[str, Any] = {}
    for name, keys, fn in (
        ("price", ["price"], nn_price),
        ("price_and_derivatives", ["price", *(f"dy{j}" for j in range(8))], nn_all),
    ):
        targets = _errors(nn_out, reference, keys)
        found = find_equivalent_paths(p, reference, targets, path_grid)
        nn_s = median_seconds(fn, device) / n_timed
        entry: Dict[str, Any] = {
            "targets": targets, **found, "nn_us": nn_s * 1e6, "mc_us": None, "speedup": None,
            "break_even": None, "break_even_with_search": None,
        }
        if found["n_paths"] is not None:
            derivatives = len(keys) > 1
            mc_s = median_seconds(
                lambda: monte_carlo(load(few), found["n_paths"], 9, derivatives=derivatives)["price"].cpu().numpy(), device, 3
            ) / n_timed_mc
            entry.update(
                mc_us=mc_s * 1e6, speedup=mc_s / nn_s, break_even=break_even_options(fixed_cost_s, mc_s, nn_s),
                break_even_with_search=break_even_options(fixed_cost_s + search_cost_s, mc_s, nn_s),
            )
        comparisons[name] = entry
    return {
        "rmse": errors, "comparisons": comparisons, "bound_us": bound_s * 1e6, "fixed_cost_s": fixed_cost_s,
        "search_cost_s": search_cost_s, "n_options": len(p),
    }


def asian_lower_bound_batched(p: torch.Tensor, batch: int = 100) -> Dict[str, torch.Tensor]:
    """La borne garde 51 transformées par option en mémoire : on procède par petits lots."""
    pieces = [asian_lower_bound(block) for block in p.split(batch)]
    return {key: torch.cat([piece[key] for piece in pieces]) for key in pieces[0]}
