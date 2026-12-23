"""
Labels d'entraînement et Monte Carlo de référence, avec la moyenne géométrique comme variable de contrôle.

    "conditional" : payoff géométrique moins son espérance sachant le chemin de variance. Gratuit.
    "exact"       : payoff géométrique moins son prix exact par Fourier. Bien plus efficace, mais coûte une inversion
                    par option. Corrige aussi une partie du biais de discrétisation.

Ces contrôles sont de moyenne nulle pour tout jeu de paramètres, donc leurs dérivées aussi. Avec un coefficient de 1,
rien n'est à estimer : ils marchent avec un seul chemin, et une seule rétropropagation donne les 8 sensibilités.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch

from fourier import geometric_asian_call
from heston import N_DATES, simulate

CONTROLS = ("none", "conditional", "exact")
CHUNK_PATHS = 1_000_000  # environ 7 Go avec les dérivées ; de plus petits lots sous-utilisent le GPU
CHUNK_OPTIONS = 1_000


def _exact(q: torch.Tensor, n_dates: int, derivatives: bool, n_nodes: int = 128) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Prix géométrique exact et ses 8 dérivées."""
    leaf = q.double().detach().requires_grad_(derivatives)
    with torch.set_grad_enabled(derivatives):
        price = geometric_asian_call(leaf, n_dates=n_dates, n_nodes=n_nodes)
    grad = torch.autograd.grad(price.sum(), leaf)[0] if derivatives else None
    return price.detach(), grad


def path_labels(
    p: torch.Tensor,
    n_paths: int,
    seed: int,
    derivatives: bool,
    control: str,
    chunk_paths: int = CHUNK_PATHS,
    chunk_options: int = 2_000,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Labels d'entraînement : moyenne de `n_paths` chemins par option, et ses 8 dérivées si demandé."""
    if control not in CONTROLS:
        raise ValueError(f"Contrôle inconnu : {control}")
    generator = torch.Generator(p.device).manual_seed(seed)
    y = torch.empty(len(p), device=p.device)
    dy = torch.empty(len(p), 8, device=p.device) if derivatives else None
    n_chunk = max(1, chunk_paths // n_paths)
    for start in range(0, len(p), n_chunk):
        block = slice(start, start + n_chunk)
        q = p[block].detach().requires_grad_(derivatives)
        z = torch.randn(N_DATES, 2, len(q), n_paths, device=p.device, generator=generator)
        with torch.set_grad_enabled(derivatives):
            payoff, geo, geo_given_vol = simulate(q[:, None, :], z)
            value = {"none": payoff, "conditional": payoff - (geo - geo_given_vol), "exact": payoff - geo}[control]
            value = value.mean(1)
        if dy is not None:
            dy[block] = torch.autograd.grad(value.sum(), q)[0]
        y[block] = value.detach()
    if control == "exact":
        for start in range(0, len(p), chunk_options):
            block = slice(start, start + chunk_options)
            price, grad = _exact(p[block], N_DATES, derivatives, n_nodes=64)
            y[block] += price.float()
            if dy is not None:
                dy[block] += grad.float()
    return y, dy


def _optimal_price(first: torch.Tensor, second: torch.Tensor, n: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Prix et erreur standard avec les coefficients optimaux des deux contrôles, à partir des moments de
    (payoff, contrôle conditionnel, reste jusqu'au prix exact). Régularisés vers 1 quand il y a peu de chemins.
    """
    cov = second - first.unsqueeze(-1) * first.unsqueeze(-2)
    c_yc, c_cc = cov[:, 0, 1:], cov[:, 1:, 1:]
    ridge = 20.0 / n * c_cc.diagonal(dim1=1, dim2=2).sum(1) + 1e-9
    c_reg = c_cc + ridge[:, None, None] * torch.eye(2, dtype=cov.dtype, device=cov.device)
    beta = 1.0 + torch.linalg.solve(c_reg, (c_yc - c_cc.sum(2)).unsqueeze(2)).squeeze(2)
    weights = torch.cat([torch.ones_like(beta[:, :1]), -beta], dim=1)
    variance = torch.einsum("ni,nij,nj->n", weights, cov, weights).clamp_min(0.0)
    return (weights * first).sum(1), torch.sqrt(variance / max(n - 1, 1))


def _path_derivatives(q: torch.Tensor, z: torch.Tensor, n_dates: int) -> Tuple[Tuple[torch.Tensor, ...], torch.Tensor]:
    """Sorties du simulateur par chemin, et 8 dérivées de (payoff - payoff géométrique) par chemin."""
    leaf = q[:, None, :].expand(-1, z.shape[-1], -1).detach().requires_grad_(True)
    outputs = simulate(leaf, z, n_dates)
    grad = torch.autograd.grad((outputs[0] - outputs[1]).sum(), leaf)[0]
    return tuple(v.detach() for v in outputs), grad


def monte_carlo(
    p: torch.Tensor,
    n_paths: int,
    seed: int,
    derivatives: bool = False,
    gamma: bool = False,
    n_dates: int = N_DATES,
    substeps: int = 1,
    chunk_paths: int = CHUNK_PATHS,
    gamma_bump: float = 0.01,
) -> Dict[str, torch.Tensor]:
    """
    Prix (strike 100) avec son erreur standard et, si demandé, ses 8 dérivées `dy` dans l'ordre de `heston.NAMES`.

    `gamma` ajoute Delta et Gamma par rapport au spot. Gamma est une différence finie de la dérivée par chemin en x,
    avec le même aléa des deux côtés.
    """
    derivatives = derivatives or gamma
    generator = torch.Generator(p.device).manual_seed(seed)
    n_chunk = max(1, min(CHUNK_OPTIONS, chunk_paths))
    pieces: List[Dict[str, torch.Tensor]] = []
    for start in range(0, len(p), n_chunk):
        q = p[start : start + n_chunk]
        exact, exact_grad = _exact(q, n_dates, derivatives)
        shifts: List[torch.Tensor] = []
        if gamma:
            for sign in (1.0, -1.0):
                shifted = q.clone()
                shifted[:, 0] += sign * gamma_bump
                shifts.append(shifted)
            up, down = (_exact(s, n_dates, True)[1][:, :1] for s in shifts)
            exact_grad = torch.cat([exact_grad, (up - down) / (2 * gamma_bump)], dim=1)

        first = second = grad_sum = grad_square = 0.0
        done = 0
        while done < n_paths:  # simple précision par lot, cumul en double
            m = min(n_paths - done, max(1, chunk_paths // len(q)))
            z = torch.randn(n_dates * substeps, 2, len(q), m, device=p.device, generator=generator)
            if derivatives:
                (payoff, geo, conditional), grad = _path_derivatives(q, z, n_dates)
                if gamma:
                    up, down = (_path_derivatives(s, z, n_dates)[1][..., :1] for s in shifts)
                    grad = torch.cat([grad, (up - down) / (2 * gamma_bump)], dim=2)
                grad_sum = grad_sum + grad.sum(1).double()
                grad_square = grad_square + (grad * grad).sum(1).double()
            else:
                with torch.no_grad():
                    payoff, geo, conditional = simulate(q[:, None, :], z, n_dates)
            values = torch.stack([payoff, geo - conditional, conditional - exact.float()[:, None]], dim=2)
            first = first + values.sum(1).double()
            second = second + (values.transpose(1, 2) @ values).double()
            done += m

        price, price_se = _optimal_price(first / n_paths, second / n_paths, n_paths)
        out = {"price": price, "price_se": price_se}
        if derivatives:
            mean = grad_sum / n_paths
            variance = (grad_square / n_paths - mean * mean).clamp_min(0.0)
            estimate, se = mean + exact_grad, torch.sqrt(variance / max(n_paths - 1, 1))
            out.update(dy=estimate[:, :8], dy_se=se[:, :8])
            if gamma:
                spot = 100.0 * torch.exp(q[:, 0].double())
                out["delta"] = estimate[:, 0] / spot
                out["gamma"] = (estimate[:, 8] - estimate[:, 0]) / spot**2
                out["gamma_se"] = se[:, 8] / spot**2
        pieces.append(out)
    return {key: torch.cat([piece[key] for piece in pieces]) for key in pieces[0]}
