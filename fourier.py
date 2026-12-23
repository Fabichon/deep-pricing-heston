"""
Formules semi-analytiques sous Heston, par inversion de Fourier.

Le logarithme de la moyenne géométrique est une combinaison linéaire des log-prix aux 50 dates. Sous Heston, sa
fonction génératrice s'obtient par une récurrence affine, date par date, en partant de la dernière (Kim & Wee, 2014).

La borne inférieure de l'option arithmétique (Fusai & Kyriakou, 2016) remplace l'exercice optimal par la condition
« moyenne géométrique au-dessus d'un seuil ». On garde le meilleur seuil.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Dict, Tuple

import numpy as np
import torch

from heston import N_DATES, STRIKE


@lru_cache(maxsize=16)
def _legendre(n_nodes: int, y_max: float) -> Tuple[np.ndarray, np.ndarray]:
    nodes, weights = np.polynomial.legendre.leggauss(n_nodes)
    return 0.5 * y_max * (nodes + 1.0), 0.5 * y_max * weights


def _riccati_step(
    a: torch.Tensor, b: torch.Tensor, dt: torch.Tensor, r: torch.Tensor,
    kappa: torch.Tensor, theta: torch.Tensor, xi: torch.Tensor, rho: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    E[exp(a ln(S_t+dt / S_t) + b v_t+dt)] = exp(A + B v_t). Renvoie (A, B).

    Écrit avec q = (1 - e^(-D dt)) / D, pour ne jamais diviser par une quantité qui s'annule quand xi tend vers 0.
    """
    c = a * a - a
    beta = kappa - rho * xi * a
    disc = torch.sqrt(beta * beta - xi * xi * c)
    decay = torch.exp(-disc * dt)
    q = (1.0 - decay) / disc
    # Solution de B' = xi²/2 B² - beta B + c/2 avec B(0) = b
    denom = 0.5 * (1.0 + decay) + 0.5 * (beta - xi * xi * b) * q
    b_next = (0.5 * b * (1.0 + decay) + 0.5 * (c - beta * b) * q) / denom
    # Intégrale de B : (beta - disc) dt / xi² - 2 ln(denom) / xi², où beta - disc = xi² c / (beta + disc)
    integral = c * dt / (beta + disc) - 2.0 * torch.log(denom) / (xi * xi)
    return r * a * dt + kappa * theta * integral, b_next


def _reference_variance(p: torch.Tensor, n_dates: int) -> torch.Tensor:
    """Variance du log de la moyenne géométrique si la variance suivait exactement sa trajectoire moyenne."""
    _, T, _, v0, kappa, theta, _, _ = (c.unsqueeze(1) for c in p.unbind(1))
    dt = T / n_dates
    j = torch.arange(n_dates, dtype=p.dtype, device=p.device)
    mean_var = theta * dt + (v0 - theta) * torch.exp(-kappa * dt * j) * (1 - torch.exp(-kappa * dt)) / kappa
    return (((n_dates - j) / n_dates) ** 2 * mean_var).sum(1, keepdim=True)


def _nodes(variance: torch.Tensor, n_nodes: int, y_max: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fréquences et poids, à l'échelle de l'écart-type du log de la moyenne géométrique."""
    y, w = _legendre(n_nodes, y_max)
    scale = torch.sqrt(variance.detach())
    return torch.as_tensor(y, device=scale.device) / scale, torch.as_tensor(w, device=scale.device) / scale


def geometric_asian_call(
    p: torch.Tensor, n_dates: int = N_DATES, n_nodes: int = 128, y_max: float = 40.0
) -> torch.Tensor:
    """
    Prix du Call sur moyenne géométrique, strike 100. Dérivable par autograd. Une seule date donne l'européen.

    On n'inverse que l'écart avec une loi log-normale de même espérance, dont le prix est connu. L'intégrande est
    alors petite, et l'inversion reste précise pour les faibles variances et les strikes éloignés.
    """
    p = p.double()
    x, T, r, v0, kappa, theta, xi, rho = (c.unsqueeze(1) for c in p.unbind(1))
    dt = T / n_dates
    variance = _reference_variance(p, n_dates)
    u, w = _nodes(variance, n_nodes, y_max)
    # Première colonne : exposant 1, qui donne l'espérance. Ensuite : 1/2 + iu, le contour d'inversion.
    s = torch.cat([torch.ones_like(x) + 0j, 0.5 + 1j * u], dim=1)
    log_mgf, b = s * x, torch.zeros_like(s)
    for j in range(1, n_dates + 1):
        step, b = _riccati_step(s * j / n_dates, b, dt, r, kappa, theta, xi, rho)
        log_mgf = log_mgf + step
    mgf = torch.exp(log_mgf + b * v0)
    forward, std = mgf[:, :1].real, torch.sqrt(variance)
    log_mean = torch.log(forward) - 0.5 * variance
    contour = s[:, 1:]
    log_normal = torch.exp(contour * log_mean + 0.5 * contour * contour * variance)
    integral = (w * (mgf[:, 1:] - log_normal).real / (u * u + 0.25)).sum(1, keepdim=True) / math.pi
    d2 = log_mean / std
    price = forward * torch.special.ndtr(d2 + std) - torch.special.ndtr(d2) - integral
    return STRIKE * (torch.exp(-r * T) * price).squeeze(1)


@torch.no_grad()
def asian_lower_bound(
    p: torch.Tensor, n_dates: int = N_DATES, n_nodes: int = 128, y_max: float = 20.0, n_thresholds: int = 48
) -> Dict[str, torch.Tensor]:
    """
    Borne inférieure du Call arithmétique, strike 100, et sa dérivée `dx` par rapport à x = ln(S / K).

    borne = e^(-rT) max_k E[(A - 1) 1{ln G > k}]. On inverse, comme pour le prix géométrique, le seul écart avec un
    modèle à variance déterministe, où tout est gaussien. Le seuil optimal annule sa propre dérivée : `dx` s'obtient
    donc à seuil fixe.
    """
    p = p.double()
    x, T, r, v0, kappa, theta, xi, rho = (c[:, None, None] for c in p.unbind(1))
    dt = T / n_dates
    variance = _reference_variance(p, n_dates)
    u, w = _nodes(variance, n_nodes, y_max)
    s = 1j * u.unsqueeze(1)

    # Transformées E[S_j / K * G^s] pour chaque date j, et E[G^s]. On remonte le temps : la ligne j s'ajoute quand on
    # atteint sa date, à partir de la récurrence commune aux dates postérieures.
    common_a, common_b = torch.zeros_like(s), torch.zeros_like(s)
    rows_a, rows_b = s[:, :0], s[:, :0]
    for i in range(n_dates, 0, -1):
        exponent = s * (n_dates - i + 1) / n_dates
        rows_a, rows_b = torch.cat([rows_a, common_a], dim=1), torch.cat([rows_b, common_b], dim=1)
        step, rows_b = _riccati_step(exponent + 1.0, rows_b, dt, r, kappa, theta, xi, rho)
        rows_a = rows_a + step
        step, common_b = _riccati_step(exponent, common_b, dt, r, kappa, theta, xi, rho)
        common_a = common_a + step
    asset = torch.exp((s + 1.0) * x + rows_a + rows_b * v0).flip(1)
    unit = torch.exp(s * x + common_a + common_b * v0)

    # Mêmes quantités avec la variance déterministe
    j = torch.arange(1, n_dates + 1, dtype=p.dtype, device=p.device)[None, :, None]
    step_var = theta * dt + (v0 - theta) * torch.exp(-kappa * dt * (j - 1)) * (1 - torch.exp(-kappa * dt)) / kappa
    weight = (n_dates - j + 1) / n_dates
    covariance = torch.cumsum(weight * step_var, dim=1)  # Cov(ln S_j, ln G)
    log_mean = (x + r * dt * j - 0.5 * torch.cumsum(step_var, dim=1)).mean(1, keepdim=True)
    forward = torch.exp(x + r * dt * j)
    total = variance.unsqueeze(2)
    unit_ref = torch.exp(s * log_mean + 0.5 * s * s * total)
    asset_gap = (asset - forward * torch.exp(s * covariance) * unit_ref).mean(1)
    unit_gap = (unit - unit_ref).squeeze(1)

    # Seuils : le meilleur est juste sous le strike, d'autant plus bas que la variance totale est grande
    span = 0.35 * step_var.sum(1) + 1e-4
    k = -span * torch.linspace(0.0, 1.0, n_thresholds, dtype=p.dtype, device=p.device)
    kernel = torch.exp(-1j * u.unsqueeze(1) * k.unsqueeze(2)) * (w / (1j * u)).unsqueeze(1) / math.pi
    std = torch.sqrt(variance)
    d = (log_mean.squeeze(2) - k) / std
    # Au-delà de 10 écarts-types, le noyau oscille plus vite que la grille : la correction, nulle en pratique, est omise
    kernel = torch.where(d.unsqueeze(2).abs() < 10.0, kernel, 0.0)
    asset_part = (forward * torch.special.ndtr(d.unsqueeze(1) + covariance / std.unsqueeze(2))).mean(1)
    asset_part = asset_part + (kernel * asset_gap.unsqueeze(1)).real.sum(2)
    unit_part = torch.special.ndtr(d) + (kernel * unit_gap.unsqueeze(1)).real.sum(2)
    value, best = (asset_part - unit_part).max(1)
    discount = STRIKE * torch.exp(-r * T)[:, 0, 0]
    return {"price": discount * value, "dx": discount * asset_part.gather(1, best[:, None]).squeeze(1)}
