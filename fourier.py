"""
Formules semi-analytiques sous Heston, par inversion de Fourier.

Le logarithme de la moyenne géométrique est une combinaison linéaire des log-prix aux 50 dates. Sous Heston, sa
fonction génératrice s'obtient par une récurrence affine, date par date, en partant de la dernière (Kim & Wee, 2014).
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Tuple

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
