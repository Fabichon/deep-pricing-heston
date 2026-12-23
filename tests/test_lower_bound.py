"""Tests de la borne inférieure asiatique par Fourier (Fusai & Kyriakou)."""

from __future__ import annotations

import math

import pytest
import torch

from fourier import asian_lower_bound, geometric_asian_call
from heston import feller_ok, sample_parameters
from monte_carlo import monte_carlo

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def domain_sample(n, seed=0):
    return sample_parameters(n, torch.Generator(DEVICE).manual_seed(seed), DEVICE)


def test_single_date_is_the_european_price():
    p = domain_sample(100)
    torch.testing.assert_close(
        asian_lower_bound(p, n_dates=1)["price"], geometric_asian_call(p, n_dates=1), atol=2e-3, rtol=0
    )


def test_bound_lies_between_geometric_price_and_monte_carlo():
    p = domain_sample(200, seed=1)
    bound = asian_lower_bound(p)["price"]
    mc = monte_carlo(p, 40_000, seed=2)
    assert (bound >= geometric_asian_call(p) - 2e-3).all()
    assert (bound <= mc["price"] + 5 * mc["price_se"] + 2e-3).all()
    gap = mc["price"] - bound
    assert float(gap.pow(2).mean().sqrt()) < 0.05
    assert (~feller_ok(p)).any()


def test_tiny_vol_of_vol_matches_black_scholes_bound():
    """Même borne calculée directement sous Black-Scholes : une racine, puis une somme de lois normales."""
    x, T, r, sigma, n = 0.05, 1.5, 0.03, 0.3, 50
    j = torch.arange(1, n + 1, dtype=torch.float64)
    t = T * j / n
    std = math.sqrt(T * (n + 1) * (2 * n + 1) / (6 * n**2))
    vol = sigma * T * j * (2 * n + 1 - j) / (2 * n**2) / std
    log_drift = x + r * t - 0.5 * vol**2
    low, high = -20.0, 20.0
    for _ in range(100):
        z = 0.5 * (low + high)
        low, high = (z, high) if float(torch.exp(log_drift + vol * z).mean()) < 1 else (low, z)
    cdf = lambda d: torch.special.ndtr(torch.as_tensor(d, dtype=torch.float64))
    expected = 100 * math.exp(-r * T) * float((torch.exp(x + r * t) * cdf(vol - z)).mean() - cdf(-z))
    p = torch.tensor([[x, T, r, sigma**2, 2.0, sigma**2, 1e-4, 0.0]], dtype=torch.float64, device=DEVICE)
    assert float(asian_lower_bound(p)["price"]) == pytest.approx(expected, abs=1e-3)


def test_delta_matches_finite_differences():
    p = domain_sample(100, seed=3).double()
    up, down = p.clone(), p.clone()
    up[:, 0] += 1e-3
    down[:, 0] -= 1e-3
    diff = (asian_lower_bound(up)["price"] - asian_lower_bound(down)["price"]) / 2e-3
    torch.testing.assert_close(asian_lower_bound(p)["dx"], diff, atol=5e-2, rtol=2e-3)


def test_far_out_of_the_money_is_clean():
    p = torch.tensor([[-0.5, 0.1, 0.03, 0.01, 2.0, 0.01, 0.1, -0.5]], dtype=torch.float64, device=DEVICE)
    out = asian_lower_bound(p)
    assert abs(float(out["price"])) < 1e-4 and abs(float(out["dx"])) < 1e-3
