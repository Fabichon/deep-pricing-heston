"""Tests du simulateur QE et de ses dérivées par chemin."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from heston import NAMES, feller_ok, path_labels, sample_parameters, simulate

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#        x    T    r     v0      kappa theta   xi   rho
MILD = [0.0, 1.0, 0.03, 0.0625, 2.0, 0.0625, 0.3, -0.5]
HARD = [0.0, 1.0, 0.03, 0.0625, 2.0, 0.0625, 0.8, -0.8]  # Feller violée


def repeat(point, n, dtype=torch.float32):
    return torch.tensor(point, dtype=dtype, device=DEVICE).expand(n, 8)


def normals(n_steps, n, seed=0, dtype=torch.float32):
    return torch.randn(n_steps, 2, n, device=DEVICE, dtype=dtype, generator=torch.Generator(DEVICE).manual_seed(seed))


def mean_se(x):
    return float(x.double().mean()), float(x.double().std()) / math.sqrt(x.numel())


def test_parameters_stay_in_domain_and_cover_both_feller_regimes():
    p = sample_parameters(10_000, torch.Generator(DEVICE).manual_seed(0), DEVICE)
    ok = feller_ok(p)
    assert p.shape == (10_000, 8) and 0.2 < float(ok.float().mean()) < 0.8
    i = {name: k for k, name in enumerate(NAMES)}
    assert torch.equal(ok, 2 * p[:, i["kappa"]] * p[:, i["theta"]] >= p[:, i["xi"]] ** 2)


@pytest.mark.parametrize("point", [MILD, HARD])
def test_discounted_spot_is_a_martingale(point):
    """Avec un strike négligeable, le payoff à une date vaut e^(-rT) S_T, dont la moyenne est S."""
    deep = [math.log(1e4), *point[1:]]
    n = 400_000
    payoff, _, _ = simulate(repeat(deep, n), normals(50, n), n_dates=1)
    mean, se = mean_se(payoff)
    assert abs(mean - (1e6 - 100 * math.exp(-0.03))) < 4 * se


def test_small_vol_of_vol_gives_black_scholes_asian():
    point = [0.05, 1.0, 0.03, 0.04, 2.0, 0.04, 0.005, 0.0]
    n = 200_000
    payoff, geo, _ = simulate(repeat(point, n, torch.float64), normals(50, n, dtype=torch.float64))
    rng = np.random.default_rng(1)
    logs = np.cumsum((0.03 - 0.02) / 50 + 0.2 * math.sqrt(1 / 50) * rng.standard_normal((n, 50)), axis=1)
    spot = 100 * math.exp(0.05)
    for ours, average in ((payoff, np.exp(logs).mean(1)), (geo, np.exp(logs.mean(1)))):
        ref = math.exp(-0.03) * np.maximum(spot * average - 100, 0)
        mean, se = mean_se(ours)
        assert abs(mean - ref.mean()) < 4 * math.hypot(se, ref.std() / math.sqrt(n))


@pytest.mark.parametrize("point", [MILD, HARD])
def test_conditional_control_and_its_derivatives_have_zero_mean(point):
    n = 400_000
    p = repeat(point, n).clone().requires_grad_(True)
    _, geo, geo_given_vol = simulate(p, normals(50, n))
    control = geo - geo_given_vol
    grad = torch.autograd.grad(control.sum(), p)[0]
    for value in (control.detach(), *grad.T):
        mean, se = mean_se(value)
        assert abs(mean) < 4 * se


@pytest.mark.parametrize("point", [MILD, HARD])
def test_path_derivatives_match_finite_differences(point):
    """Même aléa des deux côtés : l'écart ne vient que de la dérivation, y compris quand la variance touche zéro."""
    n, z = 1_000_000, normals(50, 1_000_000)
    p = repeat(point, n).clone().requires_grad_(True)
    grad = torch.autograd.grad(simulate(p, z)[0].sum(), p)[0].double()
    assert torch.isfinite(grad).all()
    for j, name in enumerate(NAMES):
        h = 0.01 if name == "x" else 0.02 * abs(point[j])
        up, down = repeat(point, n).clone(), repeat(point, n).clone()
        up[:, j] += h
        down[:, j] -= h
        with torch.no_grad():
            diff = (simulate(up, z)[0].double() - simulate(down, z)[0].double()) / (2 * h)
        mean, se = mean_se(grad[:, j] - diff)
        scale = float(grad[:, j].abs().mean())
        assert abs(mean) < 4 * se + 0.004 * scale, name


def test_labels_average_paths_and_control_reduces_noise():
    p = repeat(MILD, 20_000)
    noisy, noisy_d = path_labels(p, 1, seed=1, derivatives=True, control=False)
    clean, clean_d = path_labels(p, 1, seed=1, derivatives=True, control=True)
    averaged, _ = path_labels(p, 16, seed=2, derivatives=False, control=True)
    assert noisy_d.shape == clean_d.shape == (20_000, 8)
    assert float(clean.std()) < 0.5 * float(noisy.std())
    assert (clean_d.std(0) < noisy_d.std(0)).all()
    assert float(averaged.std()) == pytest.approx(float(clean.std()) / 4, rel=0.1)
    assert abs(float(clean.mean() - noisy.mean())) < 4 * float(noisy.std()) / math.sqrt(20_000)


def test_labels_are_reproducible_and_do_not_depend_on_requesting_derivatives():
    p = sample_parameters(500, torch.Generator(DEVICE).manual_seed(3), DEVICE)
    with_d, _ = path_labels(p, 10, seed=5, derivatives=True)
    without, none = path_labels(p, 10, seed=5, derivatives=False)
    assert none is None
    torch.testing.assert_close(with_d, without)
