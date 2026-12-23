# Asian options under Heston with differential learning

*[Version française](README.md)*

A neural network prices an Asian option under stochastic volatility, along with its 8 sensitivities, in **0.1 µs per option** (in batches of one million, on an RTX 3090). For the price, that is **29,000 to 78,000 times faster** than an optimised Monte Carlo of the same accuracy. For the price and its 8 derivatives, it is 96,000 to 244,000 times faster. The range comes from the training seed. Against a good Fourier approximation, the ratio is about 10,000.

This is the third project in a series, after [Black-Scholes](https://github.com/Fabichon/deep-pricing-black-scholes) and [Asian options](https://github.com/Fabichon/deep-pricing-asian-options) (both in French).

## The question

Huge and Savine (2020) train a network on **a single simulated path per option**, provided it also learns from the derivatives of that path. For the same compute time, is that better than fewer options priced accurately?

**Short answer:**

- With a single path per option and cheap labels, learning the derivatives **divides the price error by 2.8 to 3.1**.
- The best split **depends on the budget**. With 1 s of simulation, one path per option is the differential network's best choice for derivatives, and one of its best for the price. With 10 s, **1,000 well-controlled paths on fewer options** come out ahead for both networks.
- With such accurate labels, the two networks are equally good on the price. The differential network keeps an edge on most derivatives, but not on Delta, where the price-only network is better.

![Error by budget split](en/study.png)

## Results

### At equal budget

Errors on 2,000 test options with 10 s of simulation, averaged over 3 seeds. The mean price is €17.5 for a strike of 100. Both networks get the same simulation and training time, so the price-only network sees more paths and makes 2.4 times more updates. Each network gets 4 tuning trials per row; the row without a control reuses the settings of the next one.

| Control | Paths per option | Price: price-only | Price: differential | 8 derivatives: price-only | 8 derivatives: differential |
|---|---|---|---|---|---|
| none | 1 | €0.127 | **€0.040** | 22.7% | **7.1%** |
| free | 1 | €0.065 | **€0.023** | 13.6% | **4.4%** |
| free | 10 | €0.034 | **€0.017** | 8.2% | **2.7%** |
| free | 100 | €0.024 | **€0.014** | 5.6% | **2.8%** |
| free | 1,000 | **€0.028** | €0.031 | **7.1%** | 11.4% |
| free | 10,000 | €0.033 | **€0.031** | 8.6% | **6.6%** |
| exact | 1 | **€0.067** | €0.092 | **15.1%** | 27.7% |
| exact | 10 | **€0.029** | €0.031 | **7.6%** | 9.2% |
| exact | 100 | €0.013 | €0.013 | 3.6% | **3.1%** |
| exact | 1,000 | €0.009 | **€0.008** | 2.8% | **2.1%** |
| exact | 10,000 | €0.010 | **€0.008** | 3.2% | **2.2%** |

Derivative errors are relative to the size of each derivative. The "free" control uses the geometric payoff conditional on the variance path. The "exact" control uses the geometric price computed by Fourier inversion, which is more accurate but more expensive.

With 1 s of simulation:

| Control | Paths per option | Price: price-only | Price: differential | 8 derivatives: price-only | 8 derivatives: differential |
|---|---|---|---|---|---|
| free | 1 | €0.073 | **€0.027** | 14.4% | **4.7%** |
| free | 10 | €0.059 | **€0.033** | 13.3% | **8.6%** |
| free | 100 | €0.107 | **€0.069** | **20.3%** | 32.8% |
| free | 1,000 | €0.089 | **€0.081** | **18.2%** | 25.9% |
| free | 10,000 | €0.090 | **€0.050** | 19.7% | **11.6%** |
| exact | 1 | €0.240 | **€0.162** | 36.6% | **25.0%** |
| exact | 10 | **€0.093** | €0.102 | 16.9% | **15.6%** |
| exact | 100 | **€0.044** | €0.054 | **9.0%** | 14.9% |
| exact | 1,000 | €0.030 | **€0.028** | 8.2% | **7.1%** |
| exact | 10,000 | €0.046 | **€0.023** | 10.9% | **6.0%** |

For the differential network, a single path per option (€0.027) matches 1,000 controlled paths (€0.028) on the price and gives its best derivatives. Only the 10,000-path split does better on the price (€0.023).

Differential learning does not win everywhere. At 10 s, it does worse with the free control and 1,000 paths, and with the exact control and a single path. With a single path, the exact control costs far more than the path itself: the budget only buys 189,205 options, against 67,661,768 with the free control.

### Final networks

100 s of simulation, 1,000 paths per option, exact control, averaged over 3 seeds:

| Test error | Price-only | Differential |
|---|---|---|
| Price | €0.0046 | €0.0050 |
| Price, Feller satisfied | €0.0042 | €0.0043 |
| Price, Feller violated | €0.0054 | €0.0063 |
| Delta | 0.0009 | 0.0013 |
| Gamma R² (never trained on) | 0.994 | 0.994 |
| v0 sensitivity | 1.5% | 0.9% |
| κ sensitivity | 2.5% | 1.9% |
| θ sensitivity | 0.9% | 1.0% |
| ξ sensitivity | 3.0% | 2.4% |
| ρ sensitivity | 2.8% | 2.5% |

![Sensitivities against spot](en/sensitivities.png)

### Against Monte Carlo and Fourier

The competitor is a Monte Carlo with the exact control variate. I find the number of paths that matches the network's accuracy, then time both methods, data transfers included.

| | Network | Equivalent Monte Carlo | Ratio | Pays off from |
|---|---|---|---|---|
| Price | 0.047 µs | 3,675 µs (87,219 paths) | ×78,000 | 141,000 options |
| Price + 8 derivatives | 0.101 µs | 24,661 µs (176,374 paths) | ×244,000 | 21,000 options |

![Accuracy and speed](en/benchmark.png)

How to read these numbers:

- The network measured here is the first differential seed. Its price error (€0.0040) is the best of the three; the mean is €0.0050. With the other two seeds, the ratio drops to 59,000 and 29,000 for the price, and to 124,000 and 96,000 with the derivatives (assuming Monte Carlo time is proportional to the number of paths).
- In the second row, Monte Carlo has to match the network on all 9 quantities. The ρ sensitivity is the noisiest and sets the number of paths, so Monte Carlo is more accurate than the network on the others.
- The pay-off point includes data generation and training. Adding this network's 40 tuning trials raises it to 1,234,000 and 184,000 options.
- The budgets leave out the validation set shared by both networks: 1,000 options at 100,000 paths, or about 14 s of compute. That is more than the 1 s and 10 s budgets themselves. The pay-off point leaves out this set, the 3-seed grid and the other network's tuning.
- The 200,000-path points and the timing of Monte Carlo with derivatives were measured after the main study, on the same test set with the same seeds.
- The Fourier lower bound (Fusai and Kyriakou) has a price error of €0.0077, slightly worse than the network, but it is more accurate on Delta (0.0004). It takes 452 µs per option and needs no training, so against it the network only pays off from 1,100,000 options.

## Two problems along the way

**The Euler scheme gives the right price but poor derivatives.** When the variance reaches zero, the derivative of its square root blows up. In a case where the Feller condition is violated, the v0 sensitivity estimated from batches of 100,000 paths has a standard deviation of 12.1 with Euler, against 0.17 with Andersen's QE scheme, for a value of 28.7. QE greatly reduces the problem but does not remove it everywhere (see the limitations).

![Euler against QE](en/schemes.png)

**A gradient spike could silently kill training.** In a first version of the study, some seeds failed badly. Replaying one of them showed the gradient norm jumping to 1,548, against 0.2 normally, after which the network's output stayed stuck at zero. Keeping the best checkpoint hid the failure. The norm is now clipped, a test checks it, and the whole study was rerun.

## The model

Arithmetic Asian call with 50 averaging dates, under Heston. The price is homogeneous in S and K, so 8 inputs are enough:

| Input | Range |
|---|---|
| ln(S/K) | −0.5 to 0.5 |
| Maturity T | 0.1 to 2 years |
| Rate r | 1% to 5% |
| Variances v0 and θ | 0.01 to 0.25 |
| Mean reversion κ | 0.5 to 5 |
| Volatility of variance ξ | 0.1 to 1 |
| Correlation ρ | −0.9 to 0 |

The Feller condition is violated for 31% of the test options, which are kept.

The network has 3 layers of 256 units (134,145 parameters) and an output that is always positive. Its derivatives come from automatic differentiation, so prices and sensitivities are consistent.

## Limitations

- Parameters are drawn uniformly, with no calibration to market data. Outside the ranges above, the network comes with no guarantee.
- The strike, the number of dates and the payoff type are fixed at training time (any strike can be rescaled to 100 by homogeneity).
- When the Feller condition is strongly violated, pathwise derivatives stay very noisy, even with QE. With κ = 0.5, θ = 0.01 and ξ = 1, the v0 sensitivity estimated from batches of 100,000 paths ranges from 27 to 60, for a value of about 50. Standard errors of the derivatives are unreliable there.
- There is a single simulation step per date. With 4 steps, the price difference stays within measurement noise, about €0.004. A bias of that size, close to the error of the best networks, cannot be ruled out. The network and Monte Carlo share this scheme.
- Timings come from a single machine. The full study ran on 24 GB cards and may run out of memory on smaller ones.

## Reproducing the results

```bash
git clone https://github.com/Fabichon/deep-pricing-heston.git
cd deep-pricing-heston
pip install -r requirements.txt
pytest                    # tests
python study.py --quick   # reduced version, results in quick_results/
python study.py           # full study, about 2 h on two RTX 3090s
```

Code comments, the notebook and the charts produced by `study.py` are in French.

| File | Role |
|---|---|
| `heston.py` | Simulation (QE scheme with martingale correction) |
| `fourier.py` | Exact geometric price and lower bound |
| `monte_carlo.py` | Pathwise labels, prices and sensitivities with control variates |
| `model.py` | Network and training |
| `study.py` | Full study |
| `benchmark.py`, `plots.py` | Comparisons and charts |
| `Deep_Pricing_Heston.ipynb` | Step-by-step walkthrough |
| `results_summary.json` | Study results |

## References

- B. Huge and A. Savine, *Differential Machine Learning*, 2020.
- L. Andersen, *Simple and efficient simulation of the Heston stochastic volatility model*, Journal of Computational Finance, 2008.
- B. Kim and I.-S. Wee, *Pricing of geometric Asian options under Heston's stochastic volatility model*, Quantitative Finance, 2014.
- G. Fusai and I. Kyriakou, *General optimized lower and upper bounds for discrete and continuous arithmetic Asian options*, Mathematics of Operations Research, 2016.
