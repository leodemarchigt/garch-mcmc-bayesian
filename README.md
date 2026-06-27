# Bayesian GARCH(1,1) Estimation via MCMC

Bayesian estimation of GARCH(1,1) volatility parameters using a Metropolis-Hastings MCMC sampler, applied to S&P 500 daily log-returns (2012–2025). Implemented in MATLAB as a course project.

---

## Overview

The GARCH(1,1) model captures two well-known stylized facts of financial returns: **volatility clustering** and **time-varying conditional variance**. Classical estimation via Maximum Likelihood yields point estimates; this project instead recovers full **posterior distributions** over the parameters (μ, ω, α, β) through Bayesian inference, which explicitly quantifies parameter uncertainty.

The posterior is intractable in closed form, so we use a **Gaussian random-walk Metropolis-Hastings** sampler with carefully tuned proposal covariance to achieve ~23–25% acceptance rate (the theoretically optimal range for high-dimensional targets).

---

## Model

The GARCH(1,1) conditional variance equation:

$$r_t = \mu + \varepsilon_t, \quad \varepsilon_t \sim \mathcal{N}(0, \sigma_t^2)$$

$$\sigma_t^2 = \omega + \alpha \, \varepsilon_{t-1}^2 + \beta \, \sigma_{t-1}^2$$

Stationarity requires α + β < 1.

### Priors

| Parameter | Prior | Rationale |
|-----------|-------|-----------|
| μ | N(0, 0.1²) | Near-zero mean for daily returns |
| ω | Gamma(3, 0.01) | Positive baseline variance |
| α | Beta(6, 54) | Centered near 0.1, shock sensitivity |
| β | Beta(18, 3) | Centered near 0.88, high persistence |

---

## Results

MCMC was run for **1,500,000 iterations** with a **150,000-sample burn-in**.

| Parameter | Bayes Estimate | MLE |
|-----------|---------------|-----|
| μ | 7.85 × 10⁻⁴ | — |
| ω | 4.03 × 10⁻⁶ | — |
| α | 0.1697 | ~0.17 |
| β | 0.7934 | ~0.79 |

The lower ω and higher α (relative to long-run S&P 500 benchmarks) reflect the turbulent 2012–2025 period, which includes COVID-19 volatility spikes. The Bayesian posteriors are wider than MLE confidence intervals, correctly reflecting residual parameter uncertainty.

### Diagnostic plots

Trace plots (post burn-in) confirm good chain mixing. Posterior histograms are unimodal and well-behaved for all four parameters.

![MCMC Diagnostics](diagnostic.png)
![Posterior vs MLE](stime_vere.png)

---

## Repository Structure

```
.
├── main.m                    # Full MATLAB implementation
├── S_P_500_Dati_Storici.csv  # S&P 500 daily closing prices (2012–2025)
├── diagnostic.png            # Trace plots and posterior histograms
├── stime_vere.png            # Posterior distributions with Bayes/MLE overlay
└── GARCH_MCMC.pdf            # Full project report
```

---

## How to Run

1. Open MATLAB (tested on R2021b+).
2. Place `main.m` and `S_P_500_Dati_Storici.csv` in the same folder.
3. Run `main.m`.

The script will:
- Load and preprocess S&P 500 prices into log-returns
- Plot historical prices and rolling statistics
- Run the MH sampler (warning: ~1.5M iterations, takes a few minutes)
- Plot MCMC diagnostics and posterior distributions
- Print Bayes estimates and MLE comparison to the console

> To speed up experimentation, reduce `n_iter` and `burn_in` proportionally.

---

## Key Concepts Demonstrated

- **GARCH(1,1)** conditional volatility modeling
- **Bayesian inference** with informative priors
- **Metropolis-Hastings** algorithm from scratch (no toolboxes)
- MCMC **tuning**: proposal scaling, acceptance rate, burn-in
- **Convergence diagnostics**: trace plots, posterior histograms
- Comparison of **Bayesian vs. MLE** estimates

---

## Dependencies

- MATLAB (no additional toolboxes required)

---

## References

- Bollerslev, T. (1986). *Generalized Autoregressive Conditional Heteroskedasticity*. Journal of Econometrics.
- Gelman, A. et al. (2013). *Bayesian Data Analysis*, 3rd ed.
- Roberts, G. O., Gelman, A., & Gilks, W. R. (1997). *Weak convergence and optimal scaling of random walk Metropolis algorithms*. Annals of Applied Probability.
