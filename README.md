# Operational Risk Loss Distribution Approach

Fits frequency and severity models to operational loss events and simulates annual aggregate losses to estimate 99.9% VaR and expected shortfall, with an illustrative Basel standardised-approach comparison.

**Data:** ALL SYNTHETIC. Twenty years of fixed-seed simulated loss events (973 events); they do not represent any real bank's losses. The Basel business indicator (USD 2 billion) is also an assumed input.

## Results

From `outputs/results.json`, `outputs/risk_metrics.csv` and `outputs/model_fit.csv` (USD, synthetic; 300,000 simulated years per model):

| Metric | Value |
|---|---:|
| Selected model (lowest AIC per marginal) | Negative binomial frequency, lognormal severity |
| Frequency AIC: negative binomial vs Poisson | 175.07 vs 250.02 |
| Annual mean loss | 3,043,716 |
| 99.9% annual VaR (95% Monte Carlo interval) | 11,298,962 (11,118,500 to 11,556,415) |
| 99.9% expected shortfall | 13,899,818 |
| 99.9% VaR with Pareto Type II severity instead | 18,066,681 |
| Illustrative Basel standardised capital | 184,680,979 |
| Selected VaR / illustrative Basel capital | 0.061 |

![Loss distributions](outputs/loss_distributions.png)

## How to run

Needs Python with numpy, pandas, scipy and matplotlib. From this directory:

```sh
python3 lda.py
python3 -m unittest -v
python3 verify.py
```

`lda.py` also regenerates `Project_Notes.md`. `verify.py` reruns the analysis, checks identical artifact hashes and reruns the tests, rewriting the logs under `outputs/`.

## Limits

- Educational model comparison on synthetic data, not a validated production capital model.
- The Monte Carlo interval reflects simulation noise only; it excludes parameter, model and data uncertainty, and a 20-year history cannot establish an extreme tail estimate.
- Model selection is in-sample AIC with no holdout.
- Fitted Pareto Type II can have an infinite mean or variance, so its tail estimates need care.
- The Basel figure is a formula illustration with a supplied business indicator, not regulatory advice. LDA VaR and standardised capital are different concepts.

## Details

An offline, synthetic-data portfolio project fitting frequency and severity models and simulating annual aggregate operational losses. Data do not represent real bank losses.

Run from this directory with the installed Python scientific stack:

```sh
python3 lda.py
python3 -m unittest -v
python3 verify.py
```

The analysis writes event and annual CSVs, model AIC scores, annual risk metrics, machine-readable results and a distribution figure under `outputs/`. It also regenerates `Project_Notes.md` from the executed results. The fixed seed makes results reproducible in the same dependency environment. No packages or network access are required beyond numpy, pandas, scipy and matplotlib.

After the initial analysis run, `verify.py` reruns the analysis, requires identical SHA-256 hashes of its artifacts, reruns the tests, and saves logs plus dependency versions in `outputs/verification.json`.

Synthetic history uses twenty years of negative binomial counts (mean 50, dispersion 8) and independent lognormal event severities (log median 25,000 USD, log standard deviation 1.4). Zero-event years are retained. Models are fitted by maximum likelihood; negative binomial uses a profiled mean and optimized dispersion. Both severity models fix location at zero. Poisson and negative binomial are crossed with lognormal and Pareto Type II (Lomax). Each combination simulates 300,000 annual losses in bounded batches. Selection uses marginal AIC on the full synthetic sample, without a holdout claim. USD is an illustrative unit.

The 99.9% annual VaR uses NumPy's linear empirical quantile. Expected shortfall is the sample average above VaR. The approximate 95% Monte Carlo interval uses binomial order statistics. It excludes fitting uncertainty and does not establish that an extreme tail estimate is reliable with a short history. Results also include analytic compound means where finite. Lomax can have infinite mean or variance depending on its fitted shape, so tail estimates require care.

The illustrative Basel standardised comparison uses a synthetic USD 2 billion business indicator. Marginal BIC rates are 12% up to USD 1 billion, 15% between USD 1 and 30 billion, and 18% beyond USD 30 billion. Loss component LC is 15 times the last ten synthetic years' average annual loss. ILM = ln(exp(1) - 1 + (LC/BIC)^0.8); capital = BIC times ILM. An ILM=1 scenario is also reported. Reference methodology: Basel Framework OPE25, standardised approach for operational risk (offline implementation from established formulas, not a verified current legal interpretation). The business indicator is supplied rather than computed from financial statements. Eligibility, national implementation, currency conversion, loss thresholds, recoveries and exclusions are omitted. This is a formula illustration, not regulatory advice or a claim about an actual bank's capital. Annual LDA VaR is not directly equivalent to standardised capital.

See `Project_Notes.md` for executed headline results. Tests cover bucket boundaries, the neutral multiplier case, zero-event aggregation, fitting and deterministic simulation.
