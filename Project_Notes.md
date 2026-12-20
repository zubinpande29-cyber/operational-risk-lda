# Operational Risk Loss Distribution Approach

## What it is
A frequency-severity operational risk model using exclusively fixed-seed synthetic losses. These data do not represent real bank losses. Compares Poisson and negative binomial frequency with lognormal and Pareto Type II (Lomax) severity, then simulates annual aggregate loss.

## Tech / skills
Python, NumPy, pandas, SciPy and matplotlib. Maximum likelihood estimation, AIC comparison, compound Monte Carlo, tail risk, and illustrative regulatory capital calculations. No additional dependencies installed.

## Scope / role
Implemented synthetic data generation, separate marginal fits, all candidate model combinations, Monte Carlo tail intervals, figures and reproducibility checks. Assumes independent events, stationary annual frequency and severity, complete recording and no recoveries. Selects each marginal by in-sample AIC. This is an educational model comparison, not a validated production capital model.

## Results
Seed: 20261220. Historical years: 20. Synthetic events: 973. Simulated years per model: 300000.
Annual count mean: 48.6500; sample variance: 366.1342.
Selected frequency: negative_binomial; selected severity: lognormal.
Selected annual mean loss: $3,043,715.93.
Selected annual VaR at 99.9%: $11,298,961.94.
Monte Carlo 95% order-statistic interval for that VaR: [$11,118,500.21, $11,556,415.20].
Selected expected shortfall at 99.9%: $13,899,818.22.
Illustrative Basel business indicator: $2,000,000,000.00; BIC: $270,000,000.00; loss component: $50,976,408.68; ILM: 0.684004.
Illustrative Basel capital: $184,680,979.32; capital with ILM fixed to one: $270,000,000.00.
Selected VaR / illustrative Basel capital: 0.061181.

## Limitations
The Monte Carlo interval measures simulation noise conditional on fitted parameters. It excludes parameter, model and data uncertainty. Extreme expected shortfall is especially unstable for heavy tails. Pareto here means Pareto Type II with zero location, not a threshold-tail fit. AIC values are comparable only within a marginal family using the same observations.
Basel comparison uses a supplied synthetic business indicator and recent synthetic annual average losses, with no eligibility filters. It implements the marginal BIC and loss multiplier formulas described in the README. Jurisdictional discretion and reporting rules are not modeled. LDA VaR and standardised capital measure different concepts. Regulatory details were not verified online because network access was prohibited.

## Status
Built and locally verified. Reproduce: `python3 lda.py`. Run date: 2026-12-20. Every numeric result above is emitted by this executed command.
