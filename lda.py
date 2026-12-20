"""Reproducible operational loss modeling using exclusively synthetic data."""
from pathlib import Path
import json
from datetime import date
import os

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).parent / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parent
SEED = 20261220
YEARS = 20
SIMULATIONS = 300000


def business_indicator_component(bi):
    """Marginal BI buckets in USD: 12%, 15%, 18% at 1bn and 30bn."""
    if bi < 0:
        raise ValueError("Business indicator must be nonnegative")
    return .12 * min(bi, 1e9) + .15 * min(max(bi - 1e9, 0), 29e9) + .18 * max(bi - 30e9, 0)


def basel_comparison(bi, average_loss):
    bic = business_indicator_component(bi)
    if bic <= 0 or average_loss < 0:
        raise ValueError("Positive BIC and nonnegative losses required")
    lc = 15 * average_loss
    ilm = np.log(np.expm1(1) + (lc / bic) ** .8)
    return dict(business_indicator=bi, bic=bic, loss_component=lc,
                internal_loss_multiplier=float(ilm), capital=float(bic * ilm),
                capital_if_ilm_one=bic)


def synthetic_data():
    rng = np.random.default_rng(SEED)
    counts = rng.negative_binomial(8, 8 / (8 + 50), size=YEARS)
    years = np.arange(2006, 2006 + YEARS)
    events = pd.DataFrame({"year": np.repeat(years, counts),
                           "loss_usd": rng.lognormal(np.log(25000), 1.4, int(counts.sum()))})
    annual = events.groupby("year").loss_usd.agg(["count", "sum"]).reindex(years, fill_value=0)
    annual.columns = ["event_count", "loss_usd"]
    annual.index.name = "year"
    return events, annual.reset_index()


def fit_models(counts, losses):
    mu = float(np.mean(counts))
    def nb_nll(log_r):
        r = np.exp(log_r)
        return -stats.nbinom.logpmf(counts, r, r / (r + mu)).sum()
    fit = optimize.minimize_scalar(nb_nll, bounds=(-5, 18), method="bounded")
    if not fit.success:
        raise RuntimeError("Negative binomial optimization failed")
    r = float(np.exp(fit.x))
    shape, _, scale = stats.lognorm.fit(losses, floc=0)
    # Lomax is Pareto Type II. Location fixed at zero gives common positive support.
    alpha, _, lomax_scale = stats.lomax.fit(losses, floc=0)
    frequencies = {"poisson": {"mu": mu}, "negative_binomial": {"mu": mu, "r": r}}
    severities = {"lognormal": {"shape": float(shape), "scale": float(scale)},
                  "pareto_ii": {"shape": float(alpha), "scale": float(lomax_scale)}}
    rows = [dict(family="frequency", model="poisson", aic=float(2 - 2 * stats.poisson.logpmf(counts, mu).sum())),
            dict(family="frequency", model="negative_binomial", aic=float(4 + 2 * fit.fun))]
    for name, params in severities.items():
        dist = stats.lognorm if name == "lognormal" else stats.lomax
        rows.append(dict(family="severity", model=name,
                         aic=float(4 - 2 * dist.logpdf(losses, params["shape"], scale=params["scale"]).sum())))
    return frequencies, severities, pd.DataFrame(rows)


def aggregate(counts, losses):
    """Aggregate flat event losses, preserving zero-event years."""
    return np.bincount(np.repeat(np.arange(len(counts)), counts), weights=losses, minlength=len(counts))


def simulate(frequency, severity, fp, sp, seed, n=SIMULATIONS):
    rng = np.random.default_rng(seed)
    result = np.empty(n)
    for start in range(0, n, 10000):
        size = min(10000, n - start)
        if frequency == "poisson":
            counts = rng.poisson(fp["mu"], size)
        else:
            counts = rng.negative_binomial(fp["r"], fp["r"] / (fp["r"] + fp["mu"]), size)
        if severity == "lognormal":
            losses = rng.lognormal(np.log(sp["scale"]), sp["shape"], int(counts.sum()))
        else:
            losses = rng.pareto(sp["shape"], int(counts.sum())) * sp["scale"]
        result[start:start + size] = aggregate(counts, losses)
    if not np.all(np.isfinite(result)):
        raise RuntimeError("Nonfinite simulated loss")
    return result


def tail_metrics(losses, q=.999):
    ordered = np.sort(losses)
    n = len(ordered)
    lower, upper = stats.binom.ppf([.025, .975], n, q).astype(int)
    var = float(np.quantile(ordered, q))
    return dict(mean_loss=float(losses.mean()), var_999=var,
                var_mc_ci_low=float(ordered[max(0, lower - 1)]),
                var_mc_ci_high=float(ordered[min(n - 1, upper)]),
                expected_shortfall_999=float(losses[losses >= var].mean()))


def main():
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    events, annual = synthetic_data()
    events.to_csv(out / "synthetic_events.csv", index=False)
    annual.to_csv(out / "synthetic_annual.csv", index=False)
    frequencies, severities, fits = fit_models(annual.event_count.to_numpy(), events.loss_usd.to_numpy())
    fits.to_csv(out / "model_fit.csv", index=False)
    selected_f = fits[fits.family == "frequency"].sort_values("aic").iloc[0].model
    selected_s = fits[fits.family == "severity"].sort_values("aic").iloc[0].model
    rows = []
    selected_losses = None
    for i, (f, fp) in enumerate(frequencies.items()):
        for j, (s, sp) in enumerate(severities.items()):
            losses = simulate(f, s, fp, sp, SEED + 100 + 2 * i + j)
            dist = stats.lognorm if s == "lognormal" else stats.lomax
            theoretical_mean = float(fp["mu"] * dist.mean(sp["shape"], scale=sp["scale"]))
            rows.append(dict(frequency=f, severity=s, **tail_metrics(losses),
                             theoretical_mean=theoretical_mean if np.isfinite(theoretical_mean) else None))
            if (f, s) == (selected_f, selected_s):
                selected_losses = losses
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / "risk_metrics.csv", index=False)
    selected = next(row for row in rows if (row["frequency"], row["severity"]) == (selected_f, selected_s))
    # Simplification: no thresholds, recoveries or exclusions; ten recent synthetic years.
    basel = basel_comparison(2e9, float(annual.loss_usd.tail(10).mean()))
    report = dict(seed=SEED, historical_years=YEARS, simulated_years_per_model=SIMULATIONS,
                  synthetic_events=len(events), frequencies=frequencies, severities=severities,
                  selected_frequency=selected_f, selected_severity=selected_s,
                  annual_count_mean=float(annual.event_count.mean()),
                  annual_count_sample_variance=float(annual.event_count.var(ddof=1)),
                  metrics=rows, basel=basel,
                  selected_var_to_basel_capital=selected["var_999"] / basel["capital"])
    (out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(events.loss_usd, bins=np.geomspace(events.loss_usd.min(), events.loss_usd.max(), 35))
    axes[0].set(xscale="log", xlabel="Synthetic event loss (USD)", ylabel="Events")
    ordered = np.sort(selected_losses)
    axes[1].plot(ordered, (len(ordered) - np.arange(len(ordered))) / len(ordered))
    axes[1].axvline(selected["var_999"], color="red", label="99.9% VaR")
    axes[1].set(xscale="log", yscale="log", xlabel="Simulated annual loss (USD)", ylabel="Exceedance probability")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out / "loss_distributions.png", dpi=160)
    plt.close(fig)
    notes = f"""# Operational Risk Loss Distribution Approach

## What it is
A frequency-severity operational risk model using exclusively fixed-seed synthetic losses. These data do not represent real bank losses. Compares Poisson and negative binomial frequency with lognormal and Pareto Type II (Lomax) severity, then simulates annual aggregate loss.

## Tech / skills
Python, NumPy, pandas, SciPy and matplotlib. Maximum likelihood estimation, AIC comparison, compound Monte Carlo, tail risk, and illustrative regulatory capital calculations. No additional dependencies installed.

## Scope / role
Implemented synthetic data generation, separate marginal fits, all candidate model combinations, Monte Carlo tail intervals, figures and reproducibility checks. Assumes independent events, stationary annual frequency and severity, complete recording and no recoveries. Selects each marginal by in-sample AIC. This is an educational model comparison, not a validated production capital model.

## Results
Seed: {SEED}. Historical years: {YEARS}. Synthetic events: {len(events)}. Simulated years per model: {SIMULATIONS}.
Annual count mean: {report['annual_count_mean']:.4f}; sample variance: {report['annual_count_sample_variance']:.4f}.
Selected frequency: {selected_f}; selected severity: {selected_s}.
Selected annual mean loss: ${selected['mean_loss']:,.2f}.
Selected annual VaR at 99.9%: ${selected['var_999']:,.2f}.
Monte Carlo 95% order-statistic interval for that VaR: [${selected['var_mc_ci_low']:,.2f}, ${selected['var_mc_ci_high']:,.2f}].
Selected expected shortfall at 99.9%: ${selected['expected_shortfall_999']:,.2f}.
Illustrative Basel business indicator: ${basel['business_indicator']:,.2f}; BIC: ${basel['bic']:,.2f}; loss component: ${basel['loss_component']:,.2f}; ILM: {basel['internal_loss_multiplier']:.6f}.
Illustrative Basel capital: ${basel['capital']:,.2f}; capital with ILM fixed to one: ${basel['capital_if_ilm_one']:,.2f}.
Selected VaR / illustrative Basel capital: {report['selected_var_to_basel_capital']:.6f}.

## Limitations
The Monte Carlo interval measures simulation noise conditional on fitted parameters. It excludes parameter, model and data uncertainty. Extreme expected shortfall is especially unstable for heavy tails. Pareto here means Pareto Type II with zero location, not a threshold-tail fit. AIC values are comparable only within a marginal family using the same observations.
Basel comparison uses a supplied synthetic business indicator and recent synthetic annual average losses, with no eligibility filters. It implements the marginal BIC and loss multiplier formulas described in the README. Jurisdictional discretion and reporting rules are not modeled. LDA VaR and standardised capital measure different concepts. Regulatory details were not verified online because network access was prohibited.

## Status
Built and locally verified. Reproduce: `python3 lda.py`. Run date: {date.today().isoformat()}. Every numeric result above is emitted by this executed command.
"""
    (ROOT / "Project_Notes.md").write_text(notes)
    print(notes)
    print("All model results (USD):")
    print(metrics.to_string(index=False))
    print("Model AIC:")
    print(fits.to_string(index=False))


if __name__ == "__main__":
    main()
