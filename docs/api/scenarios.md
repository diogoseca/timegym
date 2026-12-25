# Scenarios and references

**In short.** A `Scenario` is a recipe for a kind of series. `generate(seed)`
draws one `Case` from it: the past your model sees (`case.task`), the future
that then happened (`case.observed`), and the answer key (`case.reference`):
the expected value and the spread of every future step, given that past. Your
model never sees the future or the answer key; only the scorer does.
[Synthetic scenarios](../stress-cases.md) describes each recipe in plain terms.

`Scenario(kind, history_length=120, horizon=12, parameters={}, n_targets=1,
seed=0).generate(seed=None)` returns a `Case(task, observed, reference, manifest)`.
Core kinds: `white_noise`, `trend`, `seasonal`, `ar1`, `random_walk`. Kinds for
the textbook's distinctions: `ar2`, `damped_trend`, `multiplicative_seasonal`,
`seasonal_random_walk`, `ma1`. Additional joint-capable kinds: `composite`, `merton_jump_diffusion`, `garch`,
`markov_switching`. Parameters are
validated and serialized in their resolved form, including target-wise values
and the innovation correlation matrix. The four additional controlled families
resolve their parameters once at construction; create a new `Scenario` to change
them. Their scalar manifests retain scalar values, accepting a one-target
`correlation` without adding dependence fields. All random draws use local generators.

`Case` is defined in `timegym.contracts` and is also importable from `timegym` and
`timegym.scenarios`.

`scenario.display_name` provides the same parameter-aware name used in plots.
Configurations and reports record the identifiers, not the display names.

| Identifier | Display name | What a shock does |
| --- | --- | --- |
| `white_noise` | Gaussian white noise (fixed mean) | A fresh deviation from a fixed mean; no carryover |
| `trend` | Linear trend + white noise | A fresh deviation from a deterministic line; no carryover |
| `seasonal` | Seasonality + white noise | A fresh deviation from a deterministic cycle; no carryover |
| `ar1` | Stationary AR(1) | Its effect decays, possibly alternating in sign |
| `random_walk`, `drift=0` | Random walk without drift | Its effect persists in the level |
| `random_walk`, nonzero `drift` | Random walk with drift | Its effect persists, alongside an expected change per step |
| `damped_trend` | Damped trend | It moves the slope, which fades by `phi` per step, and the level, where it stays |
| `multiplicative_seasonal` | Trend × seasonality + white noise | A fresh deviation from a line times a cycle |
| `seasonal_random_walk` | Seasonal random walk | Its effect persists at its step of the cycle, every cycle after |
| `ma1` | MA(1) | It counts at its own step and the next |

A random walk is **not white noise in levels**. It accumulates white-noise
innovations: `Y[t] = Y[t-1] + drift + epsilon[t]`. Its increments, after
subtracting the drift, are white noise. By contrast, the `trend` scenario is
`Y[t] = intercept + slope*t + epsilon[t]`: only its deterministic mean trends;
the noise does not accumulate. With known parameters, a scalar random walk's
conditional variance at horizon `h` is `h*sigma**2`, whereas white noise,
linear trend plus white noise and fixed seasonality plus white noise all have
variance `sigma**2` at each horizon.
A walk with zero drift can still appear to trend in one realization.

`drift` defaults to zero and can differ across targets. Plot facets label each
target separately; a case combining zero and nonzero drifts is labeled
“Random walk (mixed drift across targets)” in aggregate views. The helper
`timegym.scenarios.scenario_label(kind, parameters=None, *, target_index=None)` also
formats recorded manifest parameters and leaves unknown custom kind names
unchanged.

`Reference.mean` and `variance` are H × D; `covariance` is (H·D) × (H·D) in
horizon-major C order. `sample(n_samples, seed)` returns S × H × D and
`quantile(levels)` returns H × D × Q. `forecast(n_samples=256, seed=0, levels=DEFAULT_LEVELS)` constructs
an explicitly privileged reference forecast for diagnostic calibration.
`timegym.contracts.DEFAULT_LEVELS` is `(0.1, 0.5, 0.9)`; it also supplies the
default marginal levels for the Gaussian AR(1) model.

The five core families have exact known-parameter Gaussian reference laws. For AR(1), |phi| < 1 and the
history starts in its stationary distribution. A random walk starts at its
configured intercept at index zero. Future innovations are integrated out.

`ar2` is a stationary AR(2), `Y[t] - mean = phi1*(Y[t-1] - mean) +
phi2*(Y[t-2] - mean) + epsilon[t]`, defaulting to `phi1=1.0, phi2=-0.5,
sigma=1.0`. It requires `phi1 + phi2 < 1`, `phi2 - phi1 < 1` and `|phi2| < 1`
and starts in its stationary distribution. With complex roots its shocks ring
and fade, giving irregular cycles with no fixed period. It is a known-parameter
kind but not one of `CORE_KINDS`, so the default suite is unchanged.

The rows of `MORE_PATTERNS` ([More rows by name](scorecard.md#more-rows-by-name))
use seven more kinds; the eighth row, `unrelated_input`, draws `random_walk`
and hands each case an input:

```text
damped_trend:             b[t] = phi*b[t-1] + e[t],  level[t] = level[t-1] + b[t],  Y[t] = level[t]
multiplicative_seasonal:  Y[t] = (intercept + slope*t) * (1 + amplitude*sin(2*pi*t/period)) + e[t]
seasonal_random_walk:     Y[t] = Y[t-period] + e[t]
ma1:                      Y[t] = mean + e[t] + theta*e[t-1]
double_seasonal:          Y[t] = mean + amplitude*sin(2*pi*t/period) + amplitude2*sin(2*pi*t/period2) + e[t]
outliers:                 Y[t] = mean + e[t] + outlier_size*J[t],  J[t] = 1 with chance outlier_rate, history only
intermittent:             Y[t] = O[t] * max(1, round(size + e[t])),  O[t] = 1 with chance rate
```

Defaults: `damped_trend` `phi=0.95, sigma=0.1`; `multiplicative_seasonal`
`intercept=5, slope=0.1, amplitude=0.3, period=12, sigma=1`;
`seasonal_random_walk` `amplitude=1, period=12, sigma=1`; `ma1` `theta=0.8,
sigma=1`; `double_seasonal` `amplitude=1, period=7, amplitude2=1, period2=30,
sigma=1`; `outliers` `sigma=1, outlier_rate=0.05, outlier_size=8`; `intermittent`
`rate=0.2, size=5, sigma=1`; every other `mean` and `intercept` is 0. The `Scenario` docstring
below says how each one starts.

The steps to forecast of `outliers` have no spikes, so its answer key is the
plain level. `intermittent` makes whole numbers, so its answer key is not
Gaussian: a `SimulationReference` with the exact mean and variance that
draws futures from the counts' own law; its targets are independent, and
`correlation` other than 0 is refused.

`ar1`, `ar2`, `random_walk`, `damped_trend`, `seasonal_random_walk` and `ma1`
accept an optional `noise` parameter: the
standard deviation of measurement noise added to each observation of the
hidden process. The noise is drawn after the process shocks, so changing it
keeps the hidden path. With `noise` set (and always for `ar2`, `damped_trend`,
`seasonal_random_walk` and `ma1`, whose slope, cycle or latest shock is hidden) the reference is
the exact Kalman-filter prediction given the noisy history, and
`reference.conditioning["reference_method"]` is `"kalman_filter"`. Without
`noise`, `ar1` and `random_walk` keep their analytic references and manifests.

The five core families are listed by `timegym.scenarios.CORE_KINDS`, derived from
the scenario defaults. `timegym.scenarios.default_scenarios(history_length=120,
horizon=12, *, n_targets=1, seed=0)` creates fresh specifications for those families.
The old `Pipeline.test()` drew them when given no scenarios; `Pipeline.run()`
draws the scorecard's ten kinds instead.

## Signatures

**Deprecated members below.** `Scenario(context_length=...)` and
`scenario.context_length` still work, warn and will be removed in a later
release: use `history_length` ([Upgrading](../guides/upgrading.md)).

::: timegym.Scenario

::: timegym.Case

::: timegym.Reference

::: timegym.SimulationReference

::: timegym.scenarios.scenario_label

::: timegym.scenarios.default_scenarios
