# bayes-knn

A Rust library implementing the probabilistic nearest-neighbour
classifier of Holmes and Adams (2002), including multiclass outcomes. It samples
the neighbourhood size `k` and neighbour strength `beta`, then averages class
probabilities over their posterior draws.

The crate provides fitting, posterior predictive probabilities and 95% credible
intervals, class predictions, posterior summaries, convergence diagnostics, and
distance-based anomaly scores.

## Run

```sh
cargo run --release --example basic_usage
cargo test
cargo clippy --all-targets -- -D warnings
```

`cargo run --release --example basic_usage` fits a small two-class example with four chains and prints
predictions, posterior summaries, diagnostics, and anomaly distances. Use release
builds for real datasets.

## Crate layout

```text
Cargo.toml                      Package metadata and dependencies
src/lib.rs                      Library entry point and public API
src/{error,math,neighbours,options,prior,sampler}.rs
                                Implementation modules
src/tests.rs                    Unit tests (including private internals)
examples/basic_usage.rs          Runnable example using the public API
tests/public_api.rs              Tests of downstream library usage
tests/prediction_memory.rs       Peak-allocation regression test
tests/fixtures/                 Reference data for numerical regression tests
README.md
LICENSE
```

Cargo discovers the library from `src/lib.rs` and the example from `examples/`;
no `src/main.rs` or explicit `[lib]` section is needed. The package name is
`bayes-knn`, and Rust code imports it as `bayes_knn`.

Before publishing, `cargo package` builds and verifies the crate archive locally.
The library has not yet been published to crates.io.

## Use as a dependency

To use the library from another Rust project, add a local dependency:

```toml
[dependencies]
bayes-knn = { path = "/path/to/bayes-knn" }
```

## Quick start

```rust
use bayes_knn::ndarray::array;
use bayes_knn::{fit_bayesknn, predict_proba, predict_class, FitOptions};

fn main() -> bayes_knn::Result<()> {
    // Rows are observations; columns are predictors.
    let x = array![[0.0], [0.2], [3.8], [4.0]];
    let y = ["a", "a", "b", "b"];
    let options = FitOptions::builder()
        .k_values([1, 2])
        .nsamples(1_000)
        .seed(42)
        .build()?;
    let fit = fit_bayesknn(x.view(), &y, &options)?;
    let test = array![[0.1], [3.9]];
    let pred = predict_proba(&fit, test.view())?;
    println!("Classes: {:?}", pred.classes);
    println!("Mean probabilities: {:?}", pred.p_mean);
    println!("Predictions: {:?}", predict_class(&fit, test.view())?.yhat);
    println!("{fit}");
    Ok(())
}
```

Standardize predictors or otherwise put them on a common scale **before** fitting.
Inputs are borrowed `ndarray::ArrayView2<f64>` matrices: pass `x.view()` from
an owned `Matrix` (an alias for `Array2<f64>`). Sliced, transposed, reversed, and
broadcast views are supported. Fitting makes one owned, contiguous row-major
copy; prediction reads query views directly without copying the matrix. The
crate re-exports `ndarray`, so construction macros and array types are available
through `bayes_knn::ndarray`. Probability summaries use `Array2<f64>`, probability
draws use `Array3<f64>`, and anomaly draws use `Array2<f64>`, all in contiguous
row-major storage. One-dimensional labels, parameter draws, and anomaly summaries
remain vectors. Labels can be strings, integers, or other types
implementing `Ord + Clone`; probability columns follow sorted class order.
Invalid inputs return `Result::Err`.

Construct settings with `FitOptions::builder()`, configure them through methods,
and call `build()?` to validate them. `FitOptions::default()` remains available
for the default configuration. Read settings through getters such as
`options.nsamples()` and `options.beta_prior()`. To modify an existing
configuration, use `options.into_builder()` (or clone it first).

Errors are structured variants, for example `Error::FeatureCountMismatch {
expected, actual }` and `Error::InvalidKValues { values, n_train }`. Match these
variants instead of parsing error messages. The error enum and output structs
are non-exhaustive to allow future additions; use a fallback match arm for
errors and `..` when destructuring outputs. Result fields remain directly readable.

## API

| Function                                | Result                                                   |
|-----------------------------------------|----------------------------------------------------------|
| `fit_bayesknn(x.view(), &y, &options)`        | Fitted model and posterior draws                         |
| `predict_proba_mean(&fit, test.view())`       | `p_mean`, `classes`; no intervals or probability draws |
| `predict_proba(&fit, test.view())`            | `p_mean`, `p_lo`, `p_hi`, `classes`; `p_draws: None` |
| `predict_proba_with_draws(&fit, test.view())`  | Same summaries plus `p_draws: Some(...)` |
| `predict_class(&fit, test.view())`            | `yhat`, `yhat_encoded`, probability summaries, classes   |
| `posterior_k_pmf(&fit)`                 | Candidate `k` values and posterior probabilities         |
| `posterior_beta_summary(&fit)`          | Mean, median, 2.5% and 97.5% quantiles                   |
| `anomaly_score(&fit, test.view(), threshold)` | Distance summaries, optional threshold exceedance; `distance_draws: None` |
| `anomaly_score_with_draws(&fit, test.view(), threshold)` | Same summaries plus `distance_draws: Some(...)` |

Probability matrices use `[[test_row, class]]`; when requested, `p_draws` contains
`[[draw, test_row, class]]`. When requested, anomaly `distance_draws` contains
`[[draw, test_row]]`, in the same order as the fitted chain.
Read-only accessors expose the training data, encoded labels, classes, candidates,
chain, diagnostics, and samples per chain.

Defaults are `k = 1..=min(n_train - 1, 50)`, half-normal beta prior with
scale 5, proposal step 0.5, 5,000 retained draws, 1,000 discarded transitions,
and one chain. Omit `.k_values(...)` or call `.default_k_values()` for the default;
an explicitly empty list is invalid. Multiple chains run in parallel using Rayon.
Draws are concatenated in chain order. `.seed(...)` makes results reproducible with the same locked
dependencies, independently of the Rayon thread count.

Use a gamma prior parameterized by shape and scale with:

```rust
use bayes_knn::{FitOptions, GammaPrior};
let options = FitOptions::builder()
    .beta_prior(GammaPrior { shape: 2.0, scale: 1.0 })
    .build()?;
```

Other continuous priors on positive beta can implement `BetaPrior`, supplying
validation, sampling, and a log density, optionally up to an additive constant.
Use `Error::InvalidPrior { reason: ... }` to report custom validation failures.

Sampling settings and prior parameters are checked by `build()`. Data-dependent
checks, including the upper bound on k, run during fitting. Prior validation is
repeated at fitting time in case a custom prior has changed internally.

## Prediction memory

Choose the amount of detail you need:

```rust
use bayes_knn::{predict_proba_mean, predict_proba, predict_proba_with_draws};

let means = predict_proba_mean(&fit, test.view())?; // Streams means; no interval calculation.
let summary = predict_proba(&fit, test.view())?;   // Means and exact 95% intervals.
assert!(summary.p_draws.is_none());

// Opt in only when individual draws are needed, e.g. for joint calculations.
let full = predict_proba_with_draws(&fit, test.view())?;
if let Some(draws) = &full.p_draws {
    println!("First draw, first probability: {}", draws[[0, 0, 0]]);
}
```

All three functions use the same posterior draws and produce identical means.
Summary and full-draw predictions also produce identical credible intervals.
`predict_class` returns labels and probability intervals using the summary path.

With `S = total_draws`, `T = n_test`, `C = n_classes`, `N = n_train`, and
`K = n_candidates`, additional memory (excluding the fit and inputs) is:

| Mode | Memory |
| --- | --- |
| Means only | `O(N + K*C + T*C)` |
| Summaries or classes with intervals | `O(N + K*C + S*C + T*C)` |
| Full draws | Adds `O(S*T*C)` storage |

Neighbour counts and interval draws are prepared one test row at a time. Distance,
running-count, count-table, and interval buffers are reused across rows. Prediction
only prepares counts for candidate k values represented in the posterior.
Interval endpoints are selected in place in linear time per class and test row,
without fully sorting the draws. Quantiles retain the exact linear interpolation
used by the sorted calculation, with no extra workspace.
Returned matrices still grow with the number of test rows, so batch calls if the
output itself is too large. The mean-only path skips interval calculation entirely.

`p_draws` is `Option<Array3<f64>>` with shape `(total_draws, n_test, n_classes)`.
Use `predict_proba_with_draws` and handle `Some(draws)` to access it.

Anomaly scoring also makes retaining draws optional:

```rust
use bayes_knn::{anomaly_score, anomaly_score_with_draws};

let summary = anomaly_score(&fit, test.view(), Some(1.0))?;
assert!(summary.distance_draws.is_none());
let full = anomaly_score_with_draws(&fit, test.view(), Some(1.0))?;
if let Some(draws) = &full.distance_draws {
    println!("First distance draw: {:?}", draws.row(0));
}
```

Anomaly distances depend only on k. Summaries use its posterior frequencies,
requiring `O(N + K + T)` additional memory, independent of the number of draws.
Quantiles match linear interpolation over the expanded distance draws exactly;
weighted means can differ from averaging expanded draws by floating-point rounding.
Threshold exceedance remains strict (`distance > threshold`). Both anomaly modes
return identical summaries; retaining draws adds `O(S*T)` memory. Callers that
previously accessed `distance_draws` should use `anomaly_score_with_draws` and
handle `Some(draws)`; the field is now `Option<Matrix>`.

## Migrating from nested vectors

Construct predictors with `array![[0.0], [1.0]]` or
`Matrix::from_shape_vec((n_rows, n_features), values)` and pass `.view()` to fitting
and prediction. Use `matrix[[row, column]]` for an element, `.row(row)` for a row,
and `.nrows()` or `.ncols()` for dimensions; `.len()` counts all elements.
Probability draws use `draws[[draw, row, class]]`, and anomaly draws use
`draws[[draw, row]]`. `fit.x_train()` returns a borrowed matrix view.
`Error::RaggedMatrix` has been removed because ndarray enforces rectangular
shapes at construction; empty and nonfinite inputs still return structured errors.

## Statistical model and diagnostics

For each training observation, the model excludes that observation from its
neighbours and evaluates a softmax with logits `beta * class_count / k`.
The product of these leave-one-out class probabilities forms the
pseudolikelihood. Candidate k values have a uniform prior. Sampling alternates
an exact Gibbs update over k with a log-beta Metropolis–Hastings proposal,
including the proposal/Jacobian correction.

Per-chain ESS sums autocorrelations until the first nonpositive lag;
multiple chains additionally report classical split R-hat. These are not modern
rank-normalized ESS/R-hat estimators. Constant or very short chains contribute
zero ESS; undefined R-hat is `NaN`. The k diagnostics use candidate indices.
Inspect diagnostics and allow sufficient burn-in before interpreting results.

Diagnostics borrow the retained beta and k-index slices and reuse one scratch
buffer for centered draws and split-chain means. They do not clone all chains or
materialize floating-point copies of the k indices. Scratch memory is
`O(max(samples_per_chain, nchains))`. ESS still computes autocorrelations directly,
with no FFT and the same stopping rule; its worst-case runtime remains quadratic
in the number of draws per chain. Single-chain fits reuse their sample vectors,
and the training count table is released before diagnostic calculations.

Anomaly scores measure distance to the kth training neighbour for each posterior
draw. `Some(threshold)` also returns `P(distance > threshold)`. These describe
uncertainty over k, not a learned probability that a point is anomalous. Queries
at training coordinates include the matching training observation.

## Implementation details

- Rust class encodings and `chain().k_idx` are **zero-based**; k itself is still
  a neighbour count starting at 1.
- Neighbour searches use exact Euclidean distance scans with partial sorting.
  The model retains counts only at candidate k values and does not retain
  the full training neighbour order. Equal distances break ties by training row
  index.
- Identical seeded draws across platforms or dependency upgrades are not
  guaranteed. Posterior estimates are subject to Monte Carlo error.
- Labels use Rust's `Ord` bound. Floating-point labels need conversion to integers
  or strings (or an ordered wrapper). Missing values must be handled before
  fitting; `Option` labels are treated as ordinary categories.
- Prior parameters, sampling settings, matrix dimensions, finite features, and
  nonnegative finite anomaly thresholds are validated explicitly.

Neighbour preparation takes approximately `O(n_train² * n_features)` distance
work, plus sorting up to `max(k)` neighbours per row. Cached counts take
`n_train * n_candidates * n_classes` integer entries, using the smallest width
that can represent the largest candidate k:

| Largest candidate k | Bytes per count |
| --- | --- |
| Up to 255 | 1 (`u8`) |
| 256–65,535 | 2 (`u16`) |
| 65,536–4,294,967,295 | 4 (`u32`) |
| Larger, when supported by the platform | `size_of::<usize>()` |

The default k range uses one byte per count: 87.5% less count-table storage than
`usize` on a 64-bit platform. Dimensions and narrowing conversions are checked.
Counts use an `Array3` written directly in `(candidate k, training row, class)`
order, so
each likelihood evaluation scans a contiguous block. Construction does not
allocate an intermediate full-width table or transpose. The table is shared
across sampling chains and released before diagnostics. Prediction continues
to reuse its separate one-row count buffer.

Sampling scales with total
iterations × candidates × training rows × classes. Prediction memory depends on
the selected mode, as described above. A KD-tree is a possible future optimization.

## Verification

Tests cover analytical probabilities and quantiles, multiclass labels, duplicate
coordinates, validation, priors, burn-in, reproducibility across thread counts,
diagnostics, and anomaly scores. A seeded sampler test compares the joint
posterior with independent numerical integration on a small model.
Prediction tests compare all modes, exact intervals, and retained draw order.
Layout tests cover transposed, stepped, reversed, and broadcast views, and verify
that training storage is owned and contiguous. Allocation checks bound the number
of fitting and prediction allocations independently of the number of rows.
Quantile selection is checked against full sorting, including ties, constant
values, small samples, and integer and fractional quantile ranks.
A peak-allocation regression test checks that summary and class predictions do
not allocate the full draw array and that mean-only workspace is independent
of the number of posterior draws.
Allocation checks also verify that diagnostics reuse one chain-sized buffer and
that single-chain fitting avoids duplicate sample vectors. Diagnostic values and
chain boundaries are checked against the previous allocating implementation,
including odd lengths, constant chains, and undefined estimates.
Count-storage tests cover width boundaries, overflow checks, exact neighbour
counts, and identical likelihoods and seeded chains across storage widths.
Allocation checks guard against full-width staging tables during construction.

Fixed numerical fixtures check probabilities, intervals, posterior summaries,
anomaly scores, and diagnostics for regressions.

Build API documentation with `cargo doc --no-deps`.

## Citation

Holmes, C. C. and Adams, N. M. (2002). A probabilistic nearest neighbour method
for statistical pattern recognition. *Journal of the Royal Statistical Society:
Series B*, 64(2), 295–306.
