//! Bayesian multiclass nearest-neighbour classification and anomaly detection.
//!
//! Rows are observations, columns are predictors. Standardize predictors before
//! fitting. Class labels are sorted; all encoded labels and indices are zero-based.
//!
//! # Quick start
//!
//! ```
//! use bayes_knn::ndarray::array;
//! use bayes_knn::{fit_bayesknn, predict_class, FitOptions};
//! let x = array![[0.0], [0.2], [3.8], [4.0]];
//! let y = ["a", "a", "b", "b"];
//! let options = FitOptions::builder()
//!     .k_values([1, 2]).nsamples(500).seed(42).build()?;
//! let fit = fit_bayesknn(x.view(), &y, &options)?;
//! let prediction = predict_class(&fit, array![[0.1], [3.9]].view())?;
//! assert_eq!(prediction.yhat, ["a", "b"]);
//! # Ok::<(), bayes_knn::Error>(())
//! ```
//!
//! # Model and workflow
//!
//! [`fit_bayesknn`] uses Euclidean distances and a leave-one-out softmax
//! pseudolikelihood: an observation's class logits are `beta * class_count / k`
//! among its k nearest other training rows. A uniform prior on the candidate
//! k values and a configurable [`BetaPrior`] determine the posterior. Sampling
//! alternates exact Gibbs updates for k and log-scale Metropolis–Hastings updates
//! for beta, including the proposal correction.
//!
//! [`FitOptions`] controls sampling, burn-in, parallel chains, and reproducibility.
//! Inspect [`BayesKNNFit::diagnostics`] before interpreting posterior estimates;
//! the precise estimators and their limitations are described in [`Diagnostics`].
//! [`posterior_k_pmf`] and [`posterior_beta_summary`] summarize the fitted parameters.
//!
//! [`predict_proba`] averages class probabilities over retained draws and returns
//! pointwise 95% credible intervals. [`predict_proba_mean`] returns just means;
//! [`predict_proba_with_draws`] additionally retains all probability draws.
//! [`predict_class`] chooses the largest mean probability. [`anomaly_score`]
//! instead summarizes distance to the kth training
//! neighbour, propagating uncertainty in k; it is not a probability of being an
//! anomaly.
//!
//! # Data conventions and resource use
//!
//! Inputs are borrowed [`ArrayView2<f64>`](ndarray::ArrayView2) matrices;
//! pass `x.view()` from an owned [`Matrix`] (`Array2<f64>`). Sliced, transposed,
//! and other strided views are supported. Fitting copies predictors into
//! contiguous row-major storage; queries are read directly without a matrix copy.
//! Outputs also use contiguous arrays. Inputs must have at least one row and
//! column and contain finite values. Labels implement `Ord + Clone`; missing
//! labels must be handled by the caller. Prediction columns follow
//! [`BayesKNNFit::classes`]. Neighbour counts
//! k start at one, while class encodings and candidate indices start at zero.
//! Equal-distance neighbours are ordered by their training row indices.
//!
//! Prediction and anomaly queries include matching training rows, unlike the
//! leave-one-out training likelihood. Use the same feature scaling for training
//! and queries; the crate does not standardize data automatically.
//!
//! Neighbour searches scan the training set rather than using a KD-tree.
//! Training counts use the smallest integer width that holds the largest
//! candidate k and are grouped by k for contiguous likelihood scans. The default
//! candidate range uses one byte per count. This temporary table is shared by
//! sampling chains and released before diagnostics.
//! Probability summaries and class predictions process one test row at a time,
//! retaining only that row's draws to calculate exact credible intervals.
//! [`predict_proba_mean`] streams the means without storing any probability
//! draws. Full draw storage is opt-in through [`predict_proba_with_draws`] and
//! requires memory proportional to `nsamples * nchains * n_test * n_classes`.
//! Returned summary matrices still grow with the number of test rows; batch
//! queries to limit output memory. See [`predict_proba`] for memory bounds.
//! [`anomaly_score`] computes distance summaries from posterior k frequencies,
//! using memory independent of the number of draws. [`anomaly_score_with_draws`]
//! additionally retains `nsamples * nchains * n_test` distances. Neighbour-search
//! buffers are reused across rows, including during fitting.
//!
//! # API conventions
//!
//! Configure sampling with [`FitOptions::builder`] and handle [`Error`] variants
//! rather than parsing messages. The error enum and output structs are
//! non-exhaustive so new variants and result fields can be added. Existing result
//! fields remain directly readable; callers should use `..` when destructuring
//! and a fallback arm when matching errors.
//!
//! # Reference
//!
//! Holmes, C. C. and Adams, N. M. (2002). A probabilistic nearest neighbour method
//! for statistical pattern recognition. *Journal of the Royal Statistical Society:
//! Series B*, 64(2), 295–306. This crate extends the model to multiclass outcomes.

#![warn(missing_docs)]

mod error;
mod math;
mod neighbours;
mod options;
pub mod prior;
mod sampler;

/// Array types, views, and construction macros used by this crate.
pub use ndarray;
use ndarray::{Array2, Array3, ArrayView2, s};

pub use error::Error;
pub use options::{FitOptions, FitOptionsBuilder};
pub use prior::{BetaPrior, GammaPrior, HalfNormal};
use rand::{Rng, SeedableRng, rngs::StdRng};
use rayon::prelude::*;
use std::fmt;

/// An owned two-dimensional array of `f64` values, indexed `matrix[[row, column]]`.
///
/// For predictors and probability summaries, rows are observations and columns
/// are features or classes. Anomaly draw matrices use draws as rows.
/// Fitting and prediction accept [`ArrayView2`] via
/// `matrix.view()`, including noncontiguous views. Fitted predictors and returned
/// matrices use contiguous row-major storage. Construct matrices with
/// [`array!`](ndarray::array) or [`Matrix::from_shape_vec`].
/// Inputs require at least one row and column and finite values; training
/// requires at least two rows. See the [crate example](crate).
pub type Matrix = Array2<f64>;
/// Result returned by fallible fitting, prediction, and prior validation APIs.
///
/// The error type is [`Error`]; see [`fit_bayesknn`] for an example using `?`.
pub type Result<T> = std::result::Result<T, Error>;

/// Retained posterior draws, concatenated in chain order.
///
/// In a fitted model, both vectors have `nsamples * nchains` elements. Draw `s`
/// is the paired state `(beta[s], k_idx[s])`; do not reorder the vectors
/// independently. Each chain occupies a contiguous block of
/// [`BayesKNNFit::samples_per_chain`] elements. Access these draws through
/// [`BayesKNNFit::chain`]; see [`fit_bayesknn`] for an example.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Chain {
    /// Positive, finite neighbour strengths returned by fitting.
    pub beta: Vec<f64>,
    /// Zero-based candidate indices. The neighbour count for draw `s` is
    /// `fit.k_values()[fit.chain().k_idx[s]]`, not the index itself.
    pub k_idx: Vec<usize>,
}

/// Effective sample sizes and split R-hat diagnostics for the retained draws.
///
/// ESS is summed across chains, stopping at the first nonpositive lag; constant
/// or fewer-than-four-draw chains contribute zero. R-hat is classical split
/// R-hat, **not** rank-normalized, and is NaN for zero within-chain variance or
/// fewer than four draws per chain. The k diagnostics use candidate indices.
/// For odd chain lengths, the longer second half is truncated to match the first
/// half. These estimates do not guarantee convergence; see the example on
/// [`fit_bayesknn`] for accessing them.
///
/// Calculations borrow retained draws and reuse scratch storage proportional to
/// the larger of the samples per chain and the chain count. ESS uses direct
/// autocorrelations without an FFT and has quadratic worst-case time per chain.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Diagnostics {
    /// Effective sample size for beta, summed across chains.
    pub ess_beta: f64,
    /// Effective sample size for k candidate indices, summed across chains.
    pub ess_k: f64,
    /// Classical split R-hat for beta; `None` for one chain, otherwise `Some`.
    /// Undefined estimates are represented by `Some(f64::NAN)`.
    pub rhat_beta: Option<f64>,
    /// Classical split R-hat for k candidate indices; `None` for one chain.
    /// Undefined estimates, including constant k, are `Some(f64::NAN)`.
    pub rhat_k: Option<f64>,
}

/// Fitted model with immutable training data and posterior draws.
///
/// Created by [`fit_bayesknn`]. Owns copies of the training predictors and sorted
/// original labels, so callers may release their input data after fitting.
/// Accessors borrow the stored data. Cloning the fit copies its owned data and
/// draws. Its [`Display`](std::fmt::Display) implementation prints model sizes
/// and diagnostics. See [`fit_bayesknn`] for a usage example.
#[derive(Clone, Debug)]
pub struct BayesKNNFit<L> {
    x_train: Matrix,
    y_train: Vec<usize>,
    classes: Vec<L>,
    k_values: Vec<usize>,
    chain: Chain,
    diagnostics: Diagnostics,
    samples_per_chain: usize,
}

impl<L> BayesKNNFit<L> {
    /// Borrowed, contiguous row-major predictors indexed `[[training_row, feature]]`,
    /// in original row order.
    /// Values retain the caller's scale; fitting does not standardize them.
    pub fn x_train(&self) -> ArrayView2<'_, f64> {
        self.x_train.view()
    }
    /// Encoded training labels in original row order. Every value is a zero-based
    /// index into [`classes`](Self::classes).
    pub fn y_train(&self) -> &[usize] {
        &self.y_train
    }
    /// Sorted unique original labels, in the column order used by predictions.
    pub fn classes(&self) -> &[L] {
        &self.classes
    }
    /// Sorted, deduplicated candidate neighbour counts, including candidates with
    /// no retained draws. Each count satisfies `1 <= k < n_train`.
    pub fn k_values(&self) -> &[usize] {
        &self.k_values
    }
    /// Retained paired beta and k-index draws, concatenated in chain order.
    /// See [`Chain`] for indexing and [`fit_bayesknn`] for an example.
    pub fn chain(&self) -> &Chain {
        &self.chain
    }
    /// Sampling diagnostics calculated separately for each retained chain.
    /// See [`Diagnostics`] for estimator definitions and undefined cases.
    pub fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }
    /// Retained draws per chain, equal to [`FitOptions::nsamples`].
    /// The number of chains is `self.chain().beta.len() / self.samples_per_chain()`.
    pub fn samples_per_chain(&self) -> usize {
        self.samples_per_chain
    }
}

impl<L> fmt::Display for BayesKNNFit<L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "BayesKNNFit(n_train={}, n_features={}, n_classes={}, n_k={}, n_draws={})",
            self.x_train.nrows(),
            self.x_train.ncols(),
            self.classes.len(),
            self.k_values.len(),
            self.chain.beta.len()
        )?;
        write!(
            f,
            "\n  ESS: beta={:.0}, k={:.0}",
            self.diagnostics.ess_beta, self.diagnostics.ess_k
        )?;
        if let (Some(beta), Some(k)) = (self.diagnostics.rhat_beta, self.diagnostics.rhat_k) {
            write!(f, "\n  R-hat: beta={beta:.4}, k={k:.4}")?;
        }
        Ok(())
    }
}

/// Fit the leave-one-out softmax pseudolikelihood with a uniform prior over
/// candidate k values, exact Gibbs updates for k, and log-scale MH for beta.
///
/// Labels may be any `Ord + Clone` type (e.g. integers, strings, enums).
/// Training data are copied into contiguous row-major storage in the fit.
/// Missing labels should be removed before fitting; wrapper types such as
/// `Option` are treated as ordinary labels.
/// One-class training sets are allowed. Equal-distance neighbours are ordered by
/// training row index; only the observation itself is excluded, not other rows
/// with identical features.
///
/// # Arguments
///
/// - `x_train`: a borrowed matrix view with at least two rows and one feature,
///   containing finite values. Any stride layout is accepted.
///   Predictors should already be on an appropriate common scale.
/// - `y_train`: one sortable label per training row.
/// - `options`: candidates, prior, sampling settings, and optional seed. See
///   [`FitOptions`] for all defaults and constraints.
///
/// Returns an owned [`BayesKNNFit`] with `nsamples * nchains` retained draws.
/// Multiple chains use Rayon; returned chain order is deterministic for a fixed
/// seed and does not depend on worker scheduling.
///
/// # Errors
///
/// Returns [`Error`] for invalid matrix dimensions or nonfinite features,
/// mismatched label counts, invalid candidates or sampling settings, an invalid
/// prior, or overflow in checked iteration/count dimensions or Euclidean
/// distances. Sampling also fails if initialization cannot obtain a positive,
/// finite beta with finite log density within 1,024 attempts, if all candidate
/// log likelihoods are nonfinite during an update, or if a proposed beta's prior
/// log density is NaN or positive infinity. See [`BetaPrior`] for implementer
/// requirements. Allocation failures are not converted into this error type.
///
/// An OS randomness failure in an unseeded fit is reported as
/// [`Error::RandomInitializationFailed`].
///
/// # Examples
///
/// ```
/// use bayes_knn::ndarray::array;
/// use bayes_knn::{fit_bayesknn, FitOptions};
/// let x = array![[0.0], [0.2], [3.8], [4.0]];
/// let options = FitOptions::builder()
///     .k_values([1, 2]).nsamples(200).discard_initial(100)
///     .nchains(2).seed(42).build()?;
/// let fit = fit_bayesknn(x.view(), &["a", "a", "b", "b"], &options)?;
/// assert_eq!(fit.classes(), &["a", "b"]);
/// assert_eq!(fit.chain().beta.len(), 400);
/// let sampled_k: Vec<_> = fit.chain().k_idx.iter()
///     .map(|&j| fit.k_values()[j]).collect();
/// assert!(sampled_k.iter().all(|&k| k == 1 || k == 2));
/// println!("{:?}", fit.diagnostics());
/// # Ok::<(), bayes_knn::Error>(())
/// ```
pub fn fit_bayesknn<L: Ord + Clone, P: BetaPrior>(
    x_train: ArrayView2<'_, f64>,
    y_train: &[L],
    options: &FitOptions<P>,
) -> Result<BayesKNNFit<L>> {
    neighbours::validate_matrix(x_train, "Xtrain")?;
    let n = x_train.nrows();
    if n < 2 {
        return Err(Error::TooFewObservations { actual: n });
    }
    if y_train.len() != n {
        return Err(Error::LabelCountMismatch {
            expected: n,
            actual: y_train.len(),
        });
    }
    options.validate()?;
    let total_samples = options.nsamples * options.nchains;
    let mut k_values = options
        .k_values
        .clone()
        .unwrap_or_else(|| (1..=50.min(n - 1)).collect());
    k_values.sort_unstable();
    k_values.dedup();
    if k_values.is_empty() || k_values.iter().any(|&k| k == 0 || k >= n) {
        return Err(Error::InvalidKValues {
            values: k_values,
            n_train: Some(n),
        });
    }
    let mut classes = y_train.to_vec();
    classes.sort();
    classes.dedup();
    let labels: Vec<_> = y_train
        .iter()
        .map(|y| classes.binary_search(y).unwrap())
        .collect();
    checked_array_size(x_train.shape(), "training matrix dimensions")?;
    let x_train = x_train.as_standard_layout().into_owned();
    let counts = neighbours::training_counts(x_train.view(), &labels, classes.len(), &k_values)?;
    let mut rng = match options.seed {
        Some(seed) => StdRng::seed_from_u64(seed),
        None => StdRng::try_from_os_rng().map_err(|e| Error::RandomInitializationFailed {
            reason: e.to_string(),
        })?,
    };
    let seeds: Vec<u64> = (0..options.nchains).map(|_| rng.random()).collect();
    let chains: Vec<Chain> = if options.nchains == 1 {
        vec![sampler::sample_chain(
            &labels, &counts, &k_values, options, seeds[0],
        )?]
    } else {
        seeds
            .par_iter()
            .map(|&seed| sampler::sample_chain(&labels, &counts, &k_values, options, seed))
            .collect::<Result<_>>()?
    };
    // The count table is no longer needed; release it before merging draws and
    // calculating diagnostics. Keep the first chain's storage (zero-copy when
    // fitting one chain) and reserve once for any remaining chains.
    drop(counts);
    let mut chains = chains.into_iter();
    let mut chain = chains.next().unwrap();
    chain.beta.reserve_exact(total_samples - chain.beta.len());
    chain.k_idx.reserve_exact(total_samples - chain.k_idx.len());
    for c in chains {
        chain.beta.extend(c.beta);
        chain.k_idx.extend(c.k_idx);
    }
    let diagnostics = {
        let mut scratch = Vec::new();
        Diagnostics {
            ess_beta: math::ess(chain.beta.chunks(options.nsamples), &mut scratch),
            ess_k: math::ess(chain.k_idx.chunks(options.nsamples), &mut scratch),
            rhat_beta: (options.nchains > 1)
                .then(|| math::split_rhat(chain.beta.chunks(options.nsamples), &mut scratch)),
            rhat_k: (options.nchains > 1)
                .then(|| math::split_rhat(chain.k_idx.chunks(options.nsamples), &mut scratch)),
        }
    };
    Ok(BayesKNNFit {
        x_train,
        y_train: labels,
        classes,
        k_values,
        chain,
        diagnostics,
        samples_per_chain: options.nsamples,
    })
}

/// Posterior class probabilities returned by [`predict_proba`] or
/// [`predict_proba_with_draws`].
///
/// Summary matrices have shape `n_test × n_classes` in contiguous row-major
/// storage. Columns follow `classes`.
/// The bounds are marginal quantiles for each class probability; the bounds in
/// a row need not sum to one and are not a simultaneous interval across classes.
/// See [`predict_proba`] for a runnable example.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct ProbabilityPrediction<L> {
    /// Posterior mean probabilities, indexed `[[test_row, class]]`.
    /// Each row sums to one within floating-point rounding.
    pub p_mean: Matrix,
    /// Pointwise 2.5% quantiles, indexed `[[test_row, class]]`.
    pub p_lo: Matrix,
    /// Pointwise 97.5% quantiles, indexed `[[test_row, class]]`.
    pub p_hi: Matrix,
    /// Optional contiguous row-major array of shape
    /// `(total_draws, n_test, n_classes)`, indexed `[[draw, test_row, class]]`.
    /// `None` for [`predict_proba`]; `Some` for [`predict_proba_with_draws`].
    /// Draw order matches [`BayesKNNFit::chain`]. These are conditional class
    /// probabilities for each parameter draw, not sampled categorical labels.
    pub p_draws: Option<Array3<f64>>,
    /// Sorted original labels identifying probability columns.
    pub classes: Vec<L>,
}

/// Posterior means returned by [`predict_proba_mean`], without intervals or draws.
///
/// See [`predict_proba_mean`] for an example. The means use all retained parameter
/// draws, with the same weighting as [`predict_proba`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct MeanProbabilityPrediction<L> {
    /// Mean class probabilities, indexed `[[test_row, class]]`.
    /// Each row sums to one within floating-point rounding.
    pub p_mean: Matrix,
    /// Sorted original labels identifying probability columns.
    pub classes: Vec<L>,
}

/// Predicted classes and probability summaries returned by [`predict_class`].
///
/// There is one label per test row. Probability matrices have shape
/// `n_test × n_classes`. See [`predict_class`] for an example and
/// [`ProbabilityPrediction`] for interpretation of the marginal credible bounds.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct ClassPrediction<L> {
    /// Zero-based class indices. Ties choose the first sorted class.
    pub yhat_encoded: Vec<usize>,
    /// Original labels, with `yhat[i] == classes[yhat_encoded[i]]`.
    pub yhat: Vec<L>,
    /// Posterior mean probabilities, indexed `[[test_row, class]]`.
    pub p_mean: Matrix,
    /// Pointwise 2.5% quantiles, indexed `[[test_row, class]]`.
    pub p_lo: Matrix,
    /// Pointwise 97.5% quantiles, indexed `[[test_row, class]]`.
    pub p_hi: Matrix,
    /// Sorted original labels identifying probability columns.
    pub classes: Vec<L>,
}

fn checked_array_size(shape: &[usize], computation: &'static str) -> Result<()> {
    shape
        .iter()
        .try_fold(1usize, |n, &dim| n.checked_mul(dim))
        .and_then(|n| n.checked_mul(size_of::<f64>()))
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or(Error::NumericalOverflow { computation })?;
    Ok(())
}

fn validate_test<L>(fit: &BayesKNNFit<L>, x_test: ArrayView2<'_, f64>) -> Result<()> {
    let actual = neighbours::validate_matrix(x_test, "Xtest")?;
    let expected = fit.x_train.ncols();
    if actual != expected {
        return Err(Error::FeatureCountMismatch { expected, actual });
    }
    Ok(())
}

/// Posterior mean class probabilities and pointwise 95% credible intervals.
///
/// `x_test` is a borrowed matrix view with the same feature count and scaling
/// as the training data. Strided views are read directly without copying the
/// query matrix. For each retained parameter draw, this
/// computes a softmax of `beta * class_count / k`, then averages across all
/// draws. Quantiles use linear interpolation between sorted draws.
///
/// Queries include all training rows, even at training coordinates; this is not
/// leave-one-out evaluation. Equal-distance ties use training row index.
/// Draws are summarized one test row at a time and discarded. The returned
/// [`ProbabilityPrediction::p_draws`] is `None`. Credible intervals are exact
/// quantiles of the retained draws, not approximate streaming quantiles.
/// Interval endpoints are selected in place in linear time per class and test
/// row, without fully sorting the draws. Prediction introduces no additional
/// randomness.
///
/// With `S = nsamples * nchains`, `T = n_test`, `C = n_classes`, `N = n_train`,
/// and `K = n_candidates`, additional memory is `O(N + K*C + S*C + T*C)`:
/// neighbour workspace, one row's class counts, one row's probability draws,
/// and output matrices. The fitted model and caller-owned input are excluded.
/// Use [`predict_proba_mean`] to avoid the `S*C` workspace and interval calculation,
/// or [`predict_proba_with_draws`] to retain all draws explicitly.
///
/// # Errors
///
/// Returns [`Error`] if `x_test` is empty, has zero columns, contains
/// nonfinite values, or has a different feature count from the training data.
/// Also returns an error on checked neighbour-count, output, or interval-workspace
/// size overflow or an unrepresentable Euclidean distance. Allocation
/// failures are not converted into this error type.
///
/// # Examples
///
/// ```
/// use bayes_knn::ndarray::array;
/// use bayes_knn::{fit_bayesknn, predict_proba, FitOptions};
/// # let x = array![[0.0], [0.2], [3.8], [4.0]];
/// # let options = FitOptions::builder().nsamples(200).discard_initial(100)
/// #     .seed(42).build()?;
/// # let fit = fit_bayesknn(x.view(), &["a", "a", "b", "b"], &options)?;
/// let test = array![[0.1], [3.9]];
/// let pred = predict_proba(&fit, test.view())?;
/// assert_eq!(pred.classes, ["a", "b"]);
/// assert!(pred.p_draws.is_none());
/// for row in pred.p_mean.outer_iter() {
///     assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-12);
/// }
/// println!("P(a) at first point: {} (95% interval: {}, {})",
///     pred.p_mean[[0, 0]], pred.p_lo[[0, 0]], pred.p_hi[[0, 0]]);
/// # Ok::<(), bayes_knn::Error>(())
/// ```
pub fn predict_proba<L: Clone>(
    fit: &BayesKNNFit<L>,
    x_test: ArrayView2<'_, f64>,
) -> Result<ProbabilityPrediction<L>> {
    predict_probabilities(fit, x_test, PredictionMode::Summary)
}

/// Posterior means and exact 95% credible intervals, retaining every probability draw.
///
/// Computes the same summaries as [`predict_proba`], but
/// [`ProbabilityPrediction::p_draws`] is `Some(draws)`, indexed
/// `[[draw, test_row, class]]` in the order of [`BayesKNNFit::chain`]. Retaining draws
/// enables joint calculations across test points, at an additional memory cost
/// of `O(total_draws * n_test * n_classes)`.
///
/// # Errors
///
/// Returns the same errors as [`predict_proba`], and [`Error::NumericalOverflow`]
/// if the checked full-draw dimensions overflow. Allocation failures are not
/// converted into this error type.
///
/// # Examples
///
/// ```
/// use bayes_knn::ndarray::array;
/// use bayes_knn::{fit_bayesknn, predict_proba_with_draws, FitOptions};
/// # let options = FitOptions::builder().nsamples(100).seed(42).build()?;
/// # let fit = fit_bayesknn(array![[0.0], [0.2], [3.8], [4.0]].view(),
/// #     &["a", "a", "b", "b"], &options)?;
/// let pred = predict_proba_with_draws(&fit, array![[0.1], [3.9]].view())?;
/// if let Some(draws) = &pred.p_draws {
///     assert_eq!(draws.dim(), (fit.chain().beta.len(), 2, pred.classes.len()));
///     println!("First probability: {}", draws[[0, 0, 0]]);
/// }
/// # Ok::<(), bayes_knn::Error>(())
/// ```
pub fn predict_proba_with_draws<L: Clone>(
    fit: &BayesKNNFit<L>,
    x_test: ArrayView2<'_, f64>,
) -> Result<ProbabilityPrediction<L>> {
    predict_probabilities(fit, x_test, PredictionMode::Draws)
}

/// Posterior mean class probabilities without credible intervals or draw storage.
///
/// Streams all retained parameter draws into each test row's mean. Inputs and
/// class ordering follow [`predict_proba`]; no additional randomness is used.
/// There is no interval calculation or workspace proportional to the number of
/// draws. Additional memory is `O(n_train + n_candidates * n_classes +
/// n_test * n_classes)`, including the returned mean matrix but excluding the
/// existing fit and caller-owned input.
///
/// # Errors
///
/// Returns the same input, neighbour-count dimension, and distance errors as
/// [`predict_proba`].
///
/// # Examples
///
/// ```
/// use bayes_knn::ndarray::array;
/// use bayes_knn::{fit_bayesknn, predict_proba_mean, FitOptions};
/// # let options = FitOptions::builder().nsamples(100).seed(42).build()?;
/// # let fit = fit_bayesknn(array![[0.0], [0.2], [3.8], [4.0]].view(),
/// #     &["a", "a", "b", "b"], &options)?;
/// let pred = predict_proba_mean(&fit, array![[0.1], [3.9]].view())?;
/// assert_eq!(pred.classes, ["a", "b"]);
/// assert_eq!(pred.p_mean.nrows(), 2);
/// for row in pred.p_mean.outer_iter() {
///     assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-12);
/// }
/// # Ok::<(), bayes_knn::Error>(())
/// ```
pub fn predict_proba_mean<L: Clone>(
    fit: &BayesKNNFit<L>,
    x_test: ArrayView2<'_, f64>,
) -> Result<MeanProbabilityPrediction<L>> {
    let prediction = predict_probabilities(fit, x_test, PredictionMode::Mean);
    prediction.map(|p| MeanProbabilityPrediction {
        p_mean: p.p_mean,
        classes: p.classes,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PredictionMode {
    Mean,
    Summary,
    Draws,
}

// Mean mode leaves the internal interval matrices empty; only p_mean and classes
// are exposed by predict_proba_mean. All modes share the same accumulation order.
fn predict_probabilities<L: Clone>(
    fit: &BayesKNNFit<L>,
    x_test: ArrayView2<'_, f64>,
    mode: PredictionMode,
) -> Result<ProbabilityPrediction<L>> {
    validate_test(fit, x_test)?;
    let nc = fit.classes.len();
    let ns = fit.chain.beta.len();
    let intervals = mode != PredictionMode::Mean;
    if intervals {
        checked_array_size(&[nc, ns], "probability interval workspace")?;
    }
    let mut p_draws = if mode == PredictionMode::Draws {
        checked_array_size(&[ns, x_test.nrows(), nc], "probability draw dimensions")?;
        Some(Array3::zeros((ns, x_test.nrows(), nc)))
    } else {
        None
    };
    checked_array_size(&[x_test.nrows(), nc], "probability summary dimensions")?;
    let mut p_mean = Matrix::zeros((x_test.nrows(), nc));
    let mut p_lo = Matrix::zeros((if intervals { x_test.nrows() } else { 0 }, nc));
    let mut p_hi = Matrix::zeros((if intervals { x_test.nrows() } else { 0 }, nc));
    // Class-major workspace allows each class's quantile endpoints to be selected
    // in place. It is allocated only for intervals and reused for every test row.
    let mut row_draws = if intervals {
        Matrix::zeros((nc, ns))
    } else {
        Matrix::zeros((0, 0))
    };
    let mut probabilities = vec![0.0; nc];
    let mut sums = vec![0.0; nc];
    let mut first = vec![0.0; nc];
    let mut constant = vec![true; nc];
    // Candidates absent from the posterior cannot contribute to predictions.
    let frequencies = k_frequencies(fit);
    let mut k_indices = vec![0; fit.k_values.len()];
    let mut active_k = Vec::new();
    for (j, &frequency) in frequencies.iter().enumerate() {
        if frequency > 0 {
            k_indices[j] = active_k.len();
            active_k.push(fit.k_values[j]);
        }
    }
    let mut workspace = neighbours::Workspace::new(fit.x_train.nrows(), nc);
    let mut counts = neighbours::Counts::<usize>::new(1, active_k.len(), nc)?;
    for (i, point) in x_test.outer_iter().enumerate() {
        workspace.nearest(point, fit.x_train.view(), None, *active_k.last().unwrap())?;
        workspace.write_counts(&fit.y_train, &active_k, &mut counts, 0)?;
        sums.fill(0.0);
        constant.fill(true);
        for (s, (&beta, &j)) in fit.chain.beta.iter().zip(&fit.chain.k_idx).enumerate() {
            let row = counts.get(0, k_indices[j]);
            let max_count = *row.iter().max().unwrap() as f64;
            for (m, &count) in row.iter().enumerate() {
                probabilities[m] = beta * ((count as f64 - max_count) / fit.k_values[j] as f64);
            }
            math::softmax(&mut probabilities);
            for (m, &p) in probabilities.iter().enumerate() {
                sums[m] += p;
                if s == 0 {
                    first[m] = p;
                }
                constant[m] &= p == first[m];
                if intervals {
                    row_draws[[m, s]] = p;
                }
            }
            if let Some(draws) = &mut p_draws {
                draws
                    .slice_mut(s![s, i, ..])
                    .as_slice_mut()
                    .unwrap()
                    .copy_from_slice(&probabilities);
            }
        }
        // Match math::mean's exact handling of constant values. Since each
        // probability is <= 1, the sum cannot overflow for any usize draw count.
        for m in 0..nc {
            p_mean[[i, m]] = if constant[m] {
                first[m]
            } else {
                sums[m] / ns as f64
            };
        }
        if intervals {
            for (m, mut row) in row_draws.outer_iter_mut().enumerate() {
                let values = row.as_slice_mut().unwrap();
                let (lower, upper) = if constant[m] {
                    // Constant draws are already sorted. Preserve the original
                    // interpolation arithmetic while skipping selection entirely.
                    (
                        math::quantile_sorted(values, 0.025),
                        math::quantile_sorted(values, 0.975),
                    )
                } else {
                    (
                        math::quantile_in_place(values, 0.025),
                        math::quantile_in_place(values, 0.975),
                    )
                };
                p_lo[[i, m]] = lower;
                p_hi[[i, m]] = upper;
            }
        }
    }
    Ok(ProbabilityPrediction {
        p_mean,
        p_lo,
        p_hi,
        p_draws,
        classes: fit.classes.clone(),
    })
}

/// Predict the class with the largest posterior mean probability for each row.
///
/// `x_test` follows the input conventions of [`predict_proba`]. Ties select the
/// first class in sorted order. The result includes original and zero-based
/// encoded labels plus probability summaries. It uses the argmax of the mean
/// probabilities, not a majority vote of per-draw class decisions.
///
/// Uses [`predict_proba`]'s row-at-a-time summary path. It retains draws for only
/// one test row while computing intervals, never the full draw array. For mean
/// probabilities without interval calculations, use [`predict_proba_mean`].
///
/// # Errors
///
/// Returns the same errors as [`predict_proba`]: invalid or incompatible test
/// matrices, checked neighbour-count or interval-workspace dimension overflow,
/// or unrepresentable Euclidean distances.
///
/// # Examples
///
/// ```
/// use bayes_knn::ndarray::array;
/// use bayes_knn::{fit_bayesknn, predict_class, FitOptions};
/// # let x = array![[0.0], [0.2], [3.8], [4.0]];
/// # let options = FitOptions::builder().k_values([1, 2]).nsamples(200)
/// #     .discard_initial(100).seed(42).build()?;
/// # let fit = fit_bayesknn(x.view(), &["a", "a", "b", "b"], &options)?;
/// let pred = predict_class(&fit, array![[0.1], [3.9]].view())?;
/// assert_eq!(pred.yhat, ["a", "b"]);
/// assert_eq!(pred.yhat_encoded, [0, 1]);
/// # Ok::<(), bayes_knn::Error>(())
/// ```
pub fn predict_class<L: Clone>(
    fit: &BayesKNNFit<L>,
    x_test: ArrayView2<'_, f64>,
) -> Result<ClassPrediction<L>> {
    let pred = predict_proba(fit, x_test)?;
    let yhat_encoded: Vec<_> = pred
        .p_mean
        .outer_iter()
        .map(|row| {
            let mut best = 0;
            for j in 1..row.len() {
                if row[j] > row[best] {
                    best = j;
                }
            }
            best
        })
        .collect();
    let yhat = yhat_encoded
        .iter()
        .map(|&j| fit.classes[j].clone())
        .collect();
    Ok(ClassPrediction {
        yhat_encoded,
        yhat,
        p_mean: pred.p_mean,
        p_lo: pred.p_lo,
        p_hi: pred.p_hi,
        classes: pred.classes,
    })
}

/// Discrete posterior over candidate neighbour counts, from [`posterior_k_pmf`].
///
/// The vectors have equal length, with one entry per candidate, including those
/// never visited in retained draws. See [`posterior_k_pmf`] for an example.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct KPosterior {
    /// Sorted candidate neighbour counts (not zero-based candidate indices).
    pub k: Vec<usize>,
    /// Fraction of retained draws at each corresponding k value.
    /// Entries sum to one within floating-point rounding.
    pub posterior_prob: Vec<f64>,
}

/// Summarize the posterior mass on each candidate neighbourhood size.
///
/// Pools retained draws across all chains with equal weight per draw. Candidates
/// with no retained draws have probability zero. See [`KPosterior`] for output
/// fields; this function neither resamples nor changes the fit.
///
/// # Examples
///
/// ```
/// use bayes_knn::ndarray::array;
/// use bayes_knn::{fit_bayesknn, posterior_k_pmf, posterior_beta_summary, FitOptions};
/// # let x = array![[0.0], [0.2], [3.8], [4.0]];
/// # let options = FitOptions::builder().k_values([1, 2]).nsamples(200)
/// #     .discard_initial(100).seed(42).build()?;
/// # let fit = fit_bayesknn(x.view(), &["a", "a", "b", "b"], &options)?;
/// let k = posterior_k_pmf(&fit);
/// assert_eq!(k.k, [1, 2]);
/// assert!((k.posterior_prob.iter().sum::<f64>() - 1.0).abs() < 1e-12);
/// let beta = posterior_beta_summary(&fit);
/// assert!(beta.q025 <= beta.median && beta.median <= beta.q975);
/// println!("Mean beta: {}", beta.mean);
/// # Ok::<(), bayes_knn::Error>(())
/// ```
pub fn posterior_k_pmf<L>(fit: &BayesKNNFit<L>) -> KPosterior {
    KPosterior {
        k: fit.k_values.clone(),
        posterior_prob: k_frequencies(fit)
            .iter()
            .map(|&n| n as f64 / fit.chain.k_idx.len() as f64)
            .collect(),
    }
}

fn k_frequencies<L>(fit: &BayesKNNFit<L>) -> Vec<usize> {
    let mut counts = vec![0; fit.k_values.len()];
    for &j in &fit.chain.k_idx {
        counts[j] += 1;
    }
    counts
}

/// Scalar posterior summary returned by [`posterior_beta_summary`].
///
/// All retained draws have equal weight. Quantiles interpolate linearly between
/// sorted draws; `q025` and `q975` delimit an equal-tailed 95% credible interval.
/// See [`posterior_k_pmf`] for an example using both parameter summaries.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct PosteriorSummary {
    /// Arithmetic mean of the retained values.
    pub mean: f64,
    /// 50% quantile of the retained values.
    pub median: f64,
    /// 2.5% quantile of the retained values.
    pub q025: f64,
    /// 97.5% quantile of the retained values.
    pub q975: f64,
}

fn summarize(values: &[f64]) -> PosteriorSummary {
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    PosteriorSummary {
        mean: math::mean(values),
        median: math::quantile_sorted(&sorted, 0.5),
        q025: math::quantile_sorted(&sorted, 0.025),
        q975: math::quantile_sorted(&sorted, 0.975),
    }
}

/// Summarize beta draws pooled across all chains, after burn-in removal.
///
/// Returns the mean, median, and equal-tailed 95% credible interval described in
/// [`PosteriorSummary`]. Does not resample or diagnose convergence. See the
/// [`posterior_k_pmf`] example for using both posterior summary functions.
pub fn posterior_beta_summary<L>(fit: &BayesKNNFit<L>) -> PosteriorSummary {
    summarize(&fit.chain.beta)
}

/// Posterior distance summaries returned by [`anomaly_score`] and
/// [`anomaly_score_with_draws`].
///
/// Summary vectors have one entry per test row. Distances use the input feature
/// scale, and uncertainty comes only from the posterior over k. See
/// [`anomaly_score`] for a threshold-exceedance example.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct AnomalyScores {
    /// Posterior mean kth-neighbour distance for each test row.
    pub mean_distance: Vec<f64>,
    /// Posterior median kth-neighbour distance for each test row.
    pub median_distance: Vec<f64>,
    /// Pointwise 2.5% distance quantiles, using linear interpolation.
    pub q025_distance: Vec<f64>,
    /// Pointwise 97.5% distance quantiles, using linear interpolation.
    pub q975_distance: Vec<f64>,
    /// Fraction of draws with distance strictly greater than the supplied
    /// threshold, per test row. `None` when no threshold was supplied.
    pub p_gt_threshold: Option<Vec<f64>>,
    /// Contiguous row-major distance matrix of shape `(total_draws, n_test)`,
    /// indexed `[[draw, test_row]]`.
    /// Draw order matches [`BayesKNNFit::chain`]; beta does not affect distances.
    /// `None` for [`anomaly_score`], `Some` for [`anomaly_score_with_draws`].
    pub distance_draws: Option<Matrix>,
}

/// Distance to the kth training neighbour, averaged over the posterior of k.
///
/// `x_test` must have the same feature count and scaling as the training data.
/// For each retained k draw, the score is the Euclidean distance to that kth
/// neighbour. Quantiles interpolate linearly between the resulting distance
/// draws. Beta is not used. Scores reflect neighbourhood distance and uncertainty
/// in k; they do not estimate a calibrated probability of being anomalous.
///
/// `threshold` is an optional nonnegative finite distance in the same units.
/// When supplied, exceedance is strict (`distance > threshold`); otherwise
/// [`AnomalyScores::p_gt_threshold`] is `None`. Training rows are included for
/// queries at training coordinates, so a point can be its own nearest neighbour.
///
/// Computes summaries directly from posterior k frequencies, without storing
/// distance draws or sorting them. Quantiles are exactly the linear-interpolated
/// quantiles of the expanded draws. Means use a weighted calculation and may
/// differ from averaging expanded draws by floating-point rounding.
///
/// Additional memory is `O(n_train + n_candidates + n_test)`, excluding the fit
/// and inputs; neighbour buffers are reused across test rows. Prediction
/// introduces no additional randomness. Use [`anomaly_score_with_draws`] to
/// retain every distance draw.
///
/// # Errors
///
/// Returns [`Error`] if `x_test` is empty, has zero columns, contains
/// nonfinite values, or has a different feature count from the training data.
/// Also fails for a negative or nonfinite threshold or an unrepresentable
/// Euclidean distance. Allocation failures are not converted into this error type.
///
/// # Examples
///
/// ```
/// use bayes_knn::ndarray::array;
/// use bayes_knn::{anomaly_score, fit_bayesknn, FitOptions};
/// # let x = array![[0.0], [0.2], [3.8], [4.0]];
/// # let options = FitOptions::builder().k_values([1, 2]).nsamples(200)
/// #     .discard_initial(100).seed(42).build()?;
/// # let fit = fit_bayesknn(x.view(), &["a", "a", "b", "b"], &options)?;
/// let scores = anomaly_score(&fit, array![[0.1], [10.0]].view(), Some(1.0))?;
/// assert_eq!(scores.p_gt_threshold, Some(vec![0.0, 1.0]));
/// assert!(scores.mean_distance[0] < scores.mean_distance[1]);
/// assert!(scores.distance_draws.is_none());
/// # Ok::<(), bayes_knn::Error>(())
/// ```
pub fn anomaly_score<L>(
    fit: &BayesKNNFit<L>,
    x_test: ArrayView2<'_, f64>,
    threshold: Option<f64>,
) -> Result<AnomalyScores> {
    anomaly_scores(fit, x_test, threshold, false)
}

/// Summarize kth-neighbour distances and retain all individual distance draws.
///
/// Returns the same summaries as [`anomaly_score`], plus
/// [`AnomalyScores::distance_draws`] as `Some(matrix)` indexed `[[draw, test_row]]`.
/// Draw order matches [`BayesKNNFit::chain`], including concatenated chains.
/// Beta does not affect these distances. Threshold exceedance is strict (`>`).
/// See [`anomaly_score`] for input conventions and statistical interpretation.
///
/// Retaining draws adds `O(nsamples * nchains * n_test)` memory to the summary
/// path. Use [`anomaly_score`] when only summaries are needed.
///
/// # Errors
///
/// Returns the same errors as [`anomaly_score`], and [`Error::NumericalOverflow`]
/// if the draw dimensions or byte size exceed allocation limits. Allocation
/// failures are not converted into this error type.
///
/// # Examples
///
/// ```
/// use bayes_knn::ndarray::array;
/// use bayes_knn::{anomaly_score_with_draws, fit_bayesknn, FitOptions};
/// let options = FitOptions::builder().k_values([1]).nsamples(20)
///     .discard_initial(10).seed(42).build()?;
/// let fit = fit_bayesknn(array![[0.0], [2.0]].view(), &["a", "b"], &options)?;
/// let scores = anomaly_score_with_draws(&fit, array![[0.5]].view(), Some(1.0))?;
/// let draws = scores.distance_draws.as_ref().unwrap();
/// assert_eq!(draws.dim(), (20, 1));
/// assert_eq!(draws[[0, 0]], 0.5);
/// # Ok::<(), bayes_knn::Error>(())
/// ```
pub fn anomaly_score_with_draws<L>(
    fit: &BayesKNNFit<L>,
    x_test: ArrayView2<'_, f64>,
    threshold: Option<f64>,
) -> Result<AnomalyScores> {
    anomaly_scores(fit, x_test, threshold, true)
}

fn anomaly_scores<L>(
    fit: &BayesKNNFit<L>,
    x_test: ArrayView2<'_, f64>,
    threshold: Option<f64>,
    retain_draws: bool,
) -> Result<AnomalyScores> {
    validate_test(fit, x_test)?;
    if threshold.is_some_and(|t| !t.is_finite() || t < 0.0) {
        return Err(Error::InvalidParameter {
            parameter: "threshold",
            reason: "must be nonnegative and finite".into(),
        });
    }
    let ns = fit.chain.k_idx.len();
    let distance_draws = if retain_draws {
        checked_array_size(&[ns, x_test.nrows()], "anomaly draw dimensions")?;
        Some(Matrix::zeros((ns, x_test.nrows())))
    } else {
        None
    };
    let mut result = AnomalyScores {
        mean_distance: Vec::with_capacity(x_test.nrows()),
        median_distance: Vec::with_capacity(x_test.nrows()),
        q025_distance: Vec::with_capacity(x_test.nrows()),
        q975_distance: Vec::with_capacity(x_test.nrows()),
        p_gt_threshold: threshold.map(|_| Vec::with_capacity(x_test.nrows())),
        distance_draws,
    };
    let frequencies = k_frequencies(fit);
    let active: Vec<_> = fit
        .k_values
        .iter()
        .copied()
        .zip(frequencies)
        .filter(|&(_, count)| count > 0)
        .collect();
    // Distance is monotone in k. Resolve expanded-sample order statistics once,
    // using integer frequencies, then interpolate their distances per query.
    let rank_k = |rank: usize| {
        let mut cumulative = 0;
        for &(k, count) in &active {
            cumulative += count;
            if rank < cumulative {
                return k;
            }
        }
        unreachable!("rank must be within the retained draws")
    };
    let endpoints = [0.025, 0.5, 0.975].map(|p| {
        let index = (ns - 1) as f64 * p;
        (
            rank_k(index.floor() as usize),
            rank_k(index.ceil() as usize),
            index.fract(),
        )
    });
    let max_k = active.last().unwrap().0;
    let mut workspace = neighbours::Workspace::new(fit.x_train.nrows(), 0);
    for (i, point) in x_test.outer_iter().enumerate() {
        let distances = workspace.nearest(point, fit.x_train.view(), None, max_k)?;
        let mut mean = 0.0;
        let mut cumulative = 0;
        let mut above = 0;
        for &(k, count) in &active {
            let value = distances[k - 1].1;
            // A weighted incremental mean avoids overflowing value * count.
            // Sorted nonnegative distances make subtraction safe; clamp rounding
            // at the upper endpoint to keep even f64::MAX distances finite.
            cumulative += count;
            mean = (mean + (value - mean) * (count as f64 / cumulative as f64)).min(value);
            if threshold.is_some_and(|t| value > t) {
                above += count;
            }
        }
        let quantiles = endpoints.map(|(lo, hi, fraction)| {
            distances[lo - 1].1 * (1.0 - fraction) + distances[hi - 1].1 * fraction
        });
        result.mean_distance.push(mean);
        result.q025_distance.push(quantiles[0]);
        result.median_distance.push(quantiles[1]);
        result.q975_distance.push(quantiles[2]);
        if let Some(probabilities) = &mut result.p_gt_threshold {
            probabilities.push(above as f64 / ns as f64);
        }
        if let Some(draws) = &mut result.distance_draws {
            for (mut draw, &j) in draws.outer_iter_mut().zip(&fit.chain.k_idx) {
                draw[i] = distances[fit.k_values[j] - 1].1;
            }
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests;
