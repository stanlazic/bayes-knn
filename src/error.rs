use std::fmt;

/// A structured input, configuration, or numerical failure.
///
/// Match variants rather than parsing [`Display`](fmt::Display) messages. This
/// enum is non-exhaustive: callers must include a fallback arm for future errors.
/// Matrix row and column indices are zero-based. Custom priors can return
/// [`Error::InvalidPrior`] from their validation method.
///
/// ```
/// use bayes_knn::{fit_bayesknn, Error, FitOptions};
/// let result = fit_bayesknn(&[[0.0]], &["a"], &FitOptions::default());
/// match result {
///     Err(Error::TooFewObservations { actual }) => assert_eq!(actual, 1),
///     Err(other) => panic!("unexpected error: {other}"),
///     Ok(_) => panic!("a single training row must be rejected"),
/// }
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// A feature matrix has no rows or its first row has no columns.
    EmptyMatrix {
        /// Input name: `Xtrain` or `Xtest`.
        input: &'static str,
    },
    /// A feature row has a different length from the first row.
    RaggedMatrix {
        /// Input name: `Xtrain` or `Xtest`.
        input: &'static str,
        /// Zero-based offending row.
        row: usize,
        /// Number of columns in the first row.
        expected: usize,
        /// Number of columns in the offending row.
        actual: usize,
    },
    /// A predictor is NaN or infinite.
    NonFiniteFeature {
        /// Input name: `Xtrain` or `Xtest`.
        input: &'static str,
        /// Zero-based offending row.
        row: usize,
        /// Zero-based offending column.
        column: usize,
    },
    /// Fewer than two training observations were supplied.
    TooFewObservations {
        /// Number of supplied training rows.
        actual: usize,
    },
    /// The label count does not match the training row count.
    LabelCountMismatch {
        /// Required number of labels.
        expected: usize,
        /// Supplied number of labels.
        actual: usize,
    },
    /// Test predictors have a different feature count from the fitted model.
    FeatureCountMismatch {
        /// Number of training features.
        expected: usize,
        /// Number of test features.
        actual: usize,
    },
    /// Candidate neighbour counts are empty, contain zero, or exceed the
    /// training limit. During fitting, each value must be below `n_train`.
    InvalidKValues {
        /// Rejected candidate list.
        values: Vec<usize>,
        /// Training size when known; `None` during options construction.
        n_train: Option<usize>,
    },
    /// A sampling setting or anomaly threshold is invalid.
    InvalidParameter {
        /// Setting name, such as `nsamples`, `nchains`, `beta_step`, or `threshold`.
        parameter: &'static str,
        /// Human-readable explanation; do not parse this text.
        reason: String,
    },
    /// A built-in or custom prior failed parameter/support validation.
    InvalidPrior {
        /// Human-readable explanation supplied by the prior.
        reason: String,
    },
    /// An integer dimension or floating-point distance could not be represented.
    NumericalOverflow {
        /// Description of the calculation that overflowed.
        computation: &'static str,
    },
    /// Prior initialization could not obtain a usable beta draw.
    PriorInitializationFailed {
        /// Number of attempted prior draws.
        attempts: usize,
    },
    /// A prior returned NaN or positive infinity at a proposed beta.
    InvalidPriorLogDensity,
    /// No candidate k had a finite conditional log likelihood during sampling.
    NonFiniteLikelihood,
    /// The operating system could not supply randomness for an unseeded fit.
    RandomInitializationFailed {
        /// Human-readable explanation from the random source.
        reason: String,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyMatrix { input } => {
                write!(f, "{input} must have at least one row and column")
            }
            Self::RaggedMatrix {
                input,
                row,
                expected,
                actual,
            } => write!(
                f,
                "{input} row {row} has {actual} columns; expected {expected}"
            ),
            Self::NonFiniteFeature { input, row, column } => {
                write!(f, "{input}[{row}][{column}] must be finite")
            }
            Self::TooFewObservations { actual } => write!(
                f,
                "Xtrain must have at least two observations; got {actual}"
            ),
            Self::LabelCountMismatch { expected, actual } => {
                write!(f, "expected {expected} training labels; got {actual}")
            }
            Self::FeatureCountMismatch { expected, actual } => {
                write!(f, "expected {expected} test features; got {actual}")
            }
            Self::InvalidKValues {
                values,
                n_train: Some(n),
            } => write!(
                f,
                "k_values must be nonempty and satisfy 1 <= k < {n}; got {values:?}"
            ),
            Self::InvalidKValues {
                values,
                n_train: None,
            } => write!(f, "k_values must be nonempty and positive; got {values:?}"),
            Self::InvalidParameter { parameter, reason } => {
                write!(f, "invalid {parameter}: {reason}")
            }
            Self::InvalidPrior { reason } => write!(f, "invalid beta prior: {reason}"),
            Self::NumericalOverflow { computation } => {
                write!(f, "numerical overflow in {computation}")
            }
            Self::PriorInitializationFailed { attempts } => write!(
                f,
                "prior did not produce a positive finite beta with finite log density in {attempts} attempts"
            ),
            Self::InvalidPriorLogDensity => {
                f.write_str("prior returned NaN or positive infinity as a log density")
            }
            Self::NonFiniteLikelihood => {
                f.write_str("all conditional log likelihoods are nonfinite; rescale beta prior")
            }
            Self::RandomInitializationFailed { reason } => {
                write!(f, "could not initialize random source: {reason}")
            }
        }
    }
}

impl std::error::Error for Error {}
