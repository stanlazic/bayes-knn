//! Priors for the positive neighbour-strength parameter.
//!
//! [`HalfNormal`] is the default; [`GammaPrior`] provides a shape/scale alternative.
//! Select a prior through [`FitOptionsBuilder::beta_prior`](crate::FitOptionsBuilder::beta_prior).
//! Implement [`BetaPrior`] for other continuous distributions on positive beta.
//!
//! Built-in prior fields are public and construction does not validate them.
//! [`fit_bayesknn`](crate::fit_bayesknn) calls [`BetaPrior::validate`] before sampling.
//! When using a prior directly, validate it before calling `sample` or
//! `log_density`. Log densities may omit normalization constants and should not
//! be used as normalized probability densities or model evidence.

use rand::Rng;
use rand_distr::{Distribution, Gamma, StandardNormal};

use crate::{Error, Result};

/// A continuous prior supported on positive beta values.
///
/// Implementations must sample from the same density returned by `log_density`.
/// The log density may omit a constant independent of beta, must be finite
/// inside its support, and must return negative infinity outside its support.
/// `validate` must reject invalid parameters or support extending below zero.
/// Sampling uses independent RNGs for each chain; implementations must not rely
/// on shared mutable random state.
///
/// Options construction and fitting both validate the prior. Fitting then shares
/// it across chains, hence the
/// [`Sync`] bound. A bounded interval within the positive real line is allowed;
/// the prior need not assign density to every positive value. Discrete priors
/// are not supported by the log-scale continuous random-walk sampler.
///
/// # Examples
///
/// A uniform prior restricted to `1 <= beta < 2`:
///
/// ```
/// use bayes_knn::ndarray::array;
/// use bayes_knn::{BetaPrior, FitOptions, Result, fit_bayesknn};
/// use rand::Rng;
///
/// struct UniformBeta;
///
/// impl BetaPrior for UniformBeta {
///     fn validate(&self) -> Result<()> {
///         Ok(()) // This fixed interval has no invalid parameters.
///     }
///
///     fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> f64 {
///         rng.random_range(1.0..2.0)
///     }
///
///     fn log_density(&self, beta: f64) -> f64 {
///         if (1.0..2.0).contains(&beta) { 0.0 } else { f64::NEG_INFINITY }
///     }
/// }
///
/// let options = FitOptions::builder()
///     .nsamples(100).discard_initial(100).seed(42)
///     .beta_prior(UniformBeta).build()?;
/// let x = array![[0.0], [0.2], [3.8], [4.0]];
/// let fit = fit_bayesknn(x.view(), &["a", "a", "b", "b"], &options)?;
/// assert!(fit.chain().beta.iter().all(|b| (1.0..2.0).contains(b)));
/// # Ok::<(), bayes_knn::Error>(())
/// ```
pub trait BetaPrior: Sync {
    /// Check distribution parameters and support before sampling.
    ///
    /// Should not consume random numbers or mutate shared state. Fitting calls
    /// this before any draws; direct users must call it themselves. See the
    /// [trait example](BetaPrior) for a fixed prior with no free parameters.
    ///
    /// # Errors
    ///
    /// Return [`Error::InvalidPrior`] for invalid parameters, negative support, or a
    /// distribution that cannot supply positive finite samples and a usable
    /// log density. Implementations must perform their own validation; the
    /// sampler cannot inspect a custom prior's support.
    fn validate(&self) -> Result<()>;
    /// Draw beta from this prior using only the supplied RNG.
    ///
    /// Assumes [`validate`](Self::validate) succeeded. Samples should be positive
    /// and finite with finite [`log_density`](Self::log_density). Fitting retries
    /// initialization up to 1,024 times to accommodate floating-point endpoints
    /// such as zero; it returns an error if no usable draw is obtained.
    /// Implementations must return promptly rather than retrying indefinitely.
    /// See the [trait example](BetaPrior) for an implementation.
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> f64;
    /// Evaluate the natural log density at beta, optionally up to a constant
    /// independent of beta.
    ///
    /// Assumes [`validate`](Self::validate) succeeded. Return negative infinity
    /// outside the positive support, including for nonfinite or nonpositive
    /// inputs. The sampler requires finite values at usable interior points and
    /// rejects NaN or positive infinity at proposed beta values. The additive
    /// constant must remain fixed throughout sampling.
    /// See the [trait example](BetaPrior) for bounded support.
    fn log_density(&self, beta: f64) -> f64;
}

/// Half-normal prior, equivalent to `truncated(Normal(0, scale), 0, Inf)`.
///
/// The default scale is 5. Sampling returns the absolute value of a zero-mean
/// normal draw. For finite `beta > 0`, [`log_density`](BetaPrior::log_density)
/// returns `-0.5 * (beta / scale)^2`, omitting the normalization constant.
/// It returns negative infinity for nonpositive or nonfinite beta. Extremely
/// large ratios can also yield negative infinity through floating-point overflow.
///
/// [`validate`](BetaPrior::validate) rejects nonpositive or nonfinite scales.
/// Direct sampling and density evaluation do not validate the parameter.
///
/// # Examples
///
/// ```
/// use bayes_knn::{BetaPrior, FitOptions, HalfNormal};
/// let prior = HalfNormal { scale: 2.0 };
/// prior.validate()?;
/// assert_eq!(prior.log_density(2.0), -0.5);
/// let options = FitOptions::builder().beta_prior(prior).build()?;
/// assert_eq!(options.beta_prior().scale, 2.0);
/// # Ok::<(), bayes_knn::Error>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct HalfNormal {
    /// Standard deviation of the underlying zero-mean normal distribution,
    /// not of the resulting half-normal. Must be positive and finite; default 5.
    pub scale: f64,
}

impl Default for HalfNormal {
    fn default() -> Self {
        Self { scale: 5.0 }
    }
}

impl BetaPrior for HalfNormal {
    fn validate(&self) -> Result<()> {
        positive(self.scale, "half-normal scale")
    }

    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> f64 {
        let z: f64 = StandardNormal.sample(rng);
        z.abs() * self.scale
    }

    fn log_density(&self, beta: f64) -> f64 {
        if beta <= 0.0 || !beta.is_finite() {
            f64::NEG_INFINITY
        } else {
            -0.5 * (beta / self.scale).powi(2)
        }
    }
}

/// Gamma prior parameterized by shape and **scale**.
///
/// Scale is the reciprocal of rate. Both parameters must be positive and finite;
/// they are checked by [`validate`](BetaPrior::validate). This type has no default
/// parameter values. Sampling delegates to [`rand_distr::Gamma`].
///
/// For finite `beta > 0`, [`log_density`](BetaPrior::log_density) returns
/// `(shape - 1) * ln(beta) - beta / scale`, omitting the normalization constant.
/// Nonpositive and nonfinite beta return negative infinity. Extreme parameters
/// can exceed floating-point range even after parameter validation.
/// Direct sampling and density evaluation require prior validation; if the
/// underlying gamma sampler cannot be constructed, `sample` returns NaN.
///
/// # Examples
///
/// ```
/// use bayes_knn::{BetaPrior, FitOptions, GammaPrior};
/// let prior = GammaPrior { shape: 2.0, scale: 1.0 };
/// prior.validate()?;
/// let options = FitOptions::builder().beta_prior(prior).build()?;
/// assert_eq!(options.beta_prior().shape, 2.0);
/// assert!(GammaPrior { shape: 0.0, scale: 1.0 }.validate().is_err());
/// # Ok::<(), bayes_knn::Error>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct GammaPrior {
    /// Positive finite shape parameter, often written alpha or k.
    pub shape: f64,
    /// Positive finite scale parameter theta (not rate). The distribution's
    /// theoretical mean is `shape * scale` and variance is `shape * scale^2`.
    pub scale: f64,
}

impl BetaPrior for GammaPrior {
    fn validate(&self) -> Result<()> {
        positive(self.shape, "gamma shape")?;
        positive(self.scale, "gamma scale")?;
        Gamma::new(self.shape, self.scale).map_err(|e| Error::InvalidPrior {
            reason: e.to_string(),
        })?;
        Ok(())
    }

    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> f64 {
        match Gamma::new(self.shape, self.scale) {
            Ok(distribution) => distribution.sample(rng),
            Err(_) => f64::NAN,
        }
    }

    fn log_density(&self, beta: f64) -> f64 {
        if beta <= 0.0 || !beta.is_finite() {
            f64::NEG_INFINITY
        } else {
            (self.shape - 1.0) * beta.ln() - beta / self.scale
        }
    }
}

pub(crate) fn positive(value: f64, name: &str) -> Result<()> {
    if !value.is_finite() || value <= 0.0 {
        return Err(Error::InvalidPrior {
            reason: format!("{name} must be positive and finite"),
        });
    }
    Ok(())
}
