use crate::{BetaPrior, Error, HalfNormal, Result};

/// Validated prior, neighbour candidates, and MCMC settings.
///
/// Use [`FitOptions::builder`] to customize settings; fields are private so new
/// settings can be added without breaking callers. [`Default`] selects a
/// half-normal prior of scale 5, all k from 1 through `min(n_train - 1, 50)`,
/// beta step 0.5, 5,000 samples, 1,000 discarded transitions, one chain, and OS
/// randomness. The data-dependent upper bound on k is checked by
/// [`fit_bayesknn`](crate::fit_bayesknn).
///
/// ```
/// use bayes_knn::FitOptions;
/// let options = FitOptions::builder()
///     .k_values([1, 2])
///     .nsamples(1_000)
///     .nchains(4)
///     .seed(42)
///     .build()?;
/// assert_eq!(options.nsamples(), 1_000);
/// # Ok::<(), bayes_knn::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct FitOptions<P = HalfNormal> {
    pub(crate) k_values: Option<Vec<usize>>,
    pub(crate) beta_prior: P,
    pub(crate) beta_step: f64,
    pub(crate) nsamples: usize,
    pub(crate) discard_initial: usize,
    pub(crate) nchains: usize,
    pub(crate) seed: Option<u64>,
}

impl Default for FitOptions {
    fn default() -> Self {
        Self {
            k_values: None,
            beta_prior: HalfNormal::default(),
            beta_step: 0.5,
            nsamples: 5_000,
            discard_initial: 1_000,
            nchains: 1,
            seed: None,
        }
    }
}

impl FitOptions {
    /// Start with the default settings. See the [`FitOptions`] example.
    pub fn builder() -> FitOptionsBuilder {
        FitOptionsBuilder::default()
    }
}

impl<P> FitOptions<P> {
    /// Consume these settings to modify them through a builder.
    ///
    /// Clone the options first if the original configuration is still needed.
    ///
    /// ```
    /// use bayes_knn::FitOptions;
    /// let original = FitOptions::default();
    /// let revised = original.clone().into_builder().nsamples(500).build()?;
    /// assert_eq!(original.nsamples(), 5_000);
    /// assert_eq!(revised.nsamples(), 500);
    /// # Ok::<(), bayes_knn::Error>(())
    /// ```
    pub fn into_builder(self) -> FitOptionsBuilder<P> {
        FitOptionsBuilder { options: self }
    }

    /// Sorted distinct candidate counts, or `None` for the data-dependent default.
    /// See [`FitOptionsBuilder::k_values`] for constraints.
    pub fn k_values(&self) -> Option<&[usize]> {
        self.k_values.as_deref()
    }

    /// The configured prior, borrowed without copying it.
    pub fn beta_prior(&self) -> &P {
        &self.beta_prior
    }

    /// Standard deviation of the log-beta proposal (default 0.5).
    pub fn beta_step(&self) -> f64 {
        self.beta_step
    }

    /// Retained draws per chain (default 5,000).
    pub fn nsamples(&self) -> usize {
        self.nsamples
    }

    /// Discarded initial transitions per chain (default 1,000).
    pub fn discard_initial(&self) -> usize {
        self.discard_initial
    }

    /// Number of independent chains (default 1).
    pub fn nchains(&self) -> usize {
        self.nchains
    }

    /// Master RNG seed, or `None` to obtain randomness from the OS.
    pub fn seed(&self) -> Option<u64> {
        self.seed
    }
}

/// Builder for [`FitOptions`], with validation at [`build`](Self::build).
///
/// Setters consume and return the builder; later calls override earlier ones.
/// The default builder uses [`HalfNormal`]. Select another prior with
/// [`beta_prior`](Self::beta_prior), which changes the builder's generic type
/// while preserving all other settings. See [`FitOptions`] for a basic example.
#[derive(Clone, Debug)]
#[must_use = "call build() to validate and obtain fitting options"]
pub struct FitOptionsBuilder<P = HalfNormal> {
    options: FitOptions<P>,
}

impl Default for FitOptionsBuilder {
    fn default() -> Self {
        Self {
            options: FitOptions::default(),
        }
    }
}

impl<P> FitOptionsBuilder<P> {
    /// Set candidate neighbour counts from an array, vector, or range.
    ///
    /// [`build`](Self::build) sorts and deduplicates the values, rejecting an
    /// empty list or zero. Fitting additionally requires every k to be less than
    /// the training row count. The prior is uniform over distinct candidates.
    /// Use [`default_k_values`](Self::default_k_values) to restore the default.
    pub fn k_values(mut self, values: impl IntoIterator<Item = usize>) -> Self {
        self.options.k_values = Some(values.into_iter().collect());
        self
    }

    /// Select `1..=min(n_train - 1, 50)` at fitting time (the default).
    pub fn default_k_values(mut self) -> Self {
        self.options.k_values = None;
        self
    }

    /// Select a beta prior, preserving the other settings.
    ///
    /// Validation is deferred to [`build`](Self::build) and repeated when fitting
    /// in case a custom prior uses interior mutability.
    ///
    /// ```
    /// use bayes_knn::{FitOptions, GammaPrior};
    /// let options = FitOptions::builder()
    ///     .beta_prior(GammaPrior { shape: 2.0, scale: 1.0 })
    ///     .build()?;
    /// assert_eq!(options.beta_prior().shape, 2.0);
    /// # Ok::<(), bayes_knn::Error>(())
    /// ```
    pub fn beta_prior<Q>(self, beta_prior: Q) -> FitOptionsBuilder<Q> {
        FitOptionsBuilder {
            options: FitOptions {
                k_values: self.options.k_values,
                beta_prior,
                beta_step: self.options.beta_step,
                nsamples: self.options.nsamples,
                discard_initial: self.options.discard_initial,
                nchains: self.options.nchains,
                seed: self.options.seed,
            },
        }
    }

    /// Set the positive finite standard deviation of the log-beta random walk.
    /// Default: 0.5. This controls sampling, not the beta prior.
    pub fn beta_step(mut self, value: f64) -> Self {
        self.options.beta_step = value;
        self
    }

    /// Set retained draws per chain. Must be positive; default 5,000.
    pub fn nsamples(mut self, value: usize) -> Self {
        self.options.nsamples = value;
        self
    }

    /// Set discarded initial transitions per chain; default 1,000. Zero is
    /// allowed and retains the prior initialization as the first draw. Each chain
    /// runs `discard_initial + nsamples` transitions in total.
    pub fn discard_initial(mut self, value: usize) -> Self {
        self.options.discard_initial = value;
        self
    }

    /// Set the positive number of independent chains; default 1. Multiple chains
    /// use Rayon's current pool. Results are concatenated in chain order,
    /// regardless of scheduling or the number of worker threads.
    pub fn nchains(mut self, value: usize) -> Self {
        self.options.nchains = value;
        self
    }

    /// Set a reproducible master RNG seed. With fixed inputs, settings, and
    /// dependency versions, draws are independent of worker thread count.
    /// Custom priors must use the supplied RNG. Identical draws across platforms
    /// or dependency upgrades are not promised.
    pub fn seed(mut self, value: u64) -> Self {
        self.options.seed = Some(value);
        self
    }

    /// Obtain a fresh master seed from the OS when fitting (the default).
    pub fn random_seed(mut self) -> Self {
        self.options.seed = None;
        self
    }
}

impl<P: BetaPrior> FitOptionsBuilder<P> {
    /// Validate settings and return immutable fitting options.
    ///
    /// Candidate values are sorted and deduplicated. The training-dependent
    /// upper bound on k is checked later by [`fit_bayesknn`](crate::fit_bayesknn).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidParameter`] for zero sample/chain counts or a
    /// nonpositive/nonfinite beta step; [`Error::InvalidKValues`] for an empty
    /// candidate list or zero; and [`Error::NumericalOverflow`] for overflowing
    /// iteration/sample counts. Prior validation errors are propagated unchanged.
    pub fn build(mut self) -> Result<FitOptions<P>> {
        if let Some(values) = &mut self.options.k_values {
            values.sort_unstable();
            values.dedup();
        }
        self.options.validate()?;
        Ok(self.options)
    }
}

impl<P: BetaPrior> FitOptions<P> {
    pub(crate) fn validate(&self) -> Result<()> {
        for (parameter, value) in [("nsamples", self.nsamples), ("nchains", self.nchains)] {
            if value == 0 {
                return Err(Error::InvalidParameter {
                    parameter,
                    reason: "must be positive".into(),
                });
            }
        }
        if !self.beta_step.is_finite() || self.beta_step <= 0.0 {
            return Err(Error::InvalidParameter {
                parameter: "beta_step",
                reason: "must be positive and finite".into(),
            });
        }
        self.nsamples
            .checked_add(self.discard_initial)
            .ok_or(Error::NumericalOverflow {
                computation: "iteration count",
            })?;
        self.nsamples
            .checked_mul(self.nchains)
            .ok_or(Error::NumericalOverflow {
                computation: "sample count",
            })?;
        if let Some(values) = &self.k_values
            && (values.is_empty() || values.contains(&0))
        {
            return Err(Error::InvalidKValues {
                values: values.clone(),
                n_train: None,
            });
        }
        self.beta_prior.validate()
    }
}
