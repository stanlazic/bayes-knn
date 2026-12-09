//! Exercise the crate as a downstream consumer, without access to internals.

use bayes_knn::{
    BetaPrior, Error, FitOptions, FitOptionsBuilder, GammaPrior, HalfNormal, Matrix, Result,
    anomaly_score, anomaly_score_with_draws, fit_bayesknn, predict_class, predict_proba,
    predict_proba_mean, predict_proba_with_draws,
};
use rand::Rng;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

fn options() -> FitOptions {
    FitOptions::builder()
        .k_values([1, 2])
        .nsamples(50)
        .discard_initial(25)
        .seed(42)
        .build()
        .unwrap()
}

#[test]
fn builder_defaults_and_reconfiguration_preserve_settings() -> Result<()> {
    let defaults = FitOptionsBuilder::default().build()?;
    assert_eq!(defaults.k_values(), None);
    assert_eq!(defaults.beta_prior().scale, 5.0);
    assert_eq!(defaults.beta_step(), 0.5);
    assert_eq!(defaults.nsamples(), 5_000);
    assert_eq!(defaults.discard_initial(), 1_000);
    assert_eq!(defaults.nchains(), 1);
    assert_eq!(defaults.seed(), None);

    let original = FitOptions::builder()
        .k_values([3, 1, 3, 2])
        .nsamples(12)
        .discard_initial(7)
        .nchains(2)
        .beta_step(0.25)
        .seed(19)
        .build()?;
    assert_eq!(original.k_values(), Some([1, 2, 3].as_slice()));
    let gamma = original
        .clone()
        .into_builder()
        .beta_prior(GammaPrior {
            shape: 2.0,
            scale: 3.0,
        })
        .build()?;
    assert_eq!(gamma.k_values(), original.k_values());
    assert_eq!(gamma.nsamples(), 12);
    assert_eq!(gamma.discard_initial(), 7);
    assert_eq!(gamma.nchains(), 2);
    assert_eq!(gamma.beta_step(), 0.25);
    assert_eq!(gamma.seed(), Some(19));
    assert_eq!(gamma.beta_prior().shape, 2.0);
    assert_eq!(gamma.beta_prior().scale, 3.0);

    let reset = gamma
        .into_builder()
        .default_k_values()
        .random_seed()
        .nsamples(13)
        .nsamples(14)
        .build()?;
    assert_eq!(reset.k_values(), None);
    assert_eq!(reset.seed(), None);
    assert_eq!(reset.nsamples(), 14);
    assert_eq!(original.nsamples(), 12);
    Ok(())
}

#[test]
fn arrays_vectors_and_borrowed_row_slices_agree() -> Result<()> {
    let array = [[0.0, 1.0], [0.2, 1.0], [3.8, 2.0], [4.0, 2.0], [99.0, 0.0]];
    let labels = ["a", "a", "b", "b"];
    let opt = options();
    let fit = fit_bayesknn(&array[..4], &labels, &opt)?;
    let owned: Matrix = array[..4].iter().map(|row| row.to_vec()).collect();
    let borrowed: Vec<&[f64]> = array[..4].iter().map(|row| row.as_slice()).collect();
    assert_eq!(fit.chain(), fit_bayesknn(&owned, &labels, &opt)?.chain());
    assert_eq!(fit.chain(), fit_bayesknn(&borrowed, &labels, &opt)?.chain());
    let stored: &[Vec<f64>] = fit.x_train();
    assert_eq!(stored, owned);

    let query = [[0.1, 1.0], [3.9, 2.0]];
    let owned_query: Matrix = query.iter().map(|row| row.to_vec()).collect();
    let borrowed_query: Vec<&[f64]> = query.iter().map(|row| row.as_slice()).collect();
    let reference = predict_proba_with_draws(&fit, &query)?;
    assert_eq!(
        reference.p_draws,
        predict_proba_with_draws(&fit, &owned_query)?.p_draws
    );
    assert_eq!(
        reference.p_draws,
        predict_proba_with_draws(&fit, &borrowed_query)?.p_draws
    );
    assert_eq!(
        reference.p_mean,
        predict_proba_mean(&fit, &borrowed_query)?.p_mean
    );
    let summary = predict_proba(&fit, &query)?;
    assert!(summary.p_draws.is_none());
    assert_eq!(summary.p_mean, reference.p_mean);
    assert_eq!(summary.p_lo, reference.p_lo);
    assert_eq!(summary.p_hi, reference.p_hi);
    assert_eq!(
        predict_class(&fit, &query)?.yhat,
        predict_class(&fit, &borrowed_query)?.yhat
    );
    assert_eq!(
        anomaly_score_with_draws(&fit, &query, None)?.distance_draws,
        anomaly_score_with_draws(&fit, &borrowed_query, None)?.distance_draws
    );
    Ok(())
}

#[test]
fn input_errors_expose_dimensions_and_locations() -> Result<()> {
    let opt = options();
    let empty: &[[f64; 1]] = &[];
    assert!(matches!(
        fit_bayesknn(empty, &[] as &[i32], &opt),
        Err(Error::EmptyMatrix { input: "Xtrain" })
    ));
    assert!(matches!(
        fit_bayesknn(&[[1.0]], &[1], &opt),
        Err(Error::TooFewObservations { actual: 1 })
    ));
    let ragged = [&[1.0][..], &[2.0, 3.0][..]];
    assert!(matches!(
        fit_bayesknn(&ragged, &[1, 2], &opt),
        Err(Error::RaggedMatrix {
            input: "Xtrain",
            row: 1,
            expected: 1,
            actual: 2
        })
    ));
    assert!(matches!(
        fit_bayesknn(&[[1.0], [f64::NAN]], &[1, 2], &opt),
        Err(Error::NonFiniteFeature {
            input: "Xtrain",
            row: 1,
            column: 0
        })
    ));
    assert!(matches!(
        fit_bayesknn(&[[1.0], [2.0]], &[1], &opt),
        Err(Error::LabelCountMismatch {
            expected: 2,
            actual: 1
        })
    ));

    let fit = fit_bayesknn(&[[0.0], [0.2], [3.8], [4.0]], &[0, 0, 1, 1], &opt)?;
    assert!(matches!(
        predict_proba(&fit, &[[1.0, 2.0]]),
        Err(Error::FeatureCountMismatch {
            expected: 1,
            actual: 2
        })
    ));
    assert!(matches!(
        predict_class(&fit, &[[f64::INFINITY]]),
        Err(Error::NonFiniteFeature {
            input: "Xtest",
            row: 0,
            column: 0
        })
    ));
    assert!(matches!(
        anomaly_score(&fit, empty, None),
        Err(Error::EmptyMatrix { input: "Xtest" })
    ));
    assert!(matches!(
        anomaly_score(&fit, &[[0.0]], Some(-1.0)),
        Err(Error::InvalidParameter {
            parameter: "threshold",
            ..
        })
    ));
    Ok(())
}

#[test]
fn configuration_errors_distinguish_build_time_from_data_dependent_checks() -> Result<()> {
    assert!(matches!(
        FitOptions::builder().nsamples(0).build(),
        Err(Error::InvalidParameter {
            parameter: "nsamples",
            ..
        })
    ));
    assert!(matches!(
        FitOptions::builder().nchains(0).build(),
        Err(Error::InvalidParameter {
            parameter: "nchains",
            ..
        })
    ));
    assert!(matches!(
        FitOptions::builder().beta_step(f64::NAN).build(),
        Err(Error::InvalidParameter {
            parameter: "beta_step",
            ..
        })
    ));
    assert!(matches!(
        FitOptions::builder()
            .nsamples(usize::MAX)
            .discard_initial(0)
            .nchains(2)
            .build(),
        Err(Error::NumericalOverflow {
            computation: "sample count"
        })
    ));
    assert!(matches!(
        FitOptions::builder()
            .nsamples(usize::MAX)
            .discard_initial(1)
            .build(),
        Err(Error::NumericalOverflow {
            computation: "iteration count"
        })
    ));
    assert!(matches!(
        FitOptions::builder().k_values([]).build(),
        Err(Error::InvalidKValues { n_train: None, .. })
    ));
    assert!(matches!(
        FitOptions::builder().k_values([0, 1]).build(),
        Err(Error::InvalidKValues { n_train: None, .. })
    ));
    assert!(matches!(
        FitOptions::builder()
            .beta_prior(HalfNormal { scale: -1.0 })
            .build(),
        Err(Error::InvalidPrior { .. })
    ));

    let opt = FitOptions::builder().k_values(1..=2).build()?;
    match fit_bayesknn(&[[0.0], [1.0]], &[0, 1], &opt) {
        Err(Error::InvalidKValues { values, n_train }) => {
            assert_eq!(values, [1, 2]);
            assert_eq!(n_train, Some(2));
        }
        other => panic!("expected a data-dependent k error, got {other:?}"),
    }
    Ok(())
}

#[test]
fn custom_prior_validation_errors_are_preserved_and_rechecked() -> Result<()> {
    struct SwitchPrior(Arc<AtomicBool>);
    impl BetaPrior for SwitchPrior {
        fn validate(&self) -> Result<()> {
            if self.0.load(Ordering::Relaxed) {
                Err(Error::InvalidPrior {
                    reason: "disabled by caller".into(),
                })
            } else {
                Ok(())
            }
        }
        fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> f64 {
            rng.random_range(1.0..2.0)
        }
        fn log_density(&self, b: f64) -> f64 {
            if (1.0..2.0).contains(&b) {
                0.0
            } else {
                f64::NEG_INFINITY
            }
        }
    }
    let disabled = Arc::new(AtomicBool::new(false));
    let opt = options()
        .into_builder()
        .beta_prior(SwitchPrior(disabled.clone()))
        .build()?;
    let x = [[0.0], [0.2], [3.8], [4.0]];
    let fit = fit_bayesknn(&x, &[0, 0, 1, 1], &opt)?;
    assert!(fit.chain().beta.iter().all(|b| (1.0..2.0).contains(b)));
    disabled.store(true, Ordering::Relaxed);
    let expected = Error::InvalidPrior {
        reason: "disabled by caller".into(),
    };
    assert_eq!(fit_bayesknn(&x, &[0, 0, 1, 1], &opt).unwrap_err(), expected);
    assert_eq!(
        FitOptions::builder()
            .beta_prior(SwitchPrior(disabled))
            .build()
            .err(),
        Some(expected)
    );
    Ok(())
}

#[test]
fn numerical_and_sampler_failures_have_distinct_variants() -> Result<()> {
    // Deliberately broken priors exercise the sampler's defensive errors.
    struct BadPrior(u8);
    impl BetaPrior for BadPrior {
        fn validate(&self) -> Result<()> {
            Ok(())
        }
        fn sample<R: Rng + ?Sized>(&self, _: &mut R) -> f64 {
            match self.0 {
                0 => 0.0,
                1 => 1.0,
                _ => f64::MAX,
            }
        }
        fn log_density(&self, b: f64) -> f64 {
            if self.0 == 1 && b != 1.0 {
                f64::NAN
            } else {
                0.0
            }
        }
    }
    let base = FitOptions::builder()
        .k_values([1])
        .nsamples(2)
        .discard_initial(0)
        .seed(5)
        .build()?;
    for (mode, expected) in [
        (0, Error::PriorInitializationFailed { attempts: 1024 }),
        (1, Error::InvalidPriorLogDensity),
        (2, Error::NonFiniteLikelihood),
    ] {
        let opt = base
            .clone()
            .into_builder()
            .beta_prior(BadPrior(mode))
            .build()?;
        assert_eq!(
            fit_bayesknn(&[[0.0], [1.0]], &[0, 1], &opt).unwrap_err(),
            expected
        );
    }
    assert!(matches!(
        fit_bayesknn(&[[-f64::MAX], [f64::MAX]], &[0, 1], &base),
        Err(Error::NumericalOverflow { .. })
    ));
    Ok(())
}

#[test]
fn probability_modes_agree_across_chains_and_query_batches() -> Result<()> {
    let opt = options().into_builder().nchains(2).build()?;
    let fit = fit_bayesknn(
        &[[0.0], [0.2], [4.0], [4.2], [8.0], [8.2]],
        &[0, 0, 1, 1, 2, 2],
        &opt,
    )?;
    let test = [[-1.0], [0.1], [4.1], [8.1], [10.0]];
    let full = predict_proba_with_draws(&fit, &test)?;
    let summary = predict_proba(&fit, &test)?;
    let means = predict_proba_mean(&fit, &test)?;
    assert_eq!(
        full.p_draws.as_ref().unwrap().len(),
        opt.nsamples() * opt.nchains()
    );
    assert!(summary.p_draws.is_none());
    assert_eq!(means.p_mean, full.p_mean);
    assert_eq!(summary.p_mean, full.p_mean);
    assert_eq!(summary.p_lo, full.p_lo);
    assert_eq!(summary.p_hi, full.p_hi);
    let mut batch_mean = Vec::new();
    let mut batch_lo = Vec::new();
    let mut batch_hi = Vec::new();
    for batch in test.chunks(2) {
        let result = predict_proba(&fit, batch)?;
        batch_mean.extend(result.p_mean);
        batch_lo.extend(result.p_lo);
        batch_hi.extend(result.p_hi);
    }
    assert_eq!(batch_mean, full.p_mean);
    assert_eq!(batch_lo, full.p_lo);
    assert_eq!(batch_hi, full.p_hi);
    Ok(())
}

#[test]
fn anomaly_modes_agree_across_chains_batches_and_errors() -> Result<()> {
    let opt = options().into_builder().nchains(2).build()?;
    let fit = fit_bayesknn(&[[0.0], [0.0], [2.0], [4.0]], &[0, 0, 1, 1], &opt)?;
    let query = [[0.0], [0.1], [3.0], [10.0]];
    let full = anomaly_score_with_draws(&fit, &query, Some(1.0))?;
    let draws = full.distance_draws.as_ref().unwrap();
    assert_eq!(draws.len(), opt.nsamples() * opt.nchains());
    for (i, point) in query.iter().enumerate() {
        let summary = anomaly_score(&fit, std::slice::from_ref(point), Some(1.0))?;
        assert!(summary.distance_draws.is_none());
        assert_eq!(summary.mean_distance[0], full.mean_distance[i]);
        assert_eq!(summary.median_distance[0], full.median_distance[i]);
        assert_eq!(summary.q025_distance[0], full.q025_distance[i]);
        assert_eq!(summary.q975_distance[0], full.q975_distance[i]);
        assert_eq!(
            summary.p_gt_threshold.as_ref().unwrap()[0],
            full.p_gt_threshold.as_ref().unwrap()[i]
        );
        let mut distances: Vec<_> = fit
            .x_train()
            .iter()
            .map(|row| (row[0] - point[0]).abs())
            .collect();
        distances.sort_by(f64::total_cmp);
        for (s, &j) in fit.chain().k_idx.iter().enumerate() {
            assert_eq!(draws[s][i], distances[fit.k_values()[j] - 1]);
        }
    }
    assert!(anomaly_score(&fit, &query, None)?.p_gt_threshold.is_none());
    assert!(
        anomaly_score_with_draws(&fit, &query, None)?
            .p_gt_threshold
            .is_none()
    );
    for threshold in [Some(-1.0), Some(f64::NAN), Some(f64::INFINITY)] {
        assert_eq!(
            anomaly_score(&fit, &query, threshold).unwrap_err(),
            anomaly_score_with_draws(&fit, &query, threshold).unwrap_err()
        );
    }
    for invalid in [
        vec![],
        vec![vec![]],
        vec![vec![1.0, 2.0]],
        vec![vec![1.0], vec![1.0, 2.0]],
        vec![vec![f64::NAN]],
    ] {
        assert_eq!(
            anomaly_score(&fit, &invalid, None).unwrap_err(),
            anomaly_score_with_draws(&fit, &invalid, None).unwrap_err()
        );
    }
    let huge_fit = fit_bayesknn(
        &[[0.0], [f64::MAX]],
        &[0, 1],
        &opt.into_builder()
            .k_values([1])
            .nsamples(1)
            .discard_initial(0)
            .build()?,
    )?;
    assert!(matches!(
        anomaly_score(&huge_fit, &[[-f64::MAX]], None),
        Err(Error::NumericalOverflow { .. })
    ));
    assert!(matches!(
        anomaly_score_with_draws(&huge_fit, &[[-f64::MAX]], None),
        Err(Error::NumericalOverflow { .. })
    ));
    Ok(())
}
