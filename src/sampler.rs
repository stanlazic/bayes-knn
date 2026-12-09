use rand::{Rng, SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, Open01, StandardNormal};

use crate::{
    BetaPrior, Chain, Error, FitOptions, Result, math,
    neighbours::{Count, Counts, TrainingCounts},
};

pub(crate) fn log_likelihood(
    labels: &[usize],
    counts: &TrainingCounts,
    k_values: &[usize],
    beta: f64,
    k_idx: usize,
    exp_differences: &mut Vec<f64>,
) -> f64 {
    // Dispatch once per likelihood, outside the observation/class loops.
    match counts {
        TrainingCounts::U8(table) => {
            log_likelihood_for(labels, table, k_values, beta, k_idx, exp_differences)
        }
        TrainingCounts::U16(table) => {
            log_likelihood_for(labels, table, k_values, beta, k_idx, exp_differences)
        }
        TrainingCounts::U32(table) => {
            log_likelihood_for(labels, table, k_values, beta, k_idx, exp_differences)
        }
        TrainingCounts::Usize(table) => {
            log_likelihood_for(labels, table, k_values, beta, k_idx, exp_differences)
        }
    }
}

fn log_likelihood_for<T: Count>(
    labels: &[usize],
    counts: &Counts<T>,
    k_values: &[usize],
    beta: f64,
    k_idx: usize,
    exp_differences: &mut Vec<f64>,
) -> f64 {
    let k = k_values[k_idx] as f64;
    // Counts differ by an integer in 0..=k. Reuse each exponential across
    // observations/classes, keeping the original centering and sum order.
    exp_differences.clear();
    exp_differences
        .extend((0..=k_values[k_idx]).map(|difference| (beta * (-(difference as f64) / k)).exp()));
    let mut lp = 0.0;
    for (&label, row) in labels
        .iter()
        .zip(counts.for_k(k_idx).chunks_exact(counts.nc))
    {
        let max_count = row.iter().map(|&count| count.as_usize()).max().unwrap();
        // Center BEFORE multiplying by beta to preserve large-beta stability.
        let sum_exp: f64 = row
            .iter()
            .map(|&count| exp_differences[max_count - count.as_usize()])
            .sum();
        lp += beta * ((row[label].as_usize() as f64 - max_count as f64) / k) - sum_exp.ln();
    }
    lp
}

pub(crate) fn sample_chain<P: BetaPrior>(
    labels: &[usize],
    counts: &TrainingCounts,
    k_values: &[usize],
    options: &FitOptions<P>,
    seed: u64,
) -> Result<Chain> {
    let mut rng = StdRng::seed_from_u64(seed);
    let prior = &options.beta_prior;
    let mut k_idx = rng.random_range(0..k_values.len());
    let mut beta = f64::NAN;
    // A floating-point sample can land on zero even with continuous support.
    for _ in 0..1024 {
        let candidate = prior.sample(&mut rng);
        if candidate > 0.0 && candidate.is_finite() && prior.log_density(candidate).is_finite() {
            beta = candidate;
            break;
        }
    }
    if !beta.is_finite() {
        return Err(Error::PriorInitializationFailed { attempts: 1024 });
    }
    let mut result = Chain {
        beta: Vec::with_capacity(options.nsamples),
        k_idx: Vec::with_capacity(options.nsamples),
    };
    let mut conditional = vec![0.0; k_values.len()];
    let mut log_likelihoods = vec![0.0; k_values.len()];
    let mut exp_differences = Vec::with_capacity(k_values.last().unwrap() + 1);
    for iteration in 0..options.discard_initial + options.nsamples {
        // The first transition is the initial prior draw.
        if iteration > 0 {
            for (j, lp) in log_likelihoods.iter_mut().enumerate() {
                *lp = log_likelihood(labels, counts, k_values, beta, j, &mut exp_differences);
            }
            if log_likelihoods.iter().all(|lp| !lp.is_finite()) {
                return Err(Error::NonFiniteLikelihood);
            }
            conditional.copy_from_slice(&log_likelihoods);
            math::softmax(&mut conditional);
            let u: f64 = rng.random();
            let mut cumulative = 0.0;
            k_idx = conditional.len() - 1;
            for (j, prob) in conditional.iter().enumerate() {
                cumulative += prob;
                if u < cumulative {
                    k_idx = j;
                    break;
                }
            }
            let lp = log_likelihoods[k_idx] + prior.log_density(beta);
            let log_beta = beta.ln();
            let z: f64 = StandardNormal.sample(&mut rng);
            let log_proposal = log_beta + options.beta_step * z;
            let proposal = log_proposal.exp();
            if proposal.is_finite() && proposal > 0.0 {
                let log_prior = prior.log_density(proposal);
                if log_prior.is_nan() || log_prior == f64::INFINITY {
                    return Err(Error::InvalidPriorLogDensity);
                }
                let lp_proposal = log_prior
                    + log_likelihood(
                        labels,
                        counts,
                        k_values,
                        proposal,
                        k_idx,
                        &mut exp_differences,
                    );
                let uniform: f64 = Open01.sample(&mut rng);
                // Jacobian/proposal correction for a log-scale random walk.
                if uniform.ln() < lp_proposal - lp + log_proposal - log_beta {
                    beta = proposal;
                }
            }
        }
        if iteration >= options.discard_initial {
            result.beta.push(beta);
            result.k_idx.push(k_idx);
        }
    }
    Ok(result)
}
