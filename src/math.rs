pub(crate) fn softmax(logits: &mut [f64]) {
    let offset = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut total = 0.0;
    for x in logits.iter_mut() {
        *x = (*x - offset).exp();
        total += *x;
    }
    for x in logits {
        *x /= total;
    }
}

/// Diagnostic draws can be read directly from either stored parameter vector.
pub(crate) trait Sample: Copy {
    fn as_f64(self) -> f64;
}

impl Sample for f64 {
    fn as_f64(self) -> f64 {
        self
    }
}

impl Sample for usize {
    fn as_f64(self) -> f64 {
        self as f64
    }
}

pub(crate) fn mean<T: Sample>(xs: &[T]) -> f64 {
    // Preserve constants exactly (important for zero-variance diagnostics).
    let first = xs[0].as_f64();
    if xs.iter().all(|&x| x.as_f64() == first) {
        return first;
    }
    let sum: f64 = xs.iter().map(|&x| x.as_f64()).sum();
    if sum.is_finite() {
        sum / xs.len() as f64
    } else {
        // Avoid overflow when averaging large finite values.
        xs.iter().map(|&x| x.as_f64() / xs.len() as f64).sum()
    }
}

/// Linear interpolation between order statistics.
pub(crate) fn quantile_sorted(xs: &[f64], p: f64) -> f64 {
    let index = (xs.len() - 1) as f64 * p;
    let lo = index.floor() as usize;
    let hi = index.ceil() as usize;
    let fraction = index - lo as f64;
    xs[lo] * (1.0 - fraction) + xs[hi] * fraction
}

/// Exact linearly interpolated quantile of a nonempty slice of finite values.
/// Reorders the slice in place in linear time, without allocating or sorting.
/// `p` must be in [0, 1]. Interpolation matches `quantile_sorted` exactly.
pub(crate) fn quantile_in_place(xs: &mut [f64], p: f64) -> f64 {
    debug_assert!(!xs.is_empty() && (0.0..=1.0).contains(&p));
    let index = (xs.len() - 1) as f64 * p;
    let lo = index.floor() as usize;
    let hi = index.ceil() as usize;
    let fraction = index - lo as f64;
    // Select one endpoint, then find its adjacent order statistic in the
    // smaller tail. total_cmp matches the ordering used by the sorted version.
    let rank = if p <= 0.5 { hi } else { lo };
    let (left, pivot, right) = xs.select_nth_unstable_by(rank, f64::total_cmp);
    let (lower, upper) = if lo == hi {
        (*pivot, *pivot)
    } else if rank == hi {
        (*left.iter().max_by(|a, b| a.total_cmp(b)).unwrap(), *pivot)
    } else {
        (*pivot, *right.iter().min_by(|a, b| a.total_cmp(b)).unwrap())
    };
    lower * (1.0 - fraction) + upper * fraction
}

// Sum autocorrelations until the first
// nonpositive lag, then add per-chain ESS. This is not a rank-normalized ESS.
// Only the current chain is centered; reuse its buffer across parameters/chains.
pub(crate) fn ess<'a, T: Sample + 'a>(
    chains: impl Iterator<Item = &'a [T]>,
    centered: &mut Vec<f64>,
) -> f64 {
    chains
        .map(|chain| {
            let n = chain.len();
            if n < 4 {
                return 0.0;
            }
            let mu = mean(chain);
            centered.clear();
            centered.extend(chain.iter().map(|&x| x.as_f64() - mu));
            let ss: f64 = centered.iter().map(|x| x * x).sum();
            if ss == 0.0 {
                return 0.0;
            }
            let mut rho_sum = 0.0;
            for lag in 1..n {
                let rho = centered[..n - lag]
                    .iter()
                    .zip(&centered[lag..])
                    .map(|(a, b)| a * b)
                    .sum::<f64>()
                    / ss;
                if rho <= 0.0 {
                    break;
                }
                rho_sum += rho;
            }
            n as f64 / (1.0 + 2.0 * rho_sum)
        })
        .sum()
}

// Classical split R-hat (not rank-normalized).
pub(crate) fn split_rhat<'a, T: Sample + 'a>(
    chains: impl Iterator<Item = &'a [T]> + Clone,
    means: &mut Vec<f64>,
) -> f64 {
    let split = chains.flat_map(|c| {
        let half = c.len() / 2;
        [&c[..half], &c[half..]]
    });
    let n = split.clone().map(|c| c.len()).min().unwrap_or(0);
    let m = split.clone().count();
    if n < 2 || m < 2 {
        return f64::NAN;
    }
    // Reuse ESS scratch for the small vector of split-chain means. Split slices
    // themselves stay in an iterator and never need a descriptor allocation.
    means.clear();
    means.extend(split.clone().map(|c| mean(&c[..n])));
    let grand_mean = mean(means);
    let w = split
        .zip(means.iter())
        .map(|(c, mu)| {
            c[..n]
                .iter()
                .map(|&x| (x.as_f64() - mu).powi(2))
                .sum::<f64>()
                / (n - 1) as f64
        })
        .sum::<f64>()
        / m as f64;
    if w == 0.0 {
        return f64::NAN;
    }
    let b = n as f64 / (m - 1) as f64
        * means
            .iter()
            .map(|mu| (mu - grand_mean).powi(2))
            .sum::<f64>();
    (((n - 1) as f64 / n as f64 * w + b / n as f64) / w).sqrt()
}
