use super::*;
use ndarray::{Axis, array};

fn matrix(xs: &[f64]) -> Matrix {
    Matrix::from_shape_vec((xs.len(), 1), xs.to_vec()).unwrap()
}
fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-12, "{a} != {b}");
}
// Borrow the test chains through the same iterator interface used by fitting.
fn ess(chains: &[Vec<f64>]) -> f64 {
    math::ess(chains.iter().map(Vec::as_slice), &mut Vec::new())
}

fn split_rhat(chains: &[Vec<f64>]) -> f64 {
    math::split_rhat(chains.iter().map(Vec::as_slice), &mut Vec::new())
}

fn toy() -> (Matrix, Vec<&'static str>) {
    (matrix(&[0.0, 0.2, 3.8, 4.0]), vec!["a", "a", "b", "b"])
}
fn options() -> FitOptions {
    FitOptions::builder()
        .k_values([1, 2])
        .nsamples(100)
        .discard_initial(100)
        .seed(123)
        .build()
        .unwrap()
}

// Convenience wrapper for assertions that need an owned neighbour list.
fn nearest(
    point: ndarray::ArrayView1<'_, f64>,
    train: ArrayView2<'_, f64>,
    exclude: Option<usize>,
    k: usize,
) -> Result<Vec<(usize, f64)>> {
    Ok(neighbours::Workspace::new(train.nrows(), 0)
        .nearest(point, train.view(), exclude, k)?
        .to_vec())
}

// Deterministic posterior fixtures for prediction and summary tests.
fn fake<L: Ord + Clone>(
    xs: &[f64],
    ys: &[L],
    beta: &[f64],
    k_idx: &[usize],
    ks: &[usize],
) -> BayesKNNFit<L> {
    let mut classes = ys.to_vec();
    classes.sort();
    classes.dedup();
    let y_train = ys
        .iter()
        .map(|y| classes.binary_search(y).unwrap())
        .collect();
    BayesKNNFit {
        x_train: matrix(xs),
        y_train,
        classes,
        k_values: ks.to_vec(),
        chain: Chain {
            beta: beta.to_vec(),
            k_idx: k_idx.to_vec(),
        },
        samples_per_chain: beta.len(),
        diagnostics: Diagnostics {
            ess_beta: 0.0,
            ess_k: 0.0,
            rhat_beta: None,
            rhat_k: None,
        },
    }
}

#[test]
fn matrix_allocation_sizes_are_checked_without_allocating() {
    let max_elements = isize::MAX as usize / size_of::<f64>();
    assert!(checked_array_size(&[2, 3, 4], "test array").is_ok());
    assert!(checked_array_size(&[max_elements, 1], "test array").is_ok());
    for shape in [
        vec![max_elements + 1, 1],
        vec![usize::MAX / size_of::<f64>() + 1, 1],
        vec![usize::MAX, 2],
    ] {
        assert_eq!(
            checked_array_size(&shape, "test array"),
            Err(Error::NumericalOverflow {
                computation: "test array"
            })
        );
    }
}

#[test]
fn neighbours_and_sparse_counts() {
    let x = matrix(&[0.0, 1.0, 3.0]);
    let order: Vec<Vec<_>> = x
        .outer_iter()
        .enumerate()
        .map(|(i, row)| {
            nearest(row, x.view(), Some(i), 2)
                .unwrap()
                .iter()
                .map(|&(j, _)| j)
                .collect()
        })
        .collect();
    assert_eq!(order, [vec![1, 2], vec![0, 2], vec![1, 0]]);
    let counts = neighbours::counts(x.view(), x.view(), &[0, 1, 1], 2, &[1, 2], true).unwrap();
    assert_eq!(counts.get(0, 0), [0, 1]);
    assert_eq!(counts.get(0, 1), [0, 2]);
    assert_eq!(counts.get(1, 0), [1, 0]);
    assert_eq!(counts.get(1, 1), [1, 1]);
    let sparse = neighbours::counts(x.view(), x.view(), &[0, 1, 1], 2, &[2], true).unwrap();
    assert_eq!(sparse.data.len(), 6);
    assert_eq!(sparse.get(0, 0), [0, 2]);
}

#[test]
fn duplicate_coordinates_exclude_only_self_and_break_ties_by_index() {
    let x = matrix(&[0.0, 0.0, 0.0, 1.0]);
    assert_eq!(
        nearest(x.row(1), x.view(), Some(1), 2).unwrap(),
        [(0, 0.0), (2, 0.0)]
    );
    assert_eq!(
        nearest(x.row(1), x.view(), None, 2).unwrap(),
        [(0, 0.0), (1, 0.0)]
    );
    let counts = neighbours::counts(x.view(), x.view(), &[0, 1, 2, 0], 3, &[2], true).unwrap();
    assert_eq!(counts.get(1, 0), [1, 0, 1]);
}

#[test]
fn multidimensional_distances_and_overflow() {
    let x = array![[0.0, 0.0], [3.0, 4.0]];
    assert_eq!(nearest(x.row(0), x.view(), Some(0), 1).unwrap(), [(1, 5.0)]);
    assert_eq!(
        nearest(ndarray::aview1(&[0.0]), matrix(&[1e200]).view(), None, 1).unwrap()[0].1,
        1e200
    );
    assert!(
        nearest(
            ndarray::aview1(&[-f64::MAX]),
            matrix(&[f64::MAX]).view(),
            None,
            1
        )
        .is_err()
    );
}

#[test]
fn stable_softmax_and_likelihood() {
    let mut p = vec![1000.0, 1000.0];
    math::softmax(&mut p);
    assert_eq!(p, [0.5, 0.5]);
    let (x, _) = toy();
    let labels = [0, 0, 1, 1];
    let counts = neighbours::training_counts(x.view(), &labels, 2, &[1, 2]).unwrap();
    close(
        sampler::log_likelihood(&labels, &counts, &[1, 2], 2.0, 0, &mut Vec::new()),
        -4.0 * (1.0 + (-2.0_f64).exp()).ln(),
    );
    close(
        sampler::log_likelihood(&labels, &counts, &[1, 2], 2.0, 1, &mut Vec::new()),
        -4.0 * 2.0_f64.ln(),
    );
    close(
        sampler::log_likelihood(&labels, &counts, &[1, 2], f64::MAX, 0, &mut Vec::new()),
        0.0,
    );
    close(
        sampler::log_likelihood(&labels, &counts, &[1, 2], f64::MAX, 1, &mut Vec::new()),
        -4.0 * 2.0_f64.ln(),
    );
}

#[test]
fn likelihood_lookup_matches_direct_exponentials() {
    // Include sparse k, multiple classes, zero/large beta, and repeated calls
    // with shrinking and growing scratch requirements.
    let x = matrix(&[0.0, 0.0, 0.1, 1.0, 2.0, 4.0, 5.0, 9.0]);
    for labels in [vec![0; 8], vec![0, 1, 2, 3, 2, 1, 0, 3]] {
        let ks = [1, 2, 4, 7];
        let counts = neighbours::counts(x.view(), x.view(), &labels, 4, &ks, true).unwrap();
        let compact = neighbours::training_counts(x.view(), &labels, 4, &ks).unwrap();
        let mut scratch = Vec::new();
        for beta in [0.0, f64::MIN_POSITIVE, 0.37, 7.0, 1e200, f64::MAX] {
            for j in [3, 0, 2, 1, 3] {
                let mut expected = 0.0;
                for (i, &label) in labels.iter().enumerate() {
                    let row = counts.get(i, j);
                    let max = *row.iter().max().unwrap() as f64;
                    let sum: f64 = row
                        .iter()
                        .map(|&n| (beta * ((n as f64 - max) / ks[j] as f64)).exp())
                        .sum();
                    expected += beta * ((row[label] as f64 - max) / ks[j] as f64) - sum.ln();
                }
                let actual = sampler::log_likelihood(&labels, &compact, &ks, beta, j, &mut scratch);
                assert_eq!(actual, expected, "beta={beta}, k={}", ks[j]);
            }
        }
    }
}

#[test]
fn neighbour_workspace_reuses_storage_and_resets_after_errors() {
    let train = array![[0.0], [0.0], [1.0], [3.0], [7.0], [10.0]];
    let labels = [0, 1, 0, 1, 2, 2];
    let ks = [1, 3, 5];
    let mut workspace = neighbours::Workspace::new(train.nrows(), 3);
    let mut counts = neighbours::Counts::<usize>::new(1, ks.len(), 3).unwrap();
    let counts_ptr = counts.data.as_ptr();
    let distance_ptr = workspace
        .nearest(ndarray::aview1(&[0.0]), train.view(), None, 1)
        .unwrap()
        .as_ptr();
    assert!(
        workspace
            .nearest(
                ndarray::aview1(&[-f64::MAX]),
                array![[f64::MAX]].view(),
                None,
                1
            )
            .is_err()
    );
    for (i, point) in train.outer_iter().enumerate() {
        let neighbours = workspace.nearest(point, train.view(), Some(i), 5).unwrap();
        assert_eq!(neighbours.as_ptr(), distance_ptr);
        let mut expected: Vec<_> = train
            .outer_iter()
            .enumerate()
            .filter(|&(j, _)| j != i)
            .map(|(j, row)| (j, (point[0] - row[0]).abs()))
            .collect();
        expected.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        assert_eq!(neighbours, expected);
        workspace
            .write_counts(&labels, &ks, &mut counts, 0)
            .unwrap();
        assert_eq!(counts.data.as_ptr(), counts_ptr);
        for (j, &k) in ks.iter().enumerate() {
            let mut expected_counts = [0; 3];
            for &(row, _) in &expected[..k] {
                expected_counts[labels[row]] += 1;
            }
            assert_eq!(counts.get(0, j), expected_counts);
        }
    }
}

#[test]
fn compact_count_widths_and_overflow_are_checked() {
    use neighbours::{Count, Counts, TrainingCounts};

    fn check_table<T: Count>(table: &mut Counts<T>, maximum: usize, bytes: usize) {
        assert_eq!(
            size_of_val(table.data.as_slice().unwrap()),
            2 * 3 * 2 * bytes
        );
        table.set(1, 2, &[maximum, 0]).unwrap();
        assert_eq!(table.get(1, 2)[0].as_usize(), maximum);
        assert_eq!(table.get(1, 2)[1].as_usize(), 0);
    }
    for maximum in [
        1,
        50,
        255,
        256,
        65_535,
        65_536,
        u32::MAX as usize,
        usize::MAX,
    ] {
        let mut table = TrainingCounts::new(2, 3, 2, maximum).unwrap();
        match &mut table {
            TrainingCounts::U8(t) => {
                assert!(maximum <= 255);
                check_table(t, maximum, 1);
            }
            TrainingCounts::U16(t) => {
                assert!((256..=65_535).contains(&maximum));
                check_table(t, maximum, 2);
            }
            TrainingCounts::U32(t) => {
                assert!(maximum > 65_535 && u32::try_from(maximum).is_ok());
                check_table(t, maximum, 4);
            }
            TrainingCounts::Usize(t) => {
                assert!(u32::try_from(maximum).is_err());
                check_table(t, maximum, size_of::<usize>());
            }
        }
    }
    if let Some(maximum) = (u32::MAX as usize).checked_add(1) {
        assert!(matches!(
            TrainingCounts::new(1, 1, 1, maximum).unwrap(),
            TrainingCounts::Usize(_)
        ));
    }
    assert!(matches!(
        Counts::<u8>::new(1, 1, 1).unwrap().set(0, 0, &[256]),
        Err(Error::NumericalOverflow {
            computation: "neighbour count value"
        })
    ));
    assert!(
        Counts::<u16>::new(1, 1, 1)
            .unwrap()
            .set(0, 0, &[65_536])
            .is_err()
    );
    assert!(Counts::<u8>::new(usize::MAX, 2, 1).is_err());
    assert!(Counts::<u32>::new(isize::MAX as usize / 4 + 1, 1, 1).is_err());
}

#[test]
fn candidate_major_counts_match_exact_neighbours() {
    use neighbours::{Count, Counts, TrainingCounts};
    fn check<T: Count>(
        table: &Counts<T>,
        train: ArrayView2<'_, f64>,
        labels: &[usize],
        ks: &[usize],
    ) {
        for (j, &k) in ks.iter().enumerate() {
            let block = table.for_k(j);
            assert_eq!(block.len(), train.nrows() * table.nc);
            for (i, point) in train.outer_iter().enumerate() {
                let mut order: Vec<_> = train
                    .outer_iter()
                    .enumerate()
                    .filter(|&(r, _)| r != i)
                    .map(|(r, row)| (r, (point[0] - row[0]).abs()))
                    .collect();
                order.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
                let mut expected = vec![0; table.nc];
                for &(r, _) in &order[..k] {
                    expected[labels[r]] += 1;
                }
                let actual: Vec<_> = table.get(i, j).iter().map(|&c| c.as_usize()).collect();
                assert_eq!(actual, expected);
                assert_eq!(actual.iter().sum::<usize>(), k);
                let contiguous: Vec<_> = block[i * table.nc..(i + 1) * table.nc]
                    .iter()
                    .map(|&c| c.as_usize())
                    .collect();
                assert_eq!(contiguous, expected);
            }
        }
    }
    // Include duplicate points and exercise both sides of the u8 boundary using
    // actual leave-one-out searches, including counts greater than 255.
    let train = Matrix::from_shape_fn((258, 1), |(i, _)| (i / 2) as f64);
    for labels in [
        vec![0; train.nrows()],
        (0..train.nrows()).map(|i| i % 3).collect(),
    ] {
        for ks in [vec![1, 3, 255], vec![1, 255, 256, 257]] {
            let table = neighbours::training_counts(train.view(), &labels, 3, &ks).unwrap();
            match &table {
                TrainingCounts::U8(t) => check(t, train.view(), &labels, &ks),
                TrainingCounts::U16(t) => check(t, train.view(), &labels, &ks),
                _ => panic!("unexpected storage width"),
            }
        }
    }
}

#[test]
fn all_count_widths_preserve_likelihoods_and_seeded_chains() {
    use neighbours::{Count, Counts, TrainingCounts};
    fn convert<T: Count>(reference: &Counts, ks: &[usize]) -> Counts<T> {
        let mut table = Counts::new(reference.nrows, ks.len(), reference.nc).unwrap();
        for j in 0..ks.len() {
            for i in 0..reference.nrows {
                table.set(i, j, reference.get(i, j)).unwrap();
            }
        }
        table
    }
    let x = matrix(&[0.0, 0.0, 0.1, 1.0, 2.0, 4.0, 5.0, 9.0]);
    let labels = [0, 1, 2, 3, 2, 1, 0, 3];
    let ks = [1, 2, 4, 7];
    let reference = neighbours::counts(x.view(), x.view(), &labels, 4, &ks, true).unwrap();
    let tables = [
        TrainingCounts::U8(convert(&reference, &ks)),
        TrainingCounts::U16(convert(&reference, &ks)),
        TrainingCounts::U32(convert(&reference, &ks)),
        TrainingCounts::Usize(reference),
    ];
    let opt = options().into_builder().k_values(ks).build().unwrap();
    for beta in [0.0, 0.37, 7.0, 1e200, f64::MAX] {
        for j in 0..ks.len() {
            let expected =
                sampler::log_likelihood(&labels, &tables[3], &ks, beta, j, &mut Vec::new());
            for table in &tables[..3] {
                assert_eq!(
                    sampler::log_likelihood(&labels, table, &ks, beta, j, &mut Vec::new())
                        .to_bits(),
                    expected.to_bits()
                );
            }
        }
    }
    for seed in [0, 17, 123] {
        let expected = sampler::sample_chain(&labels, &tables[3], &ks, &opt, seed).unwrap();
        for table in &tables[..3] {
            assert_eq!(
                sampler::sample_chain(&labels, table, &ks, &opt, seed).unwrap(),
                expected
            );
        }
    }
}

#[test]
fn wide_counts_preserve_large_values_in_likelihoods() {
    use neighbours::{Counts, TrainingCounts};
    // Synthetic sufficient statistics test the u16/u32 boundary without a
    // quadratic neighbour search over more than 65,000 training observations.
    for k in [255, 256, 65_535, 65_536] {
        let mut reference = Counts::<usize>::new(2, 1, 2).unwrap();
        reference.set(0, 0, &[k, 0]).unwrap();
        reference.set(1, 0, &[k / 2, k - k / 2]).unwrap();
        let mut compact = TrainingCounts::new(2, 1, 2, k).unwrap();
        for (i, row) in [[k, 0], [k / 2, k - k / 2]].iter().enumerate() {
            match &mut compact {
                TrainingCounts::U8(t) => t.set(i, 0, row).unwrap(),
                TrainingCounts::U16(t) => t.set(i, 0, row).unwrap(),
                TrainingCounts::U32(t) => t.set(i, 0, row).unwrap(),
                TrainingCounts::Usize(t) => t.set(i, 0, row).unwrap(),
            }
        }
        let reference = TrainingCounts::Usize(reference);
        for beta in [0.0, 0.37, 7.0, f64::MAX] {
            assert_eq!(
                sampler::log_likelihood(&[0, 1], &compact, &[k], beta, 0, &mut Vec::new())
                    .to_bits(),
                sampler::log_likelihood(&[0, 1], &reference, &[k], beta, 0, &mut Vec::new())
                    .to_bits()
            );
        }
    }
}

#[test]
fn anomaly_histograms_match_expanded_draws() {
    let scenarios = [
        vec![2],
        vec![2, 0],
        vec![2, 0, 2, 1],
        (0..41).map(|i| usize::from(i % 7 == 0)).collect(),
        (0..101).map(|i| i % 3).collect(),
    ];
    for xs in [
        [0.0, 0.0, 1.0, 3.0, 7.0, 10.0],
        [0.0, 0.0, f64::MAX / 2.0, f64::MAX, f64::MAX, f64::MAX],
    ] {
        for indices in &scenarios {
            // Candidate k=5 is unused; k=1 and k=2 can have tied distances.
            let fit = fake(
                &xs,
                &[0; 6],
                &vec![1.0; indices.len()],
                indices,
                &[1, 2, 4, 5],
            );
            let query = array![[0.0], [1.0], [7.0]];
            let summary = anomaly_score(&fit, query.view(), Some(1.0)).unwrap();
            let full = anomaly_score_with_draws(&fit, query.view(), Some(1.0)).unwrap();
            assert!(summary.distance_draws.is_none());
            assert_eq!(summary.mean_distance, full.mean_distance);
            assert_eq!(summary.median_distance, full.median_distance);
            assert_eq!(summary.q025_distance, full.q025_distance);
            assert_eq!(summary.q975_distance, full.q975_distance);
            assert_eq!(summary.p_gt_threshold, full.p_gt_threshold);
            for (i, point) in query.outer_iter().enumerate() {
                let mut distances: Vec<_> = xs.iter().map(|x| (x - point[0]).abs()).collect();
                distances.sort_by(f64::total_cmp);
                let draws: Vec<_> = indices
                    .iter()
                    .map(|&j| distances[fit.k_values[j] - 1])
                    .collect();
                for (s, &distance) in draws.iter().enumerate() {
                    assert_eq!(full.distance_draws.as_ref().unwrap()[[s, i]], distance);
                }
                let expected = summarize(&draws);
                assert!(summary.mean_distance[i].is_finite());
                assert!(
                    (summary.mean_distance[i] - expected.mean).abs()
                        <= 1e-14 * expected.mean.max(1.0)
                );
                assert_eq!(summary.median_distance[i], expected.median);
                assert_eq!(summary.q025_distance[i], expected.q025);
                assert_eq!(summary.q975_distance[i], expected.q975);
                let above = draws.iter().filter(|&&d| d > 1.0).count();
                assert_eq!(
                    summary.p_gt_threshold.as_ref().unwrap()[i],
                    above as f64 / draws.len() as f64
                );
            }
        }
    }
}

#[test]
fn selected_quantiles_match_full_sorting_exactly() {
    fn check(values: &[f64]) {
        let mut sorted = values.to_vec();
        sorted.sort_unstable_by(f64::total_cmp);
        let mut working = values.to_vec();
        // Reuse the partitioned slice, as prediction does for the two bounds.
        for p in [0.025, 0.975, 0.0, 1.0, 0.5, 0.25, 0.75, 0.975, 0.025] {
            let expected = math::quantile_sorted(&sorted, p);
            let actual = math::quantile_in_place(&mut working, p);
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "n={}, p={p}",
                values.len()
            );
        }
    }

    // Exhaust small tied samples, including one draw and overlapping ranks.
    for n in 1..=10 {
        for mask in 0..(1 << n) {
            check(&(0..n).map(|i| ((mask >> i) & 1) as f64).collect::<Vec<_>>());
        }
    }
    let mut rng = StdRng::seed_from_u64(673);
    for n in (1..=256).chain([999, 1_024, 5_000, 8_001]) {
        let mut values: Vec<f64> = (0..n).map(|_| rng.random()).collect();
        check(&values);
        values.sort_unstable_by(f64::total_cmp);
        check(&values);
        values.reverse();
        check(&values);
        check(&vec![1.0 / 3.0; n]);
        check(
            &(0..n)
                .map(|_| rng.random_range(0..7) as f64 / 6.0)
                .collect::<Vec<_>>(),
        );
    }
    check(&[-0.0, 0.0, -0.0, 0.0]);
    check(&[
        -f64::MAX,
        -1.0,
        -0.0,
        0.0,
        f64::from_bits(1),
        f64::MIN_POSITIVE,
        1.0,
        f64::MAX,
    ]);
}

#[test]
fn prediction_intervals_match_sorting_for_many_draws() {
    let mut rng = StdRng::seed_from_u64(198);
    // Include integral 2.5%/97.5% ranks (41, 81), fractional ranks, and many
    // repeated probabilities from zero beta and tied class counts.
    for n in [1, 2, 3, 40, 41, 42, 81, 1_024] {
        let beta: Vec<_> = (0..n)
            .map(|i| {
                if i % 5 == 0 {
                    0.0
                } else {
                    rng.random_range(0.0..20.0)
                }
            })
            .collect();
        let indices: Vec<_> = (0..n).map(|_| rng.random_range(0..3)).collect();
        let fit = fake(
            &[0.0, 0.2, 4.0, 4.2, 8.0, 8.2],
            &[0, 0, 1, 1, 2, 2],
            &beta,
            &indices,
            &[1, 2, 4],
        );
        let query = array![[0.1], [2.0], [4.1], [8.0], [10.0]];
        let full = predict_proba_with_draws(&fit, query.view()).unwrap();
        let summary = predict_proba(&fit, query.view()).unwrap();
        let classes = predict_class(&fit, query.view()).unwrap();
        assert_eq!(summary.p_lo, full.p_lo);
        assert_eq!(summary.p_hi, full.p_hi);
        assert_eq!(classes.p_lo, full.p_lo);
        assert_eq!(classes.p_hi, full.p_hi);
        assert_eq!(
            predict_proba_mean(&fit, query.view()).unwrap().p_mean,
            full.p_mean
        );
        let draws = full.p_draws.as_ref().unwrap();
        for i in 0..query.nrows() {
            for m in 0..fit.classes.len() {
                let values: Vec<_> = draws.outer_iter().map(|draw| draw[[i, m]]).collect();
                let expected = summarize(&values);
                assert_eq!(full.p_mean[[i, m]], expected.mean);
                assert_eq!(full.p_lo[[i, m]].to_bits(), expected.q025.to_bits());
                assert_eq!(full.p_hi[[i, m]].to_bits(), expected.q975.to_bits());
            }
        }
        // Selection must reorder only scratch storage, never retained draws.
        for (s, (&beta, &index)) in beta.iter().zip(&indices).enumerate() {
            let one_draw = fake(
                &[0.0, 0.2, 4.0, 4.2, 8.0, 8.2],
                &[0, 0, 1, 1, 2, 2],
                &[beta],
                &[index],
                &[1, 2, 4],
            );
            assert_eq!(
                draws.index_axis(Axis(0), s),
                predict_proba_mean(&one_draw, query.view()).unwrap().p_mean
            );
        }
    }
}

#[test]
fn deterministic_predictions_and_quantiles() {
    let fit = fake(&[0.0, 4.0], &["a", "b"], &[0.0, 2.0], &[0, 0], &[1]);
    let pred = predict_proba_with_draws(&fit, matrix(&[1.0, 3.0]).view()).unwrap();
    let p = 1.0 / (1.0 + (-2.0_f64).exp());
    assert_eq!(pred.classes, ["a", "b"]);
    let draws = pred.p_draws.as_ref().unwrap();
    assert_eq!(draws.len_of(Axis(0)), 2);
    close(pred.p_mean[[0, 0]], (0.5 + p) / 2.0);
    close(pred.p_lo[[0, 0]], 0.5 * 0.975 + p * 0.025);
    close(pred.p_hi[[0, 0]], 0.5 * 0.025 + p * 0.975);
    close(pred.p_mean[[0, 0]], pred.p_mean[[1, 1]]);
    for draw in draws.outer_iter() {
        for row in draw.outer_iter() {
            close(row.iter().sum(), 1.0);
        }
    }
    let cls = predict_class(&fit, matrix(&[1.0, 3.0]).view()).unwrap();
    assert_eq!(cls.yhat, ["a", "b"]);
    assert_eq!(cls.yhat_encoded, [0, 1]);
}

#[test]
fn zero_beta_and_tied_predictions() {
    let fit = fake(&[0.0, 4.0], &["b", "a"], &[0.0], &[0], &[1]);
    let pred = predict_class(&fit, matrix(&[0.0, 2.0, 4.0]).view()).unwrap();
    assert_eq!(pred.p_mean, Matrix::from_elem((3, 2), 0.5));
    assert_eq!(pred.yhat, ["a", "a", "a"]);
}

#[test]
fn three_classes_and_integer_labels() {
    let fit = fake(&[0.0, 5.0, 10.0], &[30, 10, 20], &[10.0], &[0], &[1]);
    assert_eq!(fit.classes(), [10, 20, 30]);
    assert_eq!(fit.y_train(), [2, 0, 1]);
    let pred = predict_class(&fit, matrix(&[-1.0, 5.0, 11.0]).view()).unwrap();
    assert_eq!(pred.yhat, [30, 10, 20]);
    for row in pred.p_mean.outer_iter() {
        close(row.iter().sum(), 1.0);
    }
}

#[test]
fn imbalanced_classes() {
    let fit = fake(
        &[0.0, 0.1, 0.2, 0.3, 4.0],
        &["a", "a", "a", "a", "b"],
        &[5.0],
        &[0],
        &[1],
    );
    let pred = predict_proba(&fit, matrix(&[0.15, 3.9]).view()).unwrap();
    assert!(pred.p_mean[[0, 0]] > 0.9 && pred.p_mean[[1, 1]] > 0.9);
}

#[test]
fn posterior_summaries_and_anomaly_scores() {
    let fit = fake(
        &[0.0, 2.0, 4.0],
        &["a", "b", "a"],
        &[0.0, 1.0, 2.0],
        &[0, 1, 0],
        &[1, 2],
    );
    let pmf = posterior_k_pmf(&fit);
    assert_eq!(pmf.k, [1, 2]);
    assert_eq!(pmf.posterior_prob, [2.0 / 3.0, 1.0 / 3.0]);
    let summary = posterior_beta_summary(&fit);
    close(summary.mean, 1.0);
    close(summary.median, 1.0);
    close(summary.q025, 0.05);
    close(summary.q975, 1.95);
    let anomaly = anomaly_score_with_draws(&fit, matrix(&[0.5, 6.0]).view(), Some(1.0)).unwrap();
    assert_eq!(
        anomaly.distance_draws.unwrap(),
        array![[0.5, 2.0], [1.5, 4.0], [0.5, 2.0]]
    );
    close(anomaly.mean_distance[0], 2.5 / 3.0);
    close(anomaly.q025_distance[0], 0.5);
    close(anomaly.q975_distance[0], 1.45);
    assert_eq!(anomaly.p_gt_threshold.unwrap(), [1.0 / 3.0, 1.0]);
    assert!(
        anomaly_score(&fit, matrix(&[1.0]).view(), None)
            .unwrap()
            .p_gt_threshold
            .is_none()
    );
    // Querying training data includes self; threshold uses strict >.
    let at_training = anomaly_score_with_draws(&fit, matrix(&[0.0]).view(), Some(0.0)).unwrap();
    assert_eq!(
        at_training.distance_draws.unwrap(),
        array![[0.0], [2.0], [0.0]]
    );
    assert_eq!(at_training.p_gt_threshold.unwrap(), [1.0 / 3.0]);
}

#[test]
fn rejects_invalid_training_inputs() {
    let opt = options();
    for x in [
        Matrix::zeros((0, 1)),
        Matrix::zeros((1, 0)),
        matrix(&[1.0]),
        matrix(&[1.0, f64::INFINITY]),
        matrix(&[1.0, f64::NAN]),
    ] {
        assert!(fit_bayesknn(x.view(), &[1, 2], &opt).is_err());
    }
    assert!(fit_bayesknn(matrix(&[1.0, 2.0]).view(), &[1], &opt).is_err());
    let (x, y) = toy();
    for ks in [vec![4], vec![usize::MAX]] {
        let opt = options().into_builder().k_values(ks).build().unwrap();
        assert!(matches!(
            fit_bayesknn(x.view(), &y, &opt),
            Err(Error::InvalidKValues {
                n_train: Some(4),
                ..
            })
        ));
    }
    for ks in [vec![], vec![0]] {
        assert!(matches!(
            FitOptions::builder().k_values(ks).build(),
            Err(Error::InvalidKValues { n_train: None, .. })
        ));
    }
    for beta_step in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            FitOptions::builder().beta_step(beta_step).build(),
            Err(Error::InvalidParameter {
                parameter: "beta_step",
                ..
            })
        ));
    }
    for (nsamples, nchains, discard_initial) in
        [(0, 1, 0), (1, 0, 0), (usize::MAX, 2, 0), (1, 1, usize::MAX)]
    {
        assert!(
            FitOptions::builder()
                .nsamples(nsamples)
                .nchains(nchains)
                .discard_initial(discard_initial)
                .build()
                .is_err()
        );
    }
}

#[test]
fn rejects_invalid_queries_and_priors() {
    let fit = fake(&[0.0, 4.0], &[1, 2], &[1.0], &[0], &[1]);
    for x in [
        Matrix::zeros((0, 1)),
        array![[1.0, 2.0]],
        matrix(&[f64::NAN]),
    ] {
        assert!(predict_proba(&fit, x.view()).is_err());
        assert!(anomaly_score(&fit, x.view(), None).is_err());
    }
    for t in [-1.0, f64::INFINITY, f64::NAN] {
        assert!(matches!(
            anomaly_score(&fit, matrix(&[0.0]).view(), Some(t)),
            Err(Error::InvalidParameter {
                parameter: "threshold",
                ..
            })
        ));
    }
    for scale in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        assert!(matches!(
            FitOptions::builder()
                .beta_prior(HalfNormal { scale })
                .build(),
            Err(Error::InvalidPrior { .. })
        ));
        assert!(matches!(
            FitOptions::builder()
                .beta_prior(GammaPrior { shape: 2.0, scale })
                .build(),
            Err(Error::InvalidPrior { .. })
        ));
    }
    assert!(
        FitOptions::builder()
            .beta_prior(GammaPrior {
                shape: -1.0,
                scale: 1.0
            })
            .build()
            .is_err()
    );
}

#[test]
fn seeded_fit_and_candidate_normalization() {
    let (x, y) = toy();
    let opt = options()
        .into_builder()
        .k_values([2, 1, 2])
        .build()
        .unwrap();
    let fit = fit_bayesknn(x.view(), &y, &opt).unwrap();
    let repeat = fit_bayesknn(x.view(), &y, &opt).unwrap();
    assert_eq!(fit.chain(), repeat.chain());
    assert_eq!(fit.k_values(), [1, 2]);
    assert_eq!(fit.chain().beta.len(), opt.nsamples());
    assert!(fit.chain().beta.iter().all(|b| *b > 0.0 && b.is_finite()));
    assert!(fit.chain().k_idx.iter().all(|&j| j < 2));
    assert!(fit.diagnostics().ess_beta > 0.0);
    assert!(fit.diagnostics().rhat_beta.is_none());
    let p = predict_proba(&fit, matrix(&[0.1, 3.9]).view()).unwrap();
    assert!(p.p_mean[[0, 0]] > 0.5);
    close(p.p_mean[[0, 0]], p.p_mean[[1, 1]]);
    assert!(
        fit.to_string()
            .starts_with("BayesKNNFit(n_train=4, n_features=1, n_classes=2, n_k=2, n_draws=100)")
    );
}

#[test]
fn burn_in_discards_exact_prefix() {
    let (x, y) = toy();
    let all = fit_bayesknn(
        x.view(),
        &y,
        &options()
            .into_builder()
            .nsamples(30)
            .discard_initial(0)
            .build()
            .unwrap(),
    )
    .unwrap();
    let tail = fit_bayesknn(
        x.view(),
        &y,
        &options()
            .into_builder()
            .nsamples(20)
            .discard_initial(10)
            .build()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(&all.chain().beta[10..], tail.chain().beta);
    assert_eq!(&all.chain().k_idx[10..], tail.chain().k_idx);
}

#[test]
fn multiple_chains_reproduce_across_thread_counts() {
    let (x, y) = toy();
    let opt = options().into_builder().nchains(3).build().unwrap();
    let run = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| fit_bayesknn(x.view(), &y, &opt).unwrap())
    };
    let a = run(1);
    let b = run(3);
    assert_eq!(a.chain(), b.chain());
    assert_eq!(a.chain().beta.len(), 300);
    assert_ne!(&a.chain().beta[..100], &a.chain().beta[100..200]);
    assert!(a.diagnostics().rhat_beta.unwrap().is_finite());
    assert!(a.diagnostics().rhat_k.unwrap().is_finite());
    close(posterior_k_pmf(&a).posterior_prob.iter().sum(), 1.0);
}

#[test]
fn gamma_and_custom_bounded_prior() {
    struct UniformPrior;
    impl BetaPrior for UniformPrior {
        fn validate(&self) -> Result<()> {
            Ok(())
        }
        fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> f64 {
            rng.random_range(1.0..2.0)
        }
        fn log_density(&self, b: f64) -> f64 {
            if (1.0..=2.0).contains(&b) {
                0.0
            } else {
                f64::NEG_INFINITY
            }
        }
    }
    let (x, y) = toy();
    let gamma = fit_bayesknn(
        x.view(),
        &y,
        &options()
            .into_builder()
            .beta_prior(GammaPrior {
                shape: 2.0,
                scale: 1.0,
            })
            .build()
            .unwrap(),
    )
    .unwrap();
    assert!(gamma.chain().beta.iter().all(|b| *b > 0.0 && b.is_finite()));
    let bounded = fit_bayesknn(
        x.view(),
        &y,
        &options()
            .into_builder()
            .beta_prior(UniformPrior)
            .build()
            .unwrap(),
    )
    .unwrap();
    assert!(bounded.chain().beta.iter().all(|b| (1.0..=2.0).contains(b)));
}

#[test]
fn broken_prior_returns_error_without_hanging() {
    struct BrokenPrior;
    impl BetaPrior for BrokenPrior {
        fn validate(&self) -> Result<()> {
            Ok(())
        }
        fn sample<R: Rng + ?Sized>(&self, _: &mut R) -> f64 {
            0.0
        }
        fn log_density(&self, _: f64) -> f64 {
            0.0
        }
    }
    let (x, y) = toy();
    assert!(
        fit_bayesknn(
            x.view(),
            &y,
            &options()
                .into_builder()
                .beta_prior(BrokenPrior)
                .build()
                .unwrap()
        )
        .is_err()
    );
}

#[test]
fn constant_and_short_chain_diagnostics() {
    assert_eq!(ess(&[vec![1.0; 10]]), 0.0);
    assert_eq!(ess(&[vec![1.0, 2.0, 3.0]]), 0.0);
    assert!(split_rhat(&[vec![1.0; 10], vec![1.0; 10]]).is_nan());
    assert!(split_rhat(&[vec![1.0, 2.0]]).is_nan());
    // Both split halves are [1,2], W=0.5, B=0, n=2.
    close(split_rhat(&[vec![1.0, 2.0, 1.0, 2.0]]), 0.5_f64.sqrt());
    close(ess(&[vec![1.0, -1.0, 1.0, -1.0]]), 4.0);
}

#[test]
fn borrowed_diagnostics_match_allocating_reference() {
    fn same(actual: f64, expected: f64) {
        if expected.is_nan() {
            assert!(actual.is_nan());
        } else {
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
    }
    let mut scratch = Vec::new();
    let mut rng = StdRng::seed_from_u64(173);
    for n in (0..=20).chain([31, 32, 100, 257]) {
        for nchains in [0, 1, 2, 8] {
            for pattern in 0..5 {
                let chains: Vec<Vec<f64>> = (0..nchains)
                    .map(|c| {
                        // Unequal and odd lengths exercise split truncation.
                        let len = if pattern == 4 { n + c } else { n };
                        (0..len)
                            .map(|i| match pattern {
                                0 => 0.1,
                                1 => (i % 2) as f64,
                                2 => i as f64 + c as f64 / 3.0,
                                _ => rng.random_range(-1.0..5.0),
                            })
                            .collect()
                    })
                    .collect();
                same(
                    math::ess(chains.iter().map(Vec::as_slice), &mut scratch),
                    diagnostic_reference::ess(&chains),
                );
                same(
                    math::split_rhat(chains.iter().map(Vec::as_slice), &mut scratch),
                    diagnostic_reference::split_rhat(&chains),
                );
            }
        }
    }
    // Preserve the previous behavior even when means/variances overflow.
    let extreme = [
        vec![f64::MAX; 5],
        vec![f64::MAX / 2.0, f64::MAX, 0.0, f64::MAX, 1.0],
    ];
    same(
        math::ess(extreme.iter().map(Vec::as_slice), &mut scratch),
        diagnostic_reference::ess(&extreme),
    );
    same(
        math::split_rhat(extreme.iter().map(Vec::as_slice), &mut scratch),
        diagnostic_reference::split_rhat(&extreme),
    );

    for n in [1, 3, 4, 5, 17, 100] {
        let indices: Vec<Vec<usize>> = (0..8)
            .map(|c| {
                (0..n)
                    .map(|i| match c % 3 {
                        0 => 7,
                        1 => rng.random_range(0..9),
                        // Conversion must match an explicitly materialized f64 vector,
                        // including integer values that round to the same float.
                        _ => usize::MAX - i,
                    })
                    .collect()
            })
            .collect();
        let converted: Vec<Vec<f64>> = indices
            .iter()
            .map(|c| c.iter().map(|&v| v as f64).collect())
            .collect();
        same(
            math::ess(indices.iter().map(Vec::as_slice), &mut scratch),
            diagnostic_reference::ess(&converted),
        );
        same(
            math::split_rhat(indices.iter().map(Vec::as_slice), &mut scratch),
            diagnostic_reference::split_rhat(&converted),
        );
    }
}

#[test]
fn fitted_diagnostics_preserve_chain_boundaries_and_draw_order() {
    let (x, labels) = toy();
    for n in [1, 3, 4, 5, 16, 101] {
        for nchains in [1, 2, 4] {
            let opt = options()
                .into_builder()
                .nsamples(n)
                .nchains(nchains)
                .discard_initial(7)
                .build()
                .unwrap();
            let fit = fit_bayesknn(x.view(), &labels, &opt).unwrap();
            let counts = neighbours::training_counts(
                x.view(),
                fit.y_train(),
                fit.classes().len(),
                fit.k_values(),
            )
            .unwrap();
            let mut rng = StdRng::seed_from_u64(opt.seed().unwrap());
            let original: Vec<_> = (0..nchains)
                .map(|_| {
                    sampler::sample_chain(
                        fit.y_train(),
                        &counts,
                        fit.k_values(),
                        &opt,
                        rng.random(),
                    )
                    .unwrap()
                })
                .collect();
            assert_eq!(
                fit.chain().beta,
                original
                    .iter()
                    .flat_map(|c| c.beta.iter().copied())
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                fit.chain().k_idx,
                original
                    .iter()
                    .flat_map(|c| c.k_idx.iter().copied())
                    .collect::<Vec<_>>()
            );
            let beta: Vec<_> = original.iter().map(|c| c.beta.clone()).collect();
            let k: Vec<Vec<f64>> = original
                .iter()
                .map(|c| c.k_idx.iter().map(|&v| v as f64).collect())
                .collect();
            let actual = fit.diagnostics();
            assert_eq!(
                actual.ess_beta.to_bits(),
                diagnostic_reference::ess(&beta).to_bits()
            );
            assert_eq!(
                actual.ess_k.to_bits(),
                diagnostic_reference::ess(&k).to_bits()
            );
            for (estimate, values) in [(actual.rhat_beta, &beta), (actual.rhat_k, &k)] {
                if nchains == 1 {
                    assert!(estimate.is_none());
                } else {
                    let expected = diagnostic_reference::split_rhat(values);
                    let estimate = estimate.unwrap();
                    assert!(
                        estimate.to_bits() == expected.to_bits()
                            || (estimate.is_nan() && expected.is_nan())
                    );
                }
            }
        }
    }
}

#[test]
fn single_class_and_minimal_fit() {
    let x = matrix(&[0.0, 1.0]);
    let fit = fit_bayesknn(
        x.view(),
        &[7, 7],
        &FitOptions::builder()
            .nsamples(1)
            .discard_initial(0)
            .nchains(2)
            .seed(3)
            .build()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(fit.k_values(), [1]);
    assert_eq!(fit.chain().beta.len(), 2);
    assert!(fit.diagnostics().rhat_beta.unwrap().is_nan());
    let pred = predict_class(&fit, matrix(&[5.0]).view()).unwrap();
    assert_eq!(pred.yhat, [7]);
    assert_eq!(pred.p_mean, array![[1.0]]);
}

#[test]
fn sampler_matches_independent_numerical_posterior() {
    // For these four points: L(beta,k=1)=sigmoid(beta)^4, L(beta,k=2)=1/16.
    // Independently integrate the two posterior densities on [0,40]. This
    // catches likelihood, Gibbs-weight, prior, and MH Jacobian mistakes.
    let mut weights = [0.0; 2];
    let mut beta_weight = 0.0;
    let step = 0.002;
    for i in 0..20_000 {
        let beta = (i as f64 + 0.5) * step;
        let prior = (-beta * beta / 50.0).exp();
        let likelihood = [1.0 / (1.0 + (-beta).exp()).powi(4), 1.0 / 16.0];
        for j in 0..2 {
            let w = prior * likelihood[j] * step;
            weights[j] += w;
            beta_weight += beta * w;
        }
    }
    let total = weights.iter().sum::<f64>();
    let expected_k1 = weights[0] / total;
    let expected_beta = beta_weight / total;
    let (x, y) = toy();
    let fit = fit_bayesknn(
        x.view(),
        &y,
        &options()
            .into_builder()
            .nsamples(15_000)
            .discard_initial(2_000)
            .nchains(4)
            .seed(918)
            .build()
            .unwrap(),
    )
    .unwrap();
    let actual_k1 = posterior_k_pmf(&fit).posterior_prob[0];
    let actual_beta = posterior_beta_summary(&fit).mean;
    assert!(
        (actual_k1 - expected_k1).abs() < 0.015,
        "k: {actual_k1} vs {expected_k1}"
    );
    assert!(
        (actual_beta - expected_beta).abs() < 0.12,
        "beta: {actual_beta} vs {expected_beta}"
    );
    assert!(fit.diagnostics().rhat_beta.unwrap() < 1.05);
}

#[test]
fn matches_numerical_reference_outputs() {
    let fit = fake(
        &[0.0, 0.2, 3.8, 4.0],
        &["a", "a", "b", "b"],
        &[0.0, 0.5, 2.0, 7.0],
        &[0, 1, 2, 0],
        &[1, 2, 3],
    );
    let query = matrix(&[0.05, 3.95, 8.0]);
    let pred = predict_proba_with_draws(&fit, query.view()).unwrap();
    let anomaly = anomaly_score_with_draws(&fit, query.view(), Some(1.0)).unwrap();
    let beta = posterior_beta_summary(&fit);
    let chains = vec![
        vec![0.5, 1.0, 3.0, 2.0, 4.5, 3.5, 2.5, 1.5],
        vec![1.5, 2.0, 1.0, 3.0, 2.5, 4.0, 3.5, 2.0],
    ];
    let flatten = |m: &Matrix| m.iter().copied().collect::<Vec<_>>();
    let expected: std::collections::BTreeMap<_, Vec<f64>> =
        include_str!("../tests/fixtures/posterior_reference.txt")
            .lines()
            .map(|line| {
                let mut fields = line.split_whitespace();
                let name = fields.next().unwrap();
                (name, fields.map(|s| s.parse().unwrap()).collect())
            })
            .collect();
    let actual = [
        ("p_mean", flatten(&pred.p_mean)),
        ("p_lo", flatten(&pred.p_lo)),
        ("p_hi", flatten(&pred.p_hi)),
        (
            "p_draws",
            pred.p_draws.as_ref().unwrap().iter().copied().collect(),
        ),
        (
            "beta_summary",
            vec![beta.mean, beta.median, beta.q025, beta.q975],
        ),
        ("k_pmf", posterior_k_pmf(&fit).posterior_prob),
        (
            "distance_draws",
            flatten(anomaly.distance_draws.as_ref().unwrap()),
        ),
        ("mean_distance", anomaly.mean_distance),
        ("median_distance", anomaly.median_distance),
        ("q025_distance", anomaly.q025_distance),
        ("q975_distance", anomaly.q975_distance),
        ("p_gt_threshold", anomaly.p_gt_threshold.unwrap()),
        ("diagnostics", vec![ess(&chains), split_rhat(&chains)]),
    ];
    assert_eq!(actual.len(), expected.len());
    for (name, values) in actual {
        let reference = &expected[name];
        assert_eq!(values.len(), reference.len(), "{name}");
        for (a, b) in values.iter().zip(reference) {
            assert!((a - b).abs() < 1e-12, "{name}: actual={a}, expected={b}");
        }
    }
}

#[test]
fn prediction_modes_preserve_exact_summaries_and_draw_order() {
    let fits = [
        // Mixed k, duplicate coordinates, three classes, and extreme beta.
        fake(
            &[0.0, 0.0, 0.2, 3.0, 3.0],
            &["a", "b", "a", "c", "c"],
            &[0.0, 0.1, 2.0, f64::MAX, 4.0, 4.0],
            &[0, 1, 2, 0, 2, 1],
            &[1, 2, 4],
        ),
        // Uniform probabilities must remain exactly 1/3 after averaging.
        fake(
            &[0.0, 1.0, 2.0],
            &["a", "b", "c"],
            &[0.0; 10],
            &[0; 10],
            &[1],
        ),
        // A single retained draw and a single class.
        fake(&[0.0, 1.0], &["a", "a"], &[0.7], &[0], &[1]),
    ];
    let query = array![[0.05], [2.95], [-1.0], [0.05]];
    for fit in fits {
        let full = predict_proba_with_draws(&fit, query.view()).unwrap();
        let summary = predict_proba(&fit, query.view()).unwrap();
        let means = predict_proba_mean(&fit, query.view()).unwrap();
        let classes = predict_class(&fit, query.view()).unwrap();
        assert!(summary.p_draws.is_none());
        assert_eq!(summary.p_mean, full.p_mean);
        assert_eq!(summary.p_lo, full.p_lo);
        assert_eq!(summary.p_hi, full.p_hi);
        assert_eq!(means.p_mean, full.p_mean);
        assert_eq!(means.classes, full.classes);
        assert_eq!(classes.p_mean, full.p_mean);
        assert_eq!(classes.p_lo, full.p_lo);
        assert_eq!(classes.p_hi, full.p_hi);
        let draws = full.p_draws.as_ref().unwrap();
        assert_eq!(draws.len_of(Axis(0)), fit.chain.beta.len());
        for (i, point) in query.outer_iter().enumerate() {
            let single = predict_proba_with_draws(&fit, point.insert_axis(Axis(0))).unwrap();
            let single_draws = single.p_draws.unwrap();
            assert_eq!(full.p_mean.row(i), single.p_mean.row(0));
            assert_eq!(full.p_lo.row(i), single.p_lo.row(0));
            assert_eq!(full.p_hi.row(i), single.p_hi.row(0));
            for s in 0..draws.len_of(Axis(0)) {
                assert_eq!(draws.slice(s![s, i, ..]), single_draws.slice(s![s, 0, ..]));
            }
            for m in 0..fit.classes.len() {
                let values: Vec<_> = draws.outer_iter().map(|draw| draw[[i, m]]).collect();
                let expected = summarize(&values);
                assert_eq!(full.p_mean[[i, m]], expected.mean);
                assert_eq!(full.p_lo[[i, m]], expected.q025);
                assert_eq!(full.p_hi[[i, m]], expected.q975);
            }
        }
    }
}

#[test]
fn prediction_modes_reject_invalid_queries_consistently() {
    let fit = fake(&[0.0, 4.0], &[1, 2], &[1.0], &[0], &[1]);
    for query in [
        Matrix::zeros((0, 1)),
        Matrix::zeros((1, 0)),
        array![[1.0, 2.0]],
        array![[1.0], [f64::NAN]],
    ] {
        let expected = predict_proba(&fit, query.view()).unwrap_err();
        assert_eq!(
            predict_proba_mean(&fit, query.view()).unwrap_err(),
            expected
        );
        assert_eq!(
            predict_proba_with_draws(&fit, query.view()).unwrap_err(),
            expected
        );
        assert_eq!(predict_class(&fit, query.view()).unwrap_err(), expected);
    }
    let extreme = fake(&[-f64::MAX, 0.0], &[1, 2], &[1.0], &[0], &[1]);
    assert!(matches!(
        predict_proba_mean(&extreme, array![[f64::MAX]].view()),
        Err(Error::NumericalOverflow { .. })
    ));
    assert!(matches!(
        predict_proba_with_draws(&extreme, array![[f64::MAX]].view()),
        Err(Error::NumericalOverflow { .. })
    ));
}

// Frozen allocating implementation used to check numerical equivalence.
mod diagnostic_reference {
    pub(super) fn mean(xs: &[f64]) -> f64 {
        // Preserve constants exactly (important for zero-variance diagnostics).
        if xs.iter().all(|&x| x == xs[0]) {
            return xs[0];
        }
        let sum: f64 = xs.iter().sum();
        if sum.is_finite() {
            sum / xs.len() as f64
        } else {
            // Avoid overflow when averaging large finite values.
            xs.iter().map(|x| x / xs.len() as f64).sum()
        }
    }

    pub(super) fn ess(chains: &[Vec<f64>]) -> f64 {
        chains
            .iter()
            .map(|chain| {
                let n = chain.len();
                if n < 4 {
                    return 0.0;
                }
                let mu = mean(chain);
                let centered: Vec<_> = chain.iter().map(|x| x - mu).collect();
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

    pub(super) fn split_rhat(chains: &[Vec<f64>]) -> f64 {
        let split: Vec<&[f64]> = chains
            .iter()
            .flat_map(|c| {
                let half = c.len() / 2;
                [&c[..half], &c[half..]]
            })
            .collect();
        let n = split.iter().map(|c| c.len()).min().unwrap_or(0);
        let m = split.len();
        if n < 2 || m < 2 {
            return f64::NAN;
        }
        let means: Vec<_> = split.iter().map(|c| mean(&c[..n])).collect();
        let grand_mean = mean(&means);
        let w = split
            .iter()
            .zip(&means)
            .map(|(c, mu)| c[..n].iter().map(|x| (x - mu).powi(2)).sum::<f64>() / (n - 1) as f64)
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
}
