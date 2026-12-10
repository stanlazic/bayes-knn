//! Regression test for prediction, diagnostic, and fitting heap allocations. This binary
//! intentionally has one test, so allocation measurements cannot overlap.

use bayes_knn::ndarray::{Axis, array, s};
// Measure the actual private diagnostic routines without expanding the public API.
#[allow(dead_code)]
#[path = "../src/math.rs"]
mod diagnostic_math;

#[allow(dead_code)]
#[path = "../src/neighbours.rs"]
mod count_storage;

use bayes_knn::{
    Error, FitOptions, Matrix, Result, anomaly_score, anomaly_score_with_draws, fit_bayesknn,
    predict_class, predict_proba, predict_proba_mean, predict_proba_with_draws,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

struct TrackingAllocator;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

fn added(bytes: usize) {
    let live = LIVE.fetch_add(bytes, Relaxed) + bytes;
    PEAK.fetch_max(live, Relaxed);
}

// SAFETY: Every operation delegates to System with its original pointer/layout.
// Bookkeeping uses only atomics, never allocates, and never touches user memory.
unsafe impl GlobalAlloc for TrackingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Relaxed);
        // SAFETY: The caller provides the valid layout required by GlobalAlloc.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            added(layout.size());
        }
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Relaxed);
        // SAFETY: The caller provides the valid layout required by GlobalAlloc.
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            added(layout.size());
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: The caller supplies a live allocation and its original layout.
        unsafe { System.dealloc(ptr, layout) };
        LIVE.fetch_sub(layout.size(), Relaxed);
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Relaxed);
        // SAFETY: The caller supplies the original allocation/layout and a valid
        // nonzero new size, as required by GlobalAlloc::realloc.
        let new_ptr = unsafe { System.realloc(ptr, layout, size) };
        if !new_ptr.is_null() {
            if size >= layout.size() {
                added(size - layout.size());
            } else {
                LIVE.fetch_sub(layout.size() - size, Relaxed);
            }
        }
        new_ptr
    }
}

#[global_allocator]
static ALLOCATOR: TrackingAllocator = TrackingAllocator;

fn peak_bytes<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let baseline = LIVE.load(Relaxed);
    PEAK.store(baseline, Relaxed);
    let output = f();
    let bytes = PEAK.load(Relaxed).saturating_sub(baseline);
    (output, bytes)
}

fn allocation_count<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let before = ALLOCATIONS.load(Relaxed);
    let output = f();
    (output, ALLOCATIONS.load(Relaxed) - before)
}

#[test]
fn summary_memory_does_not_scale_as_draws_times_test_rows() -> bayes_knn::Result<()> {
    let x = array![[0.0], [0.2], [4.0], [4.2], [8.0], [8.2]];
    let labels = [0, 0, 1, 1, 2, 2];
    let options = FitOptions::builder()
        .k_values([1, 2, 3])
        .nsamples(1_024)
        .discard_initial(100)
        .seed(7)
        .build()?;
    let fit = fit_bayesknn(x.view(), &labels, &options)?;
    let query = Matrix::from_shape_fn((192, 1), |(i, _)| i as f64 * 0.05);

    let (small, small_peak) = peak_bytes(|| predict_proba(&fit, query.slice(s![..1, ..])).unwrap());
    drop(small);
    let ((summary, summary_peak), summary_allocations) =
        allocation_count(|| peak_bytes(|| predict_proba(&fit, query.view()).unwrap()));
    assert!(
        summary_allocations <= 40,
        "summary allocations: {summary_allocations}"
    );
    assert!(summary.p_draws.is_none());
    let expected = summary.p_mean;

    let ((full, full_peak), full_allocations) =
        allocation_count(|| peak_bytes(|| predict_proba_with_draws(&fit, query.view()).unwrap()));
    assert!(
        full_allocations <= 40,
        "full-draw allocations: {full_allocations}"
    );
    assert_eq!(full.p_mean, expected);
    assert_eq!(full.p_draws.as_ref().unwrap().len_of(Axis(0)), 1_024);
    drop(full);
    let (classes, class_peak) = peak_bytes(|| predict_class(&fit, query.view()).unwrap());
    assert_eq!(classes.p_mean, expected);
    drop(classes);
    let ((means, mean_peak), mean_allocations) =
        allocation_count(|| peak_bytes(|| predict_proba_mean(&fit, query.view()).unwrap()));
    assert_eq!(means.p_mean, expected);
    drop(means);
    // Matrix outputs and search/count buffers use a fixed number of allocations.
    assert!(
        mean_allocations <= 32,
        "mean allocations: {mean_allocations}"
    );
    // A strided query must not be materialized into an owned input matrix.
    let (reversed, reversed_peak) =
        peak_bytes(|| predict_proba_mean(&fit, query.slice(s![..;-1, ..])).unwrap());
    assert_eq!(reversed.p_mean, expected.slice(s![..;-1, ..]));
    assert!(reversed_peak <= mean_peak + 1024);
    drop(reversed);

    let ((anomaly, anomaly_peak), anomaly_allocations) =
        allocation_count(|| peak_bytes(|| anomaly_score(&fit, query.view(), Some(1.0)).unwrap()));
    assert!(anomaly.distance_draws.is_none());
    let (anomaly_full, anomaly_full_peak) =
        peak_bytes(|| anomaly_score_with_draws(&fit, query.view(), Some(1.0)).unwrap());
    assert_eq!(anomaly.mean_distance, anomaly_full.mean_distance);
    assert_eq!(anomaly.q025_distance, anomaly_full.q025_distance);
    assert_eq!(anomaly.q975_distance, anomaly_full.q975_distance);
    assert_eq!(anomaly.p_gt_threshold, anomaly_full.p_gt_threshold);
    assert!(
        anomaly_allocations <= 32,
        "anomaly allocations: {anomaly_allocations}"
    );
    assert!(anomaly_full_peak > anomaly_peak * 8);
    assert!(anomaly_peak < 32 * 1024, "anomaly peak: {anomaly_peak}");
    drop(anomaly_full);

    // Allow generous headroom for allocator/platform differences while rejecting
    // retention of the full 1024 x 192 x 3 probability array in summary paths.
    assert!(
        summary_peak < small_peak + 128 * 1024,
        "summary grew too much: {summary_peak} vs {small_peak}"
    );
    assert!(summary_peak < 256 * 1024, "summary peak: {summary_peak}");
    assert!(class_peak < 256 * 1024, "class peak: {class_peak}");
    assert!(
        full_peak > summary_peak * 8,
        "full {full_peak}, summary {summary_peak}"
    );

    // Quadrupling posterior draws must not increase mean-only working storage.
    let longer_options = options.into_builder().nsamples(4_096).build()?;
    let longer_fit = fit_bayesknn(x.view(), &labels, &longer_options)?;
    let (long_means, long_mean_peak) =
        peak_bytes(|| predict_proba_mean(&longer_fit, query.view()).unwrap());
    assert!(
        long_mean_peak <= mean_peak + 16 * 1024,
        "mean-only {mean_peak}, longer chain {long_mean_peak}"
    );
    drop(long_means);
    let (long_anomaly, long_anomaly_peak) =
        peak_bytes(|| anomaly_score(&longer_fit, query.view(), Some(1.0)).unwrap());
    assert!(
        long_anomaly_peak <= anomaly_peak + 1024,
        "anomaly {anomaly_peak}, longer chain {long_anomaly_peak}"
    );
    drop(long_anomaly);

    // Training stores all rows in one allocation and reuses search scratch.
    let training = Matrix::from_shape_fn((192, 1), |(i, _)| i as f64);
    let labels: Vec<_> = (0..192).map(|i| i % 3).collect();
    let small_options = FitOptions::builder()
        .k_values([1, 3, 5])
        .seed(42)
        .nsamples(2)
        .discard_initial(0)
        .build()?;
    let (small_fit, fitting_allocations) =
        allocation_count(|| fit_bayesknn(training.view(), &labels, &small_options).unwrap());
    assert!(
        fitting_allocations <= 64,
        "fit allocations: {fitting_allocations}"
    );
    drop(small_fit);

    // Diagnostics borrow both parameter arrays. Eight chains should need only
    // one chain-sized centering buffer, reused for both ESS and split R-hat.
    let beta: Vec<Vec<f64>> = (0..8)
        .map(|_| (0..8_192).map(|i| (i % 2) as f64).collect())
        .collect();
    let k: Vec<Vec<usize>> = (0..8)
        .map(|_| (0..8_192).map(|i| i % 2).collect())
        .collect();
    let ((mut scratch, diagnostic_peak), diagnostic_allocations) = allocation_count(|| {
        peak_bytes(|| {
            let mut scratch = Vec::new();
            assert_eq!(
                diagnostic_math::ess(beta.iter().map(Vec::as_slice), &mut scratch),
                8.0 * 8_192.0
            );
            assert_eq!(
                diagnostic_math::ess(k.iter().map(Vec::as_slice), &mut scratch),
                8.0 * 8_192.0
            );
            let beta_rhat =
                diagnostic_math::split_rhat(beta.iter().map(Vec::as_slice), &mut scratch);
            let k_rhat = diagnostic_math::split_rhat(k.iter().map(Vec::as_slice), &mut scratch);
            assert_eq!(beta_rhat, k_rhat);
            scratch
        })
    });
    assert!(
        diagnostic_peak <= 8_192 * size_of::<f64>() + 1024,
        "diagnostic peak: {diagnostic_peak}"
    );
    assert!(
        diagnostic_allocations <= 2,
        "diagnostic allocations: {diagnostic_allocations}"
    );
    let (_, reused_allocations) = allocation_count(|| {
        diagnostic_math::ess(beta.iter().map(Vec::as_slice), &mut scratch);
        diagnostic_math::ess(k.iter().map(Vec::as_slice), &mut scratch);
        diagnostic_math::split_rhat(beta.iter().map(Vec::as_slice), &mut scratch);
        diagnostic_math::split_rhat(k.iter().map(Vec::as_slice), &mut scratch);
    });
    assert_eq!(reused_allocations, 0);
    drop(scratch);

    // One-chain fitting retains its sample storage. Its peak should be the two
    // result vectors plus one scratch vector, rather than multiple chain copies.
    let n = 16_384;
    let long_options = FitOptions::builder()
        .k_values([1, 2])
        .nsamples(n)
        .discard_initial(100)
        .seed(17)
        .build()?;
    let (long_fit, fit_peak) =
        peak_bytes(|| fit_bayesknn(x.view(), &labels[..6], &long_options).unwrap());
    let expected_vectors = n * (2 * size_of::<f64>() + size_of::<usize>());
    assert!(
        fit_peak <= expected_vectors + 16 * 1024,
        "one-chain fit peak: {fit_peak}"
    );
    assert_eq!(long_fit.chain().beta.len(), n);
    drop(long_fit);

    // Only the selected compact table may be allocated: no full-width staging
    // table or transpose. The default k range needs exactly one byte per count.
    let cells = 10_000 * 50 * 3;
    let ((table, count_peak), count_allocations) = allocation_count(|| {
        peak_bytes(|| count_storage::TrainingCounts::new(10_000, 50, 3, 50).unwrap())
    });
    assert!(matches!(table, count_storage::TrainingCounts::U8(_)));
    assert!(
        count_peak <= cells + 1024,
        "compact count table peak: {count_peak}"
    );
    assert_eq!(count_allocations, 1);
    drop(table);
    // Check the construction path too, including neighbour-search scratch.
    let large_labels: Vec<_> = (0..training.nrows()).map(|i| i % 16).collect();
    let ks: Vec<_> = (1..=50).collect();
    let (built_counts, construction_peak) = peak_bytes(|| {
        count_storage::training_counts(training.view(), &large_labels, 16, &ks).unwrap()
    });
    let compact_bytes = training.nrows() * ks.len() * 16;
    let workspace_bytes = training.nrows() * size_of::<(usize, f64)>() + 16 * size_of::<usize>();
    assert!(
        construction_peak <= compact_bytes + workspace_bytes + 1024,
        "count construction peak: {construction_peak}"
    );
    drop(built_counts);
    eprintln!(
        "Peak additional heap bytes: mean-only={mean_peak}, summaries={summary_peak}, classes={class_peak}, full draws={full_peak}"
    );
    eprintln!(
        "Anomaly peak heap bytes: summaries={anomaly_peak}, full draws={anomaly_full_peak}; allocations: anomaly={anomaly_allocations}, mean prediction={mean_allocations}, fitting={fitting_allocations}"
    );
    eprintln!(
        "Diagnostic peak heap bytes: {diagnostic_peak}, allocations: {diagnostic_allocations}, reused allocations: {reused_allocations}; one-chain fit peak: {fit_peak}"
    );
    eprintln!(
        "Training count table bytes: {count_peak} (previous usize storage: {}), allocations: {count_allocations}; construction peak: {construction_peak}",
        cells * size_of::<usize>()
    );
    Ok(())
}
