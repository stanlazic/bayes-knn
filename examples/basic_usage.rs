//! Run with `cargo run --release --example basic_usage`.

use bayes_knn::{
    FitOptions, anomaly_score, fit_bayesknn, posterior_beta_summary, posterior_k_pmf, predict_class,
};

fn main() -> bayes_knn::Result<()> {
    let x = vec![vec![0.0], vec![0.2], vec![3.8], vec![4.0]];
    let y = ["a", "a", "b", "b"];
    let options = FitOptions::builder()
        .k_values([1, 2])
        .nsamples(2_000)
        .nchains(4)
        .seed(42)
        .build()?;
    let fit = fit_bayesknn(&x, &y, &options)?;
    println!("{fit}");
    let test = vec![vec![0.1], vec![3.9], vec![10.0]];
    let prediction = predict_class(&fit, &test)?;
    println!(
        "Classes (probability column order): {:?}",
        prediction.classes
    );
    for (i, point) in test.iter().enumerate() {
        println!(
            "{point:?}: class={}, probabilities={:?}",
            prediction.yhat[i], prediction.p_mean[i]
        );
    }
    println!("Posterior k: {:?}", posterior_k_pmf(&fit));
    println!("Posterior beta: {:?}", posterior_beta_summary(&fit));
    println!(
        "Mean anomaly distances: {:?}",
        anomaly_score(&fit, &test, None)?.mean_distance
    );
    Ok(())
}
