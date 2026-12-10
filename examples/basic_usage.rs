//! Run with `cargo run --release --example basic_usage`.

use bayes_knn::ndarray::array;
use bayes_knn::{
    FitOptions, anomaly_score, fit_bayesknn, posterior_beta_summary, posterior_k_pmf, predict_class,
};

fn main() -> bayes_knn::Result<()> {
    let x = array![[0.0], [0.2], [3.8], [4.0]];
    let y = ["a", "a", "b", "b"];
    let options = FitOptions::builder()
        .k_values([1, 2])
        .nsamples(2_000)
        .nchains(4)
        .seed(42)
        .build()?;
    let fit = fit_bayesknn(x.view(), &y, &options)?;
    println!("{fit}");
    let test = array![[0.1], [3.9], [10.0]];
    let prediction = predict_class(&fit, test.view())?;
    println!(
        "Classes (probability column order): {:?}",
        prediction.classes
    );
    for (i, point) in test.outer_iter().enumerate() {
        println!(
            "{point:?}: class={}, probabilities={:?}",
            prediction.yhat[i],
            prediction.p_mean.row(i)
        );
    }
    println!("Posterior k: {:?}", posterior_k_pmf(&fit));
    println!("Posterior beta: {:?}", posterior_beta_summary(&fit));
    println!(
        "Mean anomaly distances: {:?}",
        anomaly_score(&fit, test.view(), None)?.mean_distance
    );
    Ok(())
}
