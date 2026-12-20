//! Scaling experiment for the paper's bound
//! `O(n log n log log n + k log log n)` (Theorem, Sec. 4).
//!
//! Run: `pixi run cargo run --release --example scaling`
//!
//! Two families of normalized point sets in `{0..n-1}^4`:
//! * antichain: `(i, n-1-i, i, n-1-i)` — no pair dominates, `k = 0`.
//! * random: independent random permutations per coordinate,
//!   `k ~ n^2 / 32`.
//! For each, prints `n`, `k`, median wall time, and the ratio
//! `time / (n log2 n log2 log2 n + k log2 log2 n)` (seconds per unit
//! of the paper's bound, `log2 log2 n` floored at 1). If the bound
//! holds with a constant `C`, the ratio should stabilise as `n`
//! grows; the log-log slope of time vs `n` should stay well below 2
//! (a hidden `O(n*u)` allocation would show slope ~2 on the antichain).

use enclosure::fourd::dominance_pairs;
use enclosure::fourd::Point4;
use std::time::Instant;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 11
    }
    fn shuffle(&mut self, v: &mut [usize]) {
        for i in (1..v.len()).rev() {
            let j = (self.next() % (i as u64 + 1)) as usize;
            v.swap(i, j);
        }
    }
}

fn antichain(n: usize) -> Vec<Point4> {
    (0..n).map(|i| [i, n - 1 - i, i, n - 1 - i]).collect()
}

fn random_points(n: usize, seed: u64) -> Vec<Point4> {
    let mut rng = Lcg(seed);
    let mut cols: Vec<Vec<usize>> = (0..4).map(|_| {
        let mut v: Vec<usize> = (0..n).collect();
        rng.shuffle(&mut v);
        v
    }).collect();
    (0..n).map(|i| [cols[0][i], cols[1][i], cols[2][i], cols[3][i]]).collect()
}

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    xs[xs.len() / 2]
}

fn bound_units(n: usize, k: usize) -> f64 {
    let logn = (n as f64).log2();
    let loglog = logn.log2().max(1.0);
    n as f64 * logn * loglog + k as f64 * loglog
}

fn run(name: &str, sizes: &[usize], gen: impl Fn(usize) -> Vec<Point4>) {
    println!("{name}:  n      k          median(ms)   time/bound(s)");
    let mut prev: Option<(f64, f64)> = None;
    for &n in sizes {
        let pts = gen(n);
        // Warm up, then 3 runs, take the median.
        let _ = dominance_pairs(&pts);
        let mut times = Vec::new();
        for _ in 0..3 {
            let t = Instant::now();
            let pairs = dominance_pairs(&pts);
            times.push(t.elapsed().as_secs_f64());
            let _ = pairs;
        }
        // k is the same every run; measure once more for the count.
        let k = dominance_pairs(&pts).len();
        let med = median(times);
        let med_ms = med * 1e3;
        let ratio = med / bound_units(n, k);
        let slope = match prev {
            Some((pn, pt)) => format!("  slope={:.2}", (med / pt).log2() / (n as f64 / pn).log2()),
            None => String::new(),
        };
        println!("  {n:>6} {k:>10} {med_ms:>10.3} {ratio:>14.3e}{slope}");
        prev = Some((n as f64, med));
    }
}

fn main() {
    run("antichain (k = 0)", &[100, 200, 400, 800, 1600, 3200, 6400, 12800],
        antichain);
    run("random (k ~ n^2/32)", &[100, 200, 400, 800, 1600, 3200],
        |n| random_points(n, 42));
}
