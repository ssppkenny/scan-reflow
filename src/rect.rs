//! Rectangles, their 4D point mapping, and normalization (Lemma 2.1).

/// An axes-parallel rectangle `[l, r] x [b, t]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rectangle {
    pub l: f64,
    pub r: f64,
    pub b: f64,
    pub t: f64,
}

impl Rectangle {
    pub fn new(l: f64, r: f64, b: f64, t: f64) -> Rectangle {
        assert!(l <= r && b <= t, "invalid rectangle: l={l} r={r} b={b} t={t}");
        Rectangle { l, r, b, t }
    }

    /// Map `R = [l, r] x [b, t]` to the point `(l, b, -r, -t)` in R^4.
    ///
    /// Then `R` encloses `R'` iff `R'`'s point dominates `R`'s point
    /// (the inner rectangle has larger `l`, `b`, `-r` and `-t`).
    pub fn to_point(self) -> [f64; 4] {
        [self.l, self.b, -self.r, -self.t]
    }

    /// Direct enclosure test: `self` encloses `inner` (closed sides).
    pub fn encloses(self, inner: Rectangle) -> bool {
        self.l <= inner.l && self.r >= inner.r && self.b <= inner.b && self.t >= inner.t
    }
}

/// `p` dominates `q` iff `p_i >= q_i` for all `i`.
pub fn dominates(p: [f64; 4], q: [f64; 4]) -> bool {
    p.iter().zip(q.iter()).all(|(pi, qi)| pi >= qi)
}

/// `p` dominates `q` iff `p_i >= q_i` for all `i` (normalized points).
pub fn dominates_norm(p: [usize; 4], q: [usize; 4]) -> bool {
    p.iter().zip(q.iter()).all(|(pi, qi)| pi >= qi)
}

/// Lexicographic comparison of points, with `i` as primary key and the
/// remaining coordinates (in index order) as tie-breakers. This is a
/// total order on distinct points, so ranks are distinct per coordinate.
fn cmp_by_coord(a: &[f64; 4], b: &[f64; 4], i: usize) -> std::cmp::Ordering {
    let mut order = a[i].partial_cmp(&b[i]).unwrap_or(std::cmp::Ordering::Equal);
    if order != std::cmp::Ordering::Equal {
        return order;
    }
    for j in 0..4 {
        if j == i {
            continue;
        }
        order = a[j].partial_cmp(&b[j]).unwrap_or(std::cmp::Ordering::Equal);
        if order != std::cmp::Ordering::Equal {
            return order;
        }
    }
    std::cmp::Ordering::Equal
}

/// Normalize `points` as in Lemma 2.1: for each coordinate `i`, replace
/// it by the rank of the point in the lexicographic ordering of
/// `(p_i, p_1, ..., p_{i-1}, p_{i+1}, ..., p_4)`.
///
/// Returns points in `U^4 = {0, ..., n-1}^4` in the same order as the
/// input. Dominance is preserved, and no two output points share a
/// coordinate. Runs in `O(n log n)` time.
pub fn normalize(points: &[[f64; 4]]) -> Vec<[usize; 4]> {
    let n = points.len();
    let mut out: Vec<[usize; 4]> = vec![[0; 4]; n];
    let mut order: Vec<usize> = (0..n).collect();
    for i in 0..4 {
        order.sort_by(|&a, &b| cmp_by_coord(&points[a], &points[b], i));
        for (rank, &idx) in order.iter().enumerate() {
            out[idx][i] = rank;
        }
    }
    out
}
