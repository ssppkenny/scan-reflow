use enclosure::rect::{dominates, dominates_norm, normalize, Rectangle};

fn rects() -> Vec<Rectangle> {
    vec![
        Rectangle::new(0.0, 10.0, 0.0, 10.0), // encloses all below
        Rectangle::new(2.0, 8.0, 2.0, 8.0),
        Rectangle::new(3.0, 7.0, 3.0, 7.0),
        Rectangle::new(5.0, 6.0, 5.0, 6.0),
        Rectangle::new(20.0, 30.0, 20.0, 30.0), // disjoint
        Rectangle::new(0.0, 10.0, 0.0, 9.0),    // shares l, r, b; smaller t
    ]
}

#[test]
fn mapping_enclosure_iff_dominance() {
    let rs = rects();
    for outer in &rs {
        for inner in &rs {
            if std::ptr::eq(outer, inner) {
                continue;
            }
            // Inner rectangle's point dominates the outer rectangle's point.
            assert_eq!(
                outer.encloses(*inner),
                dominates(inner.to_point(), outer.to_point()),
                "{outer:?} vs {inner:?}"
            );
        }
    }
}

#[test]
fn normalization_preserves_dominance_and_is_permutation() {
    let points: Vec<[f64; 4]> = rects().iter().map(|r| r.to_point()).collect();
    let norm = normalize(&points);
    assert_eq!(norm.len(), points.len());
    for i in 0..4 {
        let mut column: Vec<usize> = norm.iter().map(|p| p[i]).collect();
        column.sort_unstable();
        assert_eq!(column, (0..points.len()).collect::<Vec<_>>(), "coord {i}");
    }
    for a in 0..points.len() {
        for b in 0..points.len() {
            assert_eq!(
                dominates(points[a], points[b]),
                dominates_norm(norm[a], norm[b]),
                "pair ({a}, {b})"
            );
        }
    }
}

/// Deterministic pseudo-random points; dominance must be preserved for
/// every pair, including points with equal coordinates in some dimension.
#[test]
fn normalization_preserves_dominance_random() {
    let mut state: u64 = 0x1234_5678_9abc_def0;
    let mut next = move || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 33) % 6) as f64
    };
    let points: Vec<[f64; 4]> = (0..40).map(|_| [next(), next(), next(), next()]).collect();
    // Duplicates would collapse ranks; keep only distinct points, as in the paper.
    let mut unique: Vec<[f64; 4]> = Vec::new();
    for p in points {
        if !unique.contains(&p) {
            unique.push(p);
        }
    }
    let norm = normalize(&unique);
    for a in 0..unique.len() {
        for b in 0..unique.len() {
            assert_eq!(
                dominates(unique[a], unique[b]),
                dominates_norm(norm[a], norm[b]),
                "pair ({a}, {b})"
            );
        }
    }
}

#[test]
fn normalization_edge_cases() {
    assert!(normalize(&[]).is_empty());
    assert_eq!(normalize(&[[1.0, 2.0, 3.0, 4.0]]), vec![[0, 0, 0, 0]]);
}
