//! Rectangle enclosure via 4D dominance reporting.
//!
//! Implements sections 3-4 of `Enclosure.tex`
//! (Gupta, Janardan, Smid & Dasgupta, 1995).

pub mod clean;
pub mod rect;
pub mod sweep;
pub mod fourd;
pub mod tdom;
pub mod veb;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

use std::collections::HashMap;

/// Report every enclosure pair among `rectangles`.
///
/// Returns pairs `(outer, inner)` of indices such that
/// `rectangles[outer]` encloses `rectangles[inner]`. Every enclosure,
/// including ones that share a side, is reported. Identical rectangles
/// are reported exactly once, with the earlier index as outer (stable
/// normalization ranks them consistently in every coordinate).
pub fn find_enclosures(rectangles: &[rect::Rectangle]) -> Vec<(usize, usize)> {
    if rectangles.len() < 2 {
        return Vec::new();
    }
    let points: Vec<[f64; 4]> = rectangles.iter().map(|r| r.to_point()).collect();
    let normalized = rect::normalize(&points);
    let mut index_of: HashMap<[usize; 4], usize> = HashMap::new();
    for (i, &p) in normalized.iter().enumerate() {
        index_of.insert(p, i);
    }
    // `dominance_pairs` yields `(p, q)` with `q` dominating `p`; for
    // rectangles the dominator is the inner rectangle and the dominated
    // one is the outer.
    let mut pairs: Vec<(usize, usize)> = fourd::dominance_pairs(&normalized)
        .iter()
        .map(|(dominated, dominator)| (index_of[dominated], index_of[dominator]))
        .collect();
    pairs.sort_unstable();
    pairs
}
