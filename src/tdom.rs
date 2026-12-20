//! The three-dimensional red-blue dominance algorithm (Sec. 3.3,
//! Fig. 4): alternate `Clean` and `Sweep`, discarding maximal points
//! after each sweep, until a side is empty.
//!
//! Both inputs must be sorted by decreasing `z`. Returns all pairs
//! `(r, b)` with `r` red, `b` blue, and `b` dominating `r`.

use crate::clean::{clean_both, clean_red, f_map, map_f_sorted_desc, Point3};
use crate::sweep::sweep_core;
use std::collections::HashSet;

/// `H \ S`, preserving the order of `H`.
fn without(set: &[Point3], removed: &HashSet<Point3>) -> Vec<Point3> {
    set.iter()
        .copied()
        .filter(|p| !removed.contains(p))
        .collect()
}

pub fn three_d_dom(red: &[Point3], blue: &[Point3], u: usize) -> Vec<(Point3, Point3)> {
    let (mut r, mut b) = clean_both(red, blue, u);
    let mut pairs: Vec<(Point3, Point3)> = Vec::new();
    while !r.is_empty() && !b.is_empty() {
        if r.len() >= b.len() {
            let (found, maxima) = sweep_core(&r, &b, u);
            pairs.extend(found);
            let h = without(&b, &maxima.iter().copied().collect());
            r = clean_red(&r, &h, u);
            b = h;
        } else {
            // Work in `F`-space: red becomes `F(B)`, blue becomes `F(R)`.
            let f_b = map_f_sorted_desc(&b, u);
            let f_r = map_f_sorted_desc(&r, u);
            let (found, maxima_f) = sweep_core(&f_b, &f_r, u);
            pairs.extend(found.into_iter().map(|(rf, bf)| (f_map(bf, u), f_map(rf, u))));
            let h = without(&f_r, &maxima_f.iter().copied().collect());
            // B_{i+1} = F(Clean(F(B), H)), then reverse to decreasing z.
            let cleaned = clean_red(&f_b, &h, u);
            b = cleaned.iter().rev().map(|&p| f_map(p, u)).collect();
            // R_{i+1} = F(H), then reverse to decreasing z.
            r = h.iter().rev().map(|&p| f_map(p, u)).collect();
        }
    }
    pairs
}
