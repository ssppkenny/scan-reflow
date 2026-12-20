//! The four-dimensional divide-and-conquer dominance algorithm
//! (Sec. 2.2, analyzed in Sec. 4).
//!
//! The input is a normalized set of points in `U^4` (see
//! [`crate::rect::normalize`]): no two points share a coordinate, and
//! the universe `U = {0, ..., u-1}` stays the same through the
//! recursion. Split by a threshold on the fourth coordinate; pairs
//! inside each half are found recursively, and cross pairs are found
//! with [`crate::tdom::three_d_dom`] on the 3D projections, since the
//! fourth coordinate already orders every cross pair correctly.
//!
//! Returns pairs `(p, q)` where `q` dominates `p`.

use crate::clean::Point3;
use crate::tdom::three_d_dom;
use std::collections::HashMap;

pub type Point4 = [usize; 4];

pub fn dominance_pairs(points: &[[usize; 4]]) -> Vec<(Point4, Point4)> {
    let mut sorted: Vec<Point4> = points.to_vec();
    // Merge step needs the sets sorted by decreasing third coordinate.
    sorted.sort_by(|a, b| b[2].cmp(&a[2]));
    let u = points
        .iter()
        .flat_map(|p| p.iter().copied())
        .max()
        .map(|m| m + 1)
        .unwrap_or(0);
    recurse(sorted, u)
}

fn recurse(points: Vec<Point4>, u: usize) -> Vec<(Point4, Point4)> {
    if points.len() <= 1 {
        return Vec::new();
    }
    // Threshold: the element at index `len/2` of the sorted fourth
    // coordinates. Distinctness guarantees both halves are non-empty.
    let mut vals: Vec<usize> = points.iter().map(|p| p[3]).collect();
    let threshold = *vals.select_nth_unstable(points.len() / 2).1;
    let mut s1: Vec<Point4> = Vec::new(); // p4 < threshold
    let mut s2: Vec<Point4> = Vec::new(); // p4 >= threshold
    for p in points {
        if p[3] < threshold {
            s1.push(p);
        } else {
            s2.push(p);
        }
    }
    let mut pairs = recurse(s1.clone(), u);
    pairs.extend(recurse(s2.clone(), u));

    let project = |p: &Point4| [p[0], p[1], p[2]] as Point3;
    let r3: Vec<Point3> = s1.iter().map(project).collect();
    let b3: Vec<Point3> = s2.iter().map(project).collect();
    let r_map: HashMap<Point3, Point4> =
        s1.iter().map(|&p| (project(&p), p)).collect();
    let b_map: HashMap<Point3, Point4> =
        s2.iter().map(|&p| (project(&p), p)).collect();
    for (r, b) in three_d_dom(&r3, &b3, u) {
        pairs.push((r_map[&r], b_map[&b]));
    }
    pairs
}
