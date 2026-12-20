//! The cleaning step (Sec. 3.1, Lemmas 3.1 and 3.2).
//!
//! `Clean(R, B)` returns the red points dominated by some blue point.
//! The sweep goes downward in `z`, maintaining the 2D contour of maximal
//! projections of blue points seen so far in a vEB tree keyed by `x`.
//!
//! Precondition: both inputs are sorted by *decreasing* `z`. On a `z`
//! tie, blue points are visited before red points (so a blue point with
//! the same `z` can dominate a red point). The result preserves the
//! input order of the kept points, hence is also decreasing in `z`.

use crate::veb::VEB;
use std::collections::HashMap;

/// A point `(x, y, z)` in `U^3`.
pub type Point3 = [usize; 3];

/// `b` dominates `r` iff `b_i >= r_i` for all `i`.
pub fn dominates3(b: Point3, r: Point3) -> bool {
    b.iter().zip(r.iter()).all(|(bi, ri)| bi >= ri)
}

/// The reversal mapping `F` of Sec. 3.1: `(a, b, c) -> (u-1-a, u-1-b, u-1-c)`.
/// It reverses all dominance relationships and is its own inverse.
pub fn f_map(p: Point3, u: usize) -> Point3 {
    [u - 1 - p[0], u - 1 - p[1], u - 1 - p[2]]
}

/// `true` iff some contour point dominates the projection `(x, y)`,
/// i.e. has `x' >= x` and `y' >= y`. The contour point with the
/// smallest `x' >= x` has the largest `y` among those with `x' >= x`
/// (the contour is a staircase), so one successor lookup suffices.
/// `y_of_x` maps a contour point's `x` to its `y`.
pub(crate) fn inside_contour(tree: &VEB, y_of_x: &HashMap<usize, usize>, x: usize, y: usize) -> bool {
    // Smallest contour `x' >= x`: the minimum when `x == 0`, else
    // `successor(x - 1)`.
    let cand = if x == 0 {
        tree.min()
    } else {
        tree.successor(x - 1)
    };
    match cand {
        Some(cx) => y_of_x.get(&cx).is_some_and(|&yy| yy >= y),
        None => false,
    }
}

/// Clean the red set `red` w.r.t. the blue set `blue` (Lemma 3.1).
pub fn clean_red(red: &[Point3], blue: &[Point3], u: usize) -> Vec<Point3> {
    let mut tree = VEB::new(u);
    // HashMap, not a Vec of size `u`: a merge subproblem may touch
    // only a few `x` values, and an O(u) allocation per call would
    // make the recursion O(n*u).
    let mut y_of_x: HashMap<usize, usize> = HashMap::new();
    let mut kept: Vec<Point3> = Vec::new();
    let (mut i, mut j) = (0, 0); // indices into red, blue
    while i < red.len() || j < blue.len() {
        let take_blue = match (i < red.len(), j < blue.len()) {
            (true, true) => blue[j][2] >= red[i][2], // blue first on a tie
            (true, false) => false,
            (false, true) => true,
            (false, false) => unreachable!(),
        };
        if take_blue {
            let b = blue[j];
            j += 1;
            if inside_contour(&tree, &y_of_x, b[0], b[1]) {
                continue; // projection dominated by the current contour
            }
            // Delete contour points dominated by `b`'s projection:
            // those at `x <= b_x` with `y <= b_y` (contiguous, walked
            // backwards with predecessors). Start at the largest
            // contour `x <= b_x`, which may be `b_x` itself when two
            // points share an `x` coordinate.
            let mut p = if tree.contains(b[0]) {
                Some(b[0])
            } else {
                tree.predecessor(b[0])
            };
            while let Some(px) = p {
                if y_of_x.get(&px).is_some_and(|&yy| yy <= b[1]) {
                    tree.delete(px);
                    y_of_x.remove(&px);
                    p = if px == 0 { None } else { tree.predecessor(px) };
                } else {
                    break;
                }
            }
            tree.insert(b[0]);
            y_of_x.insert(b[0], b[1]);
        } else {
            let r = red[i];
            i += 1;
            if inside_contour(&tree, &y_of_x, r[0], r[1]) {
                kept.push(r);
            }
        }
    }
    kept
}

/// `F`-map a set and sort by decreasing mapped `z` (needed whenever a
/// set is fed to a sweep after applying `F`, which reverses `z`).
pub(crate) fn map_f_sorted_desc(set: &[Point3], u: usize) -> Vec<Point3> {
    // Precondition: `set` is sorted by decreasing z. `F` reverses the
    // z order, so the mapped set is increasing in z; reversing it
    // gives decreasing z in O(m) instead of O(m log m).
    set.iter().rev().map(|&p| f_map(p, u)).collect()
}

/// Clean both sides (Lemma 3.2): returns `(R1, B1)`, both sorted by
/// decreasing `z`, where `R1` are the red points dominated by some blue
/// point and `B1` the blue points dominating some red point.
pub fn clean_both(red: &[Point3], blue: &[Point3], u: usize) -> (Vec<Point3>, Vec<Point3>) {
    let r1 = clean_red(red, blue, u);
    // B1 = F(Clean(F(B), F(R))); F reverses the z order, so sort the
    // mapped sets by decreasing mapped z before cleaning.
    let f_blue = map_f_sorted_desc(blue, u);
    let f_red = map_f_sorted_desc(red, u);
    let cleaned: Vec<Point3> = clean_red(&f_blue, &f_red, u);
    // Mapping back reverses z again; reversing the result restores
    // decreasing original z order.
    let b1: Vec<Point3> = cleaned.iter().rev().map(|&p| f_map(p, u)).collect();
    (r1, b1)
}
