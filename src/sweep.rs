//! The sweep-and-report step (Sec. 3.2): reports all pairs `(r, b)`
//! with `r` red and `b` a three-dimensional maximum of the blue set.
//!
//! Step 1 sweeps `B1` downward, recording every contour update (`M`),
//! and collects the maxima `B1'`. Step 2 sweeps `R1 ∪ B1'` upward,
//! undoing the recorded updates to reconstruct the contour, and keeps
//! candidate red points in per-blue lists `C_b`.
//!
//! Precondition for the core routine: `|R1| >= |B1|` and both sets
//! sorted by decreasing `z`. The public [`sweep`] handles the opposite
//! case by the `F` reversal mapping, as in Sec. 3.2.

use crate::clean::{f_map, inside_contour, map_f_sorted_desc, Point3};
use crate::veb::VEB;
use std::collections::{HashMap, HashSet};

struct Update {
    point: Point3,
    /// Contour points (full 3D points) whose projections were deleted
    /// when `point` was inserted during Step 1.
    deleted: Vec<Point3>,
}

/// Report all `(r, b)` with `b` a 3D maximum of `blue` and `b`
/// dominating `r`. Handles either relative size via the `F` mapping.
pub fn sweep(red: &[Point3], blue: &[Point3], u: usize) -> Vec<(Point3, Point3)> {
    if red.len() < blue.len() {
        // Report in `F`-space, then map pairs back: a reported
        // `(rf, bf)` with `bf` dominating `rf` in `F`-space corresponds
        // to the original pair `(F(bf), F(rf))`.
        let f_red = map_f_sorted_desc(blue, u);
        let f_blue = map_f_sorted_desc(red, u);
        let (pairs, _) = sweep_core(&f_red, &f_blue, u);
        return pairs
            .into_iter()
            .map(|(rf, bf)| (f_map(bf, u), f_map(rf, u)))
            .collect();
    }
    sweep_core(red, blue, u).0
}

/// Core sweep, requiring `|red| >= |blue|` and both sets sorted by
/// decreasing `z`. Returns the reported pairs plus the blue maxima
/// `B'` found in Step 1 (the caller needs `B \ B'`).
pub(crate) fn sweep_core(red: &[Point3], blue: &[Point3], u: usize) -> (Vec<(Point3, Point3)>, Vec<Point3>) {
    // ---- Step 1: downward sweep of the blue points only. ----
    let mut tree = VEB::new(u);
    // HashMap, not a Vec of size `u` (see `clean_red`): O(u) per
    // merge call would make the recursion O(n*u).
    let mut y_of_x: HashMap<usize, usize> = HashMap::new();
    let mut maxima: Vec<Point3> = Vec::new(); // `L`, decreasing z
    let mut updates: Vec<Update> = Vec::new();
    for &b in blue {
        if inside_contour(&tree, &y_of_x, b[0], b[1]) {
            continue; // projection already dominated: not a maximum
        }
        let mut deleted: Vec<Point3> = Vec::new();
        // Largest contour `x <= b_x` (may be `b_x` itself on an
        // `x` tie); walk left deleting points dominated by `b`.
        let mut p = if tree.contains(b[0]) {
            Some(b[0])
        } else {
            tree.predecessor(b[0])
        };
        while let Some(px) = p {
            if y_of_x.get(&px).is_some_and(|&yy| yy <= b[1]) {
                // Record the point being deleted (only its `x`/`y`
                // matter for the contour; keep the full point for clarity).
                let y = y_of_x[&px];
                deleted.push([px, y, 0]);
                tree.delete(px);
                y_of_x.remove(&px);
                p = if px == 0 { None } else { tree.predecessor(px) };
            } else {
                break;
            }
        }
        tree.insert(b[0]);
        y_of_x.insert(b[0], b[1]);
        updates.push(Update { point: b, deleted });
        maxima.push(b);
    }
    let update_by_x: HashMap<usize, usize> = updates
        .iter()
        .enumerate()
        .map(|(i, upd)| (upd.point[0], i))
        .collect();

    // ---- Step 2: upward sweep of `R1 ∪ B1'`. ----
    // `c_lists[x]` is `C_b` for the contour blue point with this `x`.
    let mut c_lists: HashMap<usize, Vec<Point3>> = HashMap::new();
    let mut cx = tree.min();
    while let Some(x) = cx {
        c_lists.insert(x, Vec::new());
        cx = tree.successor(x);
    }

    let mut pairs: Vec<(Point3, Point3)> = Vec::new();
    // `maxima` is in decreasing `z` (Step 1 order); Step 2 sweeps
    // upward, so consume it from the end. `i` indexes `red` (also
    // decreasing `z`), so red points are likewise taken from the end.
    let (mut i, mut j) = (red.len(), maxima.len());
    while i > 0 || j > 0 {
        // Red first on a `z` tie, so a red point joins `C_b` before
        // the blue point at the same `z` is reported.
        let take_red = match (i > 0, j > 0) {
            (true, true) => red[i - 1][2] <= maxima[j - 1][2],
            (true, false) => true,
            (false, true) => false,
            (false, false) => unreachable!(),
        };
        if take_red {
            i -= 1;
            let r = red[i];
            if inside_contour(&tree, &y_of_x, r[0], r[1]) {
                // Start at the smallest contour `x >= r_x` (a contour
                // point sharing `r`'s `x` can dominate `r`).
                let mut q = if r[0] == 0 {
                    tree.min()
                } else {
                    tree.successor(r[0] - 1)
                };
                while let Some(qx) = q {
                    if y_of_x.get(&qx).is_none_or(|&yy| yy < r[1]) {
                        break; // projection does not dominate `r`
                    }
                    c_lists.get_mut(&qx).unwrap().push(r);
                    q = tree.successor(qx);
                }
            }
        } else {
            j -= 1;
            let b = maxima[j];
            // 2.1 Undo the contour update made when `b` was visited
            // in Step 1: remove `b`, restore the deleted points.
            let upd = &updates[update_by_x[&b[0]]];
            let deleted = upd.deleted.clone();
            tree.delete(b[0]);
            y_of_x.remove(&b[0]);
            let mut new_xs: HashSet<usize> = HashSet::new();
            for &d in &deleted {
                tree.insert(d[0]);
                y_of_x.insert(d[0], d[1]);
                // 2.3: create the fresh candidate list `C_q` for each
                // newly restored contour point.
                c_lists.insert(d[0], Vec::new());
                new_xs.insert(d[0]);
            }
            // 2.2 Report all pairs with `b`.
            let candidates = c_lists.remove(&b[0]).unwrap_or_default();
            for r in &candidates {
                pairs.push((*r, b));
            }
            // 2.3 Redistribute `C_b` over the newly restored points.
            for r in candidates {
                if !inside_contour(&tree, &y_of_x, r[0], r[1]) {
                    continue;
                }
                let first_new = deleted
                    .iter()
                    .map(|d| d[0])
                    .filter(|&x| x >= r[0])
                    .min();
                if let Some(mut qx) = first_new {
                    loop {
                        if y_of_x.get(&qx).is_none_or(|&yy| yy < r[1]) {
                            break; // projection does not dominate `r`
                        }
                        if new_xs.contains(&qx) {
                            c_lists.get_mut(&qx).unwrap().push(r);
                        }
                        match tree.successor(qx) {
                            Some(next) => qx = next,
                            None => break,
                        }
                    }
                }
            }
        }
    }
    debug_assert!(tree.is_empty(), "Step 2 must empty the vEB tree");
    (pairs, maxima)
}
