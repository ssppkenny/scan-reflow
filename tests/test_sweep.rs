use enclosure::clean::{clean_both, dominates3, Point3};
use enclosure::sweep::sweep;
use std::collections::BTreeSet;

fn sort_desc_z(mut v: Vec<Point3>) -> Vec<Point3> {
    v.sort_by(|a, b| b[2].cmp(&a[2]));
    v
}

fn maxima(blue: &[Point3]) -> BTreeSet<Point3> {
    blue.iter()
        .copied()
        .filter(|&b| !blue.iter().any(|&o| o != b && dominates3(o, b)))
        .collect()
}

/// Expected output: all `(r, b)` with `b` maximal in `blue` and
/// `b` dominating `r`.
fn expected(red: &[Point3], blue: &[Point3]) -> BTreeSet<(Point3, Point3)> {
    let mx = maxima(blue);
    red.iter()
        .flat_map(|&r| mx.iter().filter(move |&&b| dominates3(b, r)).map(move |&b| (r, b)))
        .collect()
}

fn check(red: &[Point3], blue: &[Point3], u: usize) {
    let got: BTreeSet<(Point3, Point3)> = sweep(red, blue, u).into_iter().collect();
    assert_eq!(got, expected(red, blue), "red={red:?} blue={blue:?}");
}

#[test]
fn sweep_basic() {
    // Blue maxima: (8,8,8) dominates (2,2,2) and (0,3,3); (9,9,9) is
    // itself maximal and dominates everything. Red (9,9,9) equals a
    // blue point in x/y/z? No: distinct points, use (1,1,1) instead.
    let red = sort_desc_z(vec![[1, 1, 1], [2, 2, 2], [0, 3, 3], [7, 7, 7]]);
    let blue = sort_desc_z(vec![[8, 8, 8], [9, 9, 9], [3, 3, 3]]);
    check(&red, &blue, 10);
}

#[test]
fn sweep_z_tie() {
    let red = vec![[2, 2, 5]];
    let blue = vec![[5, 5, 5]];
    assert_eq!(sweep(&red, &blue, 10), vec![([2, 2, 5], [5, 5, 5])]);
}

#[test]
fn sweep_empty() {
    assert!(sweep(&[], &[[1, 1, 1]], 10).is_empty());
    assert!(sweep(&[[1, 1, 1]], &[], 10).is_empty());
    assert!(sweep(&[], &[], 10).is_empty());
}

#[test]
fn sweep_on_cleaned_sets() {
    // The setting of Sec. 3.2: inputs already cleaned (Lemma 3.2).
    let red = sort_desc_z(vec![[1, 1, 1], [2, 2, 2], [0, 3, 3], [7, 7, 7], [9, 0, 0]]);
    let blue = sort_desc_z(vec![[8, 8, 8], [9, 9, 9], [3, 3, 3], [0, 0, 9]]);
    let (r1, b1) = clean_both(&red, &blue, 10);
    check(&r1, &b1, 10);
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}

/// Distinct coordinates per dimension, random split, both size orders
/// (the smaller-red case exercises the `F` reversal in `sweep`).
#[test]
fn sweep_random_against_brute_force() {
    for universe in [8usize, 16, 40, 64] {
        let mut rng = Lcg(0x2f_9e_11_77 ^ universe as u64);
        let mut perm = |rng: &mut Lcg| {
            let mut v: Vec<usize> = (0..universe).collect();
            for i in (1..v.len()).rev() {
                let j = (rng.next() % (i as u64 + 1)) as usize;
                v.swap(i, j);
            }
            v
        };
        let xs = perm(&mut rng);
        let ys = perm(&mut rng);
        let zs = perm(&mut rng);
        let mut red: Vec<Point3> = Vec::new();
        let mut blue: Vec<Point3> = Vec::new();
        for i in 0..universe {
            let p = [xs[i], ys[i], zs[i]];
            if rng.next() % 2 == 0 {
                red.push(p);
            } else {
                blue.push(p);
            }
        }
        let red = sort_desc_z(red);
        let blue = sort_desc_z(blue);
        check(&red, &blue, universe);
        // Also on the cleaned versions, whichever side is larger.
        let (r1, b1) = clean_both(&red, &blue, universe);
        check(&r1, &b1, universe);
    }
}
