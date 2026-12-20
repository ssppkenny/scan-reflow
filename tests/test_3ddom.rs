use enclosure::clean::{dominates3, Point3};
use enclosure::tdom::three_d_dom;
use std::collections::BTreeSet;

fn sort_desc_z(mut v: Vec<Point3>) -> Vec<Point3> {
    v.sort_by(|a, b| b[2].cmp(&a[2]));
    v
}

fn brute(red: &[Point3], blue: &[Point3]) -> BTreeSet<(Point3, Point3)> {
    red.iter()
        .flat_map(|&r| {
            blue.iter()
                .filter(move |&&b| dominates3(b, r))
                .map(move |&b| (r, b))
        })
        .collect()
}

fn check(red: &[Point3], blue: &[Point3], u: usize) {
    let got: BTreeSet<(Point3, Point3)> = three_d_dom(red, blue, u).into_iter().collect();
    assert_eq!(got, brute(red, blue), "red={red:?} blue={blue:?}");
    // No duplicate reports.
    assert_eq!(got.len(), three_d_dom(red, blue, u).len());
}

#[test]
fn tdom_basic() {
    let red = sort_desc_z(vec![[1, 1, 1], [2, 2, 2], [0, 3, 3], [7, 7, 7]]);
    let blue = sort_desc_z(vec![[8, 8, 8], [9, 9, 9], [3, 3, 3]]);
    check(&red, &blue, 10);
}

#[test]
fn tdom_chain_needs_multiple_iterations() {
    // Each blue dominates only the red points below it; successive
    // iterations peel off one maximal blue at a time.
    let red = sort_desc_z(vec![[1, 1, 1], [2, 2, 2], [3, 3, 3], [4, 4, 4]]);
    let blue = sort_desc_z(vec![[4, 4, 4], [3, 3, 3], [2, 2, 2]]);
    check(&red, &blue, 10);
}

#[test]
fn tdom_blue_heavy() {
    // |blue| > |red| exercises the `F` branch.
    let red = vec![[1, 1, 1]];
    let blue = sort_desc_z(vec![[9, 9, 9], [8, 8, 8], [5, 5, 5], [2, 2, 2]]);
    check(&red, &blue, 10);
}

#[test]
fn tdom_empty_and_no_dominance() {
    assert!(three_d_dom(&[], &[[1, 1, 1]], 10).is_empty());
    assert!(three_d_dom(&[[1, 1, 1]], &[], 10).is_empty());
    assert!(three_d_dom(&[], &[], 10).is_empty());
    let red = vec![[9, 9, 9]];
    let blue = vec![[1, 1, 1]];
    assert!(three_d_dom(&red, &blue, 10).is_empty());
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}

/// Distinct coordinates per dimension, random split (both size orders).
#[test]
fn tdom_random_against_brute_force() {
    for universe in [8usize, 16, 40, 64] {
        let mut rng = Lcg(0x77_aa_42_19 ^ universe as u64);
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
        check(&sort_desc_z(red), &sort_desc_z(blue), universe);
    }
}
