use enclosure::clean::{clean_both, clean_red, dominates3, Point3};
use std::collections::BTreeSet;

fn sort_desc_z(mut v: Vec<Point3>) -> Vec<Point3> {
    v.sort_by(|a, b| b[2].cmp(&a[2]));
    v
}

fn brute_clean_red(red: &[Point3], blue: &[Point3]) -> BTreeSet<Point3> {
    red.iter()
        .copied()
        .filter(|&r| blue.iter().any(|&b| dominates3(b, r)))
        .collect()
}

fn brute_clean_blue(red: &[Point3], blue: &[Point3]) -> BTreeSet<Point3> {
    blue.iter()
        .copied()
        .filter(|&b| red.iter().any(|&r| dominates3(b, r)))
        .collect()
}

#[test]
fn clean_red_basic() {
    // Blue (8,8,8) dominates red (2,2,2); blue (0,9,9) dominates (0,3,3)
    // in y and z but not in x? x equal 0 >= 0, so yes it dominates.
    // Red (9,9,9) is dominated by nothing.
    let red = sort_desc_z(vec![[9, 9, 9], [2, 2, 2], [0, 3, 3]]);
    let blue = sort_desc_z(vec![[8, 8, 8], [0, 9, 9]]);
    let got = clean_red(&red, &blue, 10);
    assert_eq!(got, vec![[0, 3, 3], [2, 2, 2]]); // kept in decreasing-z order
}

#[test]
fn clean_red_z_tie_blue_first() {
    // Same z: blue must be visited before red or the red point is missed.
    let red = vec![[2, 2, 5]];
    let blue = vec![[5, 5, 5]];
    assert_eq!(clean_red(&red, &blue, 10), vec![[2, 2, 5]]);
}

#[test]
fn clean_both_basic() {
    let red = sort_desc_z(vec![[9, 9, 9], [2, 2, 2]]);
    let blue = sort_desc_z(vec![[8, 8, 8], [0, 9, 9]]);
    let (r1, b1) = clean_both(&red, &blue, 10);
    assert_eq!(r1, vec![[2, 2, 2]]);
    assert_eq!(b1, vec![[8, 8, 8]]); // (0,9,9) dominates no red point
}

#[test]
fn clean_empty() {
    assert!(clean_red(&[], &[[1, 1, 1]], 10).is_empty());
    assert!(clean_red(&[[1, 1, 1]], &[], 10).is_empty());
    assert_eq!(clean_both(&[], &[], 10), (vec![], vec![]));
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}

/// Points with distinct coordinates per dimension (as after
/// normalization), split randomly into red/blue, checked against brute
/// force.
#[test]
fn clean_random_against_brute_force() {
    for universe in [8usize, 16, 40] {
        let mut rng = Lcg(0x51_7c_c1_b7 ^ universe as u64);
        // A permutation of 0..u per coordinate gives distinct coordinates.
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
        assert_eq!(
            clean_red(&red, &blue, universe).iter().copied().collect::<BTreeSet<_>>(),
            brute_clean_red(&red, &blue),
            "clean_red, u={universe}"
        );
        let (r1, b1) = clean_both(&red, &blue, universe);
        assert_eq!(
            r1.iter().copied().collect::<BTreeSet<_>>(),
            brute_clean_red(&red, &blue),
            "clean_both red, u={universe}"
        );
        assert_eq!(
            b1.iter().copied().collect::<BTreeSet<_>>(),
            brute_clean_blue(&red, &blue),
            "clean_both blue, u={universe}"
        );
        // Results stay sorted by decreasing z.
        assert!(r1.windows(2).all(|w| w[0][2] >= w[1][2]));
        assert!(b1.windows(2).all(|w| w[0][2] >= w[1][2]));
    }
}
