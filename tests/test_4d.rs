use enclosure::fourd::{dominance_pairs, Point4};
use enclosure::rect::{normalize, Rectangle};
use std::collections::BTreeSet;

fn brute(points: &[[usize; 4]]) -> BTreeSet<(Point4, Point4)> {
    points
        .iter()
        .flat_map(|&p| {
            points
                .iter()
                .filter(move |&&q| q != p && q.iter().zip(p.iter()).all(|(qi, pi)| qi >= pi))
                .map(move |&q| (p, q))
        })
        .collect()
}

fn check(points: &[[usize; 4]]) {
    let got: BTreeSet<(Point4, Point4)> = dominance_pairs(points).into_iter().collect();
    assert_eq!(got, brute(points), "points={points:?}");
    assert_eq!(got.len(), dominance_pairs(points).len(), "duplicate reports");
}

#[test]
fn fourd_empty_and_single() {
    assert!(dominance_pairs(&[]).is_empty());
    assert!(dominance_pairs(&[[0, 0, 0, 0]]).is_empty());
}

#[test]
fn fourd_chain() {
    let points: Vec<Point4> = (0..6).map(|i| [i, i, i, i]).collect();
    check(&points);
}

#[test]
fn fourd_antichain() {
    // Increasing in some coordinates, decreasing in others: no dominance.
    let points: Vec<Point4> = vec![
        [0, 3, 2, 1],
        [1, 2, 3, 0],
        [2, 1, 0, 3],
        [3, 0, 1, 2],
    ];
    assert!(dominance_pairs(&points).is_empty());
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}

/// Normalized sets (a permutation of `0..n` per coordinate), random
/// orders and sizes, checked against brute force.
#[test]
fn fourd_random_normalized_against_brute_force() {
    for n in [2usize, 3, 5, 8, 16, 32, 48] {
        for seed in 0..4u64 {
            let mut rng = Lcg(0x4d_19_2f ^ (n as u64) << 8 ^ seed);
            let mut perm = |rng: &mut Lcg| {
                let mut v: Vec<usize> = (0..n).collect();
                for i in (1..v.len()).rev() {
                    let j = (rng.next() % (i as u64 + 1)) as usize;
                    v.swap(i, j);
                }
                v
            };
            let coords = [perm(&mut rng), perm(&mut rng), perm(&mut rng), perm(&mut rng)];
            let mut points: Vec<Point4> =
                (0..n).map(|i| [coords[0][i], coords[1][i], coords[2][i], coords[3][i]]).collect();
            // Shuffle the input order too.
            for i in (1..points.len()).rev() {
                let j = (rng.next() % (i as u64 + 1)) as usize;
                points.swap(i, j);
            }
            check(&points);
        }
    }
}

/// End-to-end through normalization: enclosure pairs of rectangles
/// must be exactly the dominance pairs of their normalized points.
#[test]
fn fourd_via_normalization_matches_enclosures() {
    let rects = vec![
        Rectangle::new(0.0, 10.0, 0.0, 10.0),
        Rectangle::new(2.0, 8.0, 2.0, 8.0),
        Rectangle::new(3.0, 7.0, 3.0, 7.0),
        Rectangle::new(5.0, 6.0, 5.0, 6.0),
        Rectangle::new(20.0, 30.0, 20.0, 30.0),
    ];
    let points: Vec<[f64; 4]> = rects.iter().map(|r| r.to_point()).collect();
    let norm = normalize(&points);
    let pairs: BTreeSet<(usize, usize)> = dominance_pairs(&norm)
        .into_iter()
        .map(|(p, q)| {
            (
                norm.iter().position(|&x| x == p).unwrap(),
                norm.iter().position(|&x| x == q).unwrap(),
            )
        })
        .collect();
    // Pair (outer, inner) in *point* order: the inner rectangle's
    // point dominates the outer rectangle's point (see `rect`).
    let mut expected: BTreeSet<(usize, usize)> = BTreeSet::new();
    for inner in 0..rects.len() {
        for outer in 0..rects.len() {
            if inner != outer && rects[outer].encloses(rects[inner]) {
                expected.insert((outer, inner));
            }
        }
    }
    assert_eq!(pairs, expected);
}
