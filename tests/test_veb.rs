use enclosure::veb::VEB;
use std::collections::BTreeSet;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}

fn check_all(tree: &VEB, oracle: &BTreeSet<usize>, universe: usize) {
    for x in 0..universe {
        assert_eq!(tree.contains(x), oracle.contains(&x), "contains({x})");
        assert_eq!(
            tree.predecessor(x),
            oracle.range(..x).next_back().copied(),
            "predecessor({x})"
        );
        assert_eq!(
            tree.successor(x),
            oracle.range(x.saturating_add(1)..).next().copied(),
            "successor({x})"
        );
    }
    assert_eq!(tree.is_empty(), oracle.is_empty());
    assert_eq!(tree.min(), oracle.iter().next().copied());
    assert_eq!(tree.max(), oracle.iter().next_back().copied());
}

#[test]
fn empty_and_leaf() {
    let mut t = VEB::new(2);
    assert!(t.is_empty());
    assert_eq!(t.predecessor(1), None);
    assert_eq!(t.successor(0), None);
    t.insert(0);
    assert_eq!(t.min(), Some(0));
    assert_eq!(t.max(), Some(0));
    assert_eq!(t.predecessor(1), Some(0));
    assert_eq!(t.successor(0), None);
    t.insert(1);
    assert_eq!(t.successor(0), Some(1));
    t.delete(0);
    assert_eq!(t.min(), Some(1));
    assert_eq!(t.max(), Some(1));
    t.delete(1);
    assert!(t.is_empty());
    t.delete(1); // deleting an absent key is a no-op
    assert!(t.is_empty());
}

#[test]
fn insert_duplicates_are_idempotent() {
    let mut t = VEB::new(16);
    for _ in 0..3 {
        t.insert(5);
    }
    assert_eq!(t.min(), Some(5));
    assert_eq!(t.max(), Some(5));
    assert_eq!(t.successor(4), Some(5));
    assert_eq!(t.predecessor(6), Some(5));
}

#[test]
fn random_against_btree_set() {
    for universe in [4usize, 16, 100, 256, 1024] {
        let mut rng = Lcg(0x9e37_79b9_7f4a_7c15 ^ universe as u64);
        let mut tree = VEB::new(universe);
        let mut oracle: BTreeSet<usize> = BTreeSet::new();
        for _ in 0..3000 {
            let x = (rng.next() % universe as u64) as usize;
            match rng.next() % 3 {
                0 => {
                    tree.insert(x);
                    oracle.insert(x);
                }
                1 => {
                    tree.delete(x);
                    oracle.remove(&x);
                }
                _ => {
                    assert_eq!(tree.contains(x), oracle.contains(&x));
                }
            }
            if rng.next() % 97 == 0 {
                check_all(&tree, &oracle, universe);
            }
        }
        check_all(&tree, &oracle, universe);
    }
}
