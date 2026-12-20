use enclosure::find_enclosures;
use enclosure::rect::Rectangle;

#[test]
fn nested_chain() {
    let rects = [
        Rectangle::new(0.0, 10.0, 0.0, 10.0),
        Rectangle::new(1.0, 9.0, 1.0, 9.0),
        Rectangle::new(2.0, 8.0, 2.0, 8.0),
    ];
    assert_eq!(find_enclosures(&rects), vec![(0, 1), (0, 2), (1, 2)]);
}

#[test]
fn disjoint_and_partial_overlap() {
    let rects = [
        Rectangle::new(0.0, 10.0, 0.0, 10.0),
        Rectangle::new(5.0, 15.0, 5.0, 15.0), // overlaps, encloses neither
        Rectangle::new(20.0, 30.0, 20.0, 30.0),
    ];
    assert_eq!(find_enclosures(&rects), Vec::<(usize, usize)>::new());
}

#[test]
fn shared_side_still_encloses() {
    let rects = [
        Rectangle::new(0.0, 10.0, 0.0, 10.0),
        Rectangle::new(0.0, 9.0, 1.0, 9.0), // shares left side with rect 0
    ];
    assert_eq!(find_enclosures(&rects), vec![(0, 1)]);
}

#[test]
fn identical_rectangles_reported_once() {
    let rects = [
        Rectangle::new(0.0, 10.0, 0.0, 10.0),
        Rectangle::new(0.0, 10.0, 0.0, 10.0),
    ];
    assert_eq!(find_enclosures(&rects), vec![(0, 1)]);
}

#[test]
fn empty_and_single() {
    assert_eq!(find_enclosures(&[]), Vec::<(usize, usize)>::new());
    let rects = [Rectangle::new(0.0, 1.0, 0.0, 1.0)];
    assert_eq!(find_enclosures(&rects), Vec::<(usize, usize)>::new());
}

#[test]
fn random_against_brute_force() {
    // Deterministic LCG generating integer-sided rectangles.
    let mut state: u64 = 0x1234_5678_9abc_def0;
    let mut next = move || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 33) as u64
    };
    for &n in &[2usize, 5, 12, 30] {
        for _seed in 0..4 {
            let mut rects = Vec::new();
            for _ in 0..n {
                let l = (next() % 10) as f64;
                let b = (next() % 10) as f64;
                let r = l + 1.0 + (next() % 10) as f64;
                let t = b + 1.0 + (next() % 10) as f64;
                rects.push(Rectangle::new(l, r, b, t));
            }
            let mut expected = Vec::new();
            for outer in 0..n {
                for inner in 0..n {
                    if outer != inner && rects[outer].encloses(rects[inner]) {
                        expected.push((outer, inner));
                    }
                }
            }
            // Identical rectangles are reported only once, earlier as outer.
            expected.retain(|&(o, i)| rects[o] != rects[i] || o < i);
            expected.sort_unstable();
            assert_eq!(find_enclosures(&rects), expected, "n={n}");
        }
    }
}
