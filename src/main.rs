//! Demo: report every enclosure pair among a fixed set of rectangles.

use enclosure::rect::Rectangle;
use enclosure::find_enclosures;

fn main() {
    let rectangles = [
        Rectangle::new(0.0, 10.0, 0.0, 10.0),
        Rectangle::new(1.0, 9.0, 1.0, 9.0),
        Rectangle::new(2.0, 8.0, 2.0, 8.0),
        Rectangle::new(0.0, 5.0, 0.0, 5.0),
        Rectangle::new(3.0, 7.0, 3.0, 7.0),
        Rectangle::new(20.0, 30.0, 20.0, 30.0),
    ];
    println!("rectangles:");
    for (i, r) in rectangles.iter().enumerate() {
        println!("  {i}: [{}, {}] x [{}, {}]", r.l, r.r, r.b, r.t);
    }
    let pairs = find_enclosures(&rectangles);
    println!("enclosures (outer, inner):");
    for (outer, inner) in &pairs {
        println!("  rect {outer} encloses rect {inner}");
    }
    println!("{} enclosure pairs", pairs.len());
}
