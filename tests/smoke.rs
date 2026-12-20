use enclosure::VERSION;

#[test]
fn crate_loads() {
    assert!(!VERSION.is_empty());
}
