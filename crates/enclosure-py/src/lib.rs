//! Python bindings for the `enclosure` crate (PyO3).
//!
//! Exposes [`find_enclosures`] to Python: pass a sequence of
//! `(l, r, b, t)` rectangles and get back a list of `(outer, inner)`
//! index pairs.

use enclosure::find_enclosures as rust_find_enclosures;
use enclosure::rect::Rectangle;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PySequence;

fn to_rectangle(item: &Bound<'_, PyAny>) -> PyResult<Rectangle> {
    let bad = || {
        PyValueError::new_err("each rectangle must be a sequence of four numbers (l, r, b, t)")
    };
    let seq = item.downcast::<PySequence>().map_err(|_| bad())?;
    if seq.len().map_err(|_| bad())? != 4 {
        return Err(bad());
    }
    let mut coords = [0.0; 4];
    for (i, coord) in coords.iter_mut().enumerate() {
        *coord = seq.get_item(i).map_err(|_| bad())?.extract().map_err(|_| bad())?;
    }
    let [l, r, b, t] = coords;
    if !(l <= r && b <= t) {
        return Err(PyValueError::new_err(format!(
            "invalid rectangle ({l}, {r}, {b}, {t}): need l <= r and b <= t"
        )));
    }
    Ok(Rectangle::new(l, r, b, t))
}

/// Report every enclosure pair among `rectangles`.
///
/// Each rectangle is a sequence of four numbers `(l, r, b, t)` for
/// `[l, r] x [b, t]`. Returns a sorted list of `(outer, inner)` index
/// pairs such that `rectangles[outer]` encloses `rectangles[inner]`.
/// Every enclosure is reported, including ones sharing a side; identical
/// rectangles are reported once, with the earlier index as outer.
///
/// Raises `ValueError` if a rectangle does not have exactly four numbers
/// or has `l > r` / `b > t`.
#[pyfunction]
fn find_enclosures(rectangles: &Bound<'_, PyAny>) -> PyResult<Vec<(usize, usize)>> {
    let items: Vec<Bound<'_, PyAny>> = rectangles.extract()?;
    let mut rects = Vec::with_capacity(items.len());
    for item in &items {
        rects.push(to_rectangle(item)?);
    }
    Ok(rust_find_enclosures(&rects))
}

#[pymodule]
fn enclosure_py(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(find_enclosures, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
