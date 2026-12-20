//! Van Emde Boas tree on a universe `{0, ..., u-1}` (Sec. 3 preamble).
//!
//! Recursive sqrt-decomposition: elements are stored in `sqrt(u)`
//! clusters of size `sqrt(u)`, with a summary tree over the clusters.
//! The minimum is kept only in `min` (not in any cluster); every other
//! element, including the maximum, is also stored in its cluster.
//! Insert, delete, predecessor and successor take `O(log log u)` time
//! (recursion depth `log log u`, `O(1)` work per level); space is
//! `O(m log log u)` for a set of `m` elements, with clusters allocated
//! lazily on first use so construction is `O(1)`.
//!
//! The universe size is rounded up to the next power of four (at least
//! 2), so that `universe == sqrt * sqrt` exactly.

#[derive(Debug)]
pub struct VEB {
    universe: usize,
    sqrt: usize,
    min: Option<usize>,
    max: Option<usize>,
    summary: Option<Box<VEB>>,
    // Only clusters that actually hold elements; grown on demand so
    // `VEB::new` is O(1) regardless of the universe size. Index `i`
    // (when `i < clusters.len()`) is cluster `i`, or `None` if empty.
    clusters: Vec<Option<Box<VEB>>>,
}

impl VEB {
    pub fn new(universe: usize) -> VEB {
        // Round up to a power of four (except the leaf universe 2), so
        // that `universe == sqrt * sqrt` exactly.
        let universe = if universe <= 2 {
            2
        } else {
            let e = (universe - 1).ilog2() + 1; // ceil(log2(universe))
            1usize << (e.div_ceil(2) * 2)
        };
        let sqrt = 1usize << (universe.ilog2() / 2);
        VEB {
            universe,
            sqrt,
            min: None,
            max: None,
            summary: None,
            clusters: Vec::new(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.min.is_none()
    }

    pub fn min(&self) -> Option<usize> {
        self.min
    }

    pub fn max(&self) -> Option<usize> {
        self.max
    }

    fn cluster(&self, idx: usize) -> Option<&VEB> {
        self.clusters.get(idx)?.as_deref()
    }

    fn ensure_summary(&mut self) -> &mut VEB {
        if self.summary.is_none() {
            self.summary = Some(Box::new(VEB::new(self.sqrt)));
        }
        self.summary.as_mut().unwrap()
    }

    fn ensure_cluster(&mut self, idx: usize) -> &mut VEB {
        if !matches!(self.clusters.get(idx), Some(Some(_))) {
            if idx >= self.clusters.len() {
                self.clusters.resize_with(idx + 1, || None);
            }
            if self.clusters[idx].is_none() {
                // Register the cluster in the summary before recursing
                // (summary insert may itself allocate clusters).
                self.ensure_summary().insert(idx);
                self.clusters[idx] = Some(Box::new(VEB::new(self.sqrt)));
            }
        }
        self.clusters[idx].as_mut().unwrap()
    }

    pub fn contains(&self, x: usize) -> bool {
        if self.min == Some(x) || self.max == Some(x) {
            return true;
        }
        if self.universe == 2 {
            return false;
        }
        match self.cluster(x / self.sqrt) {
            Some(cluster) => cluster.contains(x % self.sqrt),
            None => false,
        }
    }

    pub fn insert(&mut self, mut x: usize) {
        assert!(x < self.universe, "x={x} outside universe {}", self.universe);
        // O(1) duplicate check at this level; a duplicate that is
        // neither min nor max here is caught by the recursive call
        // into its cluster (where it is a min/max or goes deeper).
        if self.min == Some(x) || self.max == Some(x) {
            return;
        }
        if self.is_empty() {
            self.min = Some(x);
            self.max = Some(x);
            return;
        }
        if x < self.min.unwrap() {
            // `x` becomes the new minimum; the old minimum falls through
            // into the clusters below.
            let old_min = self.min.unwrap();
            self.min = Some(x);
            x = old_min;
        }
        if x > self.max.unwrap() {
            self.max = Some(x);
        }
        if self.universe == 2 {
            return;
        }
        let idx = x / self.sqrt;
        let off = x % self.sqrt;
        self.ensure_cluster(idx).insert(off);
    }

    pub fn delete(&mut self, x: usize) {
        assert!(x < self.universe, "x={x} outside universe {}", self.universe);
        if self.is_empty() {
            return;
        }
        if self.min == Some(x) && self.max == Some(x) {
            self.min = None;
            self.max = None;
            return;
        }
        if self.universe == 2 {
            // Universe {0, 1}: deleting one element leaves the other
            // (deleting an absent element leaves the set unchanged).
            let other = 1 - x;
            self.min = Some(other);
            self.max = Some(other);
            return;
        }
        if x == self.min.unwrap() {
            // Promote the next smallest element (stored in a cluster).
            let idx = self.summary.as_ref().unwrap().min.unwrap();
            let next = idx * self.sqrt + self.cluster(idx).unwrap().min.unwrap();
            self.min = Some(next);
            // Delete the promoted `next` from its cluster; `x` (the old
            // minimum) is not in any cluster, so this restores the
            // invariant that only the minimum lives outside the clusters.
            self.delete_from_cluster(next);
            if next == self.max.unwrap() {
                self.max = self.max_after_delete();
            }
            return;
        }
        // Absent elements (other than min/max handled above) have no
        // cluster; deleting them is a no-op.
        if self.cluster(x / self.sqrt).is_none() {
            return;
        }
        self.delete_from_cluster(x);
        if x == self.max.unwrap() {
            self.max = self.max_after_delete();
        }
    }

    /// Maximum after deleting the current maximum, or the minimum.
    fn max_after_delete(&self) -> Option<usize> {
        self.summary.as_ref().and_then(|s| {
            s.max.map(|idx| idx * self.sqrt + self.cluster(idx).unwrap().max.unwrap())
        }).or(self.min)
    }

    fn delete_from_cluster(&mut self, x: usize) {
        let idx = x / self.sqrt;
        let off = x % self.sqrt;
        let empty = {
            let cluster = self.cluster_mut(idx).unwrap();
            cluster.delete(off);
            cluster.is_empty()
        };
        if empty {
            self.clusters[idx] = None;
            self.ensure_summary().delete(idx);
        }
    }

    fn cluster_mut(&mut self, idx: usize) -> Option<&mut VEB> {
        self.clusters.get_mut(idx)?.as_deref_mut()
    }

    pub fn predecessor(&self, x: usize) -> Option<usize> {
        if let Some(max) = self.max {
            if x > max {
                return Some(max);
            }
        }
        if self.universe == 2 {
            return if x == 1 && self.min == Some(0) { Some(0) } else { None };
        }
        let min = self.min?;
        if x <= min {
            return None;
        }
        let idx = x / self.sqrt;
        let off = x % self.sqrt;
        if let Some(cluster) = self.cluster(idx) {
            if let Some(p) = cluster.predecessor(off) {
                return Some(idx * self.sqrt + p);
            }
        }
        if let Some(summary) = &self.summary {
            if let Some(pi) = summary.predecessor(idx) {
                return Some(pi * self.sqrt + self.cluster(pi).unwrap().max.unwrap());
            }
        }
        Some(min)
    }

    pub fn successor(&self, x: usize) -> Option<usize> {
        if let Some(min) = self.min {
            if x < min {
                return Some(min);
            }
        }
        if self.universe == 2 {
            return if x == 0 && self.max == Some(1) { Some(1) } else { None };
        }
        let max = self.max?;
        if x >= max {
            return None;
        }
        let idx = x / self.sqrt;
        let off = x % self.sqrt;
        if let Some(cluster) = self.cluster(idx) {
            if let Some(s) = cluster.successor(off) {
                return Some(idx * self.sqrt + s);
            }
        }
        if let Some(summary) = &self.summary {
            if let Some(si) = summary.successor(idx) {
                return Some(si * self.sqrt + self.cluster(si).unwrap().min.unwrap());
            }
        }
        Some(max)
    }
}
