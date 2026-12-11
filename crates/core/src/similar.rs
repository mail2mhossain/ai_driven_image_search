//! Similar shots: pictures taken moments apart that look alike. A burst, or the same scene
//! photographed a few times to get one good picture. Pictures are compared by the vector
//! that search by image uses for "the same object or place", and only with the pictures taken
//! shortly before them, so the work grows with the folder and not with its square.

/// Changes when the rule does, so that every folder is grouped again.
pub const VERSION: &str = "1";
/// Two pictures are compared when they were taken at most this many seconds apart.
pub const WINDOW_SECONDS: i64 = 120;
/// And belong together when their vectors are at least this alike (cosine). Measured in
/// docs/TUNING_RESULTS.md.
pub const MIN_COSINE: f32 = 0.75;
/// At most this many earlier pictures are kept to compare with: a folder whose pictures all
/// carry the same time would otherwise compare each with all.
const MOST_RECENT: usize = 48;

pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut dot, mut aa, mut bb) = (0f32, 0f32, 0f32);
    for (x, y) in a.iter().zip(b) {
        dot += x * y;
        aa += x * x;
        bb += y * y;
    }
    if aa > 0.0 && bb > 0.0 { dot / (aa.sqrt() * bb.sqrt()) } else { 0.0 }
}

/// Takes the pictures in the order they were taken and puts them into sets.
pub struct Grouper {
    window: i64,
    min: f32,
    ids: Vec<i64>,
    parent: Vec<usize>,
    recent: std::collections::VecDeque<(usize, i64, Vec<f32>)>,
}

impl Default for Grouper {
    fn default() -> Grouper {
        Grouper::new(WINDOW_SECONDS, MIN_COSINE)
    }
}

impl Grouper {
    pub fn new(window: i64, min: f32) -> Grouper {
        Grouper { window, min, ids: Vec::new(), parent: Vec::new(), recent: Default::default() }
    }

    fn root(&mut self, mut i: usize) -> usize {
        while self.parent[i] != i {
            self.parent[i] = self.parent[self.parent[i]];
            i = self.parent[i];
        }
        i
    }

    /// The next picture: its id, when it was taken (never earlier than the one before) and
    /// its vector.
    pub fn push(&mut self, id: i64, taken_at: i64, vector: Vec<f32>) {
        let me = self.ids.len();
        self.ids.push(id);
        self.parent.push(me);
        while self.recent.front().is_some_and(|(_, t, _)| taken_at - t > self.window) || self.recent.len() >= MOST_RECENT {
            self.recent.pop_front();
        }
        let alike: Vec<usize> = self.recent.iter().filter(|(_, _, v)| cosine(v, &vector) >= self.min).map(|(i, _, _)| *i).collect();
        for other in alike {
            let (a, b) = (self.root(other), self.root(me));
            // The earlier picture stays the root, so a set is named by its first picture.
            self.parent[a.max(b)] = a.min(b);
        }
        self.recent.push_back((me, taken_at, vector));
    }

    /// The sets of two or more pictures, each in the order taken, the earliest set first.
    pub fn finish(mut self) -> Vec<Vec<i64>> {
        let mut sets: std::collections::BTreeMap<usize, Vec<i64>> = Default::default();
        for i in 0..self.ids.len() {
            let root = self.root(i);
            sets.entry(root).or_default().push(self.ids[i]);
        }
        sets.into_values().filter(|s| s.len() > 1).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn groups_what_is_alike_and_close_in_time() {
        let (a, b, c) = (vec![1.0, 0.0, 0.0], vec![0.95, 0.31, 0.0], vec![0.0, 0.0, 1.0]);
        let mut g = Grouper::new(120, 0.9);
        g.push(1, 1000, a.clone());
        g.push(2, 1002, b.clone()); // like 1, two seconds later
        g.push(3, 1003, c.clone()); // something else in between
        g.push(4, 1100, a.clone()); // like 1 and 2, still inside the window of 2
        g.push(5, 5000, a.clone()); // like them, but an hour later
        g.push(6, 5001, c.clone());
        g.push(7, 5060, c); // like 6
        assert_eq!(g.finish(), vec![vec![1, 2, 4], vec![6, 7]]);
        assert!(cosine(&a, &b) > 0.9 && cosine(&a, &[0.0, 0.0, 0.0]) == 0.0);
    }

    #[test]
    fn a_chain_joins_through_its_middle() {
        // 1 is like 2 and 2 is like 3; 1 and 3 are not alike enough by themselves.
        let mut g = Grouper::new(120, 0.9);
        g.push(1, 0, vec![1.0, 0.0]);
        g.push(2, 1, vec![0.92, 0.39]);
        g.push(3, 2, vec![0.7, 0.71]);
        assert_eq!(g.finish(), vec![vec![1, 2, 3]]);
    }
}
