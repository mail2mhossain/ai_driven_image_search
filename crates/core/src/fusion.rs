//! How both searches end: each list of hits is reduced to one entry per picture, the lists
//! are combined into one ranking, and every result says why it is there.
use std::collections::HashMap;

/// A picture across the folders being searched: (position of the folder in the request, asset id).
pub type AssetKey = (u16, i64);

/// One entry of a list, already one per picture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ranked {
    pub key: AssetKey,
    /// The item that scored best for this picture: the whole picture or one of its objects.
    pub item_id: i64,
    pub score: f32,
}

pub struct RankedList {
    pub name: &'static str,
    pub weight: f32,
    /// Best first.
    pub entries: Vec<Ranked>,
}

/// Where a result stood in one list.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reason {
    pub list: &'static str,
    /// 1 is the top of the list.
    pub rank: u32,
    pub score: f32,
    pub item_id: i64,
}

#[derive(Clone, Debug)]
pub struct Fused {
    pub key: AssetKey,
    pub score: f32,
    /// One reason per list the picture appeared in, in the order of the lists.
    pub why: Vec<Reason>,
}

/// Reduce item hits (best first or not) to one entry per picture, keeping each picture's
/// best item, and cut the list at `limit`.
pub fn collapse(hits: impl IntoIterator<Item = Ranked>, limit: usize) -> Vec<Ranked> {
    let mut best: HashMap<AssetKey, Ranked> = HashMap::new();
    for h in hits {
        best.entry(h.key).and_modify(|b| if h.score > b.score { *b = h }).or_insert(h);
    }
    let mut out: Vec<Ranked> = best.into_values().collect();
    out.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.key.cmp(&b.key)));
    out.truncate(limit);
    out
}

pub trait Fusion {
    fn fuse(&self, lists: &[RankedList]) -> Vec<Fused>;
}

/// Weighted reciprocal rank fusion: a picture's score is the sum over the lists of
/// `weight / (k + rank)`. Only ranks count, so lists from different models can be mixed.
pub struct WeightedRrf {
    pub k: f32,
}

impl Default for WeightedRrf {
    fn default() -> WeightedRrf {
        WeightedRrf { k: 60.0 }
    }
}

impl Fusion for WeightedRrf {
    fn fuse(&self, lists: &[RankedList]) -> Vec<Fused> {
        let mut all: HashMap<AssetKey, Fused> = HashMap::new();
        for list in lists.iter().filter(|l| l.weight > 0.0) {
            for (i, e) in list.entries.iter().enumerate() {
                let f = all.entry(e.key).or_insert_with(|| Fused { key: e.key, score: 0.0, why: Vec::new() });
                f.score += list.weight / (self.k + (i + 1) as f32);
                f.why.push(Reason { list: list.name, rank: (i + 1) as u32, score: e.score, item_id: e.item_id });
            }
        }
        let mut out: Vec<Fused> = all.into_values().collect();
        out.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.key.cmp(&b.key)));
        out
    }
}

/// Weighted score fusion: within each list the scores are put on a scale from 1 (the best)
/// to 0 (the last), and a picture's score is the weighted sum over the lists. Unlike rank
/// fusion it keeps how far ahead the top of a list is.
pub struct ScoreFusion;

impl Fusion for ScoreFusion {
    fn fuse(&self, lists: &[RankedList]) -> Vec<Fused> {
        let mut all: HashMap<AssetKey, Fused> = HashMap::new();
        for list in lists.iter().filter(|l| l.weight > 0.0) {
            let (Some(top), Some(last)) = (list.entries.first().map(|e| e.score), list.entries.last().map(|e| e.score)) else { continue };
            let span = top - last;
            for (i, e) in list.entries.iter().enumerate() {
                let f = all.entry(e.key).or_insert_with(|| Fused { key: e.key, score: 0.0, why: Vec::new() });
                f.score += list.weight * if span > 0.0 { (e.score - last) / span } else { 1.0 };
                f.why.push(Reason { list: list.name, rank: (i + 1) as u32, score: e.score, item_id: e.item_id });
            }
        }
        let mut out: Vec<Fused> = all.into_values().collect();
        out.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.key.cmp(&b.key)));
        out
    }
}

impl Fused {
    /// The reason to show first, and whose item gives the box drawn on the result: the list
    /// the picture stood highest in.
    pub fn lead(&self) -> &Reason {
        self.why.iter().min_by_key(|r| r.rank).expect("a fused result came from at least one list")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(asset: i64, item: i64, score: f32) -> Ranked {
        Ranked { key: (0, asset), item_id: item, score }
    }

    #[test]
    fn collapse_keeps_the_best_item_of_each_picture() {
        let out = collapse([r(1, 10, 0.2), r(2, 20, 0.5), r(1, 11, 0.9), r(3, 30, 0.1)], 2);
        assert_eq!(out, [r(1, 11, 0.9), r(2, 20, 0.5)]);
    }

    #[test]
    fn score_fusion_keeps_the_distance() {
        // In list a, picture 1 is far ahead; in list b, 2 is barely ahead of 1.
        let a = RankedList { name: "a", weight: 1.0, entries: vec![r(1, 10, 0.9), r(2, 20, 0.3), r(3, 30, 0.2)] };
        let b = RankedList { name: "b", weight: 1.0, entries: vec![r(2, 21, 0.52), r(1, 11, 0.50), r(3, 31, 0.1)] };
        let fused = ScoreFusion.fuse(&[a, b]);
        assert_eq!(fused.iter().map(|f| f.key.1).collect::<Vec<_>>(), [1, 2, 3]);
        assert!((fused[0].score - (1.0 + 0.4 / 0.42)).abs() < 1e-4);
        assert_eq!(fused[2].score, 0.0);
        // A list of one entry gives that entry its full weight.
        let one = ScoreFusion.fuse(&[RankedList { name: "a", weight: 0.5, entries: vec![r(7, 70, 0.1)] }]);
        assert_eq!((one[0].key.1, one[0].score), (7, 0.5));
    }

    #[test]
    fn rrf_weights_and_reasons() {
        let a = RankedList { name: "a", weight: 1.0, entries: vec![r(1, 10, 0.9), r(2, 20, 0.8), r(3, 30, 0.7)] };
        let b = RankedList { name: "b", weight: 1.0, entries: vec![r(3, 31, 0.5), r(2, 21, 0.4)] };
        let fused = WeightedRrf::default().fuse(&[a, b]);
        // 2 is second in both lists; 3 is third and first; 1 is first in one list only.
        assert_eq!(fused.iter().map(|f| f.key.1).collect::<Vec<_>>(), [3, 2, 1]);
        assert_eq!(fused[0].why.len(), 2);
        assert_eq!((fused[0].lead().list, fused[0].lead().item_id), ("b", 31));

        // With the second list weighted down to nothing, the first list's order is the answer.
        let a = RankedList { name: "a", weight: 1.0, entries: vec![r(1, 10, 0.9), r(2, 20, 0.8)] };
        let b = RankedList { name: "b", weight: 0.0, entries: vec![r(2, 21, 0.4)] };
        let fused = WeightedRrf::default().fuse(&[a, b]);
        assert_eq!(fused.iter().map(|f| f.key.1).collect::<Vec<_>>(), [1, 2]);
        assert_eq!(fused[1].why.len(), 1);
    }
}
