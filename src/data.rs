//! RNG (SplitMix64), the synthetic corpus, and the byte-level BPE trainer.

// ───────── RNG (SplitMix64 stream) ─────────
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut z = seed;
        let mut mix = move || {
            z = z.wrapping_add(0x9E3779B97F4A7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
            x ^ (x >> 31)
        };
        let _ = mix();
        let _ = mix();
        Rng(mix())
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
        x ^ (x >> 31)
    }
    pub fn below(&mut self, n: usize) -> usize {
        let n = n as u64;
        let zone = u64::MAX - (u64::MAX % n) - 1;
        loop {
            let r = self.next_u64();
            if r <= zone {
                return (r % n) as usize;
            }
        }
    }
    pub fn shuffle<T>(&mut self, xs: &mut [T]) {
        for i in (1..xs.len()).rev() {
            xs.swap(i, self.below(i + 1));
        }
    }
    pub fn normal(&mut self) -> f32 {
        let mut u = (self.next_u64() >> 11) as f64 * (1.0 / 9007199254740992.0);
        if u <= 0.0 {
            u = 1e-12;
        }
        let v = (self.next_u64() >> 11) as f64 * (1.0 / 9007199254740992.0);
        ((-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()) as f32
    }
    pub fn normal_vec(&mut self, n: usize, std: f32) -> Vec<f32> {
        (0..n).map(|_| self.normal() * std).collect()
    }
}

// ───────── corpus ─────────
pub const COLORS: [&str; 8] = [
    "blue", "pink", "gray", "gold", "jade", "teal", "navy", "ruby",
];
pub const ANIMALS: [&str; 8] = [
    "wolf", "bear", "lion", "seal", "hare", "crab", "mole", "lynx",
];
pub const ITEMS: [&str; 8] = [
    "coin", "ring", "book", "lamp", "bell", "card", "rope", "drum",
];

pub fn corpus(rng: &mut Rng) -> (Vec<Vec<u8>>, Vec<Vec<u8>>) {
    let mut rows: Vec<Vec<u8>> = Vec::with_capacity(512);
    for c in COLORS {
        for a in ANIMALS {
            for i in ITEMS {
                rows.push(
                    format!("the {} {} saw a {}. the {} hid the {}.", c, a, i, a, i).into_bytes(),
                );
            }
        }
    }
    let mut seen = rows.clone();
    seen.sort();
    seen.dedup();
    assert_eq!(seen.len(), 512, "rows must be unique");
    assert!(rows.iter().all(|r| r.len() == 48));
    rng.shuffle(&mut rows);
    let mut split = rows;
    let test = split.drain(..64).collect();
    (split, test)
}

// ───────── BPE (re-implementation; tie-break may differ from tokenizers) ─────────
pub fn chunk_text(text: &[u8]) -> Vec<Vec<u8>> {
    let mut words = Vec::new();
    let mut cur: Vec<u8> = Vec::new();
    for &b in text {
        if b.is_ascii_alphabetic() {
            cur.push(b);
        } else {
            if !cur.is_empty() {
                words.push(std::mem::take(&mut cur));
            }
            words.push(vec![b]);
        }
    }
    if !cur.is_empty() {
        words.push(cur);
    }
    words
}

pub fn apply_merges(
    word: &[u8],
    vocab_bytes: &[Vec<u8>],
    rank: &std::collections::HashMap<(u32, u32), usize>,
) -> Vec<u32> {
    let mut ids: Vec<u32> = word.iter().map(|&b| b as u32).collect();
    loop {
        let mut best: Option<(usize, usize)> = None;
        for i in 0..ids.len().saturating_sub(1) {
            if let Some(&r) = rank.get(&(ids[i], ids[i + 1]))
                && best.is_none_or(|(br, _)| r < br)
            {
                best = Some((r, i));
            }
        }
        match best {
            Some((r, i)) => {
                ids.splice(i..=i + 1, [(256 + r) as u32]);
            }
            None => break,
        }
    }
    let _ = vocab_bytes;
    ids
}

pub fn fit_bpe(train: &[Vec<u8>]) -> Bpe {
    fit_bpe_to(train, 384)
}

pub fn fit_bpe_to(train: &[Vec<u8>], target: usize) -> Bpe {
    let mut inv: std::collections::HashMap<Vec<u8>, u32> = std::collections::HashMap::new();
    for row in train {
        for w in chunk_text(row) {
            *inv.entry(w).or_insert(0) += 1;
        }
    }
    let words: Vec<(Vec<u8>, u32)> = inv.into_iter().collect();
    let mut vocab: Vec<Vec<u8>> = (0..256u32).map(|b| vec![b as u8]).collect();
    let mut merges: Vec<(u32, u32)> = Vec::new();
    let mut rank: std::collections::HashMap<(u32, u32), usize> = std::collections::HashMap::new();
    while vocab.len() < target {
        let mut pair_counts: std::collections::HashMap<(u32, u32), u64> =
            std::collections::HashMap::new();
        for (w, cnt) in &words {
            if w.len() < 2 {
                continue;
            }
            let ids = apply_merges(w, &vocab, &rank);
            for p in ids.windows(2) {
                *pair_counts.entry((p[0], p[1])).or_insert(0) += *cnt as u64;
            }
        }
        let mut best: Option<((u32, u32), u64)> = None;
        for (&p, &c) in &pair_counts {
            if c < 2 {
                continue;
            }
            if best.is_none_or(|(bp, bc)| c > bc || (c == bc && p < bp)) {
                best = Some((p, c));
            }
        }
        let (pair, _) = match best {
            Some(x) => x,
            None => break,
        };
        rank.insert(pair, merges.len());
        merges.push(pair);
        let mut m = vocab[pair.0 as usize].clone();
        m.extend_from_slice(&vocab[pair.1 as usize]);
        vocab.push(m);
    }
    Bpe {
        vocab,
        merge_rank: rank,
    }
}

pub struct Bpe {
    pub vocab: Vec<Vec<u8>>,
    pub merge_rank: std::collections::HashMap<(u32, u32), usize>,
}
impl Bpe {
    pub fn encode(&self, text: &[u8]) -> Vec<u32> {
        let mut ids = Vec::new();
        for w in chunk_text(text) {
            ids.extend(apply_merges(&w, &self.vocab, &self.merge_rank));
        }
        ids
    }
    pub fn decode(&self, ids: &[u32]) -> Vec<u8> {
        ids.iter()
            .flat_map(|&i| self.vocab[i as usize].iter().copied())
            .collect()
    }
}

// ───────── benchmark corpora (upstream throughput.py) ─────────

/// The synthetic Japanese-English prose corpus (fictional numbers/routes/
/// times; exercises multibyte boundaries).
    #[allow(clippy::format_in_format_args)] // deliberate: format_in_format_args flagged here
pub fn bilingual() -> String {
    let mut s = String::new();
    for i in 0..24 {
        s.push_str(&format!(
            "記録{i:03}。駅の北口を出て{}メートル歩くと、川沿いの遊歩道に着きます。今日は午前{}時に集合し、橋を渡って図書館まで歩きました。雨が降り始めたので、{}人が屋根のあるベンチで地図を確認しました。\n",
            100 + i * 7,
            7 + i % 4,
            i % 9 + 2
        ));
        s.push_str(&format!(
            "Walk {i:03}. The group left the station, followed the river and stopped at the library. We counted {} bicycles under the bridge. The last bus leaves at {}.\n",
            i % 6 + 2,
            format!("{}:30", 16 + i % 5)
        ));
    }
    s
}

/// The Python-code corpus: upstream benchmarks against its own
/// `tests/test_omni.py`; this port embeds the same file (MIT, attributed in
/// the README).
pub fn python_corpus() -> &'static str {
    include_str!("../benchmarks/corpus_test_omni.py")
}
