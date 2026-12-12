//! Input preparation for the Omni model. Port of `pixel_omni/omni_data.py`'s
//! `OmniProcessor` over typed in-memory inputs.
//!
//! A batch is a list of ordered part lists, plus optional target strings.
//! The fast path (every row a single text part) packs straight into
//! `[B, count, text_width]`; the general path packs text/image/audio/video
//! blocks into `[B, positions, media_width]`.

use crate::encoding::encode_text_len;
use crate::media::{pcm_bytes, rgb_patches, sample_indices, AudioInput, RgbImage};
use crate::omni::OmniConfig;
use crate::utf8::EOS;

pub const TEXT: i32 = 0;
pub const IMAGE: i32 = 1;
pub const AUDIO: i32 = 2;
pub const VIDEO: i32 = 3;

/// One input part (exactly one modality, mirroring upstream's one-key dicts).
#[derive(Clone)]
pub enum Part {
    Text(String),
    Image(RgbImage),
    Audio(AudioInput, u32),
    Video(Vec<RgbImage>),
}

/// A processed batch, ready for `Omni::forward` / `generate_text`.
pub struct Batch {
    /// `[B * positions * width]` uint8 source bytes.
    pub source_values: Vec<u8>,
    /// `[B * positions * 4]` metadata: (kind, length, start, frame).
    pub source_metadata: Vec<i32>,
    pub batch: usize,
    pub positions: usize,
    /// bytes per source position (text_width on the fast path, media_width otherwise)
    pub width: usize,
    /// `[B * label_cols]` int labels (bytes, one EOS, then IGNORE padding).
    pub labels: Option<Vec<i32>>,
    pub label_cols: usize,
}

pub struct OmniProcessor {
    pub config: OmniConfig,
    pub width: usize,
    pub text_width: usize,
}

impl OmniProcessor {
    pub fn new(config: OmniConfig) -> Self {
        let width = 3 * config.patch_size * config.patch_size;
        let text_width = 3 * config.text_patch_pixels;
        OmniProcessor { config, width, text_width }
    }

    /// Pack UTF-8 directly into a compact, right-padded batch
    /// (`[B, count, text_width]` bytes + metadata). Returns
    /// (values, metadata, count).
    pub fn pack_text(&self, texts: &[&str]) -> Result<(Vec<u8>, Vec<i32>, usize), String> {
        if texts.is_empty() {
            return Err("Expected a batch of nonempty strings".into());
        }
        let mut rows = Vec::with_capacity(texts.len());
        let mut sizes = Vec::with_capacity(texts.len());
        for s in texts {
            if s.is_empty() {
                return Err("Expected a batch of nonempty strings".into());
            }
            let bytes = s.as_bytes().to_vec();
            sizes.push(bytes.len());
            rows.push(bytes);
        }
        let width = self.text_width;
        let count = sizes.iter().max().unwrap().div_ceil(width);
        if count > self.config.max_source_patches {
            return Err("max_source_patches exceeded".into());
        }
        let mut values = vec![0u8; texts.len() * count * width];
        let mut meta = vec![0i32; texts.len() * count * 4];
        for (i, row) in rows.iter().enumerate() {
            values[i * count * width..i * count * width + row.len()]
                .copy_from_slice(row);
            for j in 0..count {
                let len = (sizes[i] as i64 - (j as i64) * width as i64)
                    .clamp(0, width as i64) as i32;
                meta[(i * count + j) * 4] = TEXT;
                meta[(i * count + j) * 4 + 1] = len;
                if j == 0 {
                    meta[(i * count + j) * 4 + 2] = 1;
                }
            }
        }
        Ok((values, meta, count))
    }

    /// General packing for one row of parts (upstream `_pack`).
    #[allow(clippy::if_same_then_else)] // deliberate: if_same_then_else flagged here
    fn pack_row(&self, parts: &[Part]) -> Result<(Vec<u8>, Vec<i32>, usize), String> {
        if parts.is_empty() {
            return Err("Expected a nonempty sequence of input parts".into());
        }
        let cfg = &self.config;
        let media_w = self.width;
        let text_w = self.text_width;
        // (bytes, columns per row); text blocks carry text_w columns,
        // media blocks media_w — both left-aligned inside the media-width rows.
        let mut blocks: Vec<(Vec<u8>, usize)> = Vec::new();
        let mut meta: Vec<[i32; 4]> = Vec::new();
        // upstream `valid = n % w or w`: a full block keeps its full width
        let or_full = |rem: usize, w: usize| if rem == 0 { w } else { rem };

        for part in parts {
            match part {
                Part::Text(s) => {
                    let (mut raw, n) = encode_text_len(s);
                    let w = text_w;
                    let pad = raw.len() % w;
                    if pad != 0 {
                        raw.resize(raw.len() + (w - pad), 0);
                    }
                    let count = raw.len() / w;
                    if count == 0 {
                        return Err("Empty source or max_source_patches exceeded".into());
                    }
                    if meta.len() + count > cfg.max_source_patches {
                        return Err("Empty source or max_source_patches exceeded".into());
                    }
                    let valid_last = or_full(n % w, w);
                    for j in 0..count {
                        meta.push([
                            TEXT,
                            if j + 1 == count { valid_last as i32 } else { w as i32 },
                            if j == 0 { 1 } else { 0 },
                            0,
                        ]);
                    }
                    blocks.push((raw, w));
                }
                Part::Image(img) => {
                    let tiles = rgb_patches(img, cfg.image_size, cfg.patch_size)?;
                    let count = tiles.len() / media_w;
                    if count == 0 {
                        return Err("Empty source or max_source_patches exceeded".into());
                    }
                    if meta.len() + count > cfg.max_source_patches {
                        return Err("Empty source or max_source_patches exceeded".into());
                    }
                    for j in 0..count {
                        meta.push([
                            IMAGE,
                            if j + 1 == count { media_w as i32 } else { media_w as i32 },
                            if j == 0 { 1 } else { 0 },
                            0,
                        ]);
                    }
                    blocks.push((tiles, media_w));
                }
                Part::Audio(input, sr) => {
                    let remaining = cfg.max_source_patches - meta.len();
                    let raw = pcm_bytes(input, *sr, cfg.sample_rate, remaining * media_w)?;
                    let mut padded = raw.clone();
                    let pad = padded.len() % media_w;
                    if pad != 0 {
                        padded.resize(padded.len() + (media_w - pad), 0);
                    }
                    let count = padded.len() / media_w;
                    if count == 0 {
                        return Err("Empty source or max_source_patches exceeded".into());
                    }
                    if meta.len() + count > cfg.max_source_patches {
                        return Err("Empty source or max_source_patches exceeded".into());
                    }
                    let valid_last = or_full(raw.len() % media_w, media_w);
                    for j in 0..count {
                        meta.push([
                            AUDIO,
                            if j + 1 == count { valid_last as i32 } else { media_w as i32 },
                            if j == 0 { 1 } else { 0 },
                            0,
                        ]);
                    }
                    blocks.push((padded, media_w));
                }
                Part::Video(frames) => {
                    let idx = sample_indices(frames.len(), cfg.max_frames)?;
                    for (k, fi) in idx.iter().enumerate() {
                        let tiles = rgb_patches(&frames[*fi], cfg.image_size, cfg.patch_size)?;
                        let count = tiles.len() / media_w;
                        if count == 0 {
                            return Err("Empty source or max_source_patches exceeded".into());
                        }
                        if meta.len() + count > cfg.max_source_patches {
                            return Err("Empty source or max_source_patches exceeded".into());
                        }
                        let frame = (k + 1) as i32;
                        for j in 0..count {
                            meta.push([
                                VIDEO,
                                media_w as i32,
                                if j == 0 && frame <= 1 { 1 } else { 0 },
                                frame,
                            ]);
                        }
                        blocks.push((tiles, media_w));
                    }
                }
            }
        }
        let total = meta.len();
        let mut values = vec![0u8; total * media_w];
        let mut pos = 0usize;
        for (block, cols) in &blocks {
            let count = block.len() / cols;
            for r in 0..count {
                values[(pos + r) * media_w..(pos + r) * media_w + cols]
                    .copy_from_slice(&block[r * cols..(r + 1) * cols]);
            }
            pos += count;
        }
        let mut flat = Vec::with_capacity(total * 4);
        for row in &meta {
            flat.extend_from_slice(row);
        }
        Ok((values, flat, total))
    }

    /// Process a batch (upstream `__call__`).
    pub fn batch(
        &self,
        inputs: &[Vec<Part>],
        targets: Option<&[&str]>,
    ) -> Result<Batch, String> {
        if inputs.is_empty() {
            return Err("Empty batch".into());
        }
        let all_single_text = inputs.iter().all(|row| {
            row.len() == 1 && matches!(row[0], Part::Text(_))
        });
        let (source_values, source_metadata, positions, width) = if all_single_text {
            let texts: Vec<&str> = inputs
                .iter()
                .map(|row| match &row[0] {
                    Part::Text(s) => s.as_str(),
                    _ => unreachable!(),
                })
                .collect();
            let (v, m, count) = self.pack_text(&texts)?;
            (v, m, count, self.text_width)
        } else {
            let packed: Vec<(Vec<u8>, Vec<i32>, usize)> = inputs
                .iter()
                .map(|parts| self.pack_row(parts))
                .collect::<Result<_, _>>()?;
            let n = packed.iter().map(|(_, _, p)| *p).max().unwrap_or(0);
            let mut source = vec![0u8; inputs.len() * n * self.width];
            let mut meta = vec![0i32; inputs.len() * n * 4];
            for (i, (values, m, _p)) in packed.iter().enumerate() {
                source[i * n * self.width..i * n * self.width + values.len()]
                    .copy_from_slice(values);
                meta[i * n * 4..i * n * 4 + m.len()].copy_from_slice(m);
            }
            (source, meta, n, self.width)
        };

        let labels = match targets {
            None => None,
            Some(ts) => {
                if ts.len() != inputs.len() {
                    return Err("Provide exactly one target string per input".into());
                }
                let mut rows: Vec<Vec<i32>> = Vec::with_capacity(ts.len());
                for s in ts {
                    let mut raw: Vec<i32> = s.as_bytes().iter().map(|&b| b as i32).collect();
                    raw.push(EOS);
                    if raw.len() > self.config.max_position_embeddings * 3 {
                        return Err("Target plus EOS exceeds the decoder context".into());
                    }
                    rows.push(raw);
                }
                let maxlen = rows.iter().map(|r| r.len()).max().unwrap_or(0);
                let columns = 3 * maxlen.div_ceil(3);
                let mut labels = vec![crate::utf8::IGNORE; inputs.len() * columns];
                for (i, row) in rows.iter().enumerate() {
                    labels[i * columns..i * columns + row.len()].copy_from_slice(row);
                }
                Some(labels)
            }
        };
        let label_cols = labels.as_ref().map(|l| l.len() / inputs.len()).unwrap_or(0);
        Ok(Batch {
            source_values,
            source_metadata,
            batch: inputs.len(),
            positions,
            width,
            labels,
            label_cols,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn demo_cfg() -> OmniConfig {
        OmniConfig {
            hidden_size: 32,
            num_attention_heads: 4,
            num_hidden_layers: 1,
            num_encoder_layers: 1,
            intermediate_size: 64,
            max_source_patches: 32,
            max_position_embeddings: 8,
            image_size: 16,
            patch_size: 8,
            max_frames: 2,
            text_patch_pixels: 1,
            ..OmniConfig::default()
        }
    }

    fn arange_img() -> RgbImage {
        let mut data = Vec::new();
        for v in 0..16 * 16 * 3usize {
            data.push((v % 256) as u8);
        }
        RgbImage::new(16, 16, data).unwrap()
    }

    fn mixed() -> Vec<Part> {
        vec![
            Part::Text("色?".into()),
            Part::Image(arange_img()),
            Part::Audio(AudioInput::I16((0..200i16).collect()), 16000),
            Part::Video(vec![arange_img(), {
                let mut data = Vec::new();
                for v in 0..16 * 16 * 3usize {
                    data.push(255u8.saturating_sub((v % 256) as u8));
                }
                RgbImage::new(16, 16, data).unwrap()
            }]),
        ]
    }

    #[test]
    fn shapes_byte_lengths_and_boundaries() {
        let proc = OmniProcessor::new(demo_cfg());
        let rows = vec![mixed(), vec![Part::Text("a\0".into()), Part::Text("b".into())]];
        let batch = proc.batch(&rows, Some(&["あ\0", ""])).unwrap();
        assert_eq!(batch.positions, 17);
        assert_eq!(batch.width, 192);
        // kinds: 2 text + 4 image + 3 audio + 8 video
        let kinds: Vec<i32> = (0..17).map(|p| batch.source_metadata[p * 4]).collect();
        assert_eq!(kinds, [vec![0, 0], vec![1; 4], vec![2; 3], vec![3; 8]].concat());
        let lengths: Vec<i32> = (0..17).map(|p| batch.source_metadata[p * 4 + 1]).collect();
        assert_eq!(lengths, [3, 1, 192, 192, 192, 192, 192, 192, 16, 192, 192, 192, 192, 192, 192, 192, 192]);
        let starts: Vec<usize> = (0..17)
            .filter(|&p| batch.source_metadata[p * 4 + 2] == 1)
            .collect();
        assert_eq!(starts, vec![0, 2, 6, 9]);
        let frames: Vec<i32> = (9..17).map(|p| batch.source_metadata[p * 4 + 3]).collect();
        assert_eq!(frames, [1, 1, 1, 1, 2, 2, 2, 2]);
        // row 1: two text parts, lengths [2, 1], starts [1, 1]
        assert_eq!(&batch.source_metadata[17 * 4..17 * 4 + 2 * 4], &[0, 2, 1, 0, 0, 1, 1, 0]);
        // labels: "あ\0" + EOS = 4 bytes + EOS; "" = EOS only
        let cols = batch.label_cols;
        assert_eq!(cols, 6);
        let l0 = &batch.labels.as_ref().unwrap()[0..6];
        let a = "あ".as_bytes();
        assert_eq!(l0, &[a[0] as i32, a[1] as i32, a[2] as i32, 0, EOS, crate::utf8::IGNORE]);
        let l1 = &batch.labels.as_ref().unwrap()[6..12];
        assert_eq!(l1, &[EOS, crate::utf8::IGNORE, crate::utf8::IGNORE, crate::utf8::IGNORE, crate::utf8::IGNORE, crate::utf8::IGNORE]);
        // audio first bytes are the int16 LE samples 0,1,2
        let audio_pos = 6;
        assert_eq!(
            &batch.source_values[audio_pos * 192..audio_pos * 192 + 6],
            &[0, 0, 1, 0, 2, 0]
        );
    }

    #[test]
    fn invalid_parts_are_refused() {
        let proc = OmniProcessor::new(demo_cfg());
        let cases: Vec<Vec<Part>> = vec![
            vec![],
            vec![Part::Text("".into())],
            vec![Part::Text("x".repeat(97))],
            vec![Part::Video(vec![])],
            vec![Part::Audio(AudioInput::F32(vec![f32::NAN]), 8)],
        ];
        for parts in cases {
            assert!(proc.batch(&[parts], None).is_err(), "expected refusal");
        }
    }

    #[test]
    fn no_silent_truncation() {
        let proc = OmniProcessor::new(demo_cfg());
        // あ = 3 bytes; 8 chars = 24 bytes + EOS = 25 > max_pos*3 = 24
        assert!(proc.batch(&[mixed()], Some(&["あ".repeat(8).as_str()])).is_err());
    }

    #[test]
    fn pack_text_fast_path() {
        let proc = OmniProcessor::new(demo_cfg());
        let (v, m, count) = proc.pack_text(&["あ🍉", "a"]).unwrap();
        // "あ🍉" = 3 + 4 = 7 bytes; text_w = 3 -> count 3
        assert_eq!(count, 3);
        assert_eq!(v.len(), 2 * 3 * 3);
        let expected = "あ🍉".as_bytes();
        assert_eq!(&v[0..7], expected);
        // row lengths [3, 3, 1]; start flag only at j == 0
        assert_eq!(&m[0..12], &[0, 3, 1, 0, 0, 3, 0, 0, 0, 1, 0, 0]);
        // second row: 1 byte then padding with length 0
        assert_eq!(&m[12..24], &[0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    }

    #[test]
    fn pack_text_rejects_overflow() {
        let proc = OmniProcessor::new(demo_cfg());
        assert!(proc.pack_text(&["z".repeat(97).as_str()]).is_err());
        assert!(proc.pack_text(&[""]).is_err());
    }
}
