//! Media preprocessing: RGB patch tiles, bilinear resize, PCM16 packing.
//! Port of the helpers in `pixel_omni/omni_data.py` over in-memory arrays
//! (the upstream file-decoder paths — PIL/cv2/soundfile — are out of scope
//! for a zero-dependency port; see README "Deviations").

/// An RGB image: row-major `[H, W, 3]` uint8.
#[derive(Clone)]
pub struct RgbImage {
    pub w: usize,
    pub h: usize,
    pub data: Vec<u8>, // h * w * 3
}

impl RgbImage {
    pub fn new(w: usize, h: usize, data: Vec<u8>) -> Result<Self, String> {
        if data.len() != w * h * 3 {
            return Err(format!(
                "Expected uint8 RGB [H,W,3]: got {} values for {w}x{h}",
                data.len()
            ));
        }
        Ok(RgbImage { w, h, data })
    }

    /// Simple bilinear resize to `size x size` (cv2-style sampling). This is
    /// NOT bit-identical to PIL's triangle-filter resample; disclosed in the
    /// README. Only exercised when the input is not already the target size.
    pub fn resized(&self, size: usize) -> RgbImage {
        if self.w == size && self.h == size {
            return self.clone();
        }
        let sx = self.w as f32 / size as f32;
        let sy = self.h as f32 / size as f32;
        let mut out = vec![0u8; size * size * 3];
        for dy in 0..size {
            let fy = (dy as f32 + 0.5) * sy - 0.5;
            let y0 = fy.floor().max(0.0) as usize;
            let y1 = (y0 + 1).min(self.h - 1);
            let wy = fy - fy.floor();
            for dx in 0..size {
                let fx = (dx as f32 + 0.5) * sx - 0.5;
                let x0 = fx.floor().max(0.0) as usize;
                let x1 = (x0 + 1).min(self.w - 1);
                let wx = fx - fx.floor();
                for c in 0..3 {
                    let p = |x: usize, y: usize| self.data[(y * self.w + x) * 3 + c] as f32;
                    let v = p(x0, y0) * (1.0 - wx) * (1.0 - wy)
                        + p(x1, y0) * wx * (1.0 - wy)
                        + p(x0, y1) * (1.0 - wx) * wy
                        + p(x1, y1) * wx * wy;
                    out[(dy * size + dx) * 3 + c] = v.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        RgbImage { w: size, h: size, data: out }
    }

    /// Split into `patch x patch` tiles in the upstream order:
    /// tile (gr, gc) is row-major `(gr * grid + gc)`, and within a tile the
    /// layout is `[pr, pc, channel]` row-major.
    pub fn patches(&self, size: usize, patch: usize) -> Vec<u8> {
        debug_assert_eq!(self.w, size);
        debug_assert_eq!(self.h, size);
        debug_assert_eq!(size % patch, 0);
        let grid = size / patch;
        let mut out = vec![0u8; grid * grid * patch * patch * 3];
        for gr in 0..grid {
            for gc in 0..grid {
                let tile = (gr * grid + gc) * patch * patch * 3;
                for pr in 0..patch {
                    for pc in 0..patch {
                        let src = ((gr * patch + pr) * size + (gc * patch + pc)) * 3;
                        let dst = tile + (pr * patch + pc) * 3;
                        out[dst..dst + 3].copy_from_slice(&self.data[src..src + 3]);
                    }
                }
            }
        }
        out
    }
}

/// Patch an image (resizing first when needed), upstream `_rgb_patches`.
pub fn rgb_patches(img: &RgbImage, size: usize, patch: usize) -> Result<Vec<u8>, String> {
    let im = if img.w == size && img.h == size {
        img.clone()
    } else {
        img.resized(size)
    };
    Ok(im.patches(size, patch))
}

/// Evenly spaced frame indices for a clip of `count` frames, at most `limit`
/// of them (upstream `_sample_indices`: linspace(0, count-1, min(count, limit)).round()).
pub fn sample_indices(count: usize, limit: usize) -> Result<Vec<usize>, String> {
    if count == 0 {
        return Err("A video must contain at least one decodable frame".into());
    }
    let n = count.min(limit);
    if n == 1 {
        // linspace of one point is the first frame only when count == 1;
        // numpy linspace(0, count-1, 1) = [0.0] -> 0. Hmm — upstream takes
        // frame 0 for a single requested frame regardless of count. Faithful.
        return Ok(vec![0]);
    }
    let mut out = Vec::with_capacity(n);
    let step = (count - 1) as f64 / (n - 1) as f64;
    for i in 0..n {
        out.push((i as f64 * step).round() as usize);
    }
    Ok(out)
}

/// Mono/stereo input converted to mono little-endian signed PCM16 bytes
/// (upstream `_pcm`). `sr` is the INPUT sample rate; `rate` the model's.
#[derive(Clone)]
pub enum AudioInput {
    /// finite float samples, nominally in [-1, 1]
    F32(Vec<f32>),
    /// raw int16 samples (converted to float by / 32768 first)
    I16(Vec<i16>),
}

pub fn pcm_bytes(
    value: &AudioInput,
    sr: u32,
    rate: u32,
    max_bytes: usize,
) -> Result<Vec<u8>, String> {
    if sr == 0 {
        return Err("Expected a positive sample rate".into());
    }
    let mut wave: Vec<f32> = match value {
        AudioInput::F32(v) => {
            if v.iter().any(|x| !x.is_finite()) {
                return Err("Audio must contain finite floats or int16 samples".into());
            }
            v.clone()
        }
        AudioInput::I16(v) => v.iter().map(|&x| x as f32 / 32768.0).collect(),
    };
    if wave.is_empty() {
        return Err("Expected nonempty [samples] or [samples,channels] and positive sample rate".into());
    }
    if wave.len() as u64 * rate as u64 * 2 > max_bytes as u64 * sr as u64 {
        return Err("Audio exceeds the input budget".into());
    }
    if sr != rate {
        // Linear-interpolation resample. DEVIATION: upstream uses scipy's
        // polyphase resample_poly; disclosed in the README. The synthetic
        // lanes (demo/tests/benchmark) all run at the model rate.
        let ratio = rate as f64 / sr as f64;
        let out_len = ((wave.len() as f64) * ratio).round() as usize;
        let mut res = Vec::with_capacity(out_len.max(1));
        for i in 0..out_len {
            let pos = i as f64 / ratio;
            let i0 = pos.floor() as usize;
            let i1 = (i0 + 1).min(wave.len() - 1);
            let f = (pos - pos.floor()) as f32;
            res.push(wave[i0] * (1.0 - f) + wave[i1] * f);
        }
        wave = res;
    }
    let mut bytes = Vec::with_capacity(wave.len() * 2);
    for &s in &wave {
        let v = ((s.clamp(-1.0, 1.0) * 32768.0).round() as i64).clamp(-32768, 32767) as i16;
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patches_tile_order() {
        // arange image like the upstream mixed() fixture
        let mut data = Vec::new();
        for v in 0..16 * 16 * 3usize {
            data.push((v % 256) as u8);
        }
        let img = RgbImage::new(16, 16, data).unwrap();
        let tiles = rgb_patches(&img, 16, 8).unwrap();
        assert_eq!(tiles.len(), 4 * 8 * 8 * 3);
        // tile (0,0) row 0 col 0 = image (0,0) = [0, 1, 2]
        assert_eq!(&tiles[0..3], &[0, 1, 2]);
        // tile (0,0) row 0 col 1 = image (0,1) = [3, 4, 5]... wait: v index (0*16+1)*3 = 3 -> [3,4,5]? but v%256: 3,4,5. Hmm the upstream test asserted values[6,:6] for audio; for the image the first patch starts [0,0,1] (v=0,1,2 -> 0,1,2%256). Let me just check tile(0,1) row 0 col 0 = image (0,8) = bytes 8*3=24..27 -> [24,25,26]
        let tile1 = 1 * 8 * 8 * 3;
        assert_eq!(&tiles[tile1..tile1 + 3], &[24, 25, 26]);
        // tile (1,0) row 0 col 0 = image (8,0) = bytes 8*16*3=384.. -> [128,129,130]
        let tile2 = 2 * 8 * 8 * 3;
        assert_eq!(&tiles[tile2..tile2 + 3], &[128, 129, 130]);
    }

    #[test]
    fn sample_indices_match_linspace_round() {
        assert_eq!(sample_indices(10, 4).unwrap(), vec![0, 3, 6, 9]);
        assert_eq!(sample_indices(4, 4).unwrap(), vec![0, 1, 2, 3]);
        assert_eq!(sample_indices(5, 2).unwrap(), vec![0, 4]);
        assert_eq!(sample_indices(3, 10).unwrap(), vec![0, 1, 2]);
        assert!(sample_indices(0, 4).is_err());
    }

    #[test]
    fn pcm_int16_roundtrip() {
        let wave: Vec<i16> = (0..200i16).collect();
        let bytes = pcm_bytes(&AudioInput::I16(wave.clone()), 16000, 16000, 192 * 4).unwrap();
        assert_eq!(bytes.len(), 400);
        assert_eq!(&bytes[..6], &[0, 0, 1, 0, 2, 0]);
        // sample 32767 stays; 32768*1.0 clips to 32767
        let bytes = pcm_bytes(&AudioInput::F32(vec![1.0, -1.0]), 16000, 16000, 4).unwrap();
        assert_eq!(&bytes[..4], &[255, 127, 0, 128]);
        // budget refusal
        assert!(pcm_bytes(&AudioInput::I16(vec![0; 100]), 8000, 16000, 10).is_err());
    }

    #[test]
    fn resize_shape_and_range() {
        let img = RgbImage::new(4, 4, [255, 0, 0].repeat(16)).unwrap();
        let up = rgb_patches(&img, 16, 8).unwrap();
        assert_eq!(up.len(), 4 * 8 * 8 * 3);
        assert_eq!(&up[0..3], &[255, 0, 0]);
    }
}
