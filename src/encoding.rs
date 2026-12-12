//! Port of `pixel_omni/encoding.py`: pack UTF-8 into RGB triplets, decode back.
//!
//! A known byte length preserves genuine trailing NUL bytes; without one,
//! `trim_padding` strips all trailing zero bytes (including data).

/// Pack UTF-8 bytes into RGB triplets. Returns the flat pixel bytes
/// (`[sequence, 3]` row-major) with zero padding to a multiple of 3.
pub fn encode_text(text: &str) -> Vec<u8> {
    encode_text_len(text).0
}

/// Same, plus the original byte length (disambiguates trailing NULs).
pub fn encode_text_len(text: &str) -> (Vec<u8>, usize) {
    let raw = text.as_bytes();
    let length = raw.len();
    let mut buf = Vec::with_capacity(length.div_ceil(3) * 3);
    buf.extend_from_slice(raw);
    buf.resize(length.div_ceil(3) * 3, 0);
    (buf, length)
}

/// Decode one RGB sequence (flat `[sequence * 3]` byte values).
///
/// * `byte_length` — keep only the first N bytes before decoding (preserves
///   genuine trailing NULs); `None` uses the whole buffer.
/// * `trim_padding` — without a byte length, strip trailing NUL bytes first.
/// * `strict` — refuse invalid UTF-8 instead of replacing it with U+FFFD.
pub fn decode_pixels(
    pixels: &[u8],
    byte_length: Option<usize>,
    trim_padding: bool,
    strict: bool,
) -> Result<String, String> {
    let mut raw: &[u8] = pixels;
    if let Some(len) = byte_length {
        if len > raw.len() {
            return Err("byte_length exceeds the available bytes or is negative".into());
        }
        raw = &raw[..len];
    } else if trim_padding {
        let end = raw.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);
        raw = &raw[..end];
    }
    if strict {
        String::from_utf8(raw.to_vec()).map_err(|e| format!("invalid utf-8: {e}"))
    } else {
        Ok(String::from_utf8_lossy(raw).into_owned())
    }
}

/// Decode from an f32 channel buffer, validating finite whole bytes in
/// [0, 255] first (the upstream float-tensor path).
pub fn decode_pixels_f32(pixels: &[f32], strict: bool) -> Result<String, String> {
    let mut bytes = Vec::with_capacity(pixels.len());
    for (i, &v) in pixels.iter().enumerate() {
        if !v.is_finite() || v.trunc() != v {
            return Err(format!("Pixel channels must be finite integers (index {i})"));
        }
        if !(0.0..=255.0).contains(&v) {
            return Err(format!("Pixel channels must be in [0, 255] (index {i})"));
        }
        bytes.push(v as u8);
    }
    decode_pixels(&bytes, None, false, strict)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf8_roundtrip() {
        for text in ["", "Pixel", "こんにちは", "🌈", "Pixel: こんにちは 🌈"] {
            let pixels = encode_text(text);
            assert_eq!(pixels.len() % 3, 0);
            assert_eq!(
                decode_pixels(&pixels, None, true, false).unwrap(),
                text,
                "roundtrip {text}"
            );
        }
    }

    #[test]
    fn explicit_length_is_lossless_with_trailing_nuls() {
        for text in ["", "\0", "\0\0", "\0\0\0", "A", "A\0", "A\0\0", "𠮷\0", "小\0鳥\0\0"] {
            let (pixels, length) = encode_text_len(text);
            assert_eq!(length, text.len());
            assert_eq!(encode_text(text), pixels);
            assert_eq!(decode_pixels(&pixels, Some(length), false, false).unwrap(), text);
            assert_eq!(decode_pixels(&pixels, Some(length), true, false).unwrap(), text);
        }
    }

    #[test]
    fn zero_padding_requires_length_to_disambiguate() {
        assert_eq!(encode_text("A"), encode_text("A\0"));
        assert_eq!(decode_pixels(&encode_text("A\0"), None, true, false).unwrap(), "A");
        assert_eq!(decode_pixels(&encode_text("A\0"), None, false, false).unwrap(), "A\0\0");
    }

    #[test]
    fn invalid_utf8_default_and_strict_opt_in() {
        let x = [255u8, 65, 66];
        assert_eq!(decode_pixels(&x, None, false, false).unwrap(), "\u{fffd}AB");
        assert!(decode_pixels(&x, None, false, true).is_err());
    }

    #[test]
    fn float_validation() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 42.5] {
            assert!(decode_pixels_f32(&[0.0, bad, 0.0], false).is_err());
        }
        assert!(decode_pixels_f32(&[0.0, 256.0, 0.0], false).is_err());
        assert!(decode_pixels_f32(&[-1.0, 0.0, 0.0], false).is_err());
        assert_eq!(decode_pixels_f32(&[80.0, 105.0, 0.0], false).unwrap(), "Pi\0");
    }

    #[test]
    fn byte_length_bounds() {
        let pixels = encode_text("x");
        assert!(decode_pixels(&pixels, Some(4), false, false).is_err());
        assert_eq!(decode_pixels(&pixels, Some(0), false, false).unwrap(), "");
    }
}
