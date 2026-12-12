//! Minimal zero-dependency checkpoint format (replaces upstream's
//! `save_pretrained`/`from_pretrained`).
//!
//! ```text
//! magic  "POMNI1"          6 bytes
//! kind   u32               1 = omni, 2 = pixel LM
//! config u64 x N           omni config fields (kind 1) / pixel fields (kind 2)
//! eps    f32 bits
//! u64 dec_len + f32 LE x dec_len
//! u64 om_len  + f32 LE x om_len   (omni only)
//! ```

use crate::model::{Layout, PixelModel};
use crate::omni::{Omni, OmniConfig};
use crate::data::Rng;

const MAGIC: &[u8; 6] = b"POMNI1";
const KIND_OMNI: u32 = 1;
const KIND_PIXEL: u32 = 2;

fn put_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn put_f32s(out: &mut Vec<u8>, v: &[f32]) {
    put_u64(out, v.len() as u64);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn u64(&mut self) -> Result<u64, String> {
        if self.pos + 8 > self.data.len() {
            return Err("truncated checkpoint".into());
        }
        let v = u64::from_le_bytes(self.data[self.pos..self.pos + 8].try_into().unwrap());
        self.pos += 8;
        Ok(v)
    }
    fn f32s(&mut self) -> Result<Vec<f32>, String> {
        let n = self.u64()? as usize;
        if self.pos + n * 4 > self.data.len() {
            return Err("truncated checkpoint".into());
        }
        let mut v = Vec::with_capacity(n);
        for i in 0..n {
            let b: [u8; 4] = self.data[self.pos + i * 4..self.pos + i * 4 + 4].try_into().unwrap();
            v.push(f32::from_le_bytes(b));
        }
        self.pos += n * 4;
        Ok(v)
    }
}

/// Serialize an Omni model.
pub fn save_omni(model: &Omni) -> Vec<u8> {
    let c = &model.cfg;
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    put_u64(&mut out, KIND_OMNI as u64);
    for v in [
        c.hidden_size as u64,
        c.num_hidden_layers as u64,
        c.num_attention_heads as u64,
        c.intermediate_size as u64,
        c.max_position_embeddings as u64,
        c.num_encoder_layers as u64,
        c.max_source_patches as u64,
        c.image_size as u64,
        c.patch_size as u64,
        c.max_frames as u64,
        c.sample_rate as u64,
        c.text_patch_pixels as u64,
    ] {
        put_u64(&mut out, v);
    }
    put_u64(&mut out, (c.layer_norm_eps.to_bits()) as u64);
    put_f32s(&mut out, &model.dec_p);
    put_f32s(&mut out, &model.om);
    out
}

/// Restore an Omni model (config + params; no RNG state).
pub fn load_omni(data: &[u8]) -> Result<Omni, String> {
    if data.len() < 6 || &data[..6] != MAGIC {
        return Err("not a pixel-omni checkpoint".into());
    }
    let mut r = Reader { data, pos: 6 };
    let kind = r.u64()? as u32;
    if kind != KIND_OMNI {
        return Err("expected an omni checkpoint".into());
    }
    let mut cfg = [0u64; 12];
    for v in &mut cfg {
        *v = r.u64()?;
    }
    let eps = f32::from_bits(r.u64()? as u32);
    let config = OmniConfig {
        hidden_size: cfg[0] as usize,
        num_hidden_layers: cfg[1] as usize,
        num_attention_heads: cfg[2] as usize,
        intermediate_size: cfg[3] as usize,
        max_position_embeddings: cfg[4] as usize,
        num_encoder_layers: cfg[5] as usize,
        max_source_patches: cfg[6] as usize,
        image_size: cfg[7] as usize,
        patch_size: cfg[8] as usize,
        max_frames: cfg[9] as usize,
        sample_rate: cfg[10] as u32,
        text_patch_pixels: cfg[11] as usize,
        layer_norm_eps: eps,
    };
    config.validate()?;
    let dec_p = r.f32s()?;
    let om = r.f32s()?;
    let layout = crate::omni::OmniLayout::new(config.clone());
    if dec_p.len() != layout.dec.total || om.len() != layout.offs.total {
        return Err("checkpoint parameter sizes do not match the config".into());
    }
    Ok(Omni { cfg: config, layout, dec_p, om })
}

/// Serialize a pixel LM (used by `from_pixel` warm starts and the pixel
/// checkpoints of the tests).
pub fn save_pixel(model: &PixelModel) -> Vec<u8> {
    let l = &model.layout;
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    put_u64(&mut out, KIND_PIXEL as u64);
    for v in [
        l.h as u64,
        l.heads as u64,
        l.layers as u64,
        l.ffn as u64,
        l.max_pos() as u64,
    ] {
        put_u64(&mut out, v);
    }
    put_f32s(&mut out, &model.params);
    out
}

/// Restore a pixel LM.
pub fn load_pixel(data: &[u8]) -> Result<PixelModel, String> {
    if data.len() < 6 || &data[..6] != MAGIC {
        return Err("not a pixel-omni checkpoint".into());
    }
    let mut r = Reader { data, pos: 6 };
    let kind = r.u64()? as u32;
    if kind != KIND_PIXEL {
        return Err("expected a pixel checkpoint".into());
    }
    let h = r.u64()? as usize;
    let heads = r.u64()? as usize;
    let layers = r.u64()? as usize;
    let ffn = r.u64()? as usize;
    let p = r.u64()? as usize;
    let params = r.f32s()?;
    let layout = Layout::full(crate::model::Kind::Rgb, 0, ffn, p, layers, heads, h);
    if params.len() != layout.total {
        return Err("checkpoint parameter sizes do not match the config".into());
    }
    Ok(PixelModel { layout, params })
}

/// Warm start (upstream `from_pixel`): copy a trained pixel decoder into a
/// fresh Omni; the encoder starts from a fresh init.
pub fn from_pixel(pixel: &PixelModel, cfg: OmniConfig, rng: &mut Rng) -> Result<Omni, String> {
    let layout = crate::omni::OmniLayout::new(cfg.clone());
    if pixel.params.len() != layout.dec.total || pixel.layout.h != layout.h {
        return Err("pixel checkpoint does not match the Omni config".into());
    }
    let om = crate::omni::init_omni(&layout, rng);
    Ok(Omni { cfg, layout, dec_p: pixel.params.clone(), om })
}

/// Write to `<output>/model.pomni` and return the path.
pub fn save_to_dir(model: &Omni, dir: &std::path::Path) -> Result<std::path::PathBuf, String> {
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let path = dir.join("model.pomni");
    std::fs::write(&path, save_omni(model)).map_err(|e| e.to_string())?;
    Ok(path)
}

pub fn load_from_dir(dir: &std::path::Path) -> Result<Omni, String> {
    let path = dir.join("model.pomni");
    let data = std::fs::read(&path).map_err(|_| format!("no checkpoint at {}", path.display()))?;
    load_omni(&data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn omni_roundtrip() {
        let cfg = OmniConfig {
            hidden_size: 32,
            num_hidden_layers: 1,
            num_attention_heads: 4,
            intermediate_size: 64,
            num_encoder_layers: 1,
            max_source_patches: 32,
            max_position_embeddings: 8,
            image_size: 16,
            patch_size: 8,
            max_frames: 2,
            text_patch_pixels: 1,
            ..Default::default()
        };
        let mut rng = Rng::new(7);
        let model = Omni::new(cfg, &mut rng);
        let bytes = save_omni(&model);
        let restored = load_omni(&bytes).unwrap();
        assert_eq!(model.dec_p, restored.dec_p);
        assert_eq!(model.om, restored.om);
    }

    #[test]
    fn pixel_roundtrip() {
        let mut rng = Rng::new(9);
        let layout = Layout::with_layers(crate::model::Kind::Rgb, 0, 96, 12, 2, 48);
        let model = PixelModel::new(layout, &mut rng);
        let bytes = save_pixel(&model);
        let restored = load_pixel(&bytes).unwrap();
        assert_eq!(model.params, restored.params);
    }
}
