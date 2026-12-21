use anyhow::Result;
use candle_core::{Device, Tensor};
use image::{Rgb, RgbImage, imageops::FilterType};

#[derive(Debug, Clone, Copy)]
pub struct Letterbox {
    pub scale: f32,
    pub new_w: u32,
    pub new_h: u32,
    pub pad_x: u32,
    pub pad_y: u32,
    pub width: u32,
    pub height: u32,
}

pub fn letterbox(img: &RgbImage, size: u32, device: &Device) -> Result<(Tensor, Letterbox)> {
    let (width, height) = img.dimensions();
    let scale = (size as f32 / width as f32).min(size as f32 / height as f32);
    let new_w = ((width as f32 * scale).round() as u32).clamp(1, size);
    let new_h = ((height as f32 * scale).round() as u32).clamp(1, size);
    let (pad_x, pad_y) = ((size - new_w) / 2, (size - new_h) / 2);
    let lb = Letterbox { scale, new_w, new_h, pad_x, pad_y, width, height };

    // GPU: resize + pad + /255 + HWC -> CHW in one custom kernel
    #[cfg(feature = "cuda")]
    if device.is_cuda() {
        let src = Tensor::from_slice(img.as_raw(), (height as usize, width as usize, 3), device)?;
        let op = crate::cuda_ops::LetterboxOp { size: size as usize, lb };
        return Ok((src.apply_op1_no_bwd(&op)?, lb));
    }

    // CPU: resize, pad, /255, HWC -> CHW
    let resized = image::imageops::resize(img, lb.new_w, lb.new_h, FilterType::Triangle);
    let mut canvas = RgbImage::from_pixel(size, size, Rgb([114, 114, 114]));
    image::imageops::overlay(&mut canvas, &resized, pad_x.into(), pad_y.into());

    let data: Vec<f32> = canvas.into_raw().into_iter().map(|p| f32::from(p) / 255.0).collect();
    let input = Tensor::from_vec(data, (size as usize, size as usize, 3), device)?
        .permute((2, 0, 1))?
        .unsqueeze(0)?
        .contiguous()?;
    Ok((input, lb))
}
