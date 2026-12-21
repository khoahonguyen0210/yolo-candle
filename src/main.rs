#[cfg(feature = "cuda")]
mod cuda_ops;
mod model;
mod postprocess;
mod preprocess;

use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use candle_core::{DType, Device, Module};
use candle_nn::VarBuilder;
use clap::Parser;
use image::{Rgb, RgbImage};

#[derive(Parser)]
struct Args {
    image: PathBuf,
    #[arg(long, default_value = "weights/yolov8n.safetensors")]
    weights: PathBuf,
    #[arg(long, default_value_t = 640)]
    imgsz: u32,
    #[arg(long, default_value_t = 0.25)]
    conf: f32,
    #[arg(long, default_value_t = 0.7)]
    iou: f32,
    #[arg(long, default_value = "output.jpg")]
    output: PathBuf,
    #[arg(long)]
    cpu: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let device = if args.cpu { Device::Cpu } else { Device::cuda_if_available(0)? };
    println!("device: {device:?}");

    let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[&args.weights], DType::F32, &device)? };
    let model = model::YoloV8::load(vb)?;
    let mut img = image::open(&args.image)?.to_rgb8();

    let (input, letterbox) = preprocess::letterbox(&img, args.imgsz, &device)?;
    postprocess::postprocess(&model.forward(&input)?, &letterbox, args.conf, args.iou)?;

    // 1. Preprocess: image -> [1, 3, 640, 640]
    let start = Instant::now();
    let (input, letterbox) = preprocess::letterbox(&img, args.imgsz, &device)?;
    device.synchronize()?;
    let preprocessed = Instant::now();

    // 2. Model: [1, 3, 640, 640] -> [1, 84, 8400]
    let preds = model.forward(&input)?;
    device.synchronize()?;
    let inferred = Instant::now();

    // 3. Postprocess: score filter + NMS -> boxes
    let detections = postprocess::postprocess(&preds, &letterbox, args.conf, args.iou)?;
    let done = Instant::now();

    let ms = |a: Instant, b: Instant| (b - a).as_secs_f64() * 1000.0;
    println!(
        "preprocess {:.1} ms | inference {:.1} ms | postprocess {:.1} ms",
        ms(start, preprocessed),
        ms(preprocessed, inferred),
        ms(inferred, done)
    );

    for d in &detections {
        let [x1, y1, x2, y2] = d.bbox;
        println!("{:<14} {:.2}  [{x1:.0}, {y1:.0}, {x2:.0}, {y2:.0}]", postprocess::COCO_CLASSES[d.class_id], d.score);
        draw_box(&mut img, d.bbox);
    }
    img.save(&args.output)?;
    println!("{} objects, saved {}", detections.len(), args.output.display());
    Ok(())
}

fn draw_box(img: &mut RgbImage, [x1, y1, x2, y2]: [f32; 4]) {
    let (x1, y1, x2, y2) = (x1 as u32, y1 as u32, x2 as u32, y2 as u32);
    let mut put = |x: u32, y: u32| {
        if let Some(p) = img.get_pixel_mut_checked(x, y) {
            *p = Rgb([255, 0, 0]);
        }
    };
    for t in 0..2 {
        for x in x1..=x2 {
            put(x, y1 + t);
            put(x, y2.saturating_sub(t));
        }
        for y in y1..=y2 {
            put(x1 + t, y);
            put(x2.saturating_sub(t), y);
        }
    }
}
