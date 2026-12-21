use candle_core::{Result, Tensor};

use crate::preprocess::Letterbox;

const MAX_DET: usize = 300;

pub struct Detection {
    pub class_id: usize,
    pub score: f32,
    pub bbox: [f32; 4],
}

pub fn postprocess(preds: &Tensor, lb: &Letterbox, conf: f32, iou: f32) -> Result<Vec<Detection>> {
    let unletter = |v: f32, pad: u32, max: u32| ((v - pad as f32) / lb.scale).clamp(0.0, max as f32);

    // Map boxes back to the original image
    let mut candidates: Vec<Detection> = filter(preds, conf)?
        .into_iter()
        .map(|[cx, cy, w, h, score, class]| Detection {
            class_id: class as usize,
            score,
            bbox: [
                unletter(cx - w / 2.0, lb.pad_x, lb.width),
                unletter(cy - h / 2.0, lb.pad_y, lb.height),
                unletter(cx + w / 2.0, lb.pad_x, lb.width),
                unletter(cy + h / 2.0, lb.pad_y, lb.height),
            ],
        })
        .collect();

    // NMS
    candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<Detection> = Vec::new();
    for d in candidates {
        if kept.iter().all(|k| k.class_id != d.class_id || box_iou(&k.bbox, &d.bbox) <= iou) {
            kept.push(d);
            if kept.len() == MAX_DET {
                break;
            }
        }
    }
    Ok(kept)
}

// Score filter: keep anchors whose best class score >= conf, as rows of (cx, cy, w, h, score, class)
fn filter(preds: &Tensor, conf: f32) -> Result<Vec<[f32; 6]>> {
    let preds = preds.squeeze(0)?;

    // GPU: one custom kernel, then copy only the kept rows
    #[cfg(feature = "cuda")]
    if preds.device().is_cuda() {
        let out = preds.apply_op1_no_bwd(&crate::cuda_ops::FilterOp { conf })?;
        let count = out.narrow(0, 0, 1)?.to_vec1::<f32>()?[0] as usize;
        let rows = out.narrow(0, 1, 6 * count)?.to_vec1::<f32>()?;
        return Ok(rows.chunks_exact(6).map(|r| [r[0], r[1], r[2], r[3], r[4], r[5]]).collect());
    }

    let mut rows = Vec::new();
    for row in preds.t()?.contiguous()?.to_vec2::<f32>()? {
        let (class_id, &score) = row[4..].iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap();
        if score >= conf {
            rows.push([row[0], row[1], row[2], row[3], score, class_id as f32]);
        }
    }
    Ok(rows)
}

fn box_iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let inter_w = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let inter_h = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let inter = inter_w * inter_h;
    let area = |r: &[f32; 4]| (r[2] - r[0]) * (r[3] - r[1]);
    inter / (area(a) + area(b) - inter + 1e-9)
}

pub const COCO_CLASSES: [&str; 80] = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
];
