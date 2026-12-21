use candle_core::{Device, Module, Result, Tensor};
use candle_nn::VarBuilder;

const NUM_CLASSES: usize = 80;
const REG_MAX: usize = 16;
const STRIDES: [usize; 3] = [8, 16, 32];

struct Conv {
    weight: Tensor,
    bias: Tensor,
    stride: usize,
    padding: usize,
    silu: bool,
}

impl Module for Conv {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        if x.device().is_cuda() {
            let op = crate::cuda_ops::ConvOp { stride: self.stride, padding: self.padding, silu: self.silu };
            return x.contiguous()?.apply_op3_no_bwd(&self.weight, &self.bias, &op);
        }
        let y = x.conv2d(&self.weight, self.padding, self.stride, 1, 1)?;
        let y = y.broadcast_add(&self.bias.reshape((1, (), 1, 1))?)?;
        if self.silu { candle_nn::ops::silu(&y) } else { Ok(y) }
    }
}

fn conv_bn(c_in: usize, c_out: usize, k: usize, stride: usize, vb: VarBuilder) -> Result<Conv> {
    let weight = vb.get((c_out, c_in, k, k), "conv.weight")?;
    let bn = vb.pp("bn");
    let scale = (bn.get(c_out, "weight")? / (bn.get(c_out, "running_var")? + 1e-3)?.sqrt()?)?;
    let bias = (bn.get(c_out, "bias")? - (bn.get(c_out, "running_mean")? * &scale)?)?;
    let weight = weight.broadcast_mul(&scale.reshape((c_out, 1, 1, 1))?)?;
    Ok(Conv { weight, bias, stride, padding: k / 2, silu: true })
}

struct Bottleneck { //double-check
    cv1: Conv,
    cv2: Conv,
    shortcut: bool,
}

impl Bottleneck {
    fn load(c: usize, shortcut: bool, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            cv1: conv_bn(c, c, 3, 1, vb.pp("cv1"))?,
            cv2: conv_bn(c, c, 3, 1, vb.pp("cv2"))?,
            shortcut,
        })
    }
}

impl Module for Bottleneck {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = self.cv2.forward(&self.cv1.forward(x)?)?;
        if self.shortcut { x.add(&y) } else { Ok(y) }
    }
}

struct C2f {
    cv1: Conv,
    cv2: Conv,
    m: Vec<Bottleneck>,
}

impl C2f {
    fn load(c_in: usize, c_out: usize, n: usize, shortcut: bool, vb: VarBuilder) -> Result<Self> {
        let c = c_out / 2;
        let m = (0..n)
            .map(|i| Bottleneck::load(c, shortcut, vb.pp(format!("m.{i}"))))
            .collect::<Result<_>>()?;
        Ok(Self {
            cv1: conv_bn(c_in, 2 * c, 1, 1, vb.pp("cv1"))?,
            cv2: conv_bn((2 + n) * c, c_out, 1, 1, vb.pp("cv2"))?,
            m,
        })
    }
}

impl Module for C2f {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut ys = self.cv1.forward(x)?.chunk(2, 1)?;
        for bottleneck in &self.m {
            let y = bottleneck.forward(ys.last().unwrap())?;
            ys.push(y);
        }
        self.cv2.forward(&Tensor::cat(&ys, 1)?)
    }
}

struct Sppf { //zoom lens
    cv1: Conv,
    cv2: Conv,
}

impl Sppf {
    fn load(c_in: usize, c_out: usize, vb: VarBuilder) -> Result<Self> {
        let c = c_in / 2;
        Ok(Self {
            cv1: conv_bn(c_in, c, 1, 1, vb.pp("cv1"))?,
            cv2: conv_bn(4 * c, c_out, 1, 1, vb.pp("cv2"))?,
        })
    }
}

impl Module for Sppf {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let pool = |t: &Tensor| t.pad_with_same(2, 2, 2)?.pad_with_same(3, 2, 2)?.max_pool2d_with_stride(5, 1);
        let x = self.cv1.forward(x)?;
        let p1 = pool(&x)?;
        let p2 = pool(&p1)?;
        let p3 = pool(&p2)?;
        self.cv2.forward(&Tensor::cat(&[&x, &p1, &p2, &p3], 1)?)
    }
}

struct HeadBranch {
    conv1: Conv,
    conv2: Conv,
    out: Conv,
}

impl HeadBranch {
    fn load(c_in: usize, c_mid: usize, c_out: usize, vb: VarBuilder) -> Result<Self> {
        let out = vb.pp("2");
        Ok(Self {
            conv1: conv_bn(c_in, c_mid, 3, 1, vb.pp("0"))?,
            conv2: conv_bn(c_mid, c_mid, 3, 1, vb.pp("1"))?,
            out: Conv {
                weight: out.get((c_out, c_mid, 1, 1), "weight")?,
                bias: out.get(c_out, "bias")?,
                stride: 1,
                padding: 0,
                silu: false,
            },
        })
    }
}

impl Module for HeadBranch {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.out.forward(&self.conv2.forward(&self.conv1.forward(x)?)?)
    }
}

struct Detect {
    box_branches: Vec<HeadBranch>,
    cls_branches: Vec<HeadBranch>,
}

impl Detect {
    fn load(ch: [usize; 3], vb: VarBuilder) -> Result<Self> {
        let c_box = 16.max(ch[0] / 4).max(4 * REG_MAX);
        let c_cls = ch[0].max(NUM_CLASSES.min(100));
        let mut box_branches = Vec::new(); //location
        let mut cls_branches = Vec::new(); //name
        for (i, &c) in ch.iter().enumerate() {
            box_branches.push(HeadBranch::load(c, c_box, 4 * REG_MAX, vb.pp(format!("cv2.{i}")))?);
            cls_branches.push(HeadBranch::load(c, c_cls, NUM_CLASSES, vb.pp(format!("cv3.{i}")))?);
        }
        Ok(Self { box_branches, cls_branches })
    }

    fn forward(&self, feats: [&Tensor; 3]) -> Result<Tensor> {
        let mut boxes = Vec::new();
        let mut scores = Vec::new();
        for (i, feat) in feats.iter().enumerate() {
            boxes.push(self.box_branches[i].forward(feat)?.flatten_from(2)?);
            scores.push(self.cls_branches[i].forward(feat)?.flatten_from(2)?);
        }
        let boxes = Tensor::cat(&boxes, 2)?;
        let scores = candle_nn::ops::sigmoid(&Tensor::cat(&scores, 2)?)?;

        let (b, _, n) = boxes.dims3()?;
        let device = boxes.device();
        let prob = candle_nn::ops::softmax(&boxes.reshape((b, 4, REG_MAX, n))?, 2)?;
        let bins = Tensor::arange(0f32, REG_MAX as f32, device)?.reshape((1, 1, REG_MAX, 1))?;
        let dist = prob.broadcast_mul(&bins)?.sum(2)?;

        let (anchors, strides) = make_anchors(feats, device)?;
        let x1y1 = anchors.broadcast_sub(&dist.narrow(1, 0, 2)?)?;
        let x2y2 = anchors.broadcast_add(&dist.narrow(1, 2, 2)?)?;
        let center = ((&x1y1 + &x2y2)? / 2.0)?;
        let size = (x2y2 - x1y1)?;
        let xywh = Tensor::cat(&[center, size], 1)?.broadcast_mul(&strides)?;
        Tensor::cat(&[xywh, scores], 1)
    }
}

fn make_anchors(feats: [&Tensor; 3], device: &Device) -> Result<(Tensor, Tensor)> {
    let (mut xs, mut ys, mut strides) = (Vec::new(), Vec::new(), Vec::new());
    for (feat, &stride) in feats.iter().zip(&STRIDES) {
        let (_, _, h, w) = feat.dims4()?;
        for y in 0..h {
            for x in 0..w {
                xs.push(x as f32 + 0.5);
                ys.push(y as f32 + 0.5);
                strides.push(stride as f32);
            }
        }
    }
    let n = xs.len();
    xs.extend(ys);
    Ok((Tensor::from_vec(xs, (2, n), device)?, Tensor::from_vec(strides, (1, n), device)?))
}

pub struct YoloV8 {
    l0: Conv,
    l1: Conv,
    l2: C2f,
    l3: Conv,
    l4: C2f,
    l5: Conv,
    l6: C2f,
    l7: Conv,
    l8: C2f,
    l9: Sppf,
    l12: C2f,
    l15: C2f,
    l16: Conv,
    l18: C2f,
    l19: Conv,
    l21: C2f,
    l22: Detect,
}

impl YoloV8 {
    pub fn load(vb: VarBuilder) -> Result<Self> {
        let m = |i: usize| vb.pp(format!("model.{i}"));
        Ok(Self {
            l0: conv_bn(3, 16, 3, 2, m(0))?,
            l1: conv_bn(16, 32, 3, 2, m(1))?,
            l2: C2f::load(32, 32, 1, true, m(2))?,
            l3: conv_bn(32, 64, 3, 2, m(3))?,
            l4: C2f::load(64, 64, 2, true, m(4))?,
            l5: conv_bn(64, 128, 3, 2, m(5))?,
            l6: C2f::load(128, 128, 2, true, m(6))?,
            l7: conv_bn(128, 256, 3, 2, m(7))?,
            l8: C2f::load(256, 256, 1, true, m(8))?,
            l9: Sppf::load(256, 256, m(9))?,
            l12: C2f::load(256 + 128, 128, 1, false, m(12))?,
            l15: C2f::load(128 + 64, 64, 1, false, m(15))?,
            l16: conv_bn(64, 64, 3, 2, m(16))?,
            l18: C2f::load(64 + 128, 128, 1, false, m(18))?,
            l19: conv_bn(128, 128, 3, 2, m(19))?,
            l21: C2f::load(128 + 256, 256, 1, false, m(21))?,
            l22: Detect::load([64, 128, 256], m(22))?,
        })
    }
}

impl Module for YoloV8 {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // Backbone
        let x = self.l1.forward(&self.l0.forward(x)?)?;
        let x = self.l3.forward(&self.l2.forward(&x)?)?;
        let p3 = self.l4.forward(&x)?;
        let p4 = self.l6.forward(&self.l5.forward(&p3)?)?;
        let x = self.l8.forward(&self.l7.forward(&p4)?)?;
        let p5 = self.l9.forward(&x)?;

        // Neck
        let x = Tensor::cat(&[&upsample2(&p5)?, &p4], 1)?;
        let n4 = self.l12.forward(&x)?;
        let x = Tensor::cat(&[&upsample2(&n4)?, &p3], 1)?;
        let out_small = self.l15.forward(&x)?;

        let x = Tensor::cat(&[&self.l16.forward(&out_small)?, &n4], 1)?;
        let out_medium = self.l18.forward(&x)?;
        let x = Tensor::cat(&[&self.l19.forward(&out_medium)?, &p5], 1)?;
        let out_large = self.l21.forward(&x)?;

        // Head
        self.l22.forward([&out_small, &out_medium, &out_large])
    }
}

fn upsample2(x: &Tensor) -> Result<Tensor> {
    let (_, _, h, w) = x.dims4()?;
    x.upsample_nearest2d(2 * h, 2 * w)
}
