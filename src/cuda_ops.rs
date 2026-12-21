use std::sync::OnceLock;

use candle_core::cuda::cudarc::driver::{CudaView, LaunchConfig, PushKernelArg};
use candle_core::cuda::cudarc::nvrtc::compile_ptx;
use candle_core::cuda::{CudaDType, WrapErr};
use candle_core::{CpuStorage, CudaStorage, CustomOp1, CustomOp3, Layout, Result, Shape, bail};

use crate::preprocess::Letterbox;

const MODULE: &str = "yolo_kernels";

fn ptx() -> Result<&'static str> {
    static PTX: OnceLock<String> = OnceLock::new();
    if let Some(ptx) = PTX.get() {
        return Ok(ptx);
    }
    let ptx = compile_ptx(include_str!("kernels.cu")).map_err(|e| candle_core::Error::Msg(format!("{e:?}")))?;
    Ok(PTX.get_or_init(|| ptx.to_src()))
}

fn contiguous<'a, T: CudaDType>(storage: &'a CudaStorage, layout: &Layout) -> Result<CudaView<'a, T>> {
    match layout.contiguous_offsets() {
        Some((start, end)) => Ok(storage.as_cuda_slice::<T>()?.slice(start..end)),
        None => bail!("custom kernels need contiguous inputs"),
    }
}

pub struct LetterboxOp {
    pub size: usize,
    pub lb: Letterbox,
}

impl CustomOp1 for LetterboxOp {
    fn name(&self) -> &'static str {
        "letterbox"
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        bail!("letterbox kernel is CUDA only")
    }

    fn cuda_fwd(&self, storage: &CudaStorage, layout: &Layout) -> Result<(CudaStorage, Shape)> {
        let (src_h, src_w, _) = layout.shape().dims3()?;
        let src = contiguous::<u8>(storage, layout)?;
        let dev = &storage.device;
        let func = dev.get_or_load_custom_func("letterbox", MODULE, ptx()?)?;
        let out = unsafe { dev.alloc::<f32>(3 * self.size * self.size)? };

        let (src_w, src_h, size) = (src_w as i32, src_h as i32, self.size as i32);
        let (new_w, new_h) = (self.lb.new_w as i32, self.lb.new_h as i32);
        let (pad_x, pad_y) = (self.lb.pad_x as i32, self.lb.pad_y as i32);
        let blocks = self.size.div_ceil(16) as u32;
        let cfg = LaunchConfig { grid_dim: (blocks, blocks, 1), block_dim: (16, 16, 1), shared_mem_bytes: 0 };
        let mut builder = func.builder();
        builder.arg(&src).arg(&src_w).arg(&src_h).arg(&out).arg(&size);
        builder.arg(&new_w).arg(&new_h).arg(&pad_x).arg(&pad_y);
        unsafe { builder.launch(cfg) }.w()?;
        Ok((CudaStorage::wrap_cuda_slice(out, dev.clone()), Shape::from((1, 3, self.size, self.size))))
    }
}

pub struct FilterOp {
    pub conf: f32,
}

impl CustomOp1 for FilterOp {
    fn name(&self) -> &'static str {
        "filter_candidates"
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        bail!("filter kernel is CUDA only")
    }

    fn cuda_fwd(&self, storage: &CudaStorage, layout: &Layout) -> Result<(CudaStorage, Shape)> {
        let (rows, n) = layout.shape().dims2()?;
        let preds = contiguous::<f32>(storage, layout)?;
        let dev = &storage.device;
        let func = dev.get_or_load_custom_func("filter_candidates", MODULE, ptx()?)?;
        let out = dev.alloc_zeros::<f32>(1 + 6 * n)?;

        let (n_i, classes) = (n as i32, rows as i32 - 4);
        let mut builder = func.builder();
        builder.arg(&preds).arg(&n_i).arg(&classes).arg(&self.conf).arg(&out);
        unsafe { builder.launch(LaunchConfig::for_num_elems(n as u32)) }.w()?;
        Ok((CudaStorage::wrap_cuda_slice(out, dev.clone()), Shape::from(1 + 6 * n)))
    }
}

pub struct ConvOp {
    pub stride: usize,
    pub padding: usize,
    pub silu: bool,
}

impl CustomOp3 for ConvOp {
    fn name(&self) -> &'static str {
        "conv2d_bias_silu"
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        bail!("conv kernel is CUDA only")
    }

    fn cuda_fwd(
        &self,
        xs: &CudaStorage,
        xl: &Layout,
        ws: &CudaStorage,
        wl: &Layout,
        bs: &CudaStorage,
        bl: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let (n, c_in, h, w) = xl.shape().dims4()?;
        let (c_out, _, k, _) = wl.shape().dims4()?;
        let oh = (h + 2 * self.padding - k) / self.stride + 1;
        let ow = (w + 2 * self.padding - k) / self.stride + 1;
        let (x, weight, bias) = (contiguous::<f32>(xs, xl)?, contiguous::<f32>(ws, wl)?, contiguous::<f32>(bs, bl)?);

        let dev = &xs.device;
        // Tile height = output channels per block: smaller tiles only for layers with few channels
        let bm = [16, 32].into_iter().find(|&bm| c_out <= bm).unwrap_or(64);
        let func = dev.get_or_load_custom_func(&format!("conv2d_bias_silu_{bm}"), MODULE, ptx()?)?;
        let out = unsafe { dev.alloc::<f32>(n * c_out * oh * ow)? };

        let cfg = LaunchConfig {
            grid_dim: ((oh * ow).div_ceil(4096 / bm) as u32, c_out.div_ceil(bm) as u32, n as u32),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let ints = [c_in, h, w, c_out, oh, ow, k, self.stride, self.padding, usize::from(self.silu)].map(|v| v as i32);
        let mut builder = func.builder();
        builder.arg(&x).arg(&weight).arg(&bias).arg(&out);
        for v in &ints {
            builder.arg(v);
        }
        unsafe { builder.launch(cfg) }.w()?;
        Ok((CudaStorage::wrap_cuda_slice(out, dev.clone()), Shape::from((n, c_out, oh, ow))))
    }
}
