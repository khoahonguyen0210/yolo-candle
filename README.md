# yolo-candle

YOLOv8 inference in pure Rust with [Candle](https://github.com/huggingface/candle), then sped up on the GPU with custom CUDA kernels. Reference implementation for correctness and speed: [ultralytics/inference](https://github.com/ultralytics/inference) (ONNX Runtime).

## Setup

```bash
pip install ultralytics safetensors
python scripts/convert_weights.py yolov8n.pt   # -> weights/yolov8n.safetensors

cargo run --release -- image.jpg                  # CPU
CUDA_COMPUTE_CAP=120 cargo run --release --features cuda -- image.jpg  # GPU (RTX 50xx = compute 12.0)
```

## Roadmap

1. [x] Project, weight conversion, letterbox preprocessing (`src/preprocess.rs`)
2. [x] Full YOLOv8n forward pass (`src/model.rs`)
3. [x] Decode + NMS, draw boxes (`src/postprocess.rs`, `src/main.rs`)
4. [x] Verify: on the same 640x640 input, outputs match Ultralytics exactly
5. [x] Run on CUDA
6. [x] Profile with Nsight Systems (`nsys`)
7. [x] Fold BatchNorm into conv weights at load time
8. [x] Custom CUDA kernels via Candle `CustomOp` (`src/kernels.cu`, `src/cuda_ops.rs`):
   - fused letterbox: bilinear resize + pad + /255 + HWC->CHW in one kernel
   - fused Conv2d + bias + SiLU as an implicit GEMM (no im2col buffer)
9. [x] Benchmark
10. [ ] Next: GPU postprocessing, conv tiles for small channel counts, Tensor Cores (TF32/FP16)

## Benchmark

YOLOv8n, `assets/bus.jpg` (810x1080) letterboxed to 640x640, RTX 5070 Laptop, WSL2 Ubuntu. Median latency in ms after warm-up.

| Backend                      | Preprocess | Inference | Postprocess | Total |
| ---------------------------- | ---------- | --------- | ----------- | ----- |
| Ultralytics (PyTorch) CPU    | 0.9        | 17.0      | 0.5         | 18.4  |
| Ultralytics (PyTorch) CUDA   | 0.8        | 3.5       | 0.6         | 4.9   |
| ONNX Runtime CPU             | 2.4        | 25.6      | 0.2         | 28.2  |
| ONNX Runtime CUDA            | 2.7        | 5.6       | 0.2         | 8.5   |
| Candle CPU                   | 11.5       | 256.1     | 2.0         | 269.6 |
| Candle CUDA                  | 7.9        | 16.2      | 1.3         | 25.4  |
| Candle CUDA + BN folding     | 6.6        | 11.0      | 1.2         | 18.8  |
| Candle CUDA + custom kernels | 0.5        | 6.2       | 1.2         | 7.9   |

- Ultralytics: `scripts/bench_ultralytics.py` (PyTorch from `https://download.pytorch.org/whl/cu130`), `rect=False`, median of 15 runs after 5 warm-up runs.
- ONNX Runtime: the reference Rust CLI, `ultralytics-inference predict --model yolov8n.onnx --source assets/bus.jpg --rect false --device cpu|cuda:0`, median of 5 (CPU) / 10 (CUDA) runs. Its inference time includes copying the input to the GPU and the output back; Candle's does not.
- ONNX Runtime alone, `session.run` median of 100 runs (`scripts/bench_ort.py`): 16.6-20.1 ms CPU, 3.6-4.2 ms CUDA across runs.
- Candle: `cargo run --release [--features cuda] -- assets/bus.jpg [--cpu]`, median of 5 (CPU) / 10 (CUDA) runs. BN folding also brings Candle CPU inference to 167.9 ms.
