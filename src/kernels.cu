// Preprocess: [H, W, 3] u8 -> [1, 3, size, size] f32 (resize + pad + /255 + HWC -> CHW)
extern "C" __global__ void letterbox(
    const unsigned char* __restrict__ src, int src_w, int src_h,
    float* __restrict__ dst, int size, int new_w, int new_h, int pad_x, int pad_y)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= size || y >= size) return;

    int rx = x - pad_x;
    int ry = y - pad_y;
    float rgb[3];
    if (rx < 0 || ry < 0 || rx >= new_w || ry >= new_h) {
        rgb[0] = rgb[1] = rgb[2] = 114.0f / 255.0f;
    } else {
        float fx = fminf(fmaxf((rx + 0.5f) * src_w / new_w - 0.5f, 0.0f), src_w - 1.0f);
        float fy = fminf(fmaxf((ry + 0.5f) * src_h / new_h - 0.5f, 0.0f), src_h - 1.0f);
        int x0 = (int)fx, y0 = (int)fy;
        int x1 = min(x0 + 1, src_w - 1), y1 = min(y0 + 1, src_h - 1);
        float dx = fx - x0, dy = fy - y0;
        const unsigned char* p00 = src + (y0 * src_w + x0) * 3;
        const unsigned char* p01 = src + (y0 * src_w + x1) * 3;
        const unsigned char* p10 = src + (y1 * src_w + x0) * 3;
        const unsigned char* p11 = src + (y1 * src_w + x1) * 3;
        for (int c = 0; c < 3; ++c) {
            float top = (1.0f - dx) * p00[c] + dx * p01[c];
            float bottom = (1.0f - dx) * p10[c] + dx * p11[c];
            rgb[c] = ((1.0f - dy) * top + dy * bottom) / 255.0f;
        }
    }
    int hw = size * size, i = y * size + x;
    dst[i] = rgb[0];
    dst[hw + i] = rgb[1];
    dst[2 * hw + i] = rgb[2];
}

// Conv2d + bias + SiLU in one kernel (implicit GEMM, no im2col)
// Tile = BM output channels x BN pixels; 256 threads, each computes 4x4 outputs
#define BK 16

template <int BM, int BN>
__device__ __forceinline__ void conv_tile(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ bias,
    float* __restrict__ out,
    int c_in, int h, int wd, int c_out, int oh, int ow, int k, int stride, int pad, int silu)
{
    __shared__ __align__(16) float As[BK][BM];
    __shared__ __align__(16) float Bs[BK][BN];

    const int K = c_in * k * k;
    const int P = oh * ow;
    const int kk2 = k * k;
    const int co0 = blockIdx.y * BM;
    const int p0 = blockIdx.x * BN;
    const float* xn = x + (size_t)blockIdx.z * c_in * h * wd;
    const int tid = threadIdx.x;
    const int tx = tid % (BN / 4), ty = tid / (BN / 4);

    const int a_k = tid % BK;
    const int b_p = tid % BN;
    const int p = p0 + b_p;
    const bool p_ok = p < P;
    const int iy0 = (p / ow) * stride - pad;
    const int ix0 = (p % ow) * stride - pad;

    float acc[4][4] = {};
    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int m = tid / BK; m < BM; m += 256 / BK) {
            int co = co0 + m, kg = k0 + a_k;
            As[a_k][m] = (co < c_out && kg < K) ? w[(size_t)co * K + kg] : 0.0f;
        }
        for (int kk = tid / BN; kk < BK; kk += 256 / BN) {
            int kg = k0 + kk;
            float v = 0.0f;
            if (p_ok && kg < K) {
                int ci = kg, iy = iy0, ix = ix0;
                if (k != 1) {
                    ci = kg / kk2;
                    int r = kg - ci * kk2, ky = r / k;
                    iy += ky;
                    ix += r - ky * k;
                }
                if (iy >= 0 && iy < h && ix >= 0 && ix < wd) v = xn[((size_t)ci * h + iy) * wd + ix];
            }
            Bs[kk][b_p] = v;
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            float4 a = *reinterpret_cast<const float4*>(&As[kk][ty * 4]);
            float4 b = *reinterpret_cast<const float4*>(&Bs[kk][tx * 4]);
            float av[4] = {a.x, a.y, a.z, a.w};
            float bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] += av[i] * bv[j];
        }
        __syncthreads();
    }

    float* outn = out + (size_t)blockIdx.z * c_out * P;
    for (int i = 0; i < 4; ++i) {
        int co = co0 + ty * 4 + i;
        if (co >= c_out) continue;
        float b = bias[co];
        for (int j = 0; j < 4; ++j) {
            int p = p0 + tx * 4 + j;
            if (p >= P) continue;
            float v = acc[i][j] + b;
            if (silu) v = v / (1.0f + expf(-v));
            outn[(size_t)co * P + p] = v;
        }
    }
}

#define CONV_KERNEL(BM, BN)                                                                        \
    extern "C" __global__ void __launch_bounds__(256) conv2d_bias_silu_##BM(                       \
        const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ bias,  \
        float* __restrict__ out,                                                                   \
        int c_in, int h, int wd, int c_out, int oh, int ow, int k, int stride, int pad, int silu)  \
    {                                                                                              \
        conv_tile<BM, BN>(x, w, bias, out, c_in, h, wd, c_out, oh, ow, k, stride, pad, silu);      \
    }

CONV_KERNEL(64, 64)
CONV_KERNEL(32, 128)
CONV_KERNEL(16, 256)

// Postprocess: keep anchors whose best class score >= conf; out[0] = count, then rows of (cx, cy, w, h, score, class)
extern "C" __global__ void filter_candidates(
    const float* __restrict__ preds, int n, int num_classes, float conf, float* __restrict__ out)
{
    int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= n) return;
    float best = preds[4 * n + a];
    int cls = 0;
    for (int c = 1; c < num_classes; ++c) {
        float s = preds[(4 + c) * n + a];
        if (s >= best) {
            best = s;
            cls = c;
        }
    }
    if (best < conf) return;
    float* row = out + 1 + 6 * (int)atomicAdd(&out[0], 1.0f);
    for (int k = 0; k < 4; ++k) row[k] = preds[k * n + a];
    row[4] = best;
    row[5] = (float)cls;
}
