// Chapter 6, sections 6.1.1 and 6.1.3: the convolution kernels.
//
// These are the only device code in the chapter.
//
//   Conv2DBasicKernel   listing 6.1   direct two-dimensional convolution, one
//                                     thread per output. Neighbors outside the
//                                     image are skipped, which is zero padding.
//   ConvLayerKernel<R>  listing 6.3   one convolution layer over an input region
//                                     already padded by R cells on every side:
//                                     the sum over input channels, the bias and
//                                     the ReLU. One grid slice per output
//                                     channel. R is a template parameter, so the
//                                     host compiles one version per radius and
//                                     looks it up by name, ConvLayerKernel<1>.
//
// image_convolution.py (listing 6.2) launches Conv2DBasicKernel, and cnn.py
// (listing 6.4) launches ConvLayerKernel.

extern "C" __global__ void Conv2DBasicKernel(
    const float *X, const float *F, float *Y, int m, int n, int r
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m || col >= n) return;
    int fw = 2 * r + 1;
    float acc = 0.0f;
    for (int p = -r; p <= r; ++p) {
        for (int q = -r; q <= r; ++q) {
            int in_row = row + p, in_col = col + q;
            if (0 <= in_row && in_row < m && 0 <= in_col && in_col < n)
                acc += X[in_row * n + in_col] * F[(p + r) * fw + q + r];
        }
    }
    Y[row * n + col] = acc;
}

template <int R>
__global__ void ConvLayerKernel(
    const float *X, const float *Wt, const float *bias, float *Y,
    int C, int m, int n
) {
    constexpr int FW = 2 * R + 1;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int k = blockIdx.z;
    if (row >= m || col >= n) return;
    int in_m = m + 2 * R, in_n = n + 2 * R;
    float acc = bias[k];
    for (int c = 0; c < C; ++c) {
        const float *xc = X + c * in_m * in_n;
        const float *wc = Wt + (k * C + c) * FW * FW;
        for (int p = 0; p < FW; ++p)
            for (int q = 0; q < FW; ++q)
                acc += xc[(row + p) * in_n + col + q] * wc[p * FW + q];
    }
    Y[(k * m + row) * n + col] = fmaxf(acc, 0.0f);
}
