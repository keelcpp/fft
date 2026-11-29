#pragma once

#include "keel/arena.h"
#include "keel/array.h"
#include "keel/complex.h"
#include "keel/result.h"

#define KEEL_FFT_HAS_ARENA_EXEC 1
#define KEEL_FFT_HAS_2D 1

namespace keel::fft {

enum class FftDirection : i8 {
    Forward = -1,
    Inverse = 1,
};

enum class FftNormalization : u8 {
    None = 0,
    Backward,
    Ortho,
};

enum class FftStorageOrder : u8 {
    ColMajor = 0,
    RowMajor = 1,
};

enum class FftAlgorithm : u8 {
    Trivial = 0,
    Stockham = 1,
    Bluestein = 2,
};

namespace detail {

[[nodiscard]] constexpr usize sat_mul(usize a, usize b) noexcept {
    if (a == 0 || b == 0) return 0;
    if (a > Limits<usize>::kMax / b) return Limits<usize>::kMax;
    return a * b;
}

template <typename T>
constexpr void reverse_slice(MutArrayRef<T> s) noexcept {
    usize lo = 0;
    usize hi = s.size();
    while (lo + 1 < hi) {
        --hi;
        const T tmp = s[lo];
        s[lo] = s[hi];
        s[hi] = tmp;
        ++lo;
    }
}

template <typename T>
constexpr void rotate_left_inplace(MutArrayRef<T> buf, usize pivot) noexcept {
    const usize n = buf.size();
    if (n <= 1 || pivot == 0 || pivot >= n) return;
    reverse_slice(MutArrayRef<T>(buf.data(), pivot));
    reverse_slice(MutArrayRef<T>(buf.data() + pivot, n - pivot));
    reverse_slice(buf);
}

template <typename T>
constexpr void swap_blocks(T* a, T* b, usize len) noexcept {
    for (usize i = 0; i < len; ++i) {
        const T tmp = a[i];
        a[i] = b[i];
        b[i] = tmp;
    }
}

template <typename T>
constexpr void reverse_blocks(T* base, usize block_count, usize block_len) noexcept {
    usize lo = 0;
    usize hi = block_count;
    while (lo + 1 < hi) {
        --hi;
        swap_blocks(base + lo * block_len, base + hi * block_len, block_len);
        ++lo;
    }
}

template <typename T>
constexpr void rotate_blocks_left_inplace(T* base, usize block_count, usize pivot_block, usize block_len) noexcept {
    if (block_count <= 1 || pivot_block == 0 || pivot_block >= block_count || block_len == 0) return;
    reverse_blocks(base, pivot_block, block_len);
    reverse_blocks(base + pivot_block * block_len, block_count - pivot_block, block_len);
    reverse_blocks(base, block_count, block_len);
}

} // namespace detail

// Half-spectrum complex bin count for an N-point real-to-complex transform (`rfft`).
[[nodiscard]] constexpr usize rfft_spectrum_len(usize n) noexcept {
    return n / 2 + 1;
}

// Total complex element count for a 2-D `rfft_2d` / `irfft_2d` buffer:
// - `ColMajor`: `(rows / 2 + 1) * cols` (contiguous `rows` axis is compressed)
// - `RowMajor`: `rows * (cols / 2 + 1)` (contiguous `cols` axis is compressed)
[[nodiscard]] constexpr usize rfft_2d_complex_count(usize rows, usize cols, FftStorageOrder order) noexcept {
    if (rows == 0 || cols == 0) return 0;
    return (order == FftStorageOrder::ColMajor)
               ? detail::sat_mul(rows / 2 + 1, cols)
               : detail::sat_mul(rows, cols / 2 + 1);
}

// General strided batch layout for transforming N-D tensors along an arbitrary axis in a single call.
// For each outer index `o` in `[0, outer_count)` and inner index `i` in `[0, inner_count)`:
//   src_base = o * outer_src_step + i * inner_step
//   dst_base = o * outer_dst_step + i * inner_step
//   src_elem(k) = src[src_base + k * elem_stride]             for k in [0, input_len)
//   dst_elem(k) = dst[dst_base + k * effective_dst_stride()]  for k in [0, out_len)
struct FftBatchLayout {
    usize input_len = 0;
    usize fft_len = 0;
    usize elem_stride = 1;
    usize dst_elem_stride = 0;
    usize inner_count = 1;
    usize inner_step = 1;
    usize outer_count = 1;
    usize outer_src_step = 0;
    usize outer_dst_step = 0;

    [[nodiscard]] constexpr usize effective_fft_len() const noexcept {
        return (fft_len > 0) ? fft_len : input_len;
    }

    [[nodiscard]] constexpr usize effective_dst_stride() const noexcept {
        return (dst_elem_stride > 0) ? dst_elem_stride : elem_stride;
    }

    // Contiguous batch of `batch_count` 1-D signals, each of length `in_len`.
    [[nodiscard]] static constexpr FftBatchLayout contiguous(
        usize batch_count, usize in_len, usize target_fft_len = 0, usize dst_slice_len = 0) noexcept {
        const usize n = (target_fft_len > 0) ? target_fft_len : in_len;
        const usize out_step = (dst_slice_len > 0) ? dst_slice_len : n;
        return FftBatchLayout{
            .input_len = in_len,
            .fft_len = n,
            .elem_stride = 1,
            .dst_elem_stride = 1,
            .inner_count = 1,
            .inner_step = 1,
            .outer_count = batch_count,
            .outer_src_step = in_len,
            .outer_dst_step = out_step,
        };
    }

    // Column-major N-D tensor with shape `dims` transforming along `axis` (0-indexed).
    // Pass `dst_axis_len = actual_fft_len / 2 + 1` when building a layout for `rfft_batch`.
    [[nodiscard]] static constexpr FftBatchLayout from_col_major(
        ArrayRef<usize> dims, usize axis, usize target_fft_len = 0, usize dst_axis_len = 0) noexcept {
        KEEL_ASSERT(axis < dims.size());
        usize inner = 1;
        for (usize d = 0; d < axis; ++d) {
            inner = detail::sat_mul(inner, dims[d]);
        }
        usize outer = 1;
        for (usize d = axis + 1; d < dims.size(); ++d) {
            outer = detail::sat_mul(outer, dims[d]);
        }
        const usize in_len = dims[axis];
        const usize n = (target_fft_len > 0) ? target_fft_len : in_len;
        const usize out_len = (dst_axis_len > 0) ? dst_axis_len : n;
        if (inner == 1) {
            return FftBatchLayout{
                .input_len = in_len,
                .fft_len = n,
                .elem_stride = 1,
                .dst_elem_stride = 1,
                .inner_count = 1,
                .inner_step = 1,
                .outer_count = outer,
                .outer_src_step = in_len,
                .outer_dst_step = out_len,
            };
        }
        return FftBatchLayout{
            .input_len = in_len,
            .fft_len = n,
            .elem_stride = inner,
            .dst_elem_stride = inner,
            .inner_count = inner,
            .inner_step = 1,
            .outer_count = outer,
            .outer_src_step = detail::sat_mul(inner, in_len),
            .outer_dst_step = detail::sat_mul(inner, out_len),
        };
    }

    // Row-major N-D tensor with shape `dims` transforming along `axis` (0-indexed).
    [[nodiscard]] static constexpr FftBatchLayout from_row_major(
        ArrayRef<usize> dims, usize axis, usize target_fft_len = 0, usize dst_axis_len = 0) noexcept {
        KEEL_ASSERT(axis < dims.size());
        usize outer = 1;
        for (usize d = 0; d < axis; ++d) {
            outer = detail::sat_mul(outer, dims[d]);
        }
        usize inner = 1;
        for (usize d = axis + 1; d < dims.size(); ++d) {
            inner = detail::sat_mul(inner, dims[d]);
        }
        const usize in_len = dims[axis];
        const usize n = (target_fft_len > 0) ? target_fft_len : in_len;
        const usize out_len = (dst_axis_len > 0) ? dst_axis_len : n;
        if (inner == 1) {
            return FftBatchLayout{
                .input_len = in_len,
                .fft_len = n,
                .elem_stride = 1,
                .dst_elem_stride = 1,
                .inner_count = 1,
                .inner_step = 1,
                .outer_count = outer,
                .outer_src_step = in_len,
                .outer_dst_step = out_len,
            };
        }
        return FftBatchLayout{
            .input_len = in_len,
            .fft_len = n,
            .elem_stride = inner,
            .dst_elem_stride = inner,
            .inner_count = inner,
            .inner_step = 1,
            .outer_count = outer,
            .outer_src_step = detail::sat_mul(inner, in_len),
            .outer_dst_step = detail::sat_mul(inner, out_len),
        };
    }
};

// Reusable 1-D FFT plan templated on scalar precision `T` (`f64` or `f32`).
// - Smooth `{2, 3, 5}` sizes (including all powers of two `2^k`) use a self-sorting SIMD Stockham
//   mixed-radix `{2, 3, 4, 5, 8}` SoA pipeline with pre-packed per-stage twiddles and fused AoS<->SoA entry/exit.
// - Arbitrary prime / rough composite sizes use Bluestein's exact `u64`-phase chirp-z convolution.
// - All even sizes (`n % 2 == 0`) accelerate `rfft` / `irfft` via a half-size `n/2` complex plan + SIMD twist.
// - Standard `exec*` calls borrow workspace from `keel::get_scratch()`; real-time audio callers can pass an
//   explicit pre-allocated `Arena& scratch` (`scratch_bytes()` gives the exact upper bound) for zero TLS/OS activity.
template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
class FftPlan1DT {
public:
    using Real = T;
    using ComplexType = Complex<T>;

    struct Impl;

    FftPlan1DT() noexcept = default;
    FftPlan1DT(const FftPlan1DT&) = delete;
    FftPlan1DT& operator=(const FftPlan1DT&) = delete;

    FftPlan1DT(FftPlan1DT&& other) noexcept
        : m_impl(other.m_impl), m_alloc(other.m_alloc) {
        other.m_impl = nullptr;
        other.m_alloc = nullptr;
    }

    FftPlan1DT& operator=(FftPlan1DT&& other) noexcept {
        if (this != &other) {
            destroy();
            m_impl = other.m_impl;
            m_alloc = other.m_alloc;
            other.m_impl = nullptr;
            other.m_alloc = nullptr;
        }
        return *this;
    }

    ~FftPlan1DT() noexcept { destroy(); }

    // Creates a plan for transform length `n` (`1 <= n <= 2^30`).
    [[nodiscard]] static Result<FftPlan1DT> create(usize n, Allocator* alloc = nullptr);

    [[nodiscard]] FftPlan1DT clone(Allocator* alloc = nullptr) const;

    [[nodiscard]] usize size() const noexcept;
    [[nodiscard]] bool empty() const noexcept { return m_impl == nullptr; }
    [[nodiscard]] bool is_power_of_two() const noexcept;
    [[nodiscard]] bool is_smooth() const noexcept;
    [[nodiscard]] FftAlgorithm algorithm() const noexcept;
    [[nodiscard]] usize scratch_bytes() const noexcept;
    [[nodiscard]] Allocator* allocator() const noexcept { return m_alloc; }

    // --- 1-D Transforms (Thread-Local Scratch via keel::get_scratch) ---

    void exec_inplace(MutArrayRef<ComplexType> buf,
                      FftDirection dir = FftDirection::Forward,
                      FftNormalization norm = FftNormalization::Backward) const noexcept;

    void exec(ArrayRef<ComplexType> src,
              MutArrayRef<ComplexType> dst,
              FftDirection dir = FftDirection::Forward,
              FftNormalization norm = FftNormalization::Backward) const noexcept;

    void exec_rfft(ArrayRef<Real> real_src,
                   MutArrayRef<ComplexType> half_spectrum_dst,
                   FftNormalization norm = FftNormalization::Backward) const noexcept;

    void exec_real_to_complex(ArrayRef<Real> real_src,
                              MutArrayRef<ComplexType> full_dst,
                              FftNormalization norm = FftNormalization::Backward) const noexcept;

    void exec_irfft(ArrayRef<ComplexType> half_spectrum_src,
                    MutArrayRef<Real> real_dst,
                    FftNormalization norm = FftNormalization::Backward) const noexcept;

    void exec_symmetric_ifft(ArrayRef<ComplexType> src,
                             MutArrayRef<Real> real_dst,
                             FftNormalization norm = FftNormalization::Backward) const noexcept;

    // --- 1-D Transforms (Explicit Real-Time Arena Scratch, Zero Allocations) ---

    void exec_inplace(MutArrayRef<ComplexType> buf,
                      FftDirection dir,
                      FftNormalization norm,
                      Arena& scratch) const noexcept;

    void exec(ArrayRef<ComplexType> src,
              MutArrayRef<ComplexType> dst,
              FftDirection dir,
              FftNormalization norm,
              Arena& scratch) const noexcept;

    void exec_rfft(ArrayRef<Real> real_src,
                   MutArrayRef<ComplexType> half_spectrum_dst,
                   FftNormalization norm,
                   Arena& scratch) const noexcept;

    void exec_real_to_complex(ArrayRef<Real> real_src,
                              MutArrayRef<ComplexType> full_dst,
                              FftNormalization norm,
                              Arena& scratch) const noexcept;

    void exec_irfft(ArrayRef<ComplexType> half_spectrum_src,
                    MutArrayRef<Real> real_dst,
                    FftNormalization norm,
                    Arena& scratch) const noexcept;

    void exec_symmetric_ifft(ArrayRef<ComplexType> src,
                             MutArrayRef<Real> real_dst,
                             FftNormalization norm,
                             Arena& scratch) const noexcept;

    // --- Batched / Strided Transforms ---

    void exec_batch(ArrayRef<ComplexType> src,
                    MutArrayRef<ComplexType> dst,
                    const FftBatchLayout& layout,
                    FftDirection dir = FftDirection::Forward,
                    FftNormalization norm = FftNormalization::Backward) const noexcept;

    void exec_batch(ArrayRef<ComplexType> src,
                    MutArrayRef<ComplexType> dst,
                    const FftBatchLayout& layout,
                    FftDirection dir,
                    FftNormalization norm,
                    Arena& scratch) const noexcept;

    void exec_batch_real(ArrayRef<Real> src,
                         MutArrayRef<ComplexType> dst,
                         const FftBatchLayout& layout,
                         FftNormalization norm = FftNormalization::Backward) const noexcept;

    void exec_batch_real(ArrayRef<Real> src,
                         MutArrayRef<ComplexType> dst,
                         const FftBatchLayout& layout,
                         FftNormalization norm,
                         Arena& scratch) const noexcept;

    void exec_batch_rfft(ArrayRef<Real> src,
                         MutArrayRef<ComplexType> half_dst,
                         const FftBatchLayout& layout,
                         FftNormalization norm = FftNormalization::Backward) const noexcept;

    void exec_batch_rfft(ArrayRef<Real> src,
                         MutArrayRef<ComplexType> half_dst,
                         const FftBatchLayout& layout,
                         FftNormalization norm,
                         Arena& scratch) const noexcept;

    void exec_batch_irfft(ArrayRef<ComplexType> half_src,
                          MutArrayRef<Real> dst,
                          const FftBatchLayout& layout,
                          FftNormalization norm = FftNormalization::Backward) const noexcept;

    void exec_batch_irfft(ArrayRef<ComplexType> half_src,
                          MutArrayRef<Real> dst,
                          const FftBatchLayout& layout,
                          FftNormalization norm,
                          Arena& scratch) const noexcept;

    void exec_batch_symmetric_ifft(ArrayRef<ComplexType> src,
                                   MutArrayRef<Real> dst,
                                   const FftBatchLayout& layout,
                                   FftNormalization norm = FftNormalization::Backward) const noexcept;

    void exec_batch_symmetric_ifft(ArrayRef<ComplexType> src,
                                   MutArrayRef<Real> dst,
                                   const FftBatchLayout& layout,
                                   FftNormalization norm,
                                   Arena& scratch) const noexcept;

    [[nodiscard]] const Impl* raw_impl() const noexcept { return m_impl; }

private:
    explicit FftPlan1DT(Impl* impl, Allocator* alloc) noexcept : m_impl(impl), m_alloc(alloc) {}
    void destroy() noexcept;

    Impl* m_impl = nullptr;
    Allocator* m_alloc = nullptr;
};

extern template class FftPlan1DT<f64>;
extern template class FftPlan1DT<f32>;

using FftPlan1D = FftPlan1DT<f64>;
using FftPlan1DF32 = FftPlan1DT<f32>;

static_assert(IsNothrowMoveConstructible<FftPlan1D> && IsNothrowDestructible<FftPlan1D>);
static_assert(IsNothrowMoveConstructible<FftPlan1DF32> && IsNothrowDestructible<FftPlan1DF32>);

// ============================================================================
// High-Level Stateless / Bounded-LRU Thread-Cached 1-D Transforms (f64 & f32)
// ============================================================================

void fft_1d_inplace(MutArrayRef<c64> buf, FftNormalization norm = FftNormalization::Backward) noexcept;
void ifft_1d_inplace(MutArrayRef<c64> buf, FftNormalization norm = FftNormalization::Backward) noexcept;

void fft_1d(ArrayRef<c64> src, MutArrayRef<c64> dst,
            FftNormalization norm = FftNormalization::Backward) noexcept;
void ifft_1d(ArrayRef<c64> src, MutArrayRef<c64> dst,
             FftNormalization norm = FftNormalization::Backward) noexcept;

void fft_1d_real(ArrayRef<f64> src, MutArrayRef<c64> dst,
                 FftNormalization norm = FftNormalization::Backward) noexcept;
void rfft_1d(ArrayRef<f64> src, MutArrayRef<c64> half_dst,
             FftNormalization norm = FftNormalization::Backward) noexcept;
void irfft_1d(ArrayRef<c64> half_src, MutArrayRef<f64> dst, usize n,
              FftNormalization norm = FftNormalization::Backward) noexcept;
inline void irfft_1d(ArrayRef<c64> half_src, MutArrayRef<f64> dst,
                     FftNormalization norm = FftNormalization::Backward) noexcept {
    irfft_1d(half_src, dst, dst.size(), norm);
}
void ifft_1d_symmetric(ArrayRef<c64> src, MutArrayRef<f64> dst,
                       FftNormalization norm = FftNormalization::Backward) noexcept;

void fft_1d_inplace(MutArrayRef<c32> buf, FftNormalization norm = FftNormalization::Backward) noexcept;
void ifft_1d_inplace(MutArrayRef<c32> buf, FftNormalization norm = FftNormalization::Backward) noexcept;

void fft_1d(ArrayRef<c32> src, MutArrayRef<c32> dst,
            FftNormalization norm = FftNormalization::Backward) noexcept;
void ifft_1d(ArrayRef<c32> src, MutArrayRef<c32> dst,
             FftNormalization norm = FftNormalization::Backward) noexcept;

void fft_1d_real(ArrayRef<f32> src, MutArrayRef<c32> dst,
                 FftNormalization norm = FftNormalization::Backward) noexcept;
void rfft_1d(ArrayRef<f32> src, MutArrayRef<c32> half_dst,
             FftNormalization norm = FftNormalization::Backward) noexcept;
void irfft_1d(ArrayRef<c32> half_src, MutArrayRef<f32> dst, usize n,
              FftNormalization norm = FftNormalization::Backward) noexcept;
inline void irfft_1d(ArrayRef<c32> half_src, MutArrayRef<f32> dst,
                     FftNormalization norm = FftNormalization::Backward) noexcept {
    irfft_1d(half_src, dst, dst.size(), norm);
}
void ifft_1d_symmetric(ArrayRef<c32> src, MutArrayRef<f32> dst,
                       FftNormalization norm = FftNormalization::Backward) noexcept;

// ============================================================================
// High-Level Batched / Strided Multi-Dimensional Transforms (f64 & f32)
// ============================================================================

void fft_batch(ArrayRef<c64> src, MutArrayRef<c64> dst, const FftBatchLayout& layout,
               FftDirection dir = FftDirection::Forward,
               FftNormalization norm = FftNormalization::Backward) noexcept;
inline void ifft_batch(ArrayRef<c64> src, MutArrayRef<c64> dst, const FftBatchLayout& layout,
                       FftNormalization norm = FftNormalization::Backward) noexcept {
    fft_batch(src, dst, layout, FftDirection::Inverse, norm);
}

void fft_batch_real(ArrayRef<f64> src, MutArrayRef<c64> dst, const FftBatchLayout& layout,
                    FftNormalization norm = FftNormalization::Backward) noexcept;
void rfft_batch(ArrayRef<f64> src, MutArrayRef<c64> half_dst, const FftBatchLayout& layout,
                FftNormalization norm = FftNormalization::Backward) noexcept;
void irfft_batch(ArrayRef<c64> half_src, MutArrayRef<f64> dst, const FftBatchLayout& layout,
                 FftNormalization norm = FftNormalization::Backward) noexcept;
void ifft_batch_symmetric(ArrayRef<c64> src, MutArrayRef<f64> dst, const FftBatchLayout& layout,
                          FftNormalization norm = FftNormalization::Backward) noexcept;

void fft_batch(ArrayRef<c32> src, MutArrayRef<c32> dst, const FftBatchLayout& layout,
               FftDirection dir = FftDirection::Forward,
               FftNormalization norm = FftNormalization::Backward) noexcept;
inline void ifft_batch(ArrayRef<c32> src, MutArrayRef<c32> dst, const FftBatchLayout& layout,
                       FftNormalization norm = FftNormalization::Backward) noexcept {
    fft_batch(src, dst, layout, FftDirection::Inverse, norm);
}

void fft_batch_real(ArrayRef<f32> src, MutArrayRef<c32> dst, const FftBatchLayout& layout,
                    FftNormalization norm = FftNormalization::Backward) noexcept;
void rfft_batch(ArrayRef<f32> src, MutArrayRef<c32> half_dst, const FftBatchLayout& layout,
                FftNormalization norm = FftNormalization::Backward) noexcept;
void irfft_batch(ArrayRef<c32> half_src, MutArrayRef<f32> dst, const FftBatchLayout& layout,
                 FftNormalization norm = FftNormalization::Backward) noexcept;
void ifft_batch_symmetric(ArrayRef<c32> src, MutArrayRef<f32> dst, const FftBatchLayout& layout,
                          FftNormalization norm = FftNormalization::Backward) noexcept;

// ============================================================================
// High-Level 2-D Transforms (Explicit FftStorageOrder, f64 & f32)
// ============================================================================

void fft_2d(ArrayRef<c64> src, MutArrayRef<c64> dst, usize rows, usize cols,
            FftStorageOrder order,
            FftDirection dir = FftDirection::Forward,
            FftNormalization norm = FftNormalization::Backward) noexcept;
void fft_2d(ArrayRef<c64> src, MutArrayRef<c64> dst, usize rows, usize cols,
            FftStorageOrder order, FftDirection dir, FftNormalization norm, Arena& scratch) noexcept;

inline void ifft_2d(ArrayRef<c64> src, MutArrayRef<c64> dst, usize rows, usize cols,
                    FftStorageOrder order,
                    FftNormalization norm = FftNormalization::Backward) noexcept {
    fft_2d(src, dst, rows, cols, order, FftDirection::Inverse, norm);
}
inline void ifft_2d(ArrayRef<c64> src, MutArrayRef<c64> dst, usize rows, usize cols,
                    FftStorageOrder order, FftNormalization norm, Arena& scratch) noexcept {
    fft_2d(src, dst, rows, cols, order, FftDirection::Inverse, norm, scratch);
}
inline void fft_2d_inplace(MutArrayRef<c64> buf, usize rows, usize cols,
                           FftStorageOrder order,
                           FftNormalization norm = FftNormalization::Backward) noexcept {
    fft_2d(buf, buf, rows, cols, order, FftDirection::Forward, norm);
}
inline void ifft_2d_inplace(MutArrayRef<c64> buf, usize rows, usize cols,
                            FftStorageOrder order,
                            FftNormalization norm = FftNormalization::Backward) noexcept {
    fft_2d(buf, buf, rows, cols, order, FftDirection::Inverse, norm);
}

void rfft_2d(ArrayRef<f64> src, MutArrayRef<c64> half_dst, usize rows, usize cols,
             FftStorageOrder order,
             FftNormalization norm = FftNormalization::Backward) noexcept;
void rfft_2d(ArrayRef<f64> src, MutArrayRef<c64> half_dst, usize rows, usize cols,
             FftStorageOrder order, FftNormalization norm, Arena& scratch) noexcept;

void irfft_2d(ArrayRef<c64> half_src, MutArrayRef<f64> dst, usize rows, usize cols,
              FftStorageOrder order,
              FftNormalization norm = FftNormalization::Backward) noexcept;
void irfft_2d(ArrayRef<c64> half_src, MutArrayRef<f64> dst, usize rows, usize cols,
              FftStorageOrder order, FftNormalization norm, Arena& scratch) noexcept;

void fft_2d(ArrayRef<c32> src, MutArrayRef<c32> dst, usize rows, usize cols,
            FftStorageOrder order,
            FftDirection dir = FftDirection::Forward,
            FftNormalization norm = FftNormalization::Backward) noexcept;
void fft_2d(ArrayRef<c32> src, MutArrayRef<c32> dst, usize rows, usize cols,
            FftStorageOrder order, FftDirection dir, FftNormalization norm, Arena& scratch) noexcept;

inline void ifft_2d(ArrayRef<c32> src, MutArrayRef<c32> dst, usize rows, usize cols,
                    FftStorageOrder order,
                    FftNormalization norm = FftNormalization::Backward) noexcept {
    fft_2d(src, dst, rows, cols, order, FftDirection::Inverse, norm);
}
inline void ifft_2d(ArrayRef<c32> src, MutArrayRef<c32> dst, usize rows, usize cols,
                    FftStorageOrder order, FftNormalization norm, Arena& scratch) noexcept {
    fft_2d(src, dst, rows, cols, order, FftDirection::Inverse, norm, scratch);
}
inline void fft_2d_inplace(MutArrayRef<c32> buf, usize rows, usize cols,
                           FftStorageOrder order,
                           FftNormalization norm = FftNormalization::Backward) noexcept {
    fft_2d(buf, buf, rows, cols, order, FftDirection::Forward, norm);
}
inline void ifft_2d_inplace(MutArrayRef<c32> buf, usize rows, usize cols,
                            FftStorageOrder order,
                            FftNormalization norm = FftNormalization::Backward) noexcept {
    fft_2d(buf, buf, rows, cols, order, FftDirection::Inverse, norm);
}

void rfft_2d(ArrayRef<f32> src, MutArrayRef<c32> half_dst, usize rows, usize cols,
             FftStorageOrder order,
             FftNormalization norm = FftNormalization::Backward) noexcept;
void rfft_2d(ArrayRef<f32> src, MutArrayRef<c32> half_dst, usize rows, usize cols,
             FftStorageOrder order, FftNormalization norm, Arena& scratch) noexcept;

void irfft_2d(ArrayRef<c32> half_src, MutArrayRef<f32> dst, usize rows, usize cols,
              FftStorageOrder order,
              FftNormalization norm = FftNormalization::Backward) noexcept;
void irfft_2d(ArrayRef<c32> half_src, MutArrayRef<f32> dst, usize rows, usize cols,
              FftStorageOrder order, FftNormalization norm, Arena& scratch) noexcept;

// ============================================================================
// Low-Level Power-of-2 Kernel Entry Points (SIMD & Portable)
// ============================================================================

namespace fft_kernels {

void fill_twiddles_f64(MutArrayRef<c64> w, usize n, FftDirection dir = FftDirection::Forward) noexcept;
void fill_twiddles_f32(MutArrayRef<c32> w, usize n, FftDirection dir = FftDirection::Forward) noexcept;

void fft_radix2_inplace(c64* buf, usize n, const c64* w_fwd) noexcept;
void fft_radix2_inplace(c32* buf, usize n, const c32* w_fwd) noexcept;

void fft_radix4_inplace(c64* buf, usize n, const c64* w_fwd) noexcept;
void fft_radix4_inplace(c32* buf, usize n, const c32* w_fwd) noexcept;

void fft_stockham_inplace(c64* buf, usize n, const c64* w_fwd) noexcept;
void fft_stockham_inplace(c32* buf, usize n, const c32* w_fwd) noexcept;

void fft_radix2_soa_inplace(c64* buf, usize n, const c64* w_fwd) noexcept;
void fft_radix2_soa_inplace(c32* buf, usize n, const c32* w_fwd) noexcept;

void fft_radix4_soa_inplace(c64* buf, usize n, const c64* w_fwd) noexcept;
void fft_radix4_soa_inplace(c32* buf, usize n, const c32* w_fwd) noexcept;

void fft_soa_stages_inplace(f64* re, f64* im, usize n, const c64* w_fwd) noexcept;
void fft_soa_stages_inplace(f32* re, f32* im, usize n, const c32* w_fwd) noexcept;

} // namespace fft_kernels

using fft_kernels::fft_radix2_inplace;
using fft_kernels::fft_radix2_soa_inplace;
using fft_kernels::fft_radix4_inplace;
using fft_kernels::fft_radix4_soa_inplace;
using fft_kernels::fft_soa_stages_inplace;
using fft_kernels::fft_stockham_inplace;
using fft_kernels::fill_twiddles_f32;
using fft_kernels::fill_twiddles_f64;

// ============================================================================
// Spectrum Shift Helpers (DC <-> Center, 1-D & 2-D, In-Place Safe)
// ============================================================================

template <typename T>
constexpr void fftshift_1d_inplace(MutArrayRef<T> buf) noexcept {
    const usize n = buf.size();
    if (n <= 1) return;
    detail::rotate_left_inplace(buf, (n + 1) / 2);
}

template <typename T>
constexpr void ifftshift_1d_inplace(MutArrayRef<T> buf) noexcept {
    const usize n = buf.size();
    if (n <= 1) return;
    detail::rotate_left_inplace(buf, n / 2);
}

template <typename T>
constexpr void fftshift_1d(ArrayRef<T> src, MutArrayRef<T> dst) noexcept {
    const usize n = src.size();
    KEEL_ASSERT(dst.size() == n);
    if (n == 0) return;
    if (src.data() == dst.data()) {
        fftshift_1d_inplace(dst);
        return;
    }
    KEEL_ASSERT(dst.data() + n <= src.data() || src.data() + n <= dst.data());
    const usize pivot = (n + 1) / 2;
    const usize tail = n - pivot;
    for (usize i = 0; i < tail; ++i) {
        dst[i] = src[pivot + i];
    }
    for (usize i = 0; i < pivot; ++i) {
        dst[tail + i] = src[i];
    }
}

template <typename T>
constexpr void ifftshift_1d(ArrayRef<T> src, MutArrayRef<T> dst) noexcept {
    const usize n = src.size();
    KEEL_ASSERT(dst.size() == n);
    if (n == 0) return;
    if (src.data() == dst.data()) {
        ifftshift_1d_inplace(dst);
        return;
    }
    KEEL_ASSERT(dst.data() + n <= src.data() || src.data() + n <= dst.data());
    const usize pivot = n / 2;
    const usize tail = n - pivot;
    for (usize i = 0; i < tail; ++i) {
        dst[i] = src[pivot + i];
    }
    for (usize i = 0; i < pivot; ++i) {
        dst[tail + i] = src[i];
    }
}

template <typename T>
constexpr void fftshift_2d_inplace(MutArrayRef<T> buf, usize rows, usize cols, FftStorageOrder order) noexcept {
    KEEL_ASSERT(buf.size() == detail::sat_mul(rows, cols));
    if (rows == 0 || cols == 0) return;
    const usize pr = (rows + 1) / 2;
    const usize pc = (cols + 1) / 2;
    if (order == FftStorageOrder::ColMajor) {
        if (rows > 1) {
            for (usize c = 0; c < cols; ++c) {
                detail::rotate_left_inplace(MutArrayRef<T>(buf.data() + c * rows, rows), pr);
            }
        }
        detail::rotate_blocks_left_inplace(buf.data(), cols, pc, rows);
    } else {
        if (cols > 1) {
            for (usize r = 0; r < rows; ++r) {
                detail::rotate_left_inplace(MutArrayRef<T>(buf.data() + r * cols, cols), pc);
            }
        }
        detail::rotate_blocks_left_inplace(buf.data(), rows, pr, cols);
    }
}

template <typename T>
constexpr void ifftshift_2d_inplace(MutArrayRef<T> buf, usize rows, usize cols, FftStorageOrder order) noexcept {
    KEEL_ASSERT(buf.size() == detail::sat_mul(rows, cols));
    if (rows == 0 || cols == 0) return;
    const usize pr = rows / 2;
    const usize pc = cols / 2;
    if (order == FftStorageOrder::ColMajor) {
        if (rows > 1) {
            for (usize c = 0; c < cols; ++c) {
                detail::rotate_left_inplace(MutArrayRef<T>(buf.data() + c * rows, rows), pr);
            }
        }
        detail::rotate_blocks_left_inplace(buf.data(), cols, pc, rows);
    } else {
        if (cols > 1) {
            for (usize r = 0; r < rows; ++r) {
                detail::rotate_left_inplace(MutArrayRef<T>(buf.data() + r * cols, cols), pc);
            }
        }
        detail::rotate_blocks_left_inplace(buf.data(), rows, pr, cols);
    }
}

template <typename T>
constexpr void fftshift_2d(ArrayRef<T> src, MutArrayRef<T> dst, usize rows, usize cols, FftStorageOrder order) noexcept {
    const usize total = detail::sat_mul(rows, cols);
    KEEL_ASSERT(src.size() == total && dst.size() == total);
    if (total == 0) return;
    if (src.data() == dst.data()) {
        fftshift_2d_inplace(dst, rows, cols, order);
        return;
    }
    KEEL_ASSERT(dst.data() + total <= src.data() || src.data() + total <= dst.data());
    const usize pr = (rows + 1) / 2;
    const usize pc = (cols + 1) / 2;
    if (order == FftStorageOrder::ColMajor) {
        for (usize c = 0; c < cols; ++c) {
            const usize src_c = (c + pc < cols) ? (c + pc) : (c + pc - cols);
            fftshift_1d(ArrayRef<T>(src.data() + src_c * rows, rows),
                        MutArrayRef<T>(dst.data() + c * rows, rows));
        }
    } else {
        for (usize r = 0; r < rows; ++r) {
            const usize src_r = (r + pr < rows) ? (r + pr) : (r + pr - rows);
            fftshift_1d(ArrayRef<T>(src.data() + src_r * cols, cols),
                        MutArrayRef<T>(dst.data() + r * cols, cols));
        }
    }
}

template <typename T>
constexpr void ifftshift_2d(ArrayRef<T> src, MutArrayRef<T> dst, usize rows, usize cols, FftStorageOrder order) noexcept {
    const usize total = detail::sat_mul(rows, cols);
    KEEL_ASSERT(src.size() == total && dst.size() == total);
    if (total == 0) return;
    if (src.data() == dst.data()) {
        ifftshift_2d_inplace(dst, rows, cols, order);
        return;
    }
    KEEL_ASSERT(dst.data() + total <= src.data() || src.data() + total <= dst.data());
    const usize pr = rows / 2;
    const usize pc = cols / 2;
    if (order == FftStorageOrder::ColMajor) {
        for (usize c = 0; c < cols; ++c) {
            const usize src_c = (c + pc < cols) ? (c + pc) : (c + pc - cols);
            ifftshift_1d(ArrayRef<T>(src.data() + src_c * rows, rows),
                         MutArrayRef<T>(dst.data() + c * rows, rows));
        }
    } else {
        for (usize r = 0; r < rows; ++r) {
            const usize src_r = (r + pr < rows) ? (r + pr) : (r + pr - rows);
            ifftshift_1d(ArrayRef<T>(src.data() + src_r * cols, cols),
                         MutArrayRef<T>(dst.data() + r * cols, cols));
        }
    }
}

} // namespace keel::fft
