#pragma once

// Opt-in zero-copy `std::span<std::complex<T>>` overloads for `keel::fft` (builds on `keel/interop_std.h`).

#include "keel/fft.h"
#include "keel/interop_std.h"

namespace keel::fft {

[[nodiscard]] inline Error fft_1d_inplace(std::span<std::complex<f64>> buf,
                                          FftNormalization norm = FftNormalization::Backward,
                                          Allocator* alloc = nullptr) {
    return fft_1d_inplace(as_mut_complex_ref(buf), norm, alloc);
}

[[nodiscard]] inline Error ifft_1d_inplace(std::span<std::complex<f64>> buf,
                                           FftNormalization norm = FftNormalization::Backward,
                                           Allocator* alloc = nullptr) {
    return ifft_1d_inplace(as_mut_complex_ref(buf), norm, alloc);
}

[[nodiscard]] inline Error fft_1d(std::span<const std::complex<f64>> src, FftNormalization norm,
                                  std::span<std::complex<f64>> dst, Allocator* alloc = nullptr) {
    return fft_1d(as_complex_ref(src), norm, as_mut_complex_ref(dst), alloc);
}

[[nodiscard]] inline Error fft_1d(std::span<const std::complex<f64>> src,
                                  std::span<std::complex<f64>> dst, Allocator* alloc = nullptr) {
    return fft_1d(as_complex_ref(src), FftNormalization::Backward, as_mut_complex_ref(dst), alloc);
}

[[nodiscard]] inline Error ifft_1d(std::span<const std::complex<f64>> src, FftNormalization norm,
                                   std::span<std::complex<f64>> dst, Allocator* alloc = nullptr) {
    return ifft_1d(as_complex_ref(src), norm, as_mut_complex_ref(dst), alloc);
}

[[nodiscard]] inline Error ifft_1d(std::span<const std::complex<f64>> src,
                                   std::span<std::complex<f64>> dst, Allocator* alloc = nullptr) {
    return ifft_1d(as_complex_ref(src), FftNormalization::Backward, as_mut_complex_ref(dst), alloc);
}

[[nodiscard]] inline Error fft_1d_inplace(std::span<std::complex<f32>> buf,
                                          FftNormalization norm = FftNormalization::Backward,
                                          Allocator* alloc = nullptr) {
    return fft_1d_inplace(as_mut_complex_ref(buf), norm, alloc);
}

[[nodiscard]] inline Error ifft_1d_inplace(std::span<std::complex<f32>> buf,
                                           FftNormalization norm = FftNormalization::Backward,
                                           Allocator* alloc = nullptr) {
    return ifft_1d_inplace(as_mut_complex_ref(buf), norm, alloc);
}

[[nodiscard]] inline Error fft_1d(std::span<const std::complex<f32>> src, FftNormalization norm,
                                  std::span<std::complex<f32>> dst, Allocator* alloc = nullptr) {
    return fft_1d(as_complex_ref(src), norm, as_mut_complex_ref(dst), alloc);
}

[[nodiscard]] inline Error fft_1d(std::span<const std::complex<f32>> src,
                                  std::span<std::complex<f32>> dst, Allocator* alloc = nullptr) {
    return fft_1d(as_complex_ref(src), FftNormalization::Backward, as_mut_complex_ref(dst), alloc);
}

[[nodiscard]] inline Error ifft_1d(std::span<const std::complex<f32>> src, FftNormalization norm,
                                   std::span<std::complex<f32>> dst, Allocator* alloc = nullptr) {
    return ifft_1d(as_complex_ref(src), norm, as_mut_complex_ref(dst), alloc);
}

[[nodiscard]] inline Error ifft_1d(std::span<const std::complex<f32>> src,
                                   std::span<std::complex<f32>> dst, Allocator* alloc = nullptr) {
    return ifft_1d(as_complex_ref(src), FftNormalization::Backward, as_mut_complex_ref(dst), alloc);
}

} // namespace keel::fft
