#include "fft_internal.h"

#include "keel/lru_cache.h"
#include "keel/thread_pool.h"

#include <new>

namespace keel::fft {

using detail::effective_fft_threads;
using detail::kMaxCachedFftLen;
using detail::populate_linear_twiddles;
using detail::split_range;

// ============================================================================
// Reusable Orthonormal 1-D DCT Plans (`DctPlan1DT<T>`) & `dct_1d` / `idct_1d`
// ============================================================================

namespace {

[[nodiscard]] constexpr bool is_valid_dct_kind(DctKind kind) noexcept {
    return kind == DctKind::Type1 || kind == DctKind::Type2 ||
           kind == DctKind::Type3 || kind == DctKind::Type4;
}

} // namespace

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
struct DctPlan1DT<T>::Impl {
    Allocator* alloc = nullptr;
    usize n = 0;
    DctKind kind = DctKind::Type2;
    FftPlan1DT<T> fft_plan;
    Array<T> tw1_re;
    Array<T> tw1_im;
    Array<T> tw2_re;
    Array<T> tw2_im;
    usize max_scratch_bytes = 0;

    explicit Impl(Allocator* a) noexcept
        : alloc(a), tw1_re(a), tw1_im(a), tw2_re(a), tw2_im(a) {}

    [[nodiscard]] Error exec_type1(ArrayRef<T> src, MutArrayRef<T> dst, Arena& scratch) const noexcept {
        const usize m = 2 * (n - 1);
        ArenaTemp temp = scratch.begin_temp();
        T* v = scratch.try_alloc_array<T>(m, 64);
        Complex<T>* vh = scratch.try_alloc_array<Complex<T>>(n, 64);
        if (!v || !vh) return ErrorCode::Overflow;

        const T s_end_in = as<T>(keel::kSqrt2);
        v[0] = src[0] * s_end_in;
        v[n - 1] = src[n - 1] * s_end_in;
        for (usize j = 1; j + 1 < n; ++j) {
            const T xj = src[j];
            v[j] = xj;
            v[m - j] = xj;
        }

        Error err = fft_plan.exec_rfft(ArrayRef<T>(v, m), FftNormalization::None,
                                       MutArrayRef<Complex<T>>(vh, n), scratch);
        if (err.is_err()) return err;

        const f64 s_mid_d = keel::sqrt(0.5 / as<f64>(n - 1));
        const T s_mid = as<T>(s_mid_d);
        const T s_end_out = as<T>(s_mid_d / keel::kSqrt2);
        dst[0] = vh[0].re * s_end_out;
        for (usize k = 1; k + 1 < n; ++k) {
            dst[k] = vh[k].re * s_mid;
        }
        dst[n - 1] = vh[n - 1].re * s_end_out;
        return Error::ok();
    }

    [[nodiscard]] Error exec_type2_core(ArrayRef<T> src, MutArrayRef<T> dst, Arena& scratch) const noexcept {
        const usize half_bins = n / 2 + 1;
        ArenaTemp temp = scratch.begin_temp();
        T* v = scratch.try_alloc_array<T>(n, 64);
        Complex<T>* vh = scratch.try_alloc_array<Complex<T>>(half_bins, 64);
        if (!v || !vh) return ErrorCode::Overflow;

        const usize even_cnt = (n + 1) >> 1;
        const usize odd_cnt = n >> 1;
        for (usize j = 0; j < even_cnt; ++j) {
            v[j] = src[2 * j];
        }
        for (usize j = 0; j < odd_cnt; ++j) {
            v[n - 1 - j] = src[2 * j + 1];
        }

        Error err = fft_plan.exec_rfft(ArrayRef<T>(v, n), FftNormalization::None,
                                       MutArrayRef<Complex<T>>(vh, half_bins), scratch);
        if (err.is_err()) return err;

        const T s0 = as<T>(1.0 / keel::sqrt(as<f64>(n)));
        const T s = as<T>(keel::sqrt(2.0 / as<f64>(n)));
        dst[0] = vh[0].re * s0;
        const usize pairs = (n - 1) >> 1;
        const T* c_arr = tw1_re.data();
        const T* s_arr = tw1_im.data();
        for (usize k = 1; k <= pairs; ++k) {
            const T ck = c_arr[k];
            const T sk = s_arr[k];
            const T vr = vh[k].re;
            const T vi = vh[k].im;
            const T zr = vr * ck + vi * sk;
            const T zi = vi * ck - vr * sk;
            dst[k] = zr * s;
            dst[n - k] = -zi * s;
        }
        if ((n & 1) == 0) {
            const usize mid = n >> 1;
            dst[mid] = vh[mid].re * s0;
        }
        return Error::ok();
    }

    [[nodiscard]] Error exec_type3_core(ArrayRef<T> src, MutArrayRef<T> dst, Arena& scratch) const noexcept {
        const usize half_bins = n / 2 + 1;
        ArenaTemp temp = scratch.begin_temp();
        Complex<T>* vh = scratch.try_alloc_array<Complex<T>>(half_bins, 64);
        T* v = scratch.try_alloc_array<T>(n, 64);
        if (!vh || !v) return ErrorCode::Overflow;

        const T s0 = as<T>(keel::sqrt(as<f64>(n)));
        const T s = as<T>(keel::sqrt(as<f64>(n) * 0.5));
        vh[0] = Complex<T>(src[0] * s0, T(0));
        const usize pairs = (n - 1) >> 1;
        const T* c_arr = tw1_re.data();
        const T* s_arr = tw1_im.data();
        for (usize k = 1; k <= pairs; ++k) {
            const T a = src[k] * s;
            const T b = -src[n - k] * s;
            const T ck = c_arr[k];
            const T sk = s_arr[k];
            vh[k] = Complex<T>(a * ck - b * sk, a * sk + b * ck);
        }
        if ((n & 1) == 0) {
            const usize mid = n >> 1;
            vh[mid] = Complex<T>(src[mid] * s0, T(0));
        }

        Error err = fft_plan.exec_irfft(ArrayRef<Complex<T>>(vh, half_bins), FftNormalization::Backward,
                                        MutArrayRef<T>(v, n), scratch);
        if (err.is_err()) return err;

        const usize even_cnt = (n + 1) >> 1;
        const usize odd_cnt = n >> 1;
        for (usize j = 0; j < even_cnt; ++j) {
            dst[2 * j] = v[j];
        }
        for (usize j = 0; j < odd_cnt; ++j) {
            dst[2 * j + 1] = v[n - 1 - j];
        }
        return Error::ok();
    }

    [[nodiscard]] Error exec_type4_core(ArrayRef<T> src, MutArrayRef<T> dst, Arena& scratch) const noexcept {
        ArenaTemp temp = scratch.begin_temp();
        const T* pr = tw1_re.data();
        const T* pi = tw1_im.data();
        const T* qr = tw2_re.data();
        const T* qi = tw2_im.data();

        if ((n & 1) == 0) {
            const usize m_len = n >> 1;
            Complex<T>* u = scratch.try_alloc_array<Complex<T>>(m_len, 64);
            if (!u) return ErrorCode::Overflow;
            for (usize m = 0; m < m_len; ++m) {
                const T xr = src[2 * m];
                const T xi = src[n - 1 - 2 * m];
                u[m] = Complex<T>(xr * pr[m] - xi * pi[m], xr * pi[m] + xi * pr[m]);
            }
            Error err = fft_plan.exec_inplace(MutArrayRef<Complex<T>>(u, m_len),
                                              FftDirection::Forward, FftNormalization::None, scratch);
            if (err.is_err()) return err;
            for (usize r = 0; r < m_len; ++r) {
                const T ur = u[r].re;
                const T ui = u[r].im;
                dst[2 * r] = ur * qr[r] - ui * qi[r];
                dst[n - 1 - 2 * r] = -(ur * qi[r] + ui * qr[r]);
            }
            return Error::ok();
        }

        Complex<T>* u = scratch.try_alloc_array<Complex<T>>(n, 64);
        if (!u) return ErrorCode::Overflow;
        for (usize j = 0; j < n; ++j) {
            const T xj = src[j];
            u[j] = Complex<T>(xj * pr[j], xj * pi[j]);
        }
        Error err = fft_plan.exec_inplace(MutArrayRef<Complex<T>>(u, n),
                                          FftDirection::Forward, FftNormalization::None, scratch);
        if (err.is_err()) return err;

        const usize even_cnt = (n + 1) >> 1;
        const usize odd_cnt = n >> 1;
        for (usize r = 0; r < even_cnt; ++r) {
            dst[2 * r] = u[r].re * qr[r] - u[r].im * qi[r];
        }
        for (usize m = 0; m < odd_cnt; ++m) {
            const usize r = n - 1 - m;
            dst[2 * m + 1] = -(u[r].re * qr[r] - u[r].im * qi[r]);
        }
        return Error::ok();
    }
};

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
void DctPlan1DT<T>::destroy() noexcept {
    if (m_impl != nullptr) {
        m_impl->~Impl();
        m_alloc->free_bytes(m_impl, sizeof(Impl), alignof(Impl));
        m_impl = nullptr;
        m_alloc = nullptr;
    }
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Result<DctPlan1DT<T>> DctPlan1DT<T>::create(usize n, DctKind kind, Allocator* alloc) {
    if (n == 0 || !is_valid_dct_kind(kind)) {
        return ErrorCode::InvalidArgument;
    }
    if (kind == DctKind::Type1) {
        if (n > detail::kMaxFftLen / 2 + 1) return ErrorCode::InvalidArgument;
    } else if (n > detail::kMaxFftLen) {
        return ErrorCode::InvalidArgument;
    }

    Allocator* actual_alloc = alloc ? alloc : default_allocator();
    void* mem = actual_alloc->try_alloc_bytes(sizeof(Impl), alignof(Impl));
    if (!mem) return ErrorCode::Overflow;
    Impl* impl = ::new (mem) Impl(actual_alloc);
    impl->n = n;
    impl->kind = kind;

    if (n == 1) {
        impl->max_scratch_bytes = 64;
        return DctPlan1DT<T>(impl, actual_alloc);
    }

    if (kind == DctKind::Type1) {
        const usize m = 2 * (n - 1);
        Result<FftPlan1DT<T>> fp = FftPlan1DT<T>::create(m, actual_alloc);
        if (fp.is_err()) {
            impl->~Impl();
            actual_alloc->free_bytes(impl, sizeof(Impl), alignof(Impl));
            return fp.error();
        }
        impl->fft_plan = keel::move(fp).value();
        impl->max_scratch_bytes = m * sizeof(T) + n * sizeof(Complex<T>) + impl->fft_plan.scratch_bytes() + 512;
    } else if (kind == DctKind::Type2 || kind == DctKind::Type3) {
        Result<FftPlan1DT<T>> fp = FftPlan1DT<T>::create(n, actual_alloc);
        if (fp.is_err()) {
            impl->~Impl();
            actual_alloc->free_bytes(impl, sizeof(Impl), alignof(Impl));
            return fp.error();
        }
        impl->fft_plan = keel::move(fp).value();
        const usize tw_len = (n >> 1) + 1;
        impl->tw1_re.resize(tw_len);
        impl->tw1_im.resize(tw_len);
        populate_linear_twiddles<T>(impl->tw1_re.data(), impl->tw1_im.data(),
                                    tw_len, kPi / (2.0 * as<f64>(n)));
        impl->max_scratch_bytes = n * sizeof(T) + (n / 2 + 1) * sizeof(Complex<T>) +
                                  impl->fft_plan.scratch_bytes() + 512;
    } else {
        const usize m_len = ((n & 1) == 0) ? (n >> 1) : n;
        Result<FftPlan1DT<T>> fp = FftPlan1DT<T>::create(m_len, actual_alloc);
        if (fp.is_err()) {
            impl->~Impl();
            actual_alloc->free_bytes(impl, sizeof(Impl), alignof(Impl));
            return fp.error();
        }
        impl->fft_plan = keel::move(fp).value();
        impl->tw1_re.resize(m_len);
        impl->tw1_im.resize(m_len);
        impl->tw2_re.resize(m_len);
        impl->tw2_im.resize(m_len);
        const f64 s = keel::sqrt(2.0 / as<f64>(n));
        if ((n & 1) == 0) {
            const f64 base_pre = kPi / (4.0 * as<f64>(n));
            const f64 base_post = kPi / as<f64>(n);
            for (usize m = 0; m < m_len; ++m) {
                const f64 ang_pre = base_pre * as<f64>(4 * m + 1);
                impl->tw1_re[m] = as<T>(keel::cos(ang_pre));
                impl->tw1_im[m] = as<T>(-keel::sin(ang_pre));
                const f64 ang_post = base_post * as<f64>(m);
                impl->tw2_re[m] = as<T>(s * keel::cos(ang_post));
                impl->tw2_im[m] = as<T>(-s * keel::sin(ang_post));
            }
        } else {
            const f64 base_pre = kPi / (4.0 * as<f64>(n));
            const f64 base_post = kPi / as<f64>(n);
            for (usize j = 0; j < n; ++j) {
                const f64 ang_pre = base_pre * as<f64>(2 * j + 1);
                impl->tw1_re[j] = as<T>(keel::cos(ang_pre));
                impl->tw1_im[j] = as<T>(-keel::sin(ang_pre));
                const f64 ang_post = base_post * as<f64>(j);
                impl->tw2_re[j] = as<T>(s * keel::cos(ang_post));
                impl->tw2_im[j] = as<T>(-s * keel::sin(ang_post));
            }
        }
        impl->max_scratch_bytes = m_len * sizeof(Complex<T>) + impl->fft_plan.scratch_bytes() + 512;
    }

    return DctPlan1DT<T>(impl, actual_alloc);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Result<DctPlan1DT<T>> DctPlan1DT<T>::clone(Allocator* alloc) const {
    if (!m_impl) return DctPlan1DT<T>();
    Allocator* actual_alloc = alloc ? alloc : m_alloc;
    return create(m_impl->n, m_impl->kind, actual_alloc);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
usize DctPlan1DT<T>::size() const noexcept { return m_impl ? m_impl->n : 0; }

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
DctKind DctPlan1DT<T>::kind() const noexcept { return m_impl ? m_impl->kind : DctKind::Type2; }

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
usize DctPlan1DT<T>::scratch_bytes() const noexcept { return m_impl ? m_impl->max_scratch_bytes : 0; }

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error DctPlan1DT<T>::exec_forward(ArrayRef<Real> src, MutArrayRef<Real> dst,
                                  Arena& scratch) const noexcept {
    if (!m_impl || src.size() != m_impl->n || dst.size() != m_impl->n) {
        return ErrorCode::InvalidArgument;
    }
    if (src.data() != dst.data() && !detail::ranges_disjoint(src.data(), dst.data(), m_impl->n)) {
        return ErrorCode::InvalidArgument;
    }
    if (m_impl->n == 1) {
        dst[0] = src[0];
        return Error::ok();
    }
    switch (m_impl->kind) {
        case DctKind::Type1: return m_impl->exec_type1(src, dst, scratch);
        case DctKind::Type2: return m_impl->exec_type2_core(src, dst, scratch);
        case DctKind::Type3: return m_impl->exec_type3_core(src, dst, scratch);
        case DctKind::Type4: return m_impl->exec_type4_core(src, dst, scratch);
    }
    return ErrorCode::InvalidArgument;
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error DctPlan1DT<T>::exec_inverse(ArrayRef<Real> src, MutArrayRef<Real> dst,
                                  Arena& scratch) const noexcept {
    if (!m_impl || src.size() != m_impl->n || dst.size() != m_impl->n) {
        return ErrorCode::InvalidArgument;
    }
    if (src.data() != dst.data() && !detail::ranges_disjoint(src.data(), dst.data(), m_impl->n)) {
        return ErrorCode::InvalidArgument;
    }
    if (m_impl->n == 1) {
        dst[0] = src[0];
        return Error::ok();
    }
    switch (m_impl->kind) {
        case DctKind::Type1: return m_impl->exec_type1(src, dst, scratch);
        case DctKind::Type2: return m_impl->exec_type3_core(src, dst, scratch);
        case DctKind::Type3: return m_impl->exec_type2_core(src, dst, scratch);
        case DctKind::Type4: return m_impl->exec_type4_core(src, dst, scratch);
    }
    return ErrorCode::InvalidArgument;
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error DctPlan1DT<T>::exec_forward(ArrayRef<Real> src, MutArrayRef<Real> dst,
                                  Allocator* alloc) const {
    if (!m_impl) return ErrorCode::InvalidArgument;
    ArenaTemp temp = keel::get_scratch(alloc ? alloc : m_alloc);
    return exec_forward(src, dst, temp.arena());
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error DctPlan1DT<T>::exec_inverse(ArrayRef<Real> src, MutArrayRef<Real> dst,
                                  Allocator* alloc) const {
    if (!m_impl) return ErrorCode::InvalidArgument;
    ArenaTemp temp = keel::get_scratch(alloc ? alloc : m_alloc);
    return exec_inverse(src, dst, temp.arena());
}

template class DctPlan1DT<f64>;
template class DctPlan1DT<f32>;

namespace {

template <typename T, typename Fn>
[[nodiscard]] Error with_cached_dct_plan(usize n, DctKind kind, Allocator* alloc, Fn&& fn) {
    if (!is_valid_dct_kind(kind)) return ErrorCode::InvalidArgument;
    if (n > (kMaxCachedFftLen >> 1)) {
        KEEL_TRY_ASSIGN(DctPlan1DT<T> temp_plan, DctPlan1DT<T>::create(n, kind, alloc));
        return fn(temp_plan);
    }
    const u64 key = (as<u64>(n) << 3) | as<u64>(kind);
    thread_local LruCache<u64, DctPlan1DT<T>, 16> tl_dct_cache(detail::plan_cache_allocator());
    if (DctPlan1DT<T>* hit = tl_dct_cache.get(key)) {
        return fn(*hit);
    }
    KEEL_TRY_ASSIGN(DctPlan1DT<T> created, DctPlan1DT<T>::create(n, kind, detail::plan_cache_allocator()));
    DctPlan1DT<T>& stored = tl_dct_cache.put(key, keel::move(created));
    return fn(stored);
}

} // namespace

Error dct_1d(ArrayRef<f64> src, MutArrayRef<f64> dst, DctKind kind, Allocator* alloc) {
    if (src.empty() && dst.empty()) return is_valid_dct_kind(kind) ? Error::ok() : Error(ErrorCode::InvalidArgument);
    if (src.empty() || src.size() != dst.size()) return ErrorCode::InvalidArgument;
    return with_cached_dct_plan<f64>(src.size(), kind, alloc, [&](const DctPlan1D& p) {
        return p.exec_forward(src, dst, alloc);
    });
}

Error dct_1d(ArrayRef<f64> src, MutArrayRef<f64> dst, DctKind kind, Arena& scratch) {
    if (src.empty() && dst.empty()) return is_valid_dct_kind(kind) ? Error::ok() : Error(ErrorCode::InvalidArgument);
    if (src.empty() || src.size() != dst.size()) return ErrorCode::InvalidArgument;
    return with_cached_dct_plan<f64>(src.size(), kind, nullptr, [&](const DctPlan1D& p) {
        return p.exec_forward(src, dst, scratch);
    });
}

Error idct_1d(ArrayRef<f64> src, MutArrayRef<f64> dst, DctKind kind, Allocator* alloc) {
    if (src.empty() && dst.empty()) return is_valid_dct_kind(kind) ? Error::ok() : Error(ErrorCode::InvalidArgument);
    if (src.empty() || src.size() != dst.size()) return ErrorCode::InvalidArgument;
    return with_cached_dct_plan<f64>(src.size(), kind, alloc, [&](const DctPlan1D& p) {
        return p.exec_inverse(src, dst, alloc);
    });
}

Error idct_1d(ArrayRef<f64> src, MutArrayRef<f64> dst, DctKind kind, Arena& scratch) {
    if (src.empty() && dst.empty()) return is_valid_dct_kind(kind) ? Error::ok() : Error(ErrorCode::InvalidArgument);
    if (src.empty() || src.size() != dst.size()) return ErrorCode::InvalidArgument;
    return with_cached_dct_plan<f64>(src.size(), kind, nullptr, [&](const DctPlan1D& p) {
        return p.exec_inverse(src, dst, scratch);
    });
}

Error dct_1d(ArrayRef<f32> src, MutArrayRef<f32> dst, DctKind kind, Allocator* alloc) {
    if (src.empty() && dst.empty()) return is_valid_dct_kind(kind) ? Error::ok() : Error(ErrorCode::InvalidArgument);
    if (src.empty() || src.size() != dst.size()) return ErrorCode::InvalidArgument;
    return with_cached_dct_plan<f32>(src.size(), kind, alloc, [&](const DctPlan1DF32& p) {
        return p.exec_forward(src, dst, alloc);
    });
}

Error dct_1d(ArrayRef<f32> src, MutArrayRef<f32> dst, DctKind kind, Arena& scratch) {
    if (src.empty() && dst.empty()) return is_valid_dct_kind(kind) ? Error::ok() : Error(ErrorCode::InvalidArgument);
    if (src.empty() || src.size() != dst.size()) return ErrorCode::InvalidArgument;
    return with_cached_dct_plan<f32>(src.size(), kind, nullptr, [&](const DctPlan1DF32& p) {
        return p.exec_forward(src, dst, scratch);
    });
}

Error idct_1d(ArrayRef<f32> src, MutArrayRef<f32> dst, DctKind kind, Allocator* alloc) {
    if (src.empty() && dst.empty()) return is_valid_dct_kind(kind) ? Error::ok() : Error(ErrorCode::InvalidArgument);
    if (src.empty() || src.size() != dst.size()) return ErrorCode::InvalidArgument;
    return with_cached_dct_plan<f32>(src.size(), kind, alloc, [&](const DctPlan1DF32& p) {
        return p.exec_inverse(src, dst, alloc);
    });
}

Error idct_1d(ArrayRef<f32> src, MutArrayRef<f32> dst, DctKind kind, Arena& scratch) {
    if (src.empty() && dst.empty()) return is_valid_dct_kind(kind) ? Error::ok() : Error(ErrorCode::InvalidArgument);
    if (src.empty() || src.size() != dst.size()) return ErrorCode::InvalidArgument;
    return with_cached_dct_plan<f32>(src.size(), kind, nullptr, [&](const DctPlan1DF32& p) {
        return p.exec_inverse(src, dst, scratch);
    });
}

// ============================================================================
// Cache-Blocked SIMD 2-D Matrix Transpose (`transpose_2d` & `transpose_2d_inplace`)
// ============================================================================

namespace {

template <typename Elem>
inline void transpose_raw_dispatch(const Elem* src, usize src_ld,
                                   Elem* dst, usize dst_ld,
                                   usize rows, usize cols) noexcept {
    if constexpr (IsSame<Elem, f64> || IsSame<Elem, f32>) {
        detail::transpose_real(src, src_ld, dst, dst_ld, rows, cols);
    } else {
        detail::transpose_complex(src, src_ld, dst, dst_ld, rows, cols);
    }
}

template <typename Elem, IsMdLayout Layout>
[[nodiscard]] Error transpose_2d_impl(MdRef<Elem, 2, Layout> src,
                                      MutMdRef<Elem, 2, Layout> dst) noexcept {
    if (src.empty() && dst.empty()) return Error::ok();
    if (src.empty() || dst.empty() || dst.rows() != src.cols() || dst.cols() != src.rows()) {
        return ErrorCode::InvalidArgument;
    }
    const usize rows = src.rows();
    const usize cols = src.cols();
    const usize total = src.size();

    if (src.data() == dst.data()) {
        if (rows == 1 || cols == 1) return Error::ok();
        if (rows == cols) {
            detail::transpose_square_inplace(dst.data(), rows);
            return Error::ok();
        }
        return ErrorCode::InvalidArgument;
    }
    if (!detail::ranges_disjoint(src.data(), dst.data(), total)) {
        return ErrorCode::InvalidArgument;
    }

    // Canonical row-major view `[h x w] -> [w x h]`
    const usize h = IsSame<Layout, LayoutLeft> ? cols : rows;
    const usize w = IsSame<Layout, LayoutLeft> ? rows : cols;
    if (h == 1 || w == 1) {
        mem_copy(dst.data(), src.data(), total * sizeof(Elem));
        return Error::ok();
    }

#if defined(KEEL_FFT_WITH_THREADS)
    if (total * sizeof(Elem) >= 1024 * 1024 && h >= 64 && !keel::in_parallel_region()) {
        constexpr usize kBlkRows = 32;
        const usize num_blocks = (h + kBlkRows - 1) / kBlkRows;
        const u32 max_cap = (num_blocks < 65536) ? as<u32>(num_blocks) : 65536u;
        const u32 nt = effective_fft_threads(total, 131072, true, max_cap);
        if (nt > 1u) {
            keel::parallel_team(nt, [&](u32 tid, u32 actual_nt, TeamBarrier& /*barrier*/) noexcept {
                usize bb = 0, be = 0;
                split_range(num_blocks, tid, actual_nt, bb, be);
                if (bb < be) {
                    const usize r0 = bb * kBlkRows;
                    const usize r1 = (be * kBlkRows <= h) ? (be * kBlkRows) : h;
                    transpose_raw_dispatch(src.data() + r0 * w, w, dst.data() + r0, h, r1 - r0, w);
                }
            });
            return Error::ok();
        }
    }
#endif
    transpose_raw_dispatch(src.data(), w, dst.data(), h, h, w);
    return Error::ok();
}

template <typename Elem>
[[nodiscard]] Error transpose_2d_inplace_impl(MutArrayRef<Elem> data, usize rows, usize cols,
                                              bool col_major, Arena& scratch) noexcept {
    if (rows == 0 || cols == 0) {
        return data.empty() ? Error::ok() : Error(ErrorCode::InvalidArgument);
    }
    usize total = 0;
    if (!detail::checked_mul(rows, cols, total) || data.size() != total) {
        return ErrorCode::InvalidArgument;
    }
    if (rows == 1 || cols == 1) {
        return Error::ok();
    }
    if (rows == cols) {
        detail::transpose_square_inplace(data.data(), rows);
        return Error::ok();
    }

    const usize h = col_major ? cols : rows;
    const usize w = col_major ? rows : cols;
    const usize words = (total + 63) / 64;

    ArenaTemp temp = scratch.begin_temp();
    u64* visited = scratch.try_alloc_array<u64>(words, 64);
    if (!visited) {
        return ErrorCode::Overflow;
    }
    mem_zero(visited, words * sizeof(u64));

    Elem* ptr = data.data();
    const usize last = total - 1;
    for (usize start = 1; start < last; ++start) {
        const u64 start_mask = u64{1} << (start & 63);
        if ((visited[start >> 6] & start_mask) != 0u) {
            continue;
        }
        visited[start >> 6] |= start_mask;
        const usize first_src = (start % h) * w + (start / h);
        if (first_src == start) {
            continue;
        }
        const Elem saved = ptr[start];
        usize cur = start;
        usize nxt = first_src;
        while (nxt != start) {
            ptr[cur] = ptr[nxt];
            visited[nxt >> 6] |= (u64{1} << (nxt & 63));
            cur = nxt;
            nxt = (cur % h) * w + (cur / h);
        }
        ptr[cur] = saved;
    }
    return Error::ok();
}

template <typename Elem>
[[nodiscard]] Error transpose_2d_inplace_alloc_impl(MutArrayRef<Elem> data, usize rows, usize cols,
                                                    bool col_major, Allocator* alloc) {
    if (rows == 0 || cols == 0) {
        return data.empty() ? Error::ok() : Error(ErrorCode::InvalidArgument);
    }
    usize total = 0;
    if (!detail::checked_mul(rows, cols, total) || data.size() != total) {
        return ErrorCode::InvalidArgument;
    }
    if (rows == 1 || cols == 1) {
        return Error::ok();
    }
    if (rows == cols) {
        detail::transpose_square_inplace(data.data(), rows);
        return Error::ok();
    }
    ArenaTemp temp = keel::get_scratch(alloc);
    return transpose_2d_inplace_impl(data, rows, cols, col_major, temp.arena());
}

} // namespace

Error transpose_2d(MatRef<f64> src, MutMatRef<f64> dst) noexcept { return transpose_2d_impl(src, dst); }
Error transpose_2d(MatRef<f32> src, MutMatRef<f32> dst) noexcept { return transpose_2d_impl(src, dst); }
Error transpose_2d(MatRef<c64> src, MutMatRef<c64> dst) noexcept { return transpose_2d_impl(src, dst); }
Error transpose_2d(MatRef<c32> src, MutMatRef<c32> dst) noexcept { return transpose_2d_impl(src, dst); }

Error transpose_2d(RowMatRef<f64> src, MutRowMatRef<f64> dst) noexcept { return transpose_2d_impl(src, dst); }
Error transpose_2d(RowMatRef<f32> src, MutRowMatRef<f32> dst) noexcept { return transpose_2d_impl(src, dst); }
Error transpose_2d(RowMatRef<c64> src, MutRowMatRef<c64> dst) noexcept { return transpose_2d_impl(src, dst); }
Error transpose_2d(RowMatRef<c32> src, MutRowMatRef<c32> dst) noexcept { return transpose_2d_impl(src, dst); }

Error transpose_2d_inplace(MutArrayRef<f64> data, usize rows, usize cols, bool col_major, Arena& scratch) noexcept {
    return transpose_2d_inplace_impl(data, rows, cols, col_major, scratch);
}
Error transpose_2d_inplace(MutArrayRef<f32> data, usize rows, usize cols, bool col_major, Arena& scratch) noexcept {
    return transpose_2d_inplace_impl(data, rows, cols, col_major, scratch);
}
Error transpose_2d_inplace(MutArrayRef<c64> data, usize rows, usize cols, bool col_major, Arena& scratch) noexcept {
    return transpose_2d_inplace_impl(data, rows, cols, col_major, scratch);
}
Error transpose_2d_inplace(MutArrayRef<c32> data, usize rows, usize cols, bool col_major, Arena& scratch) noexcept {
    return transpose_2d_inplace_impl(data, rows, cols, col_major, scratch);
}

Error transpose_2d_inplace(MutArrayRef<f64> data, usize rows, usize cols, bool col_major, Allocator* alloc) {
    return transpose_2d_inplace_alloc_impl(data, rows, cols, col_major, alloc);
}
Error transpose_2d_inplace(MutArrayRef<f32> data, usize rows, usize cols, bool col_major, Allocator* alloc) {
    return transpose_2d_inplace_alloc_impl(data, rows, cols, col_major, alloc);
}
Error transpose_2d_inplace(MutArrayRef<c64> data, usize rows, usize cols, bool col_major, Allocator* alloc) {
    return transpose_2d_inplace_alloc_impl(data, rows, cols, col_major, alloc);
}
Error transpose_2d_inplace(MutArrayRef<c32> data, usize rows, usize cols, bool col_major, Allocator* alloc) {
    return transpose_2d_inplace_alloc_impl(data, rows, cols, col_major, alloc);
}


} // namespace keel::fft
