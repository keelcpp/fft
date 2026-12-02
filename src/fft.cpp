#include "fft_internal.h"

#include "keel/atomic.h"
#include "keel/lru_cache.h"
#include "keel/sysinfo.h"
#include "keel/thread_pool.h"

#include <new>

namespace keel::fft {

namespace {

// ============================================================================
// Thread Configuration & Work-Proportional Team Sizing
// ============================================================================

Atomic<u32> g_configured_threads{0u};

inline void split_range(usize total, u32 tid, u32 nthreads, usize& beg, usize& end) noexcept {
    if (nthreads == 0u || tid >= nthreads || total == 0) {
        beg = 0;
        end = 0;
        return;
    }
    const usize p = as<usize>(nthreads);
    const usize i = as<usize>(tid);
    const usize base = total / p;
    const usize rem = total % p;
    beg = i * base + ((i < rem) ? i : rem);
    end = beg + base + ((i < rem) ? usize{1} : usize{0});
}

[[nodiscard]] inline u32 effective_fft_threads(usize work_units, usize min_units_per_thread,
                                               bool allow_threads, u32 max_cap = 0u) noexcept {
#if defined(KEEL_FFT_WITH_THREADS)
    if (!allow_threads) return 1u;
    if (min_units_per_thread > 0 && work_units < 2 * min_units_per_thread) return 1u;
    if (keel::in_parallel_region()) return 1u;

    u32 avail = get_num_threads();
    if (avail <= 1u) return 1u;
    if (max_cap > 0u && max_cap < avail) avail = max_cap;
    if (min_units_per_thread > 0) {
        const usize by_work = work_units / min_units_per_thread;
        if (by_work < as<usize>(avail)) {
            avail = as<u32>(by_work);
        }
    }
    return (avail > 1u) ? avail : 1u;
#else
    (void)work_units;
    (void)min_units_per_thread;
    (void)allow_threads;
    (void)max_cap;
    return 1u;
#endif
}

// Minimum approximate complex butterfly-equivalents (`N * log2(N)`) to amortize thread wakeup (~1.5 us)
inline constexpr usize kMinParallelOpsF64 = 96 * 1024;
inline constexpr usize kMinParallelOpsF32 = 160 * 1024;

template <typename T>
[[nodiscard]] constexpr usize min_parallel_ops() noexcept {
    return IsSame<T, f64> ? kMinParallelOpsF64 : kMinParallelOpsF32;
}

[[nodiscard]] inline usize approx_fft_ops(usize count_1d, usize len) noexcept {
    if (count_1d == 0 || len <= 1) return 0;
    usize lg = 1;
    usize v = len;
    while (v > 2) {
        v >>= 1;
        ++lg;
    }
    return detail::sat_mul(count_1d, detail::sat_mul(len, lg));
}

// ============================================================================
// Cache-Set Skewed Strides & L2 Panel Width Selection
// ============================================================================

[[nodiscard]] constexpr usize padded_2d_stride(usize len) noexcept {
    return ((len & 31) == 0 && len >= 64) ? (len + 4) : len;
}

template <typename T>
[[nodiscard]] constexpr usize max_direct_l2_stockham_len() noexcept {
    // Up to 32K `c64` (512 KB) or 64K `c32` (512 KB), single-threaded direct Stockham stays L2-resident
    // and avoids Six-Step panel transposes; multi-threaded calls still use Six-Step across cores.
    return IsSame<T, f32> ? usize{65536} : usize{32768};
}

template <typename T>
[[nodiscard]] constexpr usize min_panel_width() noexcept {
    return 64 / sizeof(Complex<T>); // 4 for c64, 8 for c32 (one full 64-byte cache line)
}

template <typename T>
[[nodiscard]] constexpr usize choose_panel_width(usize col_len, usize total_cols = 0,
                                                 u32 nthreads = 1u) noexcept {
    // Target `col_len * B * sizeof(Complex<T>) <= 256 KB` (fits comfortably in private L2 cache)
    // while keeping `B * sizeof(Complex<T>) >= 64 bytes` (at least one full cache line per row).
    constexpr usize kMinCacheLineCols = min_panel_width<T>();
    constexpr usize kMaxCols = IsSame<T, f64> ? usize{16} : usize{32};
    constexpr usize kTargetBytes = 256 * 1024;
    usize b = kMinCacheLineCols;
    if (col_len > 0) {
        const usize row_bytes = col_len * sizeof(Complex<T>);
        const usize raw = kTargetBytes / (row_bytes > 0 ? row_bytes : 1);
        if (raw >= kMaxCols) {
            b = kMaxCols;
        } else if (raw >= 16) {
            b = 16;
        } else if (raw >= 8) {
            b = 8;
        }
    }
    // Narrow panel width down to `kMinCacheLineCols` when multi-threaded so all cores get balanced panels
    if (nthreads > 1u && total_cols > 0) {
        const usize target_panels = as<usize>(nthreads) * 4;
        while (b > kMinCacheLineCols && total_cols < target_panels * b) {
            b >>= 1;
        }
        if (b < kMinCacheLineCols) b = kMinCacheLineCols;
    }
    return b;
}

// ============================================================================
// Dedicated System Allocator for Bounded Thread-Local Plan Cache
// ============================================================================

constexpr usize kCacheHeaderBytes = 64;
constexpr usize kPlanLruCapacity = 24;
constexpr usize kMaxCachedFftLen = usize{1} << 22; // 4,194,304 (Six-Step plans are compact!)

void* cache_sys_alloc(void* /*ctx*/, usize size, usize align) noexcept {
    if (size == 0) return nullptr;
    const usize actual_align = (align < kCacheHeaderBytes) ? kCacheHeaderBytes : align;
    return ::operator new(size, std::align_val_t{actual_align}, std::nothrow);
}

void cache_sys_free(void* /*ctx*/, void* ptr, usize /*size*/, usize align) noexcept {
    if (!ptr) return;
    const usize actual_align = (align < kCacheHeaderBytes) ? kCacheHeaderBytes : align;
    ::operator delete(ptr, std::align_val_t{actual_align});
}

void* cache_sys_realloc(void* ctx, void* ptr, usize old_size, usize new_size, usize align) noexcept {
    if (!ptr) return cache_sys_alloc(ctx, new_size, align);
    if (new_size == 0) {
        cache_sys_free(ctx, ptr, old_size, align);
        return nullptr;
    }
    void* next = cache_sys_alloc(ctx, new_size, align);
    if (!next) return nullptr;
    mem_copy(next, ptr, (old_size < new_size) ? old_size : new_size);
    cache_sys_free(ctx, ptr, old_size, align);
    return next;
}

Allocator g_cache_allocator{cache_sys_alloc, cache_sys_realloc, cache_sys_free, nullptr};

// ============================================================================
// Fast Block-Anchored Twiddle Builders & Bounds Helpers
// ============================================================================

// Populates `wr[k] = cos(step_angle * k)`, `wi[k] = sin(step_angle * k)` for `k in [0, len)`
// using exact `f64` trig anchors every 16 elements and `f64` rotation steps in between (< 0.5 ULP drift).
template <typename T>
void populate_linear_twiddles_blocks(T* wr, T* wi, usize len, f64 step_angle,
                                     usize blk_beg, usize blk_end,
                                     f64 d1_r, f64 d1_i) noexcept {
    constexpr usize kBlock = 16;
    for (usize bi = blk_beg; bi < blk_end; ++bi) {
        const usize b = bi * kBlock;
        const usize lim = (b + kBlock <= len) ? (b + kBlock) : len;
        f64 cur_r = 1.0;
        f64 cur_i = 0.0;
        if (b > 0) {
            const f64 theta = step_angle * as<f64>(b);
            cur_r = keel::cos(theta);
            cur_i = keel::sin(theta);
            wr[b] = as<T>(cur_r);
            wi[b] = as<T>(cur_i);
        }
        for (usize k = b + 1; k < lim; ++k) {
            const f64 nr = cur_r * d1_r - cur_i * d1_i;
            const f64 ni = cur_r * d1_i + cur_i * d1_r;
            cur_r = nr;
            cur_i = ni;
            wr[k] = as<T>(cur_r);
            wi[k] = as<T>(cur_i);
        }
    }
}

template <typename T>
void populate_linear_twiddles(T* wr, T* wi, usize len, f64 step_angle) noexcept {
    if (len == 0) return;
    wr[0] = T(1);
    wi[0] = T(0);
    if (len == 1) return;

    constexpr usize kBlock = 16;
    const usize num_blocks = (len + kBlock - 1) / kBlock;
    const f64 d1_r = keel::cos(step_angle);
    const f64 d1_i = keel::sin(step_angle);

#if defined(KEEL_FFT_WITH_THREADS)
    if (len >= 65536 && !keel::in_parallel_region()) {
        const u32 nt = effective_fft_threads(len, 32768, true);
        if (nt > 1u) {
            keel::parallel_team(nt, [&](u32 tid, u32 actual_nt, TeamBarrier& /*barrier*/) noexcept {
                usize bb = 0, be = 0;
                split_range(num_blocks, tid, actual_nt, bb, be);
                populate_linear_twiddles_blocks(wr, wi, len, step_angle, bb, be, d1_r, d1_i);
            });
            return;
        }
    }
#endif
    populate_linear_twiddles_blocks(wr, wi, len, step_angle, 0, num_blocks, d1_r, d1_i);
}

template <typename T>
void populate_stage_twiddles(const detail::StockhamStage* stages, usize stage_count,
                             T* tw_re, T* tw_im) noexcept {
    for (usize s = 0; s < stage_count; ++s) {
        const usize l = stages[s].l;
        if (l <= 1) continue;
        const usize r = as<usize>(stages[s].radix);
        const usize span = r * l;
        const f64 base_angle = -2.0 * kPi / as<f64>(span);
        T* wr = tw_re + stages[s].tw_off;
        T* wi = tw_im + stages[s].tw_off;
        for (usize p = 1; p < r; ++p) {
            populate_linear_twiddles<T>(wr + (p - 1) * l, wi + (p - 1) * l,
                                        l, base_angle * as<f64>(p));
        }
    }
}

template <typename T>
[[nodiscard]] constexpr bool is_direct_codelet_len(usize n) noexcept {
    return n == 1 || n == 2 || n == 3 || n == 4 || n == 5 || n == 7 || n == 8 ||
           n == 16 || n == 32 || n == 64;
}

[[nodiscard]] inline bool byte_ranges_overlap(const void* a, usize a_bytes,
                                              const void* b, usize b_bytes) noexcept {
    if (a_bytes == 0 || b_bytes == 0) return false;
    const auto* a_beg = static_cast<const u8*>(a);
    const auto* b_beg = static_cast<const u8*>(b);
    return (a_beg < b_beg + b_bytes) && (b_beg < a_beg + a_bytes);
}

[[nodiscard]] bool compute_max_index(usize outer_count, usize outer_step,
                                     usize inner_count, usize inner_step,
                                     usize elem_len, usize elem_stride,
                                     usize& max_idx_out) noexcept {
    usize term_o = 0;
    usize term_i = 0;
    usize term_k = 0;
    if (!detail::checked_mul(outer_count - 1, outer_step, term_o)) return false;
    if (!detail::checked_mul(inner_count - 1, inner_step, term_i)) return false;
    if (!detail::checked_mul(elem_len - 1, elem_stride, term_k)) return false;
    usize sum_oi = 0;
    if (!detail::checked_add(term_o, term_i, sum_oi)) return false;
    return detail::checked_add(sum_oi, term_k, max_idx_out);
}

[[nodiscard]] bool validate_batch_bounds(usize src_size, usize dst_size,
                                         const FftBatchLayout& layout,
                                         usize expected_in_len,
                                         usize expected_out_len) noexcept {
    if (layout.outer_count == 0 || layout.inner_count == 0) {
        return true;
    }
    if (layout.elem_stride == 0 || layout.effective_dst_stride() == 0) {
        return false;
    }
    if (expected_in_len > 0) {
        usize max_src = 0;
        if (!compute_max_index(layout.outer_count, layout.outer_src_step,
                               layout.inner_count, layout.inner_step,
                               expected_in_len, layout.elem_stride, max_src)) {
            return false;
        }
        if (max_src >= src_size) return false;
    }
    if (expected_out_len > 0) {
        usize max_dst = 0;
        if (!compute_max_index(layout.outer_count, layout.outer_dst_step,
                               layout.inner_count, layout.inner_step,
                               expected_out_len, layout.effective_dst_stride(), max_dst)) {
            return false;
        }
        if (max_dst >= dst_size) return false;
    }
    return true;
}

} // namespace

// ============================================================================
// Public Thread Configuration Functions
// ============================================================================

void set_num_threads(u32 num_threads) noexcept {
    g_configured_threads.store(num_threads, MemoryOrder::Relaxed);
}

u32 get_num_threads() noexcept {
#if defined(KEEL_FFT_WITH_THREADS)
    const u32 cfg = g_configured_threads.load(MemoryOrder::Relaxed);
    const u32 res = (cfg == 0u) ? keel::sys_physical_cpu_count() : cfg;
    return (res > 0u) ? res : 1u;
#else
    return 1u;
#endif
}

// ============================================================================
// FftPlan1DT<T>::Impl Definition & Core Execution Recipes
// ============================================================================

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
struct FftPlan1DT<T>::Impl {
    Allocator* alloc = nullptr;
    usize n = 0;
    FftAlgorithm algo = FftAlgorithm::Trivial;
    bool pow2 = false;
    bool codelet = false;

    // Direct in-cache Stockham Mixed-Radix `{2, 3, 4, 5, 7, 8}`
    detail::StockhamStage stages[detail::kMaxStockhamStages]{};
    usize stage_count = 0;
    Array<T> tw_re;
    Array<T> tw_im;

    // Hierarchical Two-Phase Cache-Blocked Six-Step (`n == six_n1 * six_n2`, `n >= kSixStepMinLen`)
    bool use_six_step = false;
    bool sub2_aliases_sub1 = false;
    usize six_n1 = 0;
    usize six_n2 = 0;
    usize six_anchors_per_row = 0;
    Impl* sub1_impl = nullptr;
    Impl* sub2_impl = nullptr;
    Array<T> six_anchor_re;
    Array<T> six_anchor_im;
    Array<T> six_fine_re;
    Array<T> six_fine_im;

    // Bluestein Chirp-Z Convolution (`conv_m` smooth `{2, 3, 5, 7}`)
    usize conv_m = 0;
    Impl* conv_impl = nullptr;
    Array<T> chirp_re;
    Array<T> chirp_im;
    Array<T> vf_re;
    Array<T> vf_im;
    Array<Complex<T>> vf_aos;

    // Universal Half-Size RFFT / IRFFT (`n >= 2 && (n % 2 == 0)`) — compact Anchor + Fine tables
    Impl* half_impl = nullptr;
    Array<T> rfft_anchor_re;
    Array<T> rfft_anchor_im;
    Array<T> rfft_fine_re;
    Array<T> rfft_fine_im;

    usize max_scratch_bytes = 0;

    explicit Impl(Allocator* a) noexcept
        : alloc(a), tw_re(a), tw_im(a),
          six_anchor_re(a), six_anchor_im(a), six_fine_re(a), six_fine_im(a),
          chirp_re(a), chirp_im(a), vf_re(a), vf_im(a), vf_aos(a),
          rfft_anchor_re(a), rfft_anchor_im(a), rfft_fine_re(a), rfft_fine_im(a) {}

    static void free_sub_impl(Impl*& ptr, Allocator* a) noexcept {
        if (ptr != nullptr) {
            ptr->~Impl();
            a->free_bytes(ptr, sizeof(Impl), alignof(Impl));
            ptr = nullptr;
        }
    }

    ~Impl() noexcept {
        if (sub2_aliases_sub1) {
            sub2_impl = nullptr;
        }
        free_sub_impl(sub1_impl, alloc);
        free_sub_impl(sub2_impl, alloc);
        free_sub_impl(conv_impl, alloc);
        free_sub_impl(half_impl, alloc);
    }

    void populate_six_step_tables() {
        const usize na = (six_n1 + detail::kSixStepAnchorBlock - 1) / detail::kSixStepAnchorBlock;
        six_anchors_per_row = na;
        six_anchor_re.resize(six_n2 * na);
        six_anchor_im.resize(six_n2 * na);
        six_fine_re.resize(six_n2 * detail::kSixStepFineCount);
        six_fine_im.resize(six_n2 * detail::kSixStepFineCount);

        // Row `n2_idx == 0`: all twiddles are (1, 0)
        for (usize q = 0; q < na; ++q) {
            six_anchor_re[q] = T(1);
            six_anchor_im[q] = T(0);
        }
        for (usize r = 0; r < detail::kSixStepFineCount; ++r) {
            six_fine_re[r] = T(1);
            six_fine_im[r] = T(0);
        }

        const f64 neg_two_pi_over_n = -2.0 * kPi / as<f64>(n);
        const u64 un = as<u64>(n);

        for (usize n2_idx = 1; n2_idx < six_n2; ++n2_idx) {
            T* f_re = six_fine_re.data() + n2_idx * detail::kSixStepFineCount;
            T* f_im = six_fine_im.data() + n2_idx * detail::kSixStepFineCount;
            f_re[0] = T(1);
            f_im[0] = T(0);

            const f64 ang1 = neg_two_pi_over_n * as<f64>(as<u64>(n2_idx) % un);
            const f64 w1_r = keel::cos(ang1);
            const f64 w1_i = keel::sin(ang1);
            f64 cur_r = 1.0;
            f64 cur_i = 0.0;
            for (usize r = 1; r < detail::kSixStepFineCount; ++r) {
                const f64 nr = cur_r * w1_r - cur_i * w1_i;
                const f64 ni = cur_r * w1_i + cur_i * w1_r;
                cur_r = nr;
                cur_i = ni;
                f_re[r] = as<T>(cur_r);
                f_im[r] = as<T>(cur_i);
            }

            T* a_re = six_anchor_re.data() + n2_idx * na;
            T* a_im = six_anchor_im.data() + n2_idx * na;
            a_re[0] = T(1);
            a_im[0] = T(0);
            if (na > 1) {
                const u64 step_mod = (as<u64>(n2_idx) * as<u64>(detail::kSixStepAnchorBlock)) % un;
                const f64 ang_blk = neg_two_pi_over_n * as<f64>(step_mod);
                const f64 wb_r = keel::cos(ang_blk);
                const f64 wb_i = keel::sin(ang_blk);

                f64 ar = 1.0;
                f64 ai = 0.0;
                for (usize q = 1; q < na; ++q) {
                    if ((q & 7) == 0) {
                        const u64 p_mod = (step_mod * as<u64>(q)) % un;
                        const f64 theta = neg_two_pi_over_n * as<f64>(p_mod);
                        ar = keel::cos(theta);
                        ai = keel::sin(theta);
                    } else {
                        const f64 nar = ar * wb_r - ai * wb_i;
                        const f64 nai = ar * wb_i + ai * wb_r;
                        ar = nar;
                        ai = nai;
                    }
                    a_re[q] = as<T>(ar);
                    a_im[q] = as<T>(ai);
                }
            }
        }
    }

    [[nodiscard]] static Impl* build(usize len, Allocator* a, bool build_even_rfft) {
        void* mem = a->try_alloc_bytes(sizeof(Impl), alignof(Impl));
        if (!mem) return nullptr;
        Impl* impl = ::new (mem) Impl(a);
        impl->n = len;
        impl->pow2 = detail::is_pow2(len);
        impl->codelet = is_direct_codelet_len<T>(len);

        usize f_n1 = 0;
        usize f_n2 = 0;
        usize total_tw = 0;

        if (len == 1) {
            impl->algo = FftAlgorithm::Trivial;
        } else if (detail::choose_six_step_factors(len, f_n1, f_n2)) {
            impl->algo = FftAlgorithm::Stockham;
            impl->codelet = false;
            impl->use_six_step = true;
            impl->six_n1 = f_n1;
            impl->six_n2 = f_n2;
            impl->sub1_impl = build(f_n1, a, false);
            if (!impl->sub1_impl) {
                free_sub_impl(impl, a);
                return nullptr;
            }
            if (f_n2 == f_n1) {
                impl->sub2_impl = impl->sub1_impl;
                impl->sub2_aliases_sub1 = true;
            } else {
                impl->sub2_impl = build(f_n2, a, false);
                if (!impl->sub2_impl) {
                    free_sub_impl(impl, a);
                    return nullptr;
                }
            }
            impl->populate_six_step_tables();
            // For L2-resident sizes (`<= 32K` f64, `<= 64K` f32), also build direct Stockham stages
            // so `1T` / RT `Arena&` calls skip Six-Step panel transposes while `MT` calls use Six-Step!
            const bool r8_first = IsSame<T, f32> && (len <= 4096);
            if (len <= max_direct_l2_stockham_len<T>() &&
                detail::build_stockham_stages(len, impl->stages, impl->stage_count, total_tw, r8_first) &&
                total_tw > 0) {
                impl->tw_re.resize(total_tw);
                impl->tw_im.resize(total_tw);
                populate_stage_twiddles(impl->stages, impl->stage_count, impl->tw_re.data(), impl->tw_im.data());
            }
        } else if (detail::build_stockham_stages(len, impl->stages, impl->stage_count, total_tw,
                                                 IsSame<T, f32> && (len <= 4096))) {
            impl->algo = FftAlgorithm::Stockham;
            if (total_tw > 0) {
                impl->tw_re.resize(total_tw);
                impl->tw_im.resize(total_tw);
                populate_stage_twiddles(impl->stages, impl->stage_count, impl->tw_re.data(), impl->tw_im.data());
            }
        } else {
            impl->algo = FftAlgorithm::Bluestein;
            impl->codelet = false;
            const usize cm = detail::next_smooth_2357_mul4(2 * len - 1);
            impl->conv_m = cm;
            impl->conv_impl = build(cm, a, false);
            if (!impl->conv_impl) {
                free_sub_impl(impl, a);
                return nullptr;
            }

            // Exact `u64` modular phase `(k * k) % (2 * n)` prevents precision loss at large `n`
            impl->chirp_re.resize(len);
            impl->chirp_im.resize(len);
            const u64 mod = 2 * as<u64>(len);
            const f64 pi_over_n = kPi / as<f64>(len);
            for (usize k = 0; k < len; ++k) {
                const u64 kk = (as<u64>(k) * as<u64>(k)) % mod;
                const f64 angle = pi_over_n * as<f64>(kk);
                impl->chirp_re[k] = as<T>(keel::cos(angle));
                impl->chirp_im[k] = as<T>(keel::sin(angle));
            }

            if (impl->conv_impl->use_six_step) {
                impl->vf_aos.resize(cm, Complex<T>(T(0), T(0)));
                impl->vf_aos[0] = Complex<T>(impl->chirp_re[0], impl->chirp_im[0]);
                for (usize k = 1; k < len; ++k) {
                    const Complex<T> cval(impl->chirp_re[k], impl->chirp_im[k]);
                    impl->vf_aos[k] = cval;
                    impl->vf_aos[cm - k] = cval;
                }
                ArenaTemp temp = keel::get_scratch(a);
                impl->conv_impl->exec_c2c_dispatch(impl->vf_aos.data(), cm, impl->vf_aos.data(),
                                                   FftDirection::Forward, T(1), &temp.arena(), false);
            } else {
                impl->vf_re.resize(cm, T(0));
                impl->vf_im.resize(cm, T(0));
                impl->vf_re[0] = impl->chirp_re[0];
                impl->vf_im[0] = impl->chirp_im[0];
                for (usize k = 1; k < len; ++k) {
                    impl->vf_re[k] = impl->chirp_re[k];
                    impl->vf_im[k] = impl->chirp_im[k];
                    impl->vf_re[cm - k] = impl->chirp_re[k];
                    impl->vf_im[cm - k] = impl->chirp_im[k];
                }
                ArenaTemp temp = keel::get_scratch(a);
                const usize skew = detail::soa_skew_stride<T>(cm);
                MutArrayRef<T> tmp = temp.alloc_slice<T>(2 * skew, 64);
                detail::stockham_exec_soa(impl->vf_re.data(), impl->vf_im.data(),
                                          impl->conv_impl->stages, impl->conv_impl->stage_count,
                                          impl->conv_impl->tw_re.data(), impl->conv_impl->tw_im.data(),
                                          tmp.data(), tmp.data() + skew, FftDirection::Forward);
            }
        }

        if (build_even_rfft && len >= 2 && (len & 1) == 0) {
            const usize half = len >> 1;
            impl->half_impl = build(half, a, false);
            if (!impl->half_impl) {
                free_sub_impl(impl, a);
                return nullptr;
            }
            const usize w_count = (half >> 1) + 1;
            const usize na = (w_count + detail::kRfftAnchorBlock - 1) >> detail::kRfftAnchorShift;
            const usize nf = (w_count <= detail::kRfftAnchorBlock) ? w_count : detail::kRfftFineCount;
            impl->rfft_anchor_re.resize(na);
            impl->rfft_anchor_im.resize(na);
            impl->rfft_fine_re.resize(nf);
            impl->rfft_fine_im.resize(nf);
            const f64 step_fine = -2.0 * kPi / as<f64>(len);
            populate_linear_twiddles<T>(impl->rfft_fine_re.data(), impl->rfft_fine_im.data(), nf, step_fine);
            populate_linear_twiddles<T>(impl->rfft_anchor_re.data(), impl->rfft_anchor_im.data(),
                                        na, step_fine * as<f64>(detail::kRfftAnchorBlock));
        }

        impl->compute_scratch_budget();
        return impl;
    }

    [[nodiscard]] static Impl* clone(const Impl* src, Allocator* a) {
        if (!src) return nullptr;
        void* mem = a->try_alloc_bytes(sizeof(Impl), alignof(Impl));
        if (!mem) return nullptr;
        Impl* dst = ::new (mem) Impl(a);
        dst->n = src->n;
        dst->algo = src->algo;
        dst->pow2 = src->pow2;
        dst->codelet = src->codelet;
        dst->stage_count = src->stage_count;
        for (usize i = 0; i < src->stage_count; ++i) dst->stages[i] = src->stages[i];
        dst->tw_re = src->tw_re.clone(a);
        dst->tw_im = src->tw_im.clone(a);

        dst->use_six_step = src->use_six_step;
        dst->sub2_aliases_sub1 = src->sub2_aliases_sub1;
        dst->six_n1 = src->six_n1;
        dst->six_n2 = src->six_n2;
        dst->six_anchors_per_row = src->six_anchors_per_row;
        if (src->sub1_impl != nullptr) {
            dst->sub1_impl = clone(src->sub1_impl, a);
        }
        if (src->sub2_aliases_sub1) {
            dst->sub2_impl = dst->sub1_impl;
        } else if (src->sub2_impl != nullptr) {
            dst->sub2_impl = clone(src->sub2_impl, a);
        }
        dst->six_anchor_re = src->six_anchor_re.clone(a);
        dst->six_anchor_im = src->six_anchor_im.clone(a);
        dst->six_fine_re = src->six_fine_re.clone(a);
        dst->six_fine_im = src->six_fine_im.clone(a);

        dst->conv_m = src->conv_m;
        if (src->conv_impl != nullptr) {
            dst->conv_impl = clone(src->conv_impl, a);
        }
        dst->chirp_re = src->chirp_re.clone(a);
        dst->chirp_im = src->chirp_im.clone(a);
        dst->vf_re = src->vf_re.clone(a);
        dst->vf_im = src->vf_im.clone(a);
        dst->vf_aos = src->vf_aos.clone(a);

        if (src->half_impl != nullptr) {
            dst->half_impl = clone(src->half_impl, a);
        }
        dst->rfft_anchor_re = src->rfft_anchor_re.clone(a);
        dst->rfft_anchor_im = src->rfft_anchor_im.clone(a);
        dst->rfft_fine_re = src->rfft_fine_re.clone(a);
        dst->rfft_fine_im = src->rfft_fine_im.clone(a);
        dst->max_scratch_bytes = src->max_scratch_bytes;
        return dst;
    }

    [[nodiscard]] usize six_step_worker_panel_elems() const noexcept {
        const usize b1 = choose_panel_width<T>(six_n1);
        const usize b2 = choose_panel_width<T>(six_n2);
        const usize e1 = b1 * padded_2d_stride(six_n1);
        const usize e2 = b2 * padded_2d_stride(six_n2);
        return (e1 > e2) ? e1 : e2;
    }

    [[nodiscard]] usize c2c_aos_scratch_bytes() const noexcept {
        const usize pad_src_bytes = n * sizeof(Complex<T>) + 128;
        if (codelet) {
            return pad_src_bytes;
        }
        if (use_six_step) {
            const usize mid_ld = padded_2d_stride(six_n1);
            const usize buf_bytes = six_n2 * mid_ld * sizeof(Complex<T>) + 128;
            const usize panel_bytes = six_step_worker_panel_elems() * sizeof(Complex<T>) + 128;
            const usize sub_b1 = sub1_impl ? sub1_impl->c2c_aos_scratch_bytes() : 0;
            const usize sub_b2 = sub2_impl ? sub2_impl->c2c_aos_scratch_bytes() : 0;
            const usize sub_max = (sub_b1 > sub_b2) ? sub_b1 : sub_b2;
            const usize six_bytes = pad_src_bytes + buf_bytes + panel_bytes + sub_max + 256;
            if (stage_count > 0) {
                const usize direct_bytes = pad_src_bytes + 4 * detail::soa_skew_stride<T>(n) * sizeof(T) + 128;
                return (direct_bytes > six_bytes) ? direct_bytes : six_bytes;
            }
            return six_bytes;
        }
        if (algo == FftAlgorithm::Stockham) {
            return pad_src_bytes + 4 * detail::soa_skew_stride<T>(n) * sizeof(T) + 128;
        }
        if (conv_impl && conv_impl->use_six_step) {
            return pad_src_bytes + conv_m * sizeof(Complex<T>) + conv_impl->c2c_aos_scratch_bytes() + 256;
        }
        return 4 * detail::soa_skew_stride<T>(conv_m) * sizeof(T) + 128;
    }

    [[nodiscard]] usize soa_bridge_scratch_bytes() const noexcept {
        if (algo != FftAlgorithm::Bluestein) {
            if (use_six_step) {
                return c2c_aos_scratch_bytes();
            }
            return (stage_count >= 2) ? (2 * detail::soa_skew_stride<T>(n) * sizeof(T) + 128) : 0;
        }
        if (conv_impl && conv_impl->use_six_step) {
            return conv_m * sizeof(Complex<T>) + conv_impl->c2c_aos_scratch_bytes() + 256;
        }
        return 4 * detail::soa_skew_stride<T>(conv_m) * sizeof(T) + 128;
    }

    void compute_scratch_budget() noexcept {
        // Account for partial-overlap input snapshot (`n * sizeof(Complex<T>)`) + core c2c scratch
        usize hi = n * sizeof(Complex<T>) + c2c_aos_scratch_bytes() + 256;
        if (half_impl != nullptr) {
            const usize half = n >> 1;
            usize rfft_bytes = 0;
            if (half_impl->use_six_step) {
                const usize six_rfft = n * sizeof(T) + (half + 1) * sizeof(Complex<T>) +
                                       half_impl->c2c_aos_scratch_bytes() + 512;
                const usize direct_rfft = (half_impl->stage_count > 0)
                                              ? (n * sizeof(T) + (half + 1) * sizeof(Complex<T>) +
                                                 4 * detail::soa_skew_stride<T>(half) * sizeof(T) + 256)
                                              : 0;
                rfft_bytes = (direct_rfft > six_rfft) ? direct_rfft : six_rfft;
            } else {
                rfft_bytes = n * sizeof(T) + (half + 1) * sizeof(Complex<T>) +
                             2 * detail::soa_skew_stride<T>(half) * sizeof(T) +
                             half_impl->soa_bridge_scratch_bytes() + 256;
            }
            if (rfft_bytes > hi) hi = rfft_bytes;
        } else {
            const usize odd_rfft_bytes = 2 * n * sizeof(Complex<T>) + c2c_aos_scratch_bytes() + 256;
            if (odd_rfft_bytes > hi) hi = odd_rfft_bytes;
        }
        max_scratch_bytes = hi + 1024;
    }

    // Collaborative SPMD body for Six-Step (`src` must have exact length `n`; safe when `src == dst`)
    void exec_six_step_in_team(u32 tid, u32 actual_nt, u32& sense, TeamBarrier& barrier,
                               const Complex<T>* src, Complex<T>* dst,
                               Complex<T>* shared_mid_buf, usize mid_ld,
                               FftDirection dir, T scale, Arena& worker_arena) const noexcept {
        const usize b1 = choose_panel_width<T>(six_n1, six_n2, actual_nt);
        const usize b2 = choose_panel_width<T>(six_n2, six_n1, actual_nt);
        const usize p1_ld = padded_2d_stride(six_n1);
        const usize p2_ld = padded_2d_stride(six_n2);
        const usize panel_elems = six_step_worker_panel_elems();
        const usize na = six_anchors_per_row;

        ArenaTemp wtemp = worker_arena.begin_temp();
        MutArrayRef<Complex<T>> panel = wtemp.alloc_slice<Complex<T>>(panel_elems, 64);

        // Phase 1: Gather-transpose `[six_n1 x bw]` -> sub1 FFT (`six_n1`) -> fused twiddle store into `shared_mid_buf`
        const usize num_p1 = (six_n2 + b1 - 1) / b1;
        usize p1_beg = 0, p1_end = 0;
        split_range(num_p1, tid, actual_nt, p1_beg, p1_end);

        for (usize p = p1_beg; p < p1_end; ++p) {
            const usize c0 = p * b1;
            const usize bw = (c0 + b1 <= six_n2) ? b1 : (six_n2 - c0);
            detail::transpose_complex(src + c0, six_n2, panel.data(), p1_ld, six_n1, bw);

            for (usize b = 0; b < bw; ++b) {
                const usize n2_idx = c0 + b;
                Complex<T>* row_p = panel.data() + b * p1_ld;
                Complex<T>* dst_row = shared_mid_buf + n2_idx * mid_ld;
                if (n2_idx == 0) {
                    sub1_impl->exec_c2c_dispatch(row_p, six_n1, dst_row, dir, T(1), &worker_arena, false);
                } else {
                    sub1_impl->exec_c2c_dispatch(row_p, six_n1, row_p, dir, T(1), &worker_arena, false);
                    detail::six_step_twiddle_mul_store(
                        row_p, dst_row, six_n1,
                        six_anchor_re.data() + n2_idx * na,
                        six_anchor_im.data() + n2_idx * na,
                        six_fine_re.data() + n2_idx * detail::kSixStepFineCount,
                        six_fine_im.data() + n2_idx * detail::kSixStepFineCount,
                        dir);
                }
            }
        }

        if (actual_nt > 1u) {
            barrier.wait(sense);
        }

        // Phase 2: Gather-transpose `[six_n2 x bw]` from `shared_mid_buf` -> sub2 FFT (`six_n2`) -> scatter-transpose to `dst`
        const usize num_p2 = (six_n1 + b2 - 1) / b2;
        usize p2_beg = 0, p2_end = 0;
        split_range(num_p2, tid, actual_nt, p2_beg, p2_end);

        for (usize p = p2_beg; p < p2_end; ++p) {
            const usize k0 = p * b2;
            const usize bw = (k0 + b2 <= six_n1) ? b2 : (six_n1 - k0);
            detail::transpose_complex(shared_mid_buf + k0, mid_ld, panel.data(), p2_ld, six_n2, bw);

            for (usize b = 0; b < bw; ++b) {
                Complex<T>* row_p = panel.data() + b * p2_ld;
                sub2_impl->exec_c2c_dispatch(row_p, six_n2, row_p, dir, scale, &worker_arena, false);
            }

            detail::transpose_complex(panel.data(), p2_ld, dst + k0, six_n1, bw, six_n2);
        }
    }

    // Core C2C dispatcher:
    // - When `explicit_scratch != nullptr` and `!allow_threads`: deterministic 1-thread real-time path on `*explicit_scratch`.
    // - When `allow_threads`: uses `keel::parallel_team` when transform size exceeds profitability threshold.
    void exec_c2c_dispatch(const Complex<T>* src, usize src_len, Complex<T>* dst,
                           FftDirection dir, T scale,
                           Arena* explicit_scratch, bool allow_threads) const noexcept {
        const usize use_len = (src_len < n) ? src_len : n;

        // 1. Direct small codelet fast-path (zero Arena overhead when `use_len == n`)
        if (codelet && use_len == n) {
            detail::fft_small_codelet(src, dst, n, dir, scale);
            return;
        }

        // 2. Stack-resident L1 fast-path for small/medium Stockham (`n <= 512`, `use_len == n`)
        if (!use_six_step && algo == FftAlgorithm::Stockham && !codelet && use_len == n && n <= 512) {
            constexpr usize kMaxStackSkew = detail::soa_skew_stride<T>(512);
            alignas(64) T stack_work[4 * kMaxStackSkew];
            const usize skew = detail::soa_skew_stride<T>(n);
            detail::stockham_exec_aos(src, dst, stages, stage_count, tw_re.data(), tw_im.data(),
                                      stack_work, skew, dir, scale);
            return;
        }

        // 3. Large Smooth Six-Step (`n >= kSixStepMinLen`)
        if (use_six_step) {
            const usize ops = approx_fft_ops(1, n);
            constexpr usize kMinCols = min_panel_width<T>();
            const usize min_panels = keel::min((six_n2 + kMinCols - 1) / kMinCols,
                                               (six_n1 + kMinCols - 1) / kMinCols);
            const u32 max_by_panels = (min_panels > 0) ? as<u32>(min_panels) : 1u;
            const u32 nt = effective_fft_threads(ops, min_parallel_ops<T>(), allow_threads, max_by_panels);

            // When single-threaded and direct L2-resident Stockham stages are available (`<= 32K` f64, `<= 64K` f32),
            // bypass Six-Step panel transposes and fall through to direct in-cache Stockham!
            if (nt > 1u || stage_count == 0) {
                const usize mid_ld = padded_2d_stride(six_n1);
                const usize mid_total = six_n2 * mid_ld;

                if (nt <= 1u) {
                    ArenaTemp local_s;
                    Arena& s = explicit_scratch ? *explicit_scratch : (local_s = keel::get_scratch(alloc), local_s.arena());
                    ArenaTemp temp = s.begin_temp();
                    const Complex<T>* eff_src = src;
                    if (use_len < n) {
                        MutArrayRef<Complex<T>> padded = temp.alloc_slice<Complex<T>>(n, 64);
                        if (use_len > 0) mem_copy(padded.data(), src, use_len * sizeof(Complex<T>));
                        mem_zero(padded.data() + use_len, (n - use_len) * sizeof(Complex<T>));
                        eff_src = padded.data();
                    }
                    MutArrayRef<Complex<T>> mid_buf = temp.alloc_slice<Complex<T>>(mid_total, 64);
                    TeamBarrier single(1u);
                    u32 sense = 0u;
                    exec_six_step_in_team(0u, 1u, sense, single, eff_src, dst,
                                          mid_buf.data(), mid_ld, dir, scale, s);
                    return;
                }

                ArenaTemp shared_temp = keel::get_scratch(alloc);
                Arena* conflict_arena = &shared_temp.arena();
                const Complex<T>* eff_src = src;
                if (use_len < n) {
                    MutArrayRef<Complex<T>> padded = shared_temp.alloc_slice<Complex<T>>(n, 64);
                    if (use_len > 0) mem_copy(padded.data(), src, use_len * sizeof(Complex<T>));
                    mem_zero(padded.data() + use_len, (n - use_len) * sizeof(Complex<T>));
                    eff_src = padded.data();
                }
                MutArrayRef<Complex<T>> mid_buf = shared_temp.alloc_slice<Complex<T>>(mid_total, 64);

                keel::parallel_team(nt, [&](u32 tid, u32 actual_nt, TeamBarrier& barrier) noexcept {
                    ArenaTemp w_scratch = (tid == 0u) ? keel::get_scratch(&conflict_arena, 1) : keel::get_scratch();
                    u32 sense = 0u;
                    exec_six_step_in_team(tid, actual_nt, sense, barrier, eff_src, dst,
                                          mid_buf.data(), mid_ld, dir, scale, w_scratch.arena());
                });
                return;
            }
        }

        // 4. Bluestein Chirp-Z Convolution
        if (algo == FftAlgorithm::Bluestein) {
            if (conv_impl->use_six_step) {
                const usize ops = approx_fft_ops(2, conv_m);
                const u32 nt = effective_fft_threads(ops, min_parallel_ops<T>(), allow_threads);
                const usize mid_ld = padded_2d_stride(conv_impl->six_n1);
                const usize mid_total = conv_impl->six_n2 * mid_ld;
                const T combined_scale = scale / as<T>(conv_m);

                if (nt <= 1u) {
                    ArenaTemp local_s;
                    Arena& s = explicit_scratch ? *explicit_scratch : (local_s = keel::get_scratch(alloc), local_s.arena());
                    ArenaTemp temp = s.begin_temp();
                    MutArrayRef<Complex<T>> u_aos = temp.alloc_slice<Complex<T>>(conv_m, 64);
                    const T* cr = chirp_re.data();
                    const T* ci = chirp_im.data();
                    if (dir == FftDirection::Forward) {
                        for (usize k = 0; k < use_len; ++k) {
                            const T xr = src[k].re, xi = src[k].im;
                            u_aos[k] = Complex<T>(xr * cr[k] + xi * ci[k], xi * cr[k] - xr * ci[k]);
                        }
                    } else {
                        for (usize k = 0; k < use_len; ++k) {
                            const T xr = src[k].re, xi = src[k].im;
                            u_aos[k] = Complex<T>(xr * cr[k] - xi * ci[k], xr * ci[k] + xi * cr[k]);
                        }
                    }
                    if (use_len < conv_m) {
                        mem_zero(u_aos.data() + use_len, (conv_m - use_len) * sizeof(Complex<T>));
                    }
                    conv_impl->exec_c2c_dispatch(u_aos.data(), conv_m, u_aos.data(), FftDirection::Forward, T(1), &s, false);
                    const Complex<T>* vf = vf_aos.data();
                    if (dir == FftDirection::Forward) {
                        for (usize i = 0; i < conv_m; ++i) {
                            const T ur = u_aos[i].re, ui = u_aos[i].im;
                            const T vr = vf[i].re, vi = vf[i].im;
                            u_aos[i] = Complex<T>(ur * vr - ui * vi, ur * vi + ui * vr);
                        }
                    } else {
                        for (usize i = 0; i < conv_m; ++i) {
                            const T ur = u_aos[i].re, ui = u_aos[i].im;
                            const T vr = vf[i].re, vi = vf[i].im;
                            u_aos[i] = Complex<T>(ur * vr + ui * vi, ui * vr - ur * vi);
                        }
                    }
                    conv_impl->exec_c2c_dispatch(u_aos.data(), conv_m, u_aos.data(), FftDirection::Inverse, T(1), &s, false);
                    if (dir == FftDirection::Forward) {
                        for (usize k = 0; k < n; ++k) {
                            const T ur = u_aos[k].re, ui = u_aos[k].im;
                            dst[k] = Complex<T>((ur * cr[k] + ui * ci[k]) * combined_scale,
                                                (ui * cr[k] - ur * ci[k]) * combined_scale);
                        }
                    } else {
                        for (usize k = 0; k < n; ++k) {
                            const T ur = u_aos[k].re, ui = u_aos[k].im;
                            dst[k] = Complex<T>((ur * cr[k] - ui * ci[k]) * combined_scale,
                                                (ur * ci[k] + ui * cr[k]) * combined_scale);
                        }
                    }
                    return;
                }

                ArenaTemp shared_temp = keel::get_scratch(alloc);
                Arena* conflict_arena = &shared_temp.arena();
                MutArrayRef<Complex<T>> u_aos = shared_temp.alloc_slice<Complex<T>>(conv_m, 64);
                MutArrayRef<Complex<T>> mid_buf = shared_temp.alloc_slice<Complex<T>>(mid_total, 64);
                // Snapshot `src` if `src == dst`? Phase 1 reads `src` before `dst` is touched in post-chirp!
                const T* cr = chirp_re.data();
                const T* ci = chirp_im.data();
                const Complex<T>* vf = vf_aos.data();

                keel::parallel_team(nt, [&](u32 tid, u32 actual_nt, TeamBarrier& barrier) noexcept {
                    ArenaTemp w_scratch = (tid == 0u) ? keel::get_scratch(&conflict_arena, 1) : keel::get_scratch();
                    u32 sense = 0u;

                    usize b_in = 0, e_in = 0;
                    split_range(use_len, tid, actual_nt, b_in, e_in);
                    if (dir == FftDirection::Forward) {
                        for (usize k = b_in; k < e_in; ++k) {
                            const T xr = src[k].re, xi = src[k].im;
                            u_aos[k] = Complex<T>(xr * cr[k] + xi * ci[k], xi * cr[k] - xr * ci[k]);
                        }
                    } else {
                        for (usize k = b_in; k < e_in; ++k) {
                            const T xr = src[k].re, xi = src[k].im;
                            u_aos[k] = Complex<T>(xr * cr[k] - xi * ci[k], xr * ci[k] + xi * cr[k]);
                        }
                    }
                    if (use_len < conv_m) {
                        usize bz = 0, ez = 0;
                        split_range(conv_m - use_len, tid, actual_nt, bz, ez);
                        if (bz < ez) {
                            mem_zero(u_aos.data() + use_len + bz, (ez - bz) * sizeof(Complex<T>));
                        }
                    }
                    barrier.wait(sense);

                    conv_impl->exec_six_step_in_team(tid, actual_nt, sense, barrier,
                                                     u_aos.data(), u_aos.data(), mid_buf.data(), mid_ld,
                                                     FftDirection::Forward, T(1), w_scratch.arena());
                    barrier.wait(sense);

                    usize bm = 0, em = 0;
                    split_range(conv_m, tid, actual_nt, bm, em);
                    if (dir == FftDirection::Forward) {
                        for (usize i = bm; i < em; ++i) {
                            const T ur = u_aos[i].re, ui = u_aos[i].im;
                            const T vr = vf[i].re, vi = vf[i].im;
                            u_aos[i] = Complex<T>(ur * vr - ui * vi, ur * vi + ui * vr);
                        }
                    } else {
                        for (usize i = bm; i < em; ++i) {
                            const T ur = u_aos[i].re, ui = u_aos[i].im;
                            const T vr = vf[i].re, vi = vf[i].im;
                            u_aos[i] = Complex<T>(ur * vr + ui * vi, ui * vr - ur * vi);
                        }
                    }
                    barrier.wait(sense);

                    conv_impl->exec_six_step_in_team(tid, actual_nt, sense, barrier,
                                                     u_aos.data(), u_aos.data(), mid_buf.data(), mid_ld,
                                                     FftDirection::Inverse, T(1), w_scratch.arena());
                    barrier.wait(sense);

                    usize bo = 0, eo = 0;
                    split_range(n, tid, actual_nt, bo, eo);
                    if (dir == FftDirection::Forward) {
                        for (usize k = bo; k < eo; ++k) {
                            const T ur = u_aos[k].re, ui = u_aos[k].im;
                            dst[k] = Complex<T>((ur * cr[k] + ui * ci[k]) * combined_scale,
                                                (ui * cr[k] - ur * ci[k]) * combined_scale);
                        }
                    } else {
                        for (usize k = bo; k < eo; ++k) {
                            const T ur = u_aos[k].re, ui = u_aos[k].im;
                            dst[k] = Complex<T>((ur * cr[k] - ui * ci[k]) * combined_scale,
                                                (ur * ci[k] + ui * cr[k]) * combined_scale);
                        }
                    }
                });
                return;
            }

            // In-cache SoA Bluestein (`conv_m < kSixStepMinLen`)
            ArenaTemp local_s;
            Arena& s = explicit_scratch ? *explicit_scratch : (local_s = keel::get_scratch(alloc), local_s.arena());
            ArenaTemp temp = s.begin_temp();
            const usize skew = detail::soa_skew_stride<T>(conv_m);
            MutArrayRef<T> work = temp.alloc_slice<T>(4 * skew, 64);
            T* u_re = work.data();
            T* u_im = u_re + skew;
            T* tmp_re = u_re + 2 * skew;
            T* tmp_im = u_re + 3 * skew;

            detail::bluestein_pre_chirp(src, use_len, conv_m, chirp_re.data(), chirp_im.data(), dir, u_re, u_im);
            detail::stockham_exec_soa(u_re, u_im, conv_impl->stages, conv_impl->stage_count,
                                      conv_impl->tw_re.data(), conv_impl->tw_im.data(), tmp_re, tmp_im, FftDirection::Forward);
            detail::bluestein_pointwise_mul(u_re, u_im, vf_re.data(), vf_im.data(), conv_m, dir);
            detail::stockham_exec_soa(u_re, u_im, conv_impl->stages, conv_impl->stage_count,
                                      conv_impl->tw_re.data(), conv_impl->tw_im.data(), tmp_re, tmp_im, FftDirection::Inverse);
            const T combined_scale = scale / as<T>(conv_m);
            detail::bluestein_post_chirp(u_re, u_im, n, chirp_re.data(), chirp_im.data(), dir, combined_scale, dst);
            return;
        }

        // 5. Medium in-cache Stockham (`512 < n < kSixStepMinLen` or padded `use_len < n`)
        ArenaTemp local_s;
        Arena& s = explicit_scratch ? *explicit_scratch : (local_s = keel::get_scratch(alloc), local_s.arena());
        ArenaTemp temp = s.begin_temp();
        const Complex<T>* eff_src = src;
        if (use_len < n) {
            MutArrayRef<Complex<T>> padded = temp.alloc_slice<Complex<T>>(n, 64);
            if (use_len > 0) {
                mem_copy(padded.data(), src, use_len * sizeof(Complex<T>));
            }
            mem_zero(padded.data() + use_len, (n - use_len) * sizeof(Complex<T>));
            eff_src = padded.data();
        }

        if (codelet) {
            detail::fft_small_codelet(eff_src, dst, n, dir, scale);
            return;
        }

        const usize skew = detail::soa_skew_stride<T>(n);
        MutArrayRef<T> work = temp.alloc_slice<T>(4 * skew, 64);
        detail::stockham_exec_aos(eff_src, dst, stages, stage_count, tw_re.data(), tw_im.data(),
                                  work.data(), skew, dir, scale);
    }

    void exec_aos_to_soa(const Complex<T>* src, T* dst_re, T* dst_im,
                         FftDirection dir, Arena& scratch) const noexcept {
        if (algo == FftAlgorithm::Bluestein) {
            ArenaTemp temp = scratch.begin_temp();
            const usize skew = detail::soa_skew_stride<T>(conv_m);
            MutArrayRef<T> work = temp.alloc_slice<T>(4 * skew, 64);
            T* u_re = work.data();
            T* u_im = u_re + skew;
            T* tmp_re = u_re + 2 * skew;
            T* tmp_im = u_re + 3 * skew;

            detail::bluestein_pre_chirp(src, n, conv_m, chirp_re.data(), chirp_im.data(), dir, u_re, u_im);
            detail::stockham_exec_soa(u_re, u_im, conv_impl->stages, conv_impl->stage_count,
                                      conv_impl->tw_re.data(), conv_impl->tw_im.data(), tmp_re, tmp_im, FftDirection::Forward);
            detail::bluestein_pointwise_mul(u_re, u_im, vf_re.data(), vf_im.data(), conv_m, dir);
            detail::stockham_exec_soa(u_re, u_im, conv_impl->stages, conv_impl->stage_count,
                                      conv_impl->tw_re.data(), conv_impl->tw_im.data(), tmp_re, tmp_im, FftDirection::Inverse);
            detail::bluestein_post_chirp_soa(u_re, u_im, n, chirp_re.data(), chirp_im.data(),
                                             dir, T(1) / as<T>(conv_m), dst_re, dst_im);
            return;
        }

        if (stage_count <= 1) {
            detail::stockham_exec_aos_to_soa(src, dst_re, dst_im, stages, stage_count,
                                             tw_re.data(), tw_im.data(),
                                             static_cast<T*>(nullptr), static_cast<T*>(nullptr), dir);
            return;
        }
        if (n <= 512) {
            constexpr usize kMaxStackSkew = detail::soa_skew_stride<T>(512);
            alignas(64) T stack_tmp[2 * kMaxStackSkew];
            const usize skew = detail::soa_skew_stride<T>(n);
            detail::stockham_exec_aos_to_soa(src, dst_re, dst_im, stages, stage_count,
                                             tw_re.data(), tw_im.data(), stack_tmp, stack_tmp + skew, dir);
            return;
        }
        ArenaTemp temp = scratch.begin_temp();
        const usize skew = detail::soa_skew_stride<T>(n);
        MutArrayRef<T> tmp = temp.alloc_slice<T>(2 * skew, 64);
        detail::stockham_exec_aos_to_soa(src, dst_re, dst_im, stages, stage_count,
                                         tw_re.data(), tw_im.data(), tmp.data(), tmp.data() + skew, dir);
    }

    void exec_soa_to_aos(T* src_re, T* src_im, Complex<T>* dst,
                         FftDirection dir, T scale, Arena& scratch) const noexcept {
        if (algo == FftAlgorithm::Bluestein) {
            ArenaTemp temp = scratch.begin_temp();
            const usize skew = detail::soa_skew_stride<T>(conv_m);
            MutArrayRef<T> work = temp.alloc_slice<T>(4 * skew, 64);
            T* u_re = work.data();
            T* u_im = u_re + skew;
            T* tmp_re = u_re + 2 * skew;
            T* tmp_im = u_re + 3 * skew;

            detail::bluestein_pre_chirp_soa(src_re, src_im, n, conv_m, chirp_re.data(), chirp_im.data(), dir, u_re, u_im);
            detail::stockham_exec_soa(u_re, u_im, conv_impl->stages, conv_impl->stage_count,
                                      conv_impl->tw_re.data(), conv_impl->tw_im.data(), tmp_re, tmp_im, FftDirection::Forward);
            detail::bluestein_pointwise_mul(u_re, u_im, vf_re.data(), vf_im.data(), conv_m, dir);
            detail::stockham_exec_soa(u_re, u_im, conv_impl->stages, conv_impl->stage_count,
                                      conv_impl->tw_re.data(), conv_impl->tw_im.data(), tmp_re, tmp_im, FftDirection::Inverse);
            detail::bluestein_post_chirp(u_re, u_im, n, chirp_re.data(), chirp_im.data(),
                                         dir, scale / as<T>(conv_m), dst);
            return;
        }

        if (stage_count <= 1) {
            detail::stockham_exec_soa_to_aos(src_re, src_im, dst, stages, stage_count,
                                             tw_re.data(), tw_im.data(),
                                             static_cast<T*>(nullptr), static_cast<T*>(nullptr), dir, scale);
            return;
        }
        if (n <= 512) {
            constexpr usize kMaxStackSkew = detail::soa_skew_stride<T>(512);
            alignas(64) T stack_tmp[2 * kMaxStackSkew];
            const usize skew = detail::soa_skew_stride<T>(n);
            detail::stockham_exec_soa_to_aos(src_re, src_im, dst, stages, stage_count,
                                             tw_re.data(), tw_im.data(), stack_tmp, stack_tmp + skew, dir, scale);
            return;
        }
        ArenaTemp temp = scratch.begin_temp();
        const usize skew = detail::soa_skew_stride<T>(n);
        MutArrayRef<T> tmp = temp.alloc_slice<T>(2 * skew, 64);
        detail::stockham_exec_soa_to_aos(src_re, src_im, dst, stages, stage_count,
                                         tw_re.data(), tw_im.data(), tmp.data(), tmp.data() + skew, dir, scale);
    }

    void exec_rfft_core(ArrayRef<T> real_src, Complex<T>* dst, bool full_complex_tail,
                        FftNormalization norm, Arena* explicit_scratch, bool allow_threads) const noexcept {
        const T scale = detail::compute_norm_scale<T>(n, FftDirection::Forward, norm);
        const usize use_len = (real_src.size() < n) ? real_src.size() : n;

        if (n == 1) {
            const T x0 = (use_len > 0) ? real_src[0] : T(0);
            dst[0] = Complex<T>(x0 * scale, T(0));
            return;
        }

        if (half_impl != nullptr) {
            const usize half = n >> 1;

            // Large Six-Step or Large Bluestein Half-Size RFFT (single parallel_team launch, zero `z_aos` copy!)
            if (half_impl->use_six_step || (half_impl->algo == FftAlgorithm::Bluestein && half_impl->conv_impl->use_six_step)) {
                const usize ops = approx_fft_ops(1, half);
                const u32 nt = effective_fft_threads(ops, min_parallel_ops<T>(), allow_threads);
                const bool prefer_direct_1t = (nt <= 1u) && half_impl->use_six_step && (half_impl->stage_count > 0);

                if (!prefer_direct_1t) {
                    const usize pair_slots = ((half > 1) ? ((half - 1) >> 1) : 0) + 1;
                    const usize dst_elems = full_complex_tail ? n : (half + 1);

                    if (nt <= 1u || !half_impl->use_six_step) {
                        ArenaTemp local_s;
                        Arena& s = explicit_scratch ? *explicit_scratch : (local_s = keel::get_scratch(alloc), local_s.arena());
                        ArenaTemp temp = s.begin_temp();
                        const T* eff_real = real_src.data();
                        const bool partial_alias = (eff_real != reinterpret_cast<const T*>(dst)) &&
                                                   byte_ranges_overlap(eff_real, use_len * sizeof(T),
                                                                       dst, dst_elems * sizeof(Complex<T>));
                        if (use_len < n || (!half_impl->use_six_step && partial_alias)) {
                            MutArrayRef<T> pad = temp.alloc_slice<T>(n, 64);
                            if (use_len > 0) mem_copy(pad.data(), real_src.data(), use_len * sizeof(T));
                            mem_zero(pad.data() + use_len, (n - use_len) * sizeof(T));
                            eff_real = pad.data();
                        }
                        // `dst` holds `>= half + 1 > half` complex elements, and `rfft_untwist_aos_range` is 100% in-place safe!
                        half_impl->exec_c2c_dispatch(reinterpret_cast<const Complex<T>*>(eff_real), half,
                                                     dst, FftDirection::Forward, T(1),
                                                     explicit_scratch, allow_threads);
                        detail::rfft_untwist_aos_range(dst, n,
                                                       rfft_anchor_re.data(), rfft_anchor_im.data(),
                                                       rfft_fine_re.data(), rfft_fine_im.data(),
                                                       scale, dst, full_complex_tail, 0, pair_slots);
                        return;
                    }

                    ArenaTemp shared_temp = keel::get_scratch(alloc);
                    Arena* conflict_arena = &shared_temp.arena();
                    const T* eff_real = real_src.data();
                    if (use_len < n) {
                        MutArrayRef<T> pad = shared_temp.alloc_slice<T>(n, 64);
                        if (use_len > 0) mem_copy(pad.data(), real_src.data(), use_len * sizeof(T));
                        mem_zero(pad.data() + use_len, (n - use_len) * sizeof(T));
                        eff_real = pad.data();
                    }
                    const usize mid_ld = padded_2d_stride(half_impl->six_n1);
                    const usize mid_total = half_impl->six_n2 * mid_ld;
                    // Phase 1 reads `eff_real` into `mid_buf` before `barrier.wait`; Phase 2 writes directly to `dst`,
                    // and `rfft_untwist_aos_range(dst, ..., dst, ...)` untwists in-place — saving `half * sizeof(Complex<T>)`!
                    MutArrayRef<Complex<T>> mid_buf = shared_temp.alloc_slice<Complex<T>>(mid_total, 64);

                    keel::parallel_team(nt, [&](u32 tid, u32 actual_nt, TeamBarrier& barrier) noexcept {
                        ArenaTemp w_scratch = (tid == 0u) ? keel::get_scratch(&conflict_arena, 1) : keel::get_scratch();
                        u32 sense = 0u;
                        half_impl->exec_six_step_in_team(tid, actual_nt, sense, barrier,
                                                         reinterpret_cast<const Complex<T>*>(eff_real),
                                                         dst, mid_buf.data(), mid_ld,
                                                         FftDirection::Forward, T(1), w_scratch.arena());
                        barrier.wait(sense);

                        usize pb = 0, pe = 0;
                        split_range(pair_slots, tid, actual_nt, pb, pe);
                        if (pb < pe) {
                            detail::rfft_untwist_aos_range(dst, n,
                                                           rfft_anchor_re.data(), rfft_anchor_im.data(),
                                                           rfft_fine_re.data(), rfft_fine_im.data(),
                                                           scale, dst, full_complex_tail, pb, pe);
                        }
                    });
                    return;
                }
            }

            // Stack fast-path for small/medium even RFFT (`half <= 512`, `use_len == n`)
            if (use_len == n && half <= 512 && half_impl->algo != FftAlgorithm::Bluestein) {
                constexpr usize kMaxStackSkew = detail::soa_skew_stride<T>(512);
                alignas(64) T stack_z[4 * kMaxStackSkew];
                const usize skew = detail::soa_skew_stride<T>(half);
                T* z_re = stack_z;
                T* z_im = stack_z + skew;
                T* tmp_re = stack_z + 2 * skew;
                T* tmp_im = stack_z + 3 * skew;
                detail::stockham_exec_aos_to_soa(
                    reinterpret_cast<const Complex<T>*>(real_src.data()), z_re, z_im,
                    half_impl->stages, half_impl->stage_count,
                    half_impl->tw_re.data(), half_impl->tw_im.data(),
                    tmp_re, tmp_im, FftDirection::Forward);
                detail::rfft_untwist(z_re, z_im, n,
                                     rfft_anchor_re.data(), rfft_anchor_im.data(),
                                     rfft_fine_re.data(), rfft_fine_im.data(),
                                     scale, dst, full_complex_tail);
                return;
            }

            ArenaTemp local_s;
            Arena& s = explicit_scratch ? *explicit_scratch : (local_s = keel::get_scratch(alloc), local_s.arena());
            ArenaTemp temp = s.begin_temp();
            const T* eff_real = real_src.data();
            if (use_len < n) {
                MutArrayRef<T> pad = temp.alloc_slice<T>(n, 64);
                if (use_len > 0) {
                    mem_copy(pad.data(), real_src.data(), use_len * sizeof(T));
                }
                mem_zero(pad.data() + use_len, (n - use_len) * sizeof(T));
                eff_real = pad.data();
            }

            const usize skew = detail::soa_skew_stride<T>(half);
            MutArrayRef<T> z = temp.alloc_slice<T>(2 * skew, 64);
            T* z_re = z.data();
            T* z_im = z_re + skew;

            half_impl->exec_aos_to_soa(reinterpret_cast<const Complex<T>*>(eff_real),
                                       z_re, z_im, FftDirection::Forward, s);
            detail::rfft_untwist(z_re, z_im, n,
                                 rfft_anchor_re.data(), rfft_anchor_im.data(),
                                 rfft_fine_re.data(), rfft_fine_im.data(),
                                 scale, dst, full_complex_tail);
            return;
        }

        // Odd `n >= 3`: widen to complex in scratch and run forward C2C
        ArenaTemp local_s;
        Arena& s = explicit_scratch ? *explicit_scratch : (local_s = keel::get_scratch(alloc), local_s.arena());
        ArenaTemp temp = s.begin_temp();
        MutArrayRef<Complex<T>> cin = temp.alloc_slice<Complex<T>>(n, 64);
        for (usize i = 0; i < use_len; ++i) {
            cin[i] = Complex<T>(real_src[i], T(0));
        }
        for (usize i = use_len; i < n; ++i) {
            cin[i] = Complex<T>(T(0), T(0));
        }

        if (full_complex_tail) {
            exec_c2c_dispatch(cin.data(), n, dst, FftDirection::Forward, scale, explicit_scratch, allow_threads);
            dst[0] = Complex<T>(dst[0].re, T(0));
            const usize half_odd = n >> 1;
            for (usize k = 1; k <= half_odd; ++k) {
                dst[n - k] = conj(dst[k]);
            }
        } else {
            MutArrayRef<Complex<T>> cout = temp.alloc_slice<Complex<T>>(n, 64);
            exec_c2c_dispatch(cin.data(), n, cout.data(), FftDirection::Forward, scale, explicit_scratch, allow_threads);
            cout[0] = Complex<T>(cout[0].re, T(0));
            mem_copy(dst, cout.data(), (n / 2 + 1) * sizeof(Complex<T>));
        }
    }

    [[nodiscard]] Error exec_irfft_core(ArrayRef<Complex<T>> half_src, MutArrayRef<T> real_dst,
                                        FftNormalization norm, Arena* explicit_scratch, bool allow_threads) const {
        const usize half = n >> 1;
        if (half_src.size() != half + 1 || real_dst.size() != n) {
            return ErrorCode::InvalidArgument;
        }

        const T scale = detail::compute_norm_scale<T>(n, FftDirection::Inverse, norm);
        if (n == 1) {
            real_dst[0] = half_src[0].re * scale;
            return Error::ok();
        }

        if (half_impl != nullptr) {
            if (half_impl->use_six_step || (half_impl->algo == FftAlgorithm::Bluestein && half_impl->conv_impl->use_six_step)) {
                const usize ops = approx_fft_ops(1, half);
                const u32 nt = effective_fft_threads(ops, min_parallel_ops<T>(), allow_threads);
                const bool prefer_direct_1t = (nt <= 1u) && half_impl->use_six_step && (half_impl->stage_count > 0);

                if (!prefer_direct_1t) {
                    const usize pair_slots = ((half > 1) ? ((half - 1) >> 1) : 0) + 1;
                    Complex<T>* out_c = reinterpret_cast<Complex<T>*>(real_dst.data());
                    const bool io_aliased = byte_ranges_overlap(half_src.data(), (half + 1) * sizeof(Complex<T>),
                                                                real_dst.data(), n * sizeof(T));

                    if (nt <= 1u || !half_impl->use_six_step) {
                        ArenaTemp local_s;
                        Arena& s = explicit_scratch ? *explicit_scratch : (local_s = keel::get_scratch(alloc), local_s.arena());
                        ArenaTemp temp = s.begin_temp();
                        Complex<T>* twist_buf = io_aliased ? temp.alloc_slice<Complex<T>>(half, 64).data() : out_c;
                        detail::irfft_twist_aos_range(half_src.data(), n,
                                                      rfft_anchor_re.data(), rfft_anchor_im.data(),
                                                      rfft_fine_re.data(), rfft_fine_im.data(),
                                                      twist_buf, 0, pair_slots);
                        half_impl->exec_c2c_dispatch(twist_buf, half, out_c,
                                                     FftDirection::Inverse, T(2) * scale,
                                                     explicit_scratch, allow_threads);
                        return Error::ok();
                    }

                    ArenaTemp shared_temp = keel::get_scratch(alloc);
                    Arena* conflict_arena = &shared_temp.arena();
                    const usize mid_ld = padded_2d_stride(half_impl->six_n1);
                    const usize mid_total = half_impl->six_n2 * mid_ld;
                    // When `half_src` and `real_dst` don't overlap, twist directly into `real_dst` (`half` complexes)
                    // and execute Six-Step in-place — eliminating the `half * sizeof(Complex<T>)` `z_aos` buffer!
                    Complex<T>* twist_buf = io_aliased ? shared_temp.alloc_slice<Complex<T>>(half, 64).data() : out_c;
                    MutArrayRef<Complex<T>> mid_buf = shared_temp.alloc_slice<Complex<T>>(mid_total, 64);

                    keel::parallel_team(nt, [&](u32 tid, u32 actual_nt, TeamBarrier& barrier) noexcept {
                        ArenaTemp w_scratch = (tid == 0u) ? keel::get_scratch(&conflict_arena, 1) : keel::get_scratch();
                        u32 sense = 0u;

                        usize pb = 0, pe = 0;
                        split_range(pair_slots, tid, actual_nt, pb, pe);
                        if (pb < pe) {
                            detail::irfft_twist_aos_range(half_src.data(), n,
                                                          rfft_anchor_re.data(), rfft_anchor_im.data(),
                                                          rfft_fine_re.data(), rfft_fine_im.data(),
                                                          twist_buf, pb, pe);
                        }
                        barrier.wait(sense);

                        half_impl->exec_six_step_in_team(tid, actual_nt, sense, barrier,
                                                         twist_buf, out_c,
                                                         mid_buf.data(), mid_ld,
                                                         FftDirection::Inverse, T(2) * scale, w_scratch.arena());
                    });
                    return Error::ok();
                }
            }

            if (half <= 512 && half_impl->algo != FftAlgorithm::Bluestein) {
                constexpr usize kMaxStackSkew = detail::soa_skew_stride<T>(512);
                alignas(64) T stack_z[4 * kMaxStackSkew];
                const usize skew = detail::soa_skew_stride<T>(half);
                T* z_re = stack_z;
                T* z_im = stack_z + skew;
                T* tmp_re = stack_z + 2 * skew;
                T* tmp_im = stack_z + 3 * skew;
                detail::irfft_twist(half_src.data(), n,
                                    rfft_anchor_re.data(), rfft_anchor_im.data(),
                                    rfft_fine_re.data(), rfft_fine_im.data(),
                                    z_re, z_im);
                detail::stockham_exec_soa_to_aos(
                    z_re, z_im, reinterpret_cast<Complex<T>*>(real_dst.data()),
                    half_impl->stages, half_impl->stage_count,
                    half_impl->tw_re.data(), half_impl->tw_im.data(),
                    tmp_re, tmp_im, FftDirection::Inverse, T(2) * scale);
                return Error::ok();
            }

            ArenaTemp local_s;
            Arena& s = explicit_scratch ? *explicit_scratch : (local_s = keel::get_scratch(alloc), local_s.arena());
            ArenaTemp temp = s.begin_temp();
            const usize skew = detail::soa_skew_stride<T>(half);
            MutArrayRef<T> z = temp.alloc_slice<T>(2 * skew, 64);
            T* z_re = z.data();
            T* z_im = z_re + skew;

            detail::irfft_twist(half_src.data(), n,
                                rfft_anchor_re.data(), rfft_anchor_im.data(),
                                rfft_fine_re.data(), rfft_fine_im.data(),
                                z_re, z_im);
            half_impl->exec_soa_to_aos(z_re, z_im, reinterpret_cast<Complex<T>*>(real_dst.data()),
                                       FftDirection::Inverse, T(2) * scale, s);
            return Error::ok();
        }

        // Odd `n >= 3`: reconstruct conjugate-symmetric full spectrum and run inverse C2C
        ArenaTemp local_s;
        Arena& s = explicit_scratch ? *explicit_scratch : (local_s = keel::get_scratch(alloc), local_s.arena());
        ArenaTemp temp = s.begin_temp();
        MutArrayRef<Complex<T>> full = temp.alloc_slice<Complex<T>>(n, 64);
        full[0] = Complex<T>(half_src[0].re, T(0));
        for (usize k = 1; k <= half; ++k) {
            full[k] = half_src[k];
            full[n - k] = conj(half_src[k]);
        }
        MutArrayRef<Complex<T>> cout = temp.alloc_slice<Complex<T>>(n, 64);
        exec_c2c_dispatch(full.data(), n, cout.data(), FftDirection::Inverse, scale, explicit_scratch, allow_threads);
        for (usize i = 0; i < n; ++i) {
            real_dst[i] = cout[i].re;
        }
        return Error::ok();
    }

    // ========================================================================
    // Parallel & L2-Panel-Tiled Batched / Strided Execution
    // ========================================================================

    [[nodiscard]] Error exec_batch_c2c(ArrayRef<Complex<T>> src, MutArrayRef<Complex<T>> dst,
                                       const FftBatchLayout& layout,
                                       FftDirection dir, FftNormalization norm,
                                       Arena* explicit_scratch, bool allow_threads) const {
        if (layout.effective_fft_len() != n) {
            return ErrorCode::InvalidArgument;
        }
        if (!validate_batch_bounds(src.size(), dst.size(), layout, layout.input_len, n)) {
            return ErrorCode::InvalidArgument;
        }
        if (layout.outer_count == 0 || layout.inner_count == 0) return Error::ok();

        const T scale = detail::compute_norm_scale<T>(n, dir, norm);
        const usize src_stride = layout.elem_stride;
        const usize dst_stride = layout.effective_dst_stride();
        const usize use_len = (layout.input_len < n) ? layout.input_len : n;

        ArenaTemp shared_s;
        Arena& base_arena = explicit_scratch ? *explicit_scratch : (shared_s = keel::get_scratch(alloc), shared_s.arena());
        Arena* conflict_arena = &base_arena;
        ArenaTemp temp = base_arena.begin_temp();
        const Complex<T>* src_base = src.data();

        const bool buffers_overlap = byte_ranges_overlap(src.data(), src.size() * sizeof(Complex<T>),
                                                         dst.data(), dst.size() * sizeof(Complex<T>));
        const bool exact_inplace_geometry = (src.data() == dst.data()) &&
                                            (layout.outer_src_step == layout.outer_dst_step) &&
                                            (src_stride == dst_stride) &&
                                            (layout.input_len == n);
        if (buffers_overlap && !exact_inplace_geometry) {
            MutArrayRef<Complex<T>> snap = temp.alloc_slice<Complex<T>>(src.size(), 64);
            mem_copy(snap.data(), src.data(), src.size() * sizeof(Complex<T>));
            src_base = snap.data();
        }

        const usize total_transforms = layout.outer_count * layout.inner_count;
        const usize total_ops = approx_fft_ops(total_transforms, n);

        // Fast-path A: Unit-stride contiguous batch (`src_stride == 1 && dst_stride == 1`)
        if (src_stride == 1 && dst_stride == 1) {
            const u32 max_by_items = (total_transforms < 65536) ? as<u32>(total_transforms) : 65536u;
            const u32 nt = effective_fft_threads(total_ops, min_parallel_ops<T>(), allow_threads, max_by_items);
            if (nt <= 1u) {
                for (usize o = 0; o < layout.outer_count; ++o) {
                    const usize ob_src = o * layout.outer_src_step;
                    const usize ob_dst = o * layout.outer_dst_step;
                    for (usize i = 0; i < layout.inner_count; ++i) {
                        const usize off_s = ob_src + i * layout.inner_step;
                        const usize off_d = ob_dst + i * layout.inner_step;
                        exec_c2c_dispatch(src_base + off_s, use_len, dst.data() + off_d,
                                          dir, scale, &base_arena, allow_threads && total_transforms == 1);
                    }
                }
                return Error::ok();
            }

            keel::parallel_team(nt, [&](u32 tid, u32 actual_nt, TeamBarrier& /*barrier*/) noexcept {
                ArenaTemp w_scratch = (tid == 0u) ? keel::get_scratch(&conflict_arena, 1) : keel::get_scratch();
                usize idx_beg = 0, idx_end = 0;
                split_range(total_transforms, tid, actual_nt, idx_beg, idx_end);
                for (usize idx = idx_beg; idx < idx_end; ++idx) {
                    const usize o = idx / layout.inner_count;
                    const usize i = idx % layout.inner_count;
                    const usize off_s = o * layout.outer_src_step + i * layout.inner_step;
                    const usize off_d = o * layout.outer_dst_step + i * layout.inner_step;
                    exec_c2c_dispatch(src_base + off_s, use_len, dst.data() + off_d,
                                      dir, scale, &w_scratch.arena(), false);
                }
            });
            return Error::ok();
        }

        // Fast-path B: 2-D Slab Column-Axis Layout (`inner_step == 1`, `inner_count >= 4`, non-overlapping columns)
        // Converts cache-thrashing strided gather/scatter into SIMD L2-panel transposes!
        if (layout.inner_step == 1 && layout.inner_count >= 4 &&
            src_stride >= layout.inner_count && dst_stride >= layout.inner_count) {
            constexpr usize kMinCols = min_panel_width<T>();
            const usize max_possible_panels = layout.outer_count * ((layout.inner_count + kMinCols - 1) / kMinCols);
            const u32 max_by_panels = (max_possible_panels > 0 && max_possible_panels < 65536)
                                          ? as<u32>(max_possible_panels)
                                          : 65536u;
            const u32 nt = effective_fft_threads(total_ops, min_parallel_ops<T>(), allow_threads, max_by_panels);
            const usize bw_max = choose_panel_width<T>(n);
            const usize p_ld = padded_2d_stride(n);

            auto run_panels = [&](Arena& w_arena, u32 tid, u32 actual_nt) noexcept {
                const usize bw_cur = choose_panel_width<T>(n, layout.outer_count * layout.inner_count, actual_nt);
                const usize panels_per_outer = (layout.inner_count + bw_cur - 1) / bw_cur;
                const usize total_panels = layout.outer_count * panels_per_outer;
                usize p_beg = 0, p_end = 0;
                split_range(total_panels, tid, actual_nt, p_beg, p_end);
                if (p_beg >= p_end) return;

                ArenaTemp wt = w_arena.begin_temp();
                MutArrayRef<Complex<T>> panel = wt.alloc_slice<Complex<T>>(bw_max * p_ld, 64);
                for (usize pid = p_beg; pid < p_end; ++pid) {
                    const usize o = pid / panels_per_outer;
                    const usize p_idx = pid % panels_per_outer;
                    const usize c0 = p_idx * bw_cur;
                    const usize bw = (c0 + bw_cur <= layout.inner_count) ? bw_cur : (layout.inner_count - c0);
                    const Complex<T>* sp = src_base + o * layout.outer_src_step + c0;
                    Complex<T>* dp = dst.data() + o * layout.outer_dst_step + c0;

                    detail::transpose_complex(sp, src_stride, panel.data(), p_ld, use_len, bw);
                    for (usize b = 0; b < bw; ++b) {
                        Complex<T>* row_p = panel.data() + b * p_ld;
                        if (use_len < n) {
                            mem_zero(row_p + use_len, (n - use_len) * sizeof(Complex<T>));
                        }
                        exec_c2c_dispatch(row_p, n, row_p, dir, scale, &w_arena, false);
                    }
                    detail::transpose_complex(panel.data(), p_ld, dp, dst_stride, bw, n);
                }
            };

            if (nt <= 1u) {
                run_panels(base_arena, 0u, 1u);
                return Error::ok();
            }

            keel::parallel_team(nt, [&](u32 tid, u32 actual_nt, TeamBarrier& /*barrier*/) noexcept {
                ArenaTemp w_scratch = (tid == 0u) ? keel::get_scratch(&conflict_arena, 1) : keel::get_scratch();
                run_panels(w_scratch.arena(), tid, actual_nt);
            });
            return Error::ok();
        }

        // General arbitrary strided fallback (parallelized across `total_transforms`)
        const u32 max_by_items = (total_transforms < 65536) ? as<u32>(total_transforms) : 65536u;
        const u32 nt = effective_fft_threads(total_ops, min_parallel_ops<T>(), allow_threads, max_by_items);

        auto run_strided = [&](Arena& w_arena, usize idx_beg, usize idx_end) noexcept {
            ArenaTemp wt = w_arena.begin_temp();
            MutArrayRef<Complex<T>> s_in = wt.alloc_slice<Complex<T>>(n, 64);
            MutArrayRef<Complex<T>> s_out = wt.alloc_slice<Complex<T>>(n, 64);
            for (usize idx = idx_beg; idx < idx_end; ++idx) {
                const usize o = idx / layout.inner_count;
                const usize i = idx % layout.inner_count;
                const Complex<T>* sp = src_base + o * layout.outer_src_step + i * layout.inner_step;
                Complex<T>* dp = dst.data() + o * layout.outer_dst_step + i * layout.inner_step;
                for (usize k = 0; k < use_len; ++k) {
                    s_in[k] = sp[k * src_stride];
                }
                if (use_len < n) {
                    mem_zero(s_in.data() + use_len, (n - use_len) * sizeof(Complex<T>));
                }
                exec_c2c_dispatch(s_in.data(), n, s_out.data(), dir, scale, &w_arena, false);
                for (usize k = 0; k < n; ++k) {
                    dp[k * dst_stride] = s_out[k];
                }
            }
        };

        if (nt <= 1u) {
            run_strided(base_arena, 0, total_transforms);
            return Error::ok();
        }

        keel::parallel_team(nt, [&](u32 tid, u32 actual_nt, TeamBarrier& /*barrier*/) noexcept {
            ArenaTemp w_scratch = (tid == 0u) ? keel::get_scratch(&conflict_arena, 1) : keel::get_scratch();
            usize ib = 0, ie = 0;
            split_range(total_transforms, tid, actual_nt, ib, ie);
            if (ib < ie) run_strided(w_scratch.arena(), ib, ie);
        });
        return Error::ok();
    }

    [[nodiscard]] Error exec_batch_r2c(ArrayRef<T> src, MutArrayRef<Complex<T>> dst,
                                       const FftBatchLayout& layout, bool full_complex_out,
                                       FftNormalization norm,
                                       Arena* explicit_scratch, bool allow_threads) const {
        const usize out_len = full_complex_out ? n : (n / 2 + 1);
        if (layout.effective_fft_len() != n) {
            return ErrorCode::InvalidArgument;
        }
        if (!validate_batch_bounds(src.size(), dst.size(), layout, layout.input_len, out_len)) {
            return ErrorCode::InvalidArgument;
        }
        if (layout.outer_count == 0 || layout.inner_count == 0) return Error::ok();

        const usize src_stride = layout.elem_stride;
        const usize dst_stride = layout.effective_dst_stride();
        const usize use_len = (layout.input_len < n) ? layout.input_len : n;

        ArenaTemp shared_s;
        Arena& base_arena = explicit_scratch ? *explicit_scratch : (shared_s = keel::get_scratch(alloc), shared_s.arena());
        Arena* conflict_arena = &base_arena;
        ArenaTemp temp = base_arena.begin_temp();
        const T* src_base = src.data();

        if (byte_ranges_overlap(src.data(), src.size() * sizeof(T),
                                dst.data(), dst.size() * sizeof(Complex<T>))) {
            MutArrayRef<T> snap = temp.alloc_slice<T>(src.size(), 64);
            mem_copy(snap.data(), src.data(), src.size() * sizeof(T));
            src_base = snap.data();
        }

        const usize total_transforms = layout.outer_count * layout.inner_count;
        const usize total_ops = approx_fft_ops(total_transforms, (n >= 2) ? (n / 2) : 1);
        const u32 max_by_items = (total_transforms < 65536) ? as<u32>(total_transforms) : 65536u;
        const u32 nt = effective_fft_threads(total_ops, min_parallel_ops<T>(), allow_threads, max_by_items);

        if (src_stride == 1 && dst_stride == 1) {
            if (nt <= 1u) {
                for (usize o = 0; o < layout.outer_count; ++o) {
                    const usize ob_src = o * layout.outer_src_step;
                    const usize ob_dst = o * layout.outer_dst_step;
                    for (usize i = 0; i < layout.inner_count; ++i) {
                        const T* sp = src_base + ob_src + i * layout.inner_step;
                        Complex<T>* dp = dst.data() + ob_dst + i * layout.inner_step;
                        exec_rfft_core(ArrayRef<T>(sp, use_len), dp, full_complex_out, norm,
                                       &base_arena, allow_threads && total_transforms == 1);
                    }
                }
                return Error::ok();
            }

            keel::parallel_team(nt, [&](u32 tid, u32 actual_nt, TeamBarrier& /*barrier*/) noexcept {
                ArenaTemp w_scratch = (tid == 0u) ? keel::get_scratch(&conflict_arena, 1) : keel::get_scratch();
                usize ib = 0, ie = 0;
                split_range(total_transforms, tid, actual_nt, ib, ie);
                for (usize idx = ib; idx < ie; ++idx) {
                    const usize o = idx / layout.inner_count;
                    const usize i = idx % layout.inner_count;
                    const T* sp = src_base + o * layout.outer_src_step + i * layout.inner_step;
                    Complex<T>* dp = dst.data() + o * layout.outer_dst_step + i * layout.inner_step;
                    exec_rfft_core(ArrayRef<T>(sp, use_len), dp, full_complex_out, norm,
                                   &w_scratch.arena(), false);
                }
            });
            return Error::ok();
        }

        auto run_strided = [&](Arena& w_arena, usize ib, usize ie) noexcept {
            ArenaTemp wt = w_arena.begin_temp();
            MutArrayRef<T> s_in = wt.alloc_slice<T>(n, 64);
            MutArrayRef<Complex<T>> s_out = wt.alloc_slice<Complex<T>>(out_len, 64);
            for (usize idx = ib; idx < ie; ++idx) {
                const usize o = idx / layout.inner_count;
                const usize i = idx % layout.inner_count;
                const T* sp = src_base + o * layout.outer_src_step + i * layout.inner_step;
                Complex<T>* dp = dst.data() + o * layout.outer_dst_step + i * layout.inner_step;
                for (usize k = 0; k < use_len; ++k) s_in[k] = sp[k * src_stride];
                if (use_len < n) mem_zero(s_in.data() + use_len, (n - use_len) * sizeof(T));
                exec_rfft_core(s_in, s_out.data(), full_complex_out, norm, &w_arena, false);
                for (usize k = 0; k < out_len; ++k) dp[k * dst_stride] = s_out[k];
            }
        };

        if (nt <= 1u) {
            run_strided(base_arena, 0, total_transforms);
            return Error::ok();
        }

        keel::parallel_team(nt, [&](u32 tid, u32 actual_nt, TeamBarrier& /*barrier*/) noexcept {
            ArenaTemp w_scratch = (tid == 0u) ? keel::get_scratch(&conflict_arena, 1) : keel::get_scratch();
            usize ib = 0, ie = 0;
            split_range(total_transforms, tid, actual_nt, ib, ie);
            if (ib < ie) run_strided(w_scratch.arena(), ib, ie);
        });
        return Error::ok();
    }

    [[nodiscard]] Error exec_batch_irfft(ArrayRef<Complex<T>> src, MutArrayRef<T> dst,
                                         const FftBatchLayout& layout, bool symmetric_full_input,
                                         FftNormalization norm,
                                         Arena* explicit_scratch, bool allow_threads) const {
        const usize half_bins = n / 2 + 1;
        if (symmetric_full_input) {
            if (layout.effective_fft_len() != n) return ErrorCode::InvalidArgument;
        } else {
            if ((layout.fft_len > 0 && layout.fft_len != n) || layout.input_len != half_bins) {
                return ErrorCode::InvalidArgument;
            }
        }
        const usize expected_in = symmetric_full_input ? layout.input_len : half_bins;
        if (!validate_batch_bounds(src.size(), dst.size(), layout, expected_in, n)) {
            return ErrorCode::InvalidArgument;
        }
        if (layout.outer_count == 0 || layout.inner_count == 0) return Error::ok();

        const usize src_stride = layout.elem_stride;
        const usize dst_stride = layout.effective_dst_stride();

        ArenaTemp shared_s;
        Arena& base_arena = explicit_scratch ? *explicit_scratch : (shared_s = keel::get_scratch(alloc), shared_s.arena());
        Arena* conflict_arena = &base_arena;
        ArenaTemp temp = base_arena.begin_temp();
        const Complex<T>* src_base = src.data();

        if (byte_ranges_overlap(src.data(), src.size() * sizeof(Complex<T>),
                                dst.data(), dst.size() * sizeof(T))) {
            MutArrayRef<Complex<T>> snap = temp.alloc_slice<Complex<T>>(src.size(), 64);
            mem_copy(snap.data(), src.data(), src.size() * sizeof(Complex<T>));
            src_base = snap.data();
        }

        const usize total_transforms = layout.outer_count * layout.inner_count;
        const usize total_ops = approx_fft_ops(total_transforms, (n >= 2) ? (n / 2) : 1);
        const u32 max_by_items = (total_transforms < 65536) ? as<u32>(total_transforms) : 65536u;
        const u32 nt = effective_fft_threads(total_ops, min_parallel_ops<T>(), allow_threads, max_by_items);

        if (!symmetric_full_input && src_stride == 1 && dst_stride == 1) {
            if (nt <= 1u) {
                for (usize o = 0; o < layout.outer_count; ++o) {
                    const usize ob_src = o * layout.outer_src_step;
                    const usize ob_dst = o * layout.outer_dst_step;
                    for (usize i = 0; i < layout.inner_count; ++i) {
                        const Complex<T>* sp = src_base + ob_src + i * layout.inner_step;
                        T* dp = dst.data() + ob_dst + i * layout.inner_step;
                        KEEL_TRY(exec_irfft_core(ArrayRef<Complex<T>>(sp, half_bins), MutArrayRef<T>(dp, n),
                                                 norm, &base_arena, allow_threads && total_transforms == 1));
                    }
                }
                return Error::ok();
            }

            keel::parallel_team(nt, [&](u32 tid, u32 actual_nt, TeamBarrier& /*barrier*/) noexcept {
                ArenaTemp w_scratch = (tid == 0u) ? keel::get_scratch(&conflict_arena, 1) : keel::get_scratch();
                usize ib = 0, ie = 0;
                split_range(total_transforms, tid, actual_nt, ib, ie);
                for (usize idx = ib; idx < ie; ++idx) {
                    const usize o = idx / layout.inner_count;
                    const usize i = idx % layout.inner_count;
                    const Complex<T>* sp = src_base + o * layout.outer_src_step + i * layout.inner_step;
                    T* dp = dst.data() + o * layout.outer_dst_step + i * layout.inner_step;
                    (void)exec_irfft_core(ArrayRef<Complex<T>>(sp, half_bins), MutArrayRef<T>(dp, n),
                                          norm, &w_scratch.arena(), false);
                }
            });
            return Error::ok();
        }

        const usize use_in = (layout.input_len < half_bins) ? layout.input_len : half_bins;
        auto run_strided = [&](Arena& w_arena, usize ib, usize ie) noexcept {
            ArenaTemp wt = w_arena.begin_temp();
            MutArrayRef<Complex<T>> s_half = wt.alloc_slice<Complex<T>>(half_bins, 64);
            MutArrayRef<T> s_out = wt.alloc_slice<T>(n, 64);
            for (usize idx = ib; idx < ie; ++idx) {
                const usize o = idx / layout.inner_count;
                const usize i = idx % layout.inner_count;
                const Complex<T>* sp = src_base + o * layout.outer_src_step + i * layout.inner_step;
                T* dp = dst.data() + o * layout.outer_dst_step + i * layout.inner_step;
                for (usize k = 0; k < use_in; ++k) {
                    s_half[k] = sp[k * src_stride];
                }
                for (usize k = use_in; k < half_bins; ++k) {
                    s_half[k] = Complex<T>(T(0), T(0));
                }
                if (symmetric_full_input) {
                    s_half[0] = Complex<T>(s_half[0].re, T(0));
                    if ((n & 1) == 0) {
                        s_half[half_bins - 1] = Complex<T>(s_half[half_bins - 1].re, T(0));
                    }
                }
                (void)exec_irfft_core(s_half, s_out, norm, &w_arena, false);
                for (usize k = 0; k < n; ++k) {
                    dp[k * dst_stride] = s_out[k];
                }
            }
        };

        if (nt <= 1u) {
            run_strided(base_arena, 0, total_transforms);
            return Error::ok();
        }

        keel::parallel_team(nt, [&](u32 tid, u32 actual_nt, TeamBarrier& /*barrier*/) noexcept {
            ArenaTemp w_scratch = (tid == 0u) ? keel::get_scratch(&conflict_arena, 1) : keel::get_scratch();
            usize ib = 0, ie = 0;
            split_range(total_transforms, tid, actual_nt, ib, ie);
            if (ib < ie) run_strided(w_scratch.arena(), ib, ie);
        });
        return Error::ok();
    }
};

namespace {

// ============================================================================
// Bounded Thread-Local Plan Cache & Dual-Plan Acquisition
// ============================================================================

template <typename T>
struct PlanHolder {
    FftPlan1DT<T> owned{};
    const FftPlan1DT<T>* ptr = nullptr;
};

template <typename T>
[[nodiscard]] Result<PlanHolder<T>> acquire_plan(usize n) {
    if (n == 0 || n > detail::kMaxFftLen) {
        return ErrorCode::InvalidArgument;
    }
    if (n > kMaxCachedFftLen) {
        KEEL_TRY_ASSIGN(FftPlan1DT<T> tmp, FftPlan1DT<T>::create(n, &g_cache_allocator));
        PlanHolder<T> h{};
        h.owned = keel::move(tmp);
        h.ptr = &h.owned;
        return h;
    }

    thread_local LruCache<usize, FftPlan1DT<T>, kPlanLruCapacity> tl_cache(&g_cache_allocator);
    if (FftPlan1DT<T>* hit = tl_cache.get(n)) {
        PlanHolder<T> h{};
        h.ptr = hit;
        return h;
    }
    KEEL_TRY_ASSIGN(FftPlan1DT<T> created, FftPlan1DT<T>::create(n, &g_cache_allocator));
    FftPlan1DT<T>& stored = tl_cache.put(n, keel::move(created));
    PlanHolder<T> h{};
    h.ptr = &stored;
    return h;
}

template <typename T, typename Fn>
[[nodiscard]] Error with_cached_plan(usize n, Allocator* /*alloc*/, Fn&& fn) {
    if (n == 0) return Error::ok();
    KEEL_TRY_ASSIGN(PlanHolder<T> h, acquire_plan<T>(n));
    return fn(*h.ptr);
}

// ============================================================================
// Single-Team L2-Panel-Tiled 2-D Transforms (Zero Global Transpose Buffer!)
// ============================================================================

template <typename T>
[[nodiscard]] Error fft_2d_canonical(ArrayRef<Complex<T>> src, MutArrayRef<Complex<T>> dst,
                                     usize outer_n, usize contig_n,
                                     FftDirection dir, FftNormalization norm,
                                     Arena* explicit_scratch, bool allow_threads, Allocator* alloc) {
    const usize total = detail::sat_mul(outer_n, contig_n);
    if (src.size() != total || dst.size() != total) {
        return ErrorCode::InvalidArgument;
    }
    if (total == 0) return Error::ok();

    if (outer_n == 1) {
        KEEL_TRY_ASSIGN(PlanHolder<T> hp, acquire_plan<T>(contig_n));
        return explicit_scratch ? hp.ptr->exec(src, dir, norm, dst, *explicit_scratch)
                                : hp.ptr->exec(src, dir, norm, dst);
    }
    if (contig_n == 1) {
        KEEL_TRY_ASSIGN(PlanHolder<T> hp, acquire_plan<T>(outer_n));
        return explicit_scratch ? hp.ptr->exec(src, dir, norm, dst, *explicit_scratch)
                                : hp.ptr->exec(src, dir, norm, dst);
    }

    // Acquire both 1D axis plans on the calling thread BEFORE launching parallel workers
    KEEL_TRY_ASSIGN(PlanHolder<T> h_contig, acquire_plan<T>(contig_n));
    PlanHolder<T> h_outer{};
    const FftPlan1DT<T>* p_contig = h_contig.ptr;
    const FftPlan1DT<T>* p_outer = p_contig;
    if (outer_n != contig_n) {
        KEEL_TRY_ASSIGN(h_outer, acquire_plan<T>(outer_n));
        p_outer = h_outer.ptr;
    }

    ArenaTemp shared_s;
    Arena& base_arena = explicit_scratch ? *explicit_scratch : (shared_s = keel::get_scratch(alloc), shared_s.arena());
    Arena* conflict_arena = &base_arena;
    ArenaTemp temp = base_arena.begin_temp();

    const Complex<T>* src_ptr = src.data();
    if (src.data() != dst.data() &&
        byte_ranges_overlap(src.data(), total * sizeof(Complex<T>),
                            dst.data(), total * sizeof(Complex<T>))) {
        MutArrayRef<Complex<T>> snap = temp.alloc_slice<Complex<T>>(total, 64);
        mem_copy(snap.data(), src.data(), total * sizeof(Complex<T>));
        src_ptr = snap.data();
    }

    constexpr usize kMinCols = min_panel_width<T>();
    const usize bw_max = choose_panel_width<T>(outer_n);
    const usize max_possible_panels = (contig_n + kMinCols - 1) / kMinCols;
    const usize p_ld = padded_2d_stride(outer_n);
    const usize total_ops = approx_fft_ops(outer_n, contig_n) + approx_fft_ops(contig_n, outer_n);
    const usize min_par_items = keel::min(outer_n, max_possible_panels);
    const u32 max_cap = (min_par_items > 0 && min_par_items < 65536) ? as<u32>(min_par_items) : 65536u;
    const u32 nt = effective_fft_threads(total_ops, min_parallel_ops<T>(), allow_threads, max_cap);

    auto team_body = [&](u32 tid, u32 actual_nt, TeamBarrier& barrier, Arena& w_arena) noexcept {
        u32 sense = 0u;

        // Pass 1: Contiguous rows `r in [r_beg, r_end)`
        usize r_beg = 0, r_end = 0;
        split_range(outer_n, tid, actual_nt, r_beg, r_end);
        for (usize r = r_beg; r < r_end; ++r) {
            const usize off = r * contig_n;
            (void)p_contig->exec(ArrayRef<Complex<T>>(src_ptr + off, contig_n),
                                 dir, norm,
                                 MutArrayRef<Complex<T>>(dst.data() + off, contig_n),
                                 w_arena);
        }

        if (actual_nt > 1u) {
            barrier.wait(sense);
        }

        // Pass 2: L2-tiled column panels `p in [p_beg, p_end)` (zero global transpose!)
        const usize bw_cur = choose_panel_width<T>(outer_n, contig_n, actual_nt);
        const usize num_col_panels = (contig_n + bw_cur - 1) / bw_cur;
        usize p_beg = 0, p_end = 0;
        split_range(num_col_panels, tid, actual_nt, p_beg, p_end);
        if (p_beg < p_end) {
            ArenaTemp wt = w_arena.begin_temp();
            MutArrayRef<Complex<T>> slab = wt.alloc_slice<Complex<T>>(bw_max * p_ld, 64);
            for (usize p = p_beg; p < p_end; ++p) {
                const usize c0 = p * bw_cur;
                const usize bw = (c0 + bw_cur <= contig_n) ? bw_cur : (contig_n - c0);
                detail::transpose_complex(dst.data() + c0, contig_n, slab.data(), p_ld, outer_n, bw);
                for (usize b = 0; b < bw; ++b) {
                    MutArrayRef<Complex<T>> col_slice(slab.data() + b * p_ld, outer_n);
                    (void)p_outer->exec_inplace(col_slice, dir, norm, w_arena);
                }
                detail::transpose_complex(slab.data(), p_ld, dst.data() + c0, contig_n, bw, outer_n);
            }
        }
    };

    if (nt <= 1u) {
        TeamBarrier single(1u);
        team_body(0u, 1u, single, base_arena);
        return Error::ok();
    }

    keel::parallel_team(nt, [&](u32 tid, u32 actual_nt, TeamBarrier& barrier) noexcept {
        ArenaTemp w_scratch = (tid == 0u) ? keel::get_scratch(&conflict_arena, 1) : keel::get_scratch();
        team_body(tid, actual_nt, barrier, w_scratch.arena());
    });
    return Error::ok();
}

template <typename T>
[[nodiscard]] Error rfft_2d_canonical(ArrayRef<T> src, MutArrayRef<Complex<T>> half_dst,
                                      usize outer_n, usize contig_n,
                                      FftNormalization norm,
                                      Arena* explicit_scratch, bool allow_threads, Allocator* alloc) {
    const usize total_in = detail::sat_mul(outer_n, contig_n);
    const usize half_contig = contig_n / 2 + 1;
    const usize total_out = detail::sat_mul(outer_n, half_contig);
    if (src.size() != total_in || half_dst.size() != total_out) {
        return ErrorCode::InvalidArgument;
    }
    if (total_in == 0) return Error::ok();

    if (outer_n == 1) {
        KEEL_TRY_ASSIGN(PlanHolder<T> hp, acquire_plan<T>(contig_n));
        return explicit_scratch ? hp.ptr->exec_rfft(src, norm, half_dst, *explicit_scratch)
                                : hp.ptr->exec_rfft(src, norm, half_dst);
    }

    KEEL_TRY_ASSIGN(PlanHolder<T> h_contig, acquire_plan<T>(contig_n));
    PlanHolder<T> h_outer{};
    const FftPlan1DT<T>* p_contig = h_contig.ptr;
    const FftPlan1DT<T>* p_outer = p_contig;
    if (outer_n != contig_n) {
        KEEL_TRY_ASSIGN(h_outer, acquire_plan<T>(outer_n));
        p_outer = h_outer.ptr;
    }

    ArenaTemp shared_s;
    Arena& base_arena = explicit_scratch ? *explicit_scratch : (shared_s = keel::get_scratch(alloc), shared_s.arena());
    Arena* conflict_arena = &base_arena;
    ArenaTemp temp = base_arena.begin_temp();

    const bool aliased = byte_ranges_overlap(src.data(), total_in * sizeof(T),
                                             half_dst.data(), total_out * sizeof(Complex<T>));
    MutArrayRef<Complex<T>> pass1_dst = aliased ? temp.alloc_slice<Complex<T>>(total_out, 64) : half_dst;

    constexpr usize kMinCols = min_panel_width<T>();
    const usize bw_max = choose_panel_width<T>(outer_n);
    const usize max_possible_panels = (half_contig + kMinCols - 1) / kMinCols;
    const usize p_ld = padded_2d_stride(outer_n);
    const usize total_ops = approx_fft_ops(outer_n, (contig_n >= 2) ? (contig_n / 2) : 1) +
                            approx_fft_ops(half_contig, outer_n);
    const usize min_par_items = keel::min(outer_n, max_possible_panels);
    const u32 max_cap = (min_par_items > 0 && min_par_items < 65536) ? as<u32>(min_par_items) : 65536u;
    const u32 nt = effective_fft_threads(total_ops, min_parallel_ops<T>(), allow_threads, max_cap);

    auto team_body = [&](u32 tid, u32 actual_nt, TeamBarrier& barrier, Arena& w_arena) noexcept {
        u32 sense = 0u;

        // Pass 1: Real-to-Complex rows `r in [r_beg, r_end)`
        usize r_beg = 0, r_end = 0;
        split_range(outer_n, tid, actual_nt, r_beg, r_end);
        for (usize r = r_beg; r < r_end; ++r) {
            (void)p_contig->exec_rfft(ArrayRef<T>(src.data() + r * contig_n, contig_n),
                                      norm,
                                      MutArrayRef<Complex<T>>(pass1_dst.data() + r * half_contig, half_contig),
                                      w_arena);
        }

        if (actual_nt > 1u) {
            barrier.wait(sense);
        }

        // Pass 2: L2-tiled column panels `p in [p_beg, p_end)` over `half_contig` columns
        const usize bw_cur = choose_panel_width<T>(outer_n, half_contig, actual_nt);
        const usize num_col_panels = (half_contig + bw_cur - 1) / bw_cur;
        usize p_beg = 0, p_end = 0;
        split_range(num_col_panels, tid, actual_nt, p_beg, p_end);
        if (p_beg < p_end) {
            ArenaTemp wt = w_arena.begin_temp();
            MutArrayRef<Complex<T>> slab = wt.alloc_slice<Complex<T>>(bw_max * p_ld, 64);
            for (usize p = p_beg; p < p_end; ++p) {
                const usize c0 = p * bw_cur;
                const usize bw = (c0 + bw_cur <= half_contig) ? bw_cur : (half_contig - c0);
                detail::transpose_complex(pass1_dst.data() + c0, half_contig, slab.data(), p_ld, outer_n, bw);
                for (usize b = 0; b < bw; ++b) {
                    MutArrayRef<Complex<T>> col_slice(slab.data() + b * p_ld, outer_n);
                    (void)p_outer->exec_inplace(col_slice, FftDirection::Forward, norm, w_arena);
                }
                detail::transpose_complex(slab.data(), p_ld, half_dst.data() + c0, half_contig, bw, outer_n);
            }
        }
    };

    if (nt <= 1u) {
        TeamBarrier single(1u);
        team_body(0u, 1u, single, base_arena);
        return Error::ok();
    }

    keel::parallel_team(nt, [&](u32 tid, u32 actual_nt, TeamBarrier& barrier) noexcept {
        ArenaTemp w_scratch = (tid == 0u) ? keel::get_scratch(&conflict_arena, 1) : keel::get_scratch();
        team_body(tid, actual_nt, barrier, w_scratch.arena());
    });
    return Error::ok();
}

template <typename T>
[[nodiscard]] Error irfft_2d_canonical(ArrayRef<Complex<T>> half_src, MutArrayRef<T> dst,
                                       usize outer_n, usize contig_n,
                                       FftNormalization norm,
                                       Arena* explicit_scratch, bool allow_threads, Allocator* alloc) {
    const usize total_out = detail::sat_mul(outer_n, contig_n);
    const usize half_contig = contig_n / 2 + 1;
    const usize total_in = detail::sat_mul(outer_n, half_contig);
    if (half_src.size() != total_in || dst.size() != total_out) {
        return ErrorCode::InvalidArgument;
    }
    if (total_out == 0) return Error::ok();

    if (outer_n == 1) {
        KEEL_TRY_ASSIGN(PlanHolder<T> hp, acquire_plan<T>(contig_n));
        return explicit_scratch ? hp.ptr->exec_irfft(half_src, norm, dst, *explicit_scratch)
                                : hp.ptr->exec_irfft(half_src, norm, dst);
    }

    KEEL_TRY_ASSIGN(PlanHolder<T> h_contig, acquire_plan<T>(contig_n));
    PlanHolder<T> h_outer{};
    const FftPlan1DT<T>* p_contig = h_contig.ptr;
    const FftPlan1DT<T>* p_outer = p_contig;
    if (outer_n != contig_n) {
        KEEL_TRY_ASSIGN(h_outer, acquire_plan<T>(outer_n));
        p_outer = h_outer.ptr;
    }

    ArenaTemp shared_s;
    Arena& base_arena = explicit_scratch ? *explicit_scratch : (shared_s = keel::get_scratch(alloc), shared_s.arena());
    Arena* conflict_arena = &base_arena;
    ArenaTemp temp = base_arena.begin_temp();

    MutArrayRef<Complex<T>> buf_h = temp.alloc_slice<Complex<T>>(total_in, 64);

    constexpr usize kMinCols = min_panel_width<T>();
    const usize bw_max = choose_panel_width<T>(outer_n);
    const usize max_possible_panels = (half_contig + kMinCols - 1) / kMinCols;
    const usize p_ld = padded_2d_stride(outer_n);
    const usize total_ops = approx_fft_ops(half_contig, outer_n) +
                            approx_fft_ops(outer_n, (contig_n >= 2) ? (contig_n / 2) : 1);
    const usize min_par_items = keel::min(outer_n, max_possible_panels);
    const u32 max_cap = (min_par_items > 0 && min_par_items < 65536) ? as<u32>(min_par_items) : 65536u;
    const u32 nt = effective_fft_threads(total_ops, min_parallel_ops<T>(), allow_threads, max_cap);

    auto team_body = [&](u32 tid, u32 actual_nt, TeamBarrier& barrier, Arena& w_arena) noexcept {
        u32 sense = 0u;

        // Pass 1: L2-tiled inverse C2C column panels `half_src -> buf_h`
        const usize bw_cur = choose_panel_width<T>(outer_n, half_contig, actual_nt);
        const usize num_col_panels = (half_contig + bw_cur - 1) / bw_cur;
        usize p_beg = 0, p_end = 0;
        split_range(num_col_panels, tid, actual_nt, p_beg, p_end);
        if (p_beg < p_end) {
            ArenaTemp wt = w_arena.begin_temp();
            MutArrayRef<Complex<T>> slab = wt.alloc_slice<Complex<T>>(bw_max * p_ld, 64);
            for (usize p = p_beg; p < p_end; ++p) {
                const usize c0 = p * bw_cur;
                const usize bw = (c0 + bw_cur <= half_contig) ? bw_cur : (half_contig - c0);
                detail::transpose_complex(half_src.data() + c0, half_contig, slab.data(), p_ld, outer_n, bw);
                for (usize b = 0; b < bw; ++b) {
                    MutArrayRef<Complex<T>> col_slice(slab.data() + b * p_ld, outer_n);
                    (void)p_outer->exec_inplace(col_slice, FftDirection::Inverse, norm, w_arena);
                }
                detail::transpose_complex(slab.data(), p_ld, buf_h.data() + c0, half_contig, bw, outer_n);
            }
        }

        if (actual_nt > 1u) {
            barrier.wait(sense);
        }

        // Pass 2: Contiguous IRFFT rows `buf_h -> dst`
        usize r_beg = 0, r_end = 0;
        split_range(outer_n, tid, actual_nt, r_beg, r_end);
        for (usize r = r_beg; r < r_end; ++r) {
            (void)p_contig->exec_irfft(ArrayRef<Complex<T>>(buf_h.data() + r * half_contig, half_contig),
                                       norm,
                                       MutArrayRef<T>(dst.data() + r * contig_n, contig_n),
                                       w_arena);
        }
    };

    if (nt <= 1u) {
        TeamBarrier single(1u);
        team_body(0u, 1u, single, base_arena);
        return Error::ok();
    }

    keel::parallel_team(nt, [&](u32 tid, u32 actual_nt, TeamBarrier& barrier) noexcept {
        ArenaTemp w_scratch = (tid == 0u) ? keel::get_scratch(&conflict_arena, 1) : keel::get_scratch();
        team_body(tid, actual_nt, barrier, w_scratch.arena());
    });
    return Error::ok();
}

} // namespace

// ============================================================================
// FftPlan1DT<T> Member Implementations
// ============================================================================

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
void FftPlan1DT<T>::destroy() noexcept {
    if (m_impl != nullptr) {
        m_impl->~Impl();
        m_alloc->free_bytes(m_impl, sizeof(Impl), alignof(Impl));
        m_impl = nullptr;
        m_alloc = nullptr;
    }
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Result<FftPlan1DT<T>> FftPlan1DT<T>::create(usize n, Allocator* alloc) {
    if (n == 0 || n > detail::kMaxFftLen) {
        return ErrorCode::InvalidArgument;
    }
    Allocator* actual_alloc = alloc ? alloc : default_allocator();
    Impl* impl = Impl::build(n, actual_alloc, true);
    if (!impl) {
        return ErrorCode::Overflow;
    }
    return FftPlan1DT<T>(impl, actual_alloc);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Result<FftPlan1DT<T>> FftPlan1DT<T>::clone(Allocator* alloc) const {
    if (!m_impl) return FftPlan1DT<T>();
    Allocator* actual_alloc = alloc ? alloc : m_alloc;
    Impl* cloned = Impl::clone(m_impl, actual_alloc);
    if (!cloned) {
        return ErrorCode::Overflow;
    }
    return FftPlan1DT<T>(cloned, actual_alloc);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
usize FftPlan1DT<T>::size() const noexcept {
    return m_impl ? m_impl->n : 0;
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
bool FftPlan1DT<T>::is_power_of_two() const noexcept {
    return m_impl ? m_impl->pow2 : false;
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
bool FftPlan1DT<T>::is_smooth() const noexcept {
    return m_impl ? (m_impl->algo != FftAlgorithm::Bluestein) : false;
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
FftAlgorithm FftPlan1DT<T>::algorithm() const noexcept {
    return m_impl ? m_impl->algo : FftAlgorithm::Trivial;
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
usize FftPlan1DT<T>::scratch_bytes() const noexcept {
    return m_impl ? m_impl->max_scratch_bytes : 0;
}

// --- Explicit Real-Time Arena Overloads (Deterministic Single-Threaded) ---

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan1DT<T>::exec_inplace(MutArrayRef<ComplexType> buf, FftDirection dir,
                                  FftNormalization norm, Arena& scratch) const {
    if (m_impl == nullptr || buf.size() != m_impl->n) {
        return ErrorCode::InvalidArgument;
    }
    const T scale = detail::compute_norm_scale<T>(m_impl->n, dir, norm);
    m_impl->exec_c2c_dispatch(buf.data(), m_impl->n, buf.data(), dir, scale, &scratch, false);
    return Error::ok();
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan1DT<T>::exec(ArrayRef<ComplexType> src, FftDirection dir, FftNormalization norm,
                          MutArrayRef<ComplexType> dst, Arena& scratch) const {
    if (m_impl == nullptr || dst.size() != m_impl->n) {
        return ErrorCode::InvalidArgument;
    }
    const T scale = detail::compute_norm_scale<T>(m_impl->n, dir, norm);
    if (src.data() != dst.data() &&
        src.data() < dst.data() + dst.size() &&
        dst.data() < src.data() + src.size()) {
        ArenaTemp temp = scratch.begin_temp();
        const usize use_len = (src.size() < m_impl->n) ? src.size() : m_impl->n;
        MutArrayRef<ComplexType> snap = temp.alloc_slice<ComplexType>(use_len, 64);
        if (use_len > 0) mem_copy(snap.data(), src.data(), use_len * sizeof(ComplexType));
        m_impl->exec_c2c_dispatch(snap.data(), use_len, dst.data(), dir, scale, &scratch, false);
        return Error::ok();
    }
    m_impl->exec_c2c_dispatch(src.data(), src.size(), dst.data(), dir, scale, &scratch, false);
    return Error::ok();
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan1DT<T>::exec_rfft(ArrayRef<Real> real_src, FftNormalization norm,
                               MutArrayRef<ComplexType> half_spectrum_dst, Arena& scratch) const {
    if (m_impl == nullptr || half_spectrum_dst.size() != m_impl->n / 2 + 1) {
        return ErrorCode::InvalidArgument;
    }
    m_impl->exec_rfft_core(real_src, half_spectrum_dst.data(), false, norm, &scratch, false);
    return Error::ok();
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan1DT<T>::exec_real_to_complex(ArrayRef<Real> real_src, FftNormalization norm,
                                          MutArrayRef<ComplexType> full_dst, Arena& scratch) const {
    if (m_impl == nullptr || full_dst.size() != m_impl->n) {
        return ErrorCode::InvalidArgument;
    }
    m_impl->exec_rfft_core(real_src, full_dst.data(), true, norm, &scratch, false);
    return Error::ok();
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan1DT<T>::exec_irfft(ArrayRef<ComplexType> half_spectrum_src, FftNormalization norm,
                                MutArrayRef<Real> real_dst, Arena& scratch) const {
    if (m_impl == nullptr) {
        return ErrorCode::InvalidArgument;
    }
    return m_impl->exec_irfft_core(half_spectrum_src, real_dst, norm, &scratch, false);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan1DT<T>::exec_symmetric_ifft(ArrayRef<ComplexType> src, FftNormalization norm,
                                         MutArrayRef<Real> real_dst, Arena& scratch) const {
    if (m_impl == nullptr || real_dst.size() != m_impl->n) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = m_impl->n;
    const usize half_bins = n / 2 + 1;
    ArenaTemp temp = scratch.begin_temp();
    MutArrayRef<ComplexType> clean_half = temp.alloc_slice<ComplexType>(half_bins, 64);
    const usize use_len = (src.size() < half_bins) ? src.size() : half_bins;
    if (use_len > 0) {
        mem_copy(clean_half.data(), src.data(), use_len * sizeof(ComplexType));
    }
    for (usize k = use_len; k < half_bins; ++k) {
        clean_half[k] = ComplexType(T(0), T(0));
    }
    clean_half[0] = ComplexType(clean_half[0].re, T(0));
    if ((n & 1) == 0) {
        clean_half[half_bins - 1] = ComplexType(clean_half[half_bins - 1].re, T(0));
    }
    return m_impl->exec_irfft_core(clean_half, real_dst, norm, &scratch, false);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan1DT<T>::exec_batch(ArrayRef<ComplexType> src, const FftBatchLayout& layout,
                                FftDirection dir, FftNormalization norm,
                                MutArrayRef<ComplexType> dst, Arena& scratch) const {
    if (m_impl == nullptr) return ErrorCode::InvalidArgument;
    return m_impl->exec_batch_c2c(src, dst, layout, dir, norm, &scratch, false);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan1DT<T>::exec_batch_real(ArrayRef<Real> src, const FftBatchLayout& layout,
                                     FftNormalization norm, MutArrayRef<ComplexType> dst,
                                     Arena& scratch) const {
    if (m_impl == nullptr) return ErrorCode::InvalidArgument;
    return m_impl->exec_batch_r2c(src, dst, layout, true, norm, &scratch, false);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan1DT<T>::exec_batch_rfft(ArrayRef<Real> src, const FftBatchLayout& layout,
                                     FftNormalization norm, MutArrayRef<ComplexType> half_dst,
                                     Arena& scratch) const {
    if (m_impl == nullptr) return ErrorCode::InvalidArgument;
    return m_impl->exec_batch_r2c(src, half_dst, layout, false, norm, &scratch, false);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan1DT<T>::exec_batch_irfft(ArrayRef<ComplexType> half_src, const FftBatchLayout& layout,
                                      FftNormalization norm, MutArrayRef<Real> dst,
                                      Arena& scratch) const {
    if (m_impl == nullptr) return ErrorCode::InvalidArgument;
    return m_impl->exec_batch_irfft(half_src, dst, layout, false, norm, &scratch, false);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan1DT<T>::exec_batch_symmetric_ifft(ArrayRef<ComplexType> src, const FftBatchLayout& layout,
                                               FftNormalization norm, MutArrayRef<Real> dst,
                                               Arena& scratch) const {
    if (m_impl == nullptr) return ErrorCode::InvalidArgument;
    return m_impl->exec_batch_irfft(src, dst, layout, true, norm, &scratch, false);
}

// --- Standard Thread-Aware Overloads (Auto Multi-Threading for Large Transforms & Batches) ---

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan1DT<T>::exec_inplace(MutArrayRef<ComplexType> buf,
                                  FftDirection dir, FftNormalization norm) const {
    if (m_impl == nullptr || buf.size() != m_impl->n) {
        return ErrorCode::InvalidArgument;
    }
    const T scale = detail::compute_norm_scale<T>(m_impl->n, dir, norm);
    m_impl->exec_c2c_dispatch(buf.data(), m_impl->n, buf.data(), dir, scale, nullptr, true);
    return Error::ok();
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan1DT<T>::exec(ArrayRef<ComplexType> src, FftDirection dir, FftNormalization norm,
                          MutArrayRef<ComplexType> dst) const {
    if (m_impl == nullptr || dst.size() != m_impl->n) {
        return ErrorCode::InvalidArgument;
    }
    const T scale = detail::compute_norm_scale<T>(m_impl->n, dir, norm);
    if (src.data() != dst.data() &&
        src.data() < dst.data() + dst.size() &&
        dst.data() < src.data() + src.size()) {
        ArenaTemp s = keel::get_scratch(m_alloc);
        const usize use_len = (src.size() < m_impl->n) ? src.size() : m_impl->n;
        MutArrayRef<ComplexType> snap = s.alloc_slice<ComplexType>(use_len, 64);
        if (use_len > 0) mem_copy(snap.data(), src.data(), use_len * sizeof(ComplexType));
        m_impl->exec_c2c_dispatch(snap.data(), use_len, dst.data(), dir, scale, nullptr, true);
        return Error::ok();
    }
    m_impl->exec_c2c_dispatch(src.data(), src.size(), dst.data(), dir, scale, nullptr, true);
    return Error::ok();
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan1DT<T>::exec_rfft(ArrayRef<Real> real_src, FftNormalization norm,
                               MutArrayRef<ComplexType> half_spectrum_dst) const {
    if (m_impl == nullptr || half_spectrum_dst.size() != m_impl->n / 2 + 1) {
        return ErrorCode::InvalidArgument;
    }
    m_impl->exec_rfft_core(real_src, half_spectrum_dst.data(), false, norm, nullptr, true);
    return Error::ok();
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan1DT<T>::exec_real_to_complex(ArrayRef<Real> real_src, FftNormalization norm,
                                          MutArrayRef<ComplexType> full_dst) const {
    if (m_impl == nullptr || full_dst.size() != m_impl->n) {
        return ErrorCode::InvalidArgument;
    }
    m_impl->exec_rfft_core(real_src, full_dst.data(), true, norm, nullptr, true);
    return Error::ok();
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan1DT<T>::exec_irfft(ArrayRef<ComplexType> half_spectrum_src, FftNormalization norm,
                                MutArrayRef<Real> real_dst) const {
    if (m_impl == nullptr) {
        return ErrorCode::InvalidArgument;
    }
    return m_impl->exec_irfft_core(half_spectrum_src, real_dst, norm, nullptr, true);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan1DT<T>::exec_symmetric_ifft(ArrayRef<ComplexType> src, FftNormalization norm,
                                         MutArrayRef<Real> real_dst) const {
    if (m_impl == nullptr || real_dst.size() != m_impl->n) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = m_impl->n;
    const usize half_bins = n / 2 + 1;
    ArenaTemp temp = keel::get_scratch(m_alloc);
    MutArrayRef<ComplexType> clean_half = temp.alloc_slice<ComplexType>(half_bins, 64);
    const usize use_len = (src.size() < half_bins) ? src.size() : half_bins;
    if (use_len > 0) {
        mem_copy(clean_half.data(), src.data(), use_len * sizeof(ComplexType));
    }
    for (usize k = use_len; k < half_bins; ++k) {
        clean_half[k] = ComplexType(T(0), T(0));
    }
    clean_half[0] = ComplexType(clean_half[0].re, T(0));
    if ((n & 1) == 0) {
        clean_half[half_bins - 1] = ComplexType(clean_half[half_bins - 1].re, T(0));
    }
    return m_impl->exec_irfft_core(clean_half, real_dst, norm, nullptr, true);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan1DT<T>::exec_batch(ArrayRef<ComplexType> src, const FftBatchLayout& layout,
                                FftDirection dir, FftNormalization norm,
                                MutArrayRef<ComplexType> dst) const {
    if (m_impl == nullptr) return ErrorCode::InvalidArgument;
    return m_impl->exec_batch_c2c(src, dst, layout, dir, norm, nullptr, true);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan1DT<T>::exec_batch_real(ArrayRef<Real> src, const FftBatchLayout& layout,
                                     FftNormalization norm, MutArrayRef<ComplexType> dst) const {
    if (m_impl == nullptr) return ErrorCode::InvalidArgument;
    return m_impl->exec_batch_r2c(src, dst, layout, true, norm, nullptr, true);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan1DT<T>::exec_batch_rfft(ArrayRef<Real> src, const FftBatchLayout& layout,
                                     FftNormalization norm, MutArrayRef<ComplexType> half_dst) const {
    if (m_impl == nullptr) return ErrorCode::InvalidArgument;
    return m_impl->exec_batch_r2c(src, half_dst, layout, false, norm, nullptr, true);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan1DT<T>::exec_batch_irfft(ArrayRef<ComplexType> half_src, const FftBatchLayout& layout,
                                      FftNormalization norm, MutArrayRef<Real> dst) const {
    if (m_impl == nullptr) return ErrorCode::InvalidArgument;
    return m_impl->exec_batch_irfft(half_src, dst, layout, false, norm, nullptr, true);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan1DT<T>::exec_batch_symmetric_ifft(ArrayRef<ComplexType> src, const FftBatchLayout& layout,
                                               FftNormalization norm, MutArrayRef<Real> dst) const {
    if (m_impl == nullptr) return ErrorCode::InvalidArgument;
    return m_impl->exec_batch_irfft(src, dst, layout, true, norm, nullptr, true);
}

template class FftPlan1DT<f64>;
template class FftPlan1DT<f32>;

// ============================================================================
// Stateless 1-D Wrappers (f64 & f32)
// ============================================================================

Error fft_1d_inplace(MutArrayRef<c64> buf, FftNormalization norm, Allocator* alloc) {
    if (buf.empty()) return Error::ok();
    return with_cached_plan<f64>(buf.size(), alloc, [&](const FftPlan1D& p) {
        return p.exec_inplace(buf, FftDirection::Forward, norm);
    });
}

Error ifft_1d_inplace(MutArrayRef<c64> buf, FftNormalization norm, Allocator* alloc) {
    if (buf.empty()) return Error::ok();
    return with_cached_plan<f64>(buf.size(), alloc, [&](const FftPlan1D& p) {
        return p.exec_inplace(buf, FftDirection::Inverse, norm);
    });
}

Error fft_1d(ArrayRef<c64> src, FftNormalization norm, MutArrayRef<c64> dst, Allocator* alloc) {
    if (dst.empty()) return src.empty() ? Error::ok() : Error(ErrorCode::InvalidArgument);
    return with_cached_plan<f64>(dst.size(), alloc, [&](const FftPlan1D& p) {
        return p.exec(src, FftDirection::Forward, norm, dst);
    });
}

Error ifft_1d(ArrayRef<c64> src, FftNormalization norm, MutArrayRef<c64> dst, Allocator* alloc) {
    if (dst.empty()) return src.empty() ? Error::ok() : Error(ErrorCode::InvalidArgument);
    return with_cached_plan<f64>(dst.size(), alloc, [&](const FftPlan1D& p) {
        return p.exec(src, FftDirection::Inverse, norm, dst);
    });
}

Error fft_1d_real(ArrayRef<f64> src, FftNormalization norm, MutArrayRef<c64> dst, Allocator* alloc) {
    if (dst.empty()) return src.empty() ? Error::ok() : Error(ErrorCode::InvalidArgument);
    return with_cached_plan<f64>(dst.size(), alloc, [&](const FftPlan1D& p) {
        return p.exec_real_to_complex(src, norm, dst);
    });
}

Error rfft_1d(ArrayRef<f64> src, FftNormalization norm, MutArrayRef<c64> half_dst, Allocator* alloc) {
    if (src.empty()) {
        return half_dst.empty() ? Error::ok() : Error(ErrorCode::InvalidArgument);
    }
    if (half_dst.empty()) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = (half_dst.size() == src.size() / 2 + 1)
                        ? src.size()
                        : ((half_dst.size() == 1) ? usize{1} : ((half_dst.size() - 1) * 2));
    return with_cached_plan<f64>(n, alloc, [&](const FftPlan1D& p) {
        return p.exec_rfft(src, norm, half_dst);
    });
}

Error irfft_1d(ArrayRef<c64> half_src, usize n, FftNormalization norm,
               MutArrayRef<f64> dst, Allocator* alloc) {
    if (n == 0) {
        return (half_src.empty() && dst.empty()) ? Error::ok() : Error(ErrorCode::InvalidArgument);
    }
    if (dst.size() != n || half_src.size() != n / 2 + 1) {
        return ErrorCode::InvalidArgument;
    }
    return with_cached_plan<f64>(n, alloc, [&](const FftPlan1D& p) {
        return p.exec_irfft(half_src, norm, dst);
    });
}

Error ifft_1d_symmetric(ArrayRef<c64> src, FftNormalization norm, MutArrayRef<f64> dst, Allocator* alloc) {
    if (dst.empty()) return src.empty() ? Error::ok() : Error(ErrorCode::InvalidArgument);
    return with_cached_plan<f64>(dst.size(), alloc, [&](const FftPlan1D& p) {
        return p.exec_symmetric_ifft(src, norm, dst);
    });
}

Error fft_1d_inplace(MutArrayRef<c32> buf, FftNormalization norm, Allocator* alloc) {
    if (buf.empty()) return Error::ok();
    return with_cached_plan<f32>(buf.size(), alloc, [&](const FftPlan1DF32& p) {
        return p.exec_inplace(buf, FftDirection::Forward, norm);
    });
}

Error ifft_1d_inplace(MutArrayRef<c32> buf, FftNormalization norm, Allocator* alloc) {
    if (buf.empty()) return Error::ok();
    return with_cached_plan<f32>(buf.size(), alloc, [&](const FftPlan1DF32& p) {
        return p.exec_inplace(buf, FftDirection::Inverse, norm);
    });
}

Error fft_1d(ArrayRef<c32> src, FftNormalization norm, MutArrayRef<c32> dst, Allocator* alloc) {
    if (dst.empty()) return src.empty() ? Error::ok() : Error(ErrorCode::InvalidArgument);
    return with_cached_plan<f32>(dst.size(), alloc, [&](const FftPlan1DF32& p) {
        return p.exec(src, FftDirection::Forward, norm, dst);
    });
}

Error ifft_1d(ArrayRef<c32> src, FftNormalization norm, MutArrayRef<c32> dst, Allocator* alloc) {
    if (dst.empty()) return src.empty() ? Error::ok() : Error(ErrorCode::InvalidArgument);
    return with_cached_plan<f32>(dst.size(), alloc, [&](const FftPlan1DF32& p) {
        return p.exec(src, FftDirection::Inverse, norm, dst);
    });
}

Error fft_1d_real(ArrayRef<f32> src, FftNormalization norm, MutArrayRef<c32> dst, Allocator* alloc) {
    if (dst.empty()) return src.empty() ? Error::ok() : Error(ErrorCode::InvalidArgument);
    return with_cached_plan<f32>(dst.size(), alloc, [&](const FftPlan1DF32& p) {
        return p.exec_real_to_complex(src, norm, dst);
    });
}

Error rfft_1d(ArrayRef<f32> src, FftNormalization norm, MutArrayRef<c32> half_dst, Allocator* alloc) {
    if (src.empty()) {
        return half_dst.empty() ? Error::ok() : Error(ErrorCode::InvalidArgument);
    }
    if (half_dst.empty()) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = (half_dst.size() == src.size() / 2 + 1)
                        ? src.size()
                        : ((half_dst.size() == 1) ? usize{1} : ((half_dst.size() - 1) * 2));
    return with_cached_plan<f32>(n, alloc, [&](const FftPlan1DF32& p) {
        return p.exec_rfft(src, norm, half_dst);
    });
}

Error irfft_1d(ArrayRef<c32> half_src, usize n, FftNormalization norm,
               MutArrayRef<f32> dst, Allocator* alloc) {
    if (n == 0) {
        return (half_src.empty() && dst.empty()) ? Error::ok() : Error(ErrorCode::InvalidArgument);
    }
    if (dst.size() != n || half_src.size() != n / 2 + 1) {
        return ErrorCode::InvalidArgument;
    }
    return with_cached_plan<f32>(n, alloc, [&](const FftPlan1DF32& p) {
        return p.exec_irfft(half_src, norm, dst);
    });
}

Error ifft_1d_symmetric(ArrayRef<c32> src, FftNormalization norm, MutArrayRef<f32> dst, Allocator* alloc) {
    if (dst.empty()) return src.empty() ? Error::ok() : Error(ErrorCode::InvalidArgument);
    return with_cached_plan<f32>(dst.size(), alloc, [&](const FftPlan1DF32& p) {
        return p.exec_symmetric_ifft(src, norm, dst);
    });
}

// ============================================================================
// Stateless Batched Wrappers (f64 & f32)
// ============================================================================

Error fft_batch(ArrayRef<c64> src, const FftBatchLayout& layout,
                FftDirection dir, FftNormalization norm, MutArrayRef<c64> dst, Allocator* alloc) {
    if (layout.effective_fft_len() == 0) {
        return (layout.outer_count == 0 || layout.inner_count == 0)
                   ? Error::ok()
                   : Error(ErrorCode::InvalidArgument);
    }
    return with_cached_plan<f64>(layout.effective_fft_len(), alloc, [&](const FftPlan1D& p) {
        return p.exec_batch(src, layout, dir, norm, dst);
    });
}

Error fft_batch_real(ArrayRef<f64> src, const FftBatchLayout& layout,
                     FftNormalization norm, MutArrayRef<c64> dst, Allocator* alloc) {
    if (layout.effective_fft_len() == 0) {
        return (layout.outer_count == 0 || layout.inner_count == 0)
                   ? Error::ok()
                   : Error(ErrorCode::InvalidArgument);
    }
    return with_cached_plan<f64>(layout.effective_fft_len(), alloc, [&](const FftPlan1D& p) {
        return p.exec_batch_real(src, layout, norm, dst);
    });
}

Error rfft_batch(ArrayRef<f64> src, const FftBatchLayout& layout,
                 FftNormalization norm, MutArrayRef<c64> half_dst, Allocator* alloc) {
    if (layout.effective_fft_len() == 0) {
        return (layout.outer_count == 0 || layout.inner_count == 0)
                   ? Error::ok()
                   : Error(ErrorCode::InvalidArgument);
    }
    return with_cached_plan<f64>(layout.effective_fft_len(), alloc, [&](const FftPlan1D& p) {
        return p.exec_batch_rfft(src, layout, norm, half_dst);
    });
}

Error irfft_batch(ArrayRef<c64> half_src, const FftBatchLayout& layout,
                  FftNormalization norm, MutArrayRef<f64> dst, Allocator* alloc) {
    const usize n = (layout.fft_len > 0)
                        ? layout.fft_len
                        : ((layout.input_len == 0)
                               ? usize{0}
                               : ((layout.input_len == 1) ? usize{1} : (layout.input_len - 1) * 2));
    if (n == 0) {
        return (layout.outer_count == 0 || layout.inner_count == 0)
                   ? Error::ok()
                   : Error(ErrorCode::InvalidArgument);
    }
    return with_cached_plan<f64>(n, alloc, [&](const FftPlan1D& p) {
        return p.exec_batch_irfft(half_src, layout, norm, dst);
    });
}

Error ifft_batch_symmetric(ArrayRef<c64> src, const FftBatchLayout& layout,
                           FftNormalization norm, MutArrayRef<f64> dst, Allocator* alloc) {
    if (layout.effective_fft_len() == 0) {
        return (layout.outer_count == 0 || layout.inner_count == 0)
                   ? Error::ok()
                   : Error(ErrorCode::InvalidArgument);
    }
    return with_cached_plan<f64>(layout.effective_fft_len(), alloc, [&](const FftPlan1D& p) {
        return p.exec_batch_symmetric_ifft(src, layout, norm, dst);
    });
}

Error fft_batch(ArrayRef<c32> src, const FftBatchLayout& layout,
                FftDirection dir, FftNormalization norm, MutArrayRef<c32> dst, Allocator* alloc) {
    if (layout.effective_fft_len() == 0) {
        return (layout.outer_count == 0 || layout.inner_count == 0)
                   ? Error::ok()
                   : Error(ErrorCode::InvalidArgument);
    }
    return with_cached_plan<f32>(layout.effective_fft_len(), alloc, [&](const FftPlan1DF32& p) {
        return p.exec_batch(src, layout, dir, norm, dst);
    });
}

Error fft_batch_real(ArrayRef<f32> src, const FftBatchLayout& layout,
                     FftNormalization norm, MutArrayRef<c32> dst, Allocator* alloc) {
    if (layout.effective_fft_len() == 0) {
        return (layout.outer_count == 0 || layout.inner_count == 0)
                   ? Error::ok()
                   : Error(ErrorCode::InvalidArgument);
    }
    return with_cached_plan<f32>(layout.effective_fft_len(), alloc, [&](const FftPlan1DF32& p) {
        return p.exec_batch_real(src, layout, norm, dst);
    });
}

Error rfft_batch(ArrayRef<f32> src, const FftBatchLayout& layout,
                 FftNormalization norm, MutArrayRef<c32> half_dst, Allocator* alloc) {
    if (layout.effective_fft_len() == 0) {
        return (layout.outer_count == 0 || layout.inner_count == 0)
                   ? Error::ok()
                   : Error(ErrorCode::InvalidArgument);
    }
    return with_cached_plan<f32>(layout.effective_fft_len(), alloc, [&](const FftPlan1DF32& p) {
        return p.exec_batch_rfft(src, layout, norm, half_dst);
    });
}

Error irfft_batch(ArrayRef<c32> half_src, const FftBatchLayout& layout,
                  FftNormalization norm, MutArrayRef<f32> dst, Allocator* alloc) {
    const usize n = (layout.fft_len > 0)
                        ? layout.fft_len
                        : ((layout.input_len == 0)
                               ? usize{0}
                               : ((layout.input_len == 1) ? usize{1} : (layout.input_len - 1) * 2));
    if (n == 0) {
        return (layout.outer_count == 0 || layout.inner_count == 0)
                   ? Error::ok()
                   : Error(ErrorCode::InvalidArgument);
    }
    return with_cached_plan<f32>(n, alloc, [&](const FftPlan1DF32& p) {
        return p.exec_batch_irfft(half_src, layout, norm, dst);
    });
}

Error ifft_batch_symmetric(ArrayRef<c32> src, const FftBatchLayout& layout,
                           FftNormalization norm, MutArrayRef<f32> dst, Allocator* alloc) {
    if (layout.effective_fft_len() == 0) {
        return (layout.outer_count == 0 || layout.inner_count == 0)
                   ? Error::ok()
                   : Error(ErrorCode::InvalidArgument);
    }
    return with_cached_plan<f32>(layout.effective_fft_len(), alloc, [&](const FftPlan1DF32& p) {
        return p.exec_batch_symmetric_ifft(src, layout, norm, dst);
    });
}

// ============================================================================
// High-Level 2-D Transforms (Column-Major MatRef & Row-Major RowMatRef)
// ============================================================================

// --- f64 Column-Major (`MatRef` / `MutMatRef`) ---
Error fft_2d(MatRef<c64> src, FftDirection dir, FftNormalization norm,
             MutMatRef<c64> dst, Arena& scratch) {
    if (src.empty() && dst.empty()) return Error::ok();
    if (src.rows() != dst.rows() || src.cols() != dst.cols()) return ErrorCode::InvalidArgument;
    return fft_2d_canonical<f64>(src.flat(), dst.flat(), src.cols(), src.rows(), dir, norm, &scratch, false, nullptr);
}

Error fft_2d(MatRef<c64> src, FftDirection dir, FftNormalization norm,
             MutMatRef<c64> dst, Allocator* alloc) {
    if (src.empty() && dst.empty()) return Error::ok();
    if (src.rows() != dst.rows() || src.cols() != dst.cols()) return ErrorCode::InvalidArgument;
    return fft_2d_canonical<f64>(src.flat(), dst.flat(), src.cols(), src.rows(), dir, norm, nullptr, true, alloc);
}

Error rfft_2d(MatRef<f64> src, FftNormalization norm, MutMatRef<c64> half_dst, Arena& scratch) {
    if (src.empty() && half_dst.empty()) return Error::ok();
    if (src.empty() || half_dst.rows() != src.rows() / 2 + 1 || half_dst.cols() != src.cols()) {
        return ErrorCode::InvalidArgument;
    }
    return rfft_2d_canonical<f64>(src.flat(), half_dst.flat(), src.cols(), src.rows(), norm, &scratch, false, nullptr);
}

Error rfft_2d(MatRef<f64> src, FftNormalization norm, MutMatRef<c64> half_dst, Allocator* alloc) {
    if (src.empty() && half_dst.empty()) return Error::ok();
    if (src.empty() || half_dst.rows() != src.rows() / 2 + 1 || half_dst.cols() != src.cols()) {
        return ErrorCode::InvalidArgument;
    }
    return rfft_2d_canonical<f64>(src.flat(), half_dst.flat(), src.cols(), src.rows(), norm, nullptr, true, alloc);
}

Error irfft_2d(MatRef<c64> half_src, FftNormalization norm, MutMatRef<f64> dst, Arena& scratch) {
    if (half_src.empty() && dst.empty()) return Error::ok();
    if (dst.empty() || half_src.rows() != dst.rows() / 2 + 1 || half_src.cols() != dst.cols()) {
        return ErrorCode::InvalidArgument;
    }
    return irfft_2d_canonical<f64>(half_src.flat(), dst.flat(), dst.cols(), dst.rows(), norm, &scratch, false, nullptr);
}

Error irfft_2d(MatRef<c64> half_src, FftNormalization norm, MutMatRef<f64> dst, Allocator* alloc) {
    if (half_src.empty() && dst.empty()) return Error::ok();
    if (dst.empty() || half_src.rows() != dst.rows() / 2 + 1 || half_src.cols() != dst.cols()) {
        return ErrorCode::InvalidArgument;
    }
    return irfft_2d_canonical<f64>(half_src.flat(), dst.flat(), dst.cols(), dst.rows(), norm, nullptr, true, alloc);
}

// --- f64 Row-Major (`RowMatRef` / `MutRowMatRef`) ---
Error fft_2d(RowMatRef<c64> src, FftDirection dir, FftNormalization norm,
             MutRowMatRef<c64> dst, Arena& scratch) {
    if (src.empty() && dst.empty()) return Error::ok();
    if (src.rows() != dst.rows() || src.cols() != dst.cols()) return ErrorCode::InvalidArgument;
    return fft_2d_canonical<f64>(src.flat(), dst.flat(), src.rows(), src.cols(), dir, norm, &scratch, false, nullptr);
}

Error fft_2d(RowMatRef<c64> src, FftDirection dir, FftNormalization norm,
             MutRowMatRef<c64> dst, Allocator* alloc) {
    if (src.empty() && dst.empty()) return Error::ok();
    if (src.rows() != dst.rows() || src.cols() != dst.cols()) return ErrorCode::InvalidArgument;
    return fft_2d_canonical<f64>(src.flat(), dst.flat(), src.rows(), src.cols(), dir, norm, nullptr, true, alloc);
}

Error rfft_2d(RowMatRef<f64> src, FftNormalization norm, MutRowMatRef<c64> half_dst, Arena& scratch) {
    if (src.empty() && half_dst.empty()) return Error::ok();
    if (src.empty() || half_dst.rows() != src.rows() || half_dst.cols() != src.cols() / 2 + 1) {
        return ErrorCode::InvalidArgument;
    }
    return rfft_2d_canonical<f64>(src.flat(), half_dst.flat(), src.rows(), src.cols(), norm, &scratch, false, nullptr);
}

Error rfft_2d(RowMatRef<f64> src, FftNormalization norm, MutRowMatRef<c64> half_dst, Allocator* alloc) {
    if (src.empty() && half_dst.empty()) return Error::ok();
    if (src.empty() || half_dst.rows() != src.rows() || half_dst.cols() != src.cols() / 2 + 1) {
        return ErrorCode::InvalidArgument;
    }
    return rfft_2d_canonical<f64>(src.flat(), half_dst.flat(), src.rows(), src.cols(), norm, nullptr, true, alloc);
}

Error irfft_2d(RowMatRef<c64> half_src, FftNormalization norm, MutRowMatRef<f64> dst, Arena& scratch) {
    if (half_src.empty() && dst.empty()) return Error::ok();
    if (dst.empty() || half_src.rows() != dst.rows() || half_src.cols() != dst.cols() / 2 + 1) {
        return ErrorCode::InvalidArgument;
    }
    return irfft_2d_canonical<f64>(half_src.flat(), dst.flat(), dst.rows(), dst.cols(), norm, &scratch, false, nullptr);
}

Error irfft_2d(RowMatRef<c64> half_src, FftNormalization norm, MutRowMatRef<f64> dst, Allocator* alloc) {
    if (half_src.empty() && dst.empty()) return Error::ok();
    if (dst.empty() || half_src.rows() != dst.rows() || half_src.cols() != dst.cols() / 2 + 1) {
        return ErrorCode::InvalidArgument;
    }
    return irfft_2d_canonical<f64>(half_src.flat(), dst.flat(), dst.rows(), dst.cols(), norm, nullptr, true, alloc);
}

// --- f32 Column-Major (`MatRef` / `MutMatRef`) ---
Error fft_2d(MatRef<c32> src, FftDirection dir, FftNormalization norm,
             MutMatRef<c32> dst, Arena& scratch) {
    if (src.empty() && dst.empty()) return Error::ok();
    if (src.rows() != dst.rows() || src.cols() != dst.cols()) return ErrorCode::InvalidArgument;
    return fft_2d_canonical<f32>(src.flat(), dst.flat(), src.cols(), src.rows(), dir, norm, &scratch, false, nullptr);
}

Error fft_2d(MatRef<c32> src, FftDirection dir, FftNormalization norm,
             MutMatRef<c32> dst, Allocator* alloc) {
    if (src.empty() && dst.empty()) return Error::ok();
    if (src.rows() != dst.rows() || src.cols() != dst.cols()) return ErrorCode::InvalidArgument;
    return fft_2d_canonical<f32>(src.flat(), dst.flat(), src.cols(), src.rows(), dir, norm, nullptr, true, alloc);
}

Error rfft_2d(MatRef<f32> src, FftNormalization norm, MutMatRef<c32> half_dst, Arena& scratch) {
    if (src.empty() && half_dst.empty()) return Error::ok();
    if (src.empty() || half_dst.rows() != src.rows() / 2 + 1 || half_dst.cols() != src.cols()) {
        return ErrorCode::InvalidArgument;
    }
    return rfft_2d_canonical<f32>(src.flat(), half_dst.flat(), src.cols(), src.rows(), norm, &scratch, false, nullptr);
}

Error rfft_2d(MatRef<f32> src, FftNormalization norm, MutMatRef<c32> half_dst, Allocator* alloc) {
    if (src.empty() && half_dst.empty()) return Error::ok();
    if (src.empty() || half_dst.rows() != src.rows() / 2 + 1 || half_dst.cols() != src.cols()) {
        return ErrorCode::InvalidArgument;
    }
    return rfft_2d_canonical<f32>(src.flat(), half_dst.flat(), src.cols(), src.rows(), norm, nullptr, true, alloc);
}

Error irfft_2d(MatRef<c32> half_src, FftNormalization norm, MutMatRef<f32> dst, Arena& scratch) {
    if (half_src.empty() && dst.empty()) return Error::ok();
    if (dst.empty() || half_src.rows() != dst.rows() / 2 + 1 || half_src.cols() != dst.cols()) {
        return ErrorCode::InvalidArgument;
    }
    return irfft_2d_canonical<f32>(half_src.flat(), dst.flat(), dst.cols(), dst.rows(), norm, &scratch, false, nullptr);
}

Error irfft_2d(MatRef<c32> half_src, FftNormalization norm, MutMatRef<f32> dst, Allocator* alloc) {
    if (half_src.empty() && dst.empty()) return Error::ok();
    if (dst.empty() || half_src.rows() != dst.rows() / 2 + 1 || half_src.cols() != dst.cols()) {
        return ErrorCode::InvalidArgument;
    }
    return irfft_2d_canonical<f32>(half_src.flat(), dst.flat(), dst.cols(), dst.rows(), norm, nullptr, true, alloc);
}

// --- f32 Row-Major (`RowMatRef` / `MutRowMatRef`) ---
Error fft_2d(RowMatRef<c32> src, FftDirection dir, FftNormalization norm,
             MutRowMatRef<c32> dst, Arena& scratch) {
    if (src.empty() && dst.empty()) return Error::ok();
    if (src.rows() != dst.rows() || src.cols() != dst.cols()) return ErrorCode::InvalidArgument;
    return fft_2d_canonical<f32>(src.flat(), dst.flat(), src.rows(), src.cols(), dir, norm, &scratch, false, nullptr);
}

Error fft_2d(RowMatRef<c32> src, FftDirection dir, FftNormalization norm,
             MutRowMatRef<c32> dst, Allocator* alloc) {
    if (src.empty() && dst.empty()) return Error::ok();
    if (src.rows() != dst.rows() || src.cols() != dst.cols()) return ErrorCode::InvalidArgument;
    return fft_2d_canonical<f32>(src.flat(), dst.flat(), src.rows(), src.cols(), dir, norm, nullptr, true, alloc);
}

Error rfft_2d(RowMatRef<f32> src, FftNormalization norm, MutRowMatRef<c32> half_dst, Arena& scratch) {
    if (src.empty() && half_dst.empty()) return Error::ok();
    if (src.empty() || half_dst.rows() != src.rows() || half_dst.cols() != src.cols() / 2 + 1) {
        return ErrorCode::InvalidArgument;
    }
    return rfft_2d_canonical<f32>(src.flat(), half_dst.flat(), src.rows(), src.cols(), norm, &scratch, false, nullptr);
}

Error rfft_2d(RowMatRef<f32> src, FftNormalization norm, MutRowMatRef<c32> half_dst, Allocator* alloc) {
    if (src.empty() && half_dst.empty()) return Error::ok();
    if (src.empty() || half_dst.rows() != src.rows() || half_dst.cols() != src.cols() / 2 + 1) {
        return ErrorCode::InvalidArgument;
    }
    return rfft_2d_canonical<f32>(src.flat(), half_dst.flat(), src.rows(), src.cols(), norm, nullptr, true, alloc);
}

Error irfft_2d(RowMatRef<c32> half_src, FftNormalization norm, MutRowMatRef<f32> dst, Arena& scratch) {
    if (half_src.empty() && dst.empty()) return Error::ok();
    if (dst.empty() || half_src.rows() != dst.rows() || half_src.cols() != dst.cols() / 2 + 1) {
        return ErrorCode::InvalidArgument;
    }
    return irfft_2d_canonical<f32>(half_src.flat(), dst.flat(), dst.rows(), dst.cols(), norm, &scratch, false, nullptr);
}

Error irfft_2d(RowMatRef<c32> half_src, FftNormalization norm, MutRowMatRef<f32> dst, Allocator* alloc) {
    if (half_src.empty() && dst.empty()) return Error::ok();
    if (dst.empty() || half_src.rows() != dst.rows() || half_src.cols() != dst.cols() / 2 + 1) {
        return ErrorCode::InvalidArgument;
    }
    return irfft_2d_canonical<f32>(half_src.flat(), dst.flat(), dst.rows(), dst.cols(), norm, nullptr, true, alloc);
}

} // namespace keel::fft
