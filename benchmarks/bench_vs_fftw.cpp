#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/array.h"
#include "keel/complex.h"
#include "keel/core.h"
#include "keel/dynlib.h"
#include "keel/env.h"
#include "keel/fft.h"
#include "keel/format.h"
#include "keel/fs.h"
#include "keel/math.h"
#include "keel/number.h"
#include "keel/string.h"
#include "keel/sysinfo.h"
#include "keel/time.h"

namespace {

using namespace keel;
using namespace keel::fft;

constexpr i32 kFftwForward = -1;
constexpr u32 kFftwMeasure = 0u;
constexpr u32 kFftwEstimate = 1u << 6;

using FftwPlan = void*;

template <typename R>
struct FftwApi {
    DynLib core_lib{};
    DynLib threads_lib{};
    String loaded_core{};
    String loaded_threads{};

    i32 (*init_threads)() = nullptr;
    void (*plan_with_nthreads)(i32 nthreads) = nullptr;
    void (*cleanup_threads)() = nullptr;
    void (*set_timelimit)(f64 seconds) = nullptr;

    void* (*malloc_fn)(usize n) = nullptr;
    void (*free_fn)(void* p) = nullptr;

    FftwPlan (*plan_dft_1d)(i32 n, void* in, void* out, i32 sign, u32 flags) = nullptr;
    FftwPlan (*plan_dft_r2c_1d)(i32 n, R* in, void* out, u32 flags) = nullptr;
    FftwPlan (*plan_dft_c2r_1d)(i32 n, void* in, R* out, u32 flags) = nullptr;
    FftwPlan (*plan_dft_2d)(i32 n0, i32 n1, void* in, void* out, i32 sign, u32 flags) = nullptr;
    FftwPlan (*plan_dft_r2c_2d)(i32 n0, i32 n1, R* in, void* out, u32 flags) = nullptr;
    FftwPlan (*plan_dft_c2r_2d)(i32 n0, i32 n1, void* in, R* out, u32 flags) = nullptr;
    FftwPlan (*plan_many_dft)(i32 rank, const i32* n, i32 howmany,
                              void* in, const i32* inembed, i32 istride, i32 idist,
                              void* out, const i32* onembed, i32 ostride, i32 odist,
                              i32 sign, u32 flags) = nullptr;
    FftwPlan (*plan_many_dft_r2c)(i32 rank, const i32* n, i32 howmany,
                                  R* in, const i32* inembed, i32 istride, i32 idist,
                                  void* out, const i32* onembed, i32 ostride, i32 odist,
                                  u32 flags) = nullptr;

    void (*execute)(FftwPlan p) = nullptr;
    void (*execute_dft)(FftwPlan p, void* in, void* out) = nullptr;
    void (*execute_dft_r2c)(FftwPlan p, R* in, void* out) = nullptr;
    void (*execute_dft_c2r)(FftwPlan p, void* in, R* out) = nullptr;
    void (*destroy_plan)(FftwPlan p) = nullptr;

    [[nodiscard]] bool available() const noexcept {
        return core_lib.is_open() && plan_dft_1d != nullptr && execute_dft != nullptr && destroy_plan != nullptr;
    }

    [[nodiscard]] bool has_threads() const noexcept {
        return init_threads != nullptr && plan_with_nthreads != nullptr;
    }

    void configure_threads(u32 nthreads) const {
        if (plan_with_nthreads) {
            plan_with_nthreads(as<i32>(nthreads > 0u ? nthreads : 1u));
        }
    }
};

template <typename FnPtr>
FnPtr resolve_prefixed(const DynLib& lib, StringRef prefix, StringRef sym) {
    SmallString<128> full;
    format_into(full, "{}{}", prefix, sym);
    return lib.symbol<FnPtr>(full.as_ref());
}

template <typename R>
bool try_load_fftw(FftwApi<R>& api, StringRef explicit_dir) {
    constexpr bool kIsFloat = IsSame<R, f32>;
    const StringRef sym_prefix = kIsFloat ? StringRef("fftwf_") : StringRef("fftw_");
    const StringRef core_bases[3] = {
        kIsFloat ? StringRef("fftw3f") : StringRef("fftw3"),
        kIsFloat ? StringRef("libfftw3f") : StringRef("libfftw3"),
        kIsFloat ? StringRef("libfftw3f-3") : StringRef("libfftw3-3"),
    };
    const StringRef thr_bases[3] = {
        kIsFloat ? StringRef("fftw3f_threads") : StringRef("fftw3_threads"),
        kIsFloat ? StringRef("libfftw3f_threads") : StringRef("libfftw3_threads"),
        kIsFloat ? StringRef("libfftw3f-3_threads") : StringRef("libfftw3-3_threads"),
    };

    Array<String> dirs;
    if (!explicit_dir.empty()) {
        dirs.push_back(String(explicit_dir));
    }
    if (Optional<String> env_dir = env_get("KEEL_FFTW_LIB_DIR"); env_dir.has_value() && !env_dir->empty()) {
        dirs.push_back(keel::move(*env_dir));
    }
    dirs.push_back(String("/usr/local/lib"));
    dirs.push_back(String("/usr/lib/x86_64-linux-gnu"));
    dirs.push_back(String("/usr/lib64"));
    dirs.push_back(String("/usr/lib"));

    const StringRef suffixes[] = {".so.3", ".so", ".dylib", ".dll"};

    Array<String> core_candidates;
    for (usize d = 0; d < dirs.size(); ++d) {
        for (usize b = 0; b < 3; ++b) {
            for (usize s = 0; s < sizeof(suffixes) / sizeof(suffixes[0]); ++s) {
                SmallString<256> fname;
                format_into(fname, "{}{}", core_bases[b], suffixes[s]);
                core_candidates.push_back(path_join(dirs[d].as_ref(), fname.as_ref()));
            }
        }
    }
    for (usize b = 0; b < 3; ++b) {
        for (usize s = 0; s < sizeof(suffixes) / sizeof(suffixes[0]); ++s) {
            SmallString<128> fname;
            format_into(fname, "{}{}", core_bases[b], suffixes[s]);
            core_candidates.push_back(String(fname.as_ref()));
        }
    }

    for (usize i = 0; i < core_candidates.size(); ++i) {
        Result<DynLib> res = DynLib::open(core_candidates[i].as_ref(), DynLibFlags::Global);
        if (res.is_err()) continue;
        DynLib& lib = res.value();
        auto p1d = resolve_prefixed<decltype(api.plan_dft_1d)>(lib, sym_prefix, "plan_dft_1d");
        if (!p1d) continue;

        api.core_lib = keel::move(lib);
        api.loaded_core = String(core_candidates[i].as_ref());
        break;
    }

    if (!api.core_lib.is_open()) {
        return false;
    }

    api.set_timelimit = resolve_prefixed<decltype(api.set_timelimit)>(api.core_lib, sym_prefix, "set_timelimit");
    api.malloc_fn = resolve_prefixed<decltype(api.malloc_fn)>(api.core_lib, sym_prefix, "malloc");
    api.free_fn = resolve_prefixed<decltype(api.free_fn)>(api.core_lib, sym_prefix, "free");
    api.plan_dft_1d = resolve_prefixed<decltype(api.plan_dft_1d)>(api.core_lib, sym_prefix, "plan_dft_1d");
    api.plan_dft_r2c_1d = resolve_prefixed<decltype(api.plan_dft_r2c_1d)>(api.core_lib, sym_prefix, "plan_dft_r2c_1d");
    api.plan_dft_c2r_1d = resolve_prefixed<decltype(api.plan_dft_c2r_1d)>(api.core_lib, sym_prefix, "plan_dft_c2r_1d");
    api.plan_dft_2d = resolve_prefixed<decltype(api.plan_dft_2d)>(api.core_lib, sym_prefix, "plan_dft_2d");
    api.plan_dft_r2c_2d = resolve_prefixed<decltype(api.plan_dft_r2c_2d)>(api.core_lib, sym_prefix, "plan_dft_r2c_2d");
    api.plan_dft_c2r_2d = resolve_prefixed<decltype(api.plan_dft_c2r_2d)>(api.core_lib, sym_prefix, "plan_dft_c2r_2d");
    api.plan_many_dft = resolve_prefixed<decltype(api.plan_many_dft)>(api.core_lib, sym_prefix, "plan_many_dft");
    api.plan_many_dft_r2c = resolve_prefixed<decltype(api.plan_many_dft_r2c)>(api.core_lib, sym_prefix, "plan_many_dft_r2c");
    api.execute = resolve_prefixed<decltype(api.execute)>(api.core_lib, sym_prefix, "execute");
    api.execute_dft = resolve_prefixed<decltype(api.execute_dft)>(api.core_lib, sym_prefix, "execute_dft");
    api.execute_dft_r2c = resolve_prefixed<decltype(api.execute_dft_r2c)>(api.core_lib, sym_prefix, "execute_dft_r2c");
    api.execute_dft_c2r = resolve_prefixed<decltype(api.execute_dft_c2r)>(api.core_lib, sym_prefix, "execute_dft_c2r");
    api.destroy_plan = resolve_prefixed<decltype(api.destroy_plan)>(api.core_lib, sym_prefix, "destroy_plan");

    // Check if thread symbols are already in core_lib (combined build) or in libfftw3[f]_threads
    api.init_threads = resolve_prefixed<decltype(api.init_threads)>(api.core_lib, sym_prefix, "init_threads");
    api.plan_with_nthreads = resolve_prefixed<decltype(api.plan_with_nthreads)>(api.core_lib, sym_prefix, "plan_with_nthreads");
    api.cleanup_threads = resolve_prefixed<decltype(api.cleanup_threads)>(api.core_lib, sym_prefix, "cleanup_threads");

    if (api.has_threads()) {
        api.loaded_threads = String("combined");
    } else {
        Array<String> thr_candidates;
        // Prefer same directory as loaded_core first
        StringRef full_core = api.loaded_core.as_ref();
        usize slash = full_core.size();
        while (slash > 0 && full_core[slash - 1] != '/' && full_core[slash - 1] != '\\') {
            --slash;
        }
        StringRef core_parent = (slash > 1) ? full_core.substr(0, slash - 1) : StringRef{};
        if (!core_parent.empty()) {
            for (usize b = 0; b < 3; ++b) {
                for (usize s = 0; s < sizeof(suffixes) / sizeof(suffixes[0]); ++s) {
                    SmallString<256> fname;
                    format_into(fname, "{}{}", thr_bases[b], suffixes[s]);
                    thr_candidates.push_back(path_join(core_parent, fname.as_ref()));
                }
            }
        }
        for (usize d = 0; d < dirs.size(); ++d) {
            for (usize b = 0; b < 3; ++b) {
                for (usize s = 0; s < sizeof(suffixes) / sizeof(suffixes[0]); ++s) {
                    SmallString<256> fname;
                    format_into(fname, "{}{}", thr_bases[b], suffixes[s]);
                    thr_candidates.push_back(path_join(dirs[d].as_ref(), fname.as_ref()));
                }
            }
        }
        for (usize b = 0; b < 3; ++b) {
            for (usize s = 0; s < sizeof(suffixes) / sizeof(suffixes[0]); ++s) {
                SmallString<128> fname;
                format_into(fname, "{}{}", thr_bases[b], suffixes[s]);
                thr_candidates.push_back(String(fname.as_ref()));
            }
        }

        for (usize i = 0; i < thr_candidates.size(); ++i) {
            Result<DynLib> tres = DynLib::open(thr_candidates[i].as_ref(), DynLibFlags::Global);
            if (tres.is_err()) continue;
            DynLib& tlib = tres.value();
            auto p_init = resolve_prefixed<decltype(api.init_threads)>(tlib, sym_prefix, "init_threads");
            auto p_nchr = resolve_prefixed<decltype(api.plan_with_nthreads)>(tlib, sym_prefix, "plan_with_nthreads");
            if (!p_init || !p_nchr) continue;

            api.threads_lib = keel::move(tlib);
            api.loaded_threads = String(thr_candidates[i].as_ref());
            api.init_threads = p_init;
            api.plan_with_nthreads = p_nchr;
            api.cleanup_threads = resolve_prefixed<decltype(api.cleanup_threads)>(api.threads_lib, sym_prefix, "cleanup_threads");
            break;
        }
    }

    if (api.init_threads) {
        keel::discard(api.init_threads());
    }
    if (api.set_timelimit) {
        api.set_timelimit(0.25);
    }
    return api.available();
}

// 64-byte aligned buffer backed by Arena for fair AVX2/AVX-512 SIMD alignment in both keel and FFTW
template <typename Elem>
struct AlignedBuf {
    Arena arena;
    MutArrayRef<Elem> view{};

    explicit AlignedBuf(usize count)
        : arena(count * sizeof(Elem) + 4096) {
        if (count > 0) {
            view = arena.zero_slice<Elem>(count, 64);
        }
    }

    [[nodiscard]] Elem* data() noexcept { return view.data(); }
    [[nodiscard]] const Elem* data() const noexcept { return view.data(); }
    [[nodiscard]] usize size() const noexcept { return view.size(); }
    [[nodiscard]] ArrayRef<Elem> ref() const noexcept { return ArrayRef<Elem>(view.data(), view.size()); }
    [[nodiscard]] MutArrayRef<Elem> mut_ref() noexcept { return view; }
};

volatile f64 g_sink = 0.0;

template <typename Fn>
f64 bench_us(Fn&& fn, f64 target_batch_ms = 16.0, i32 trials = 5) {
    fn();

    i32 iters = 1;
    for (;;) {
        const u64 t0 = monotonic_ns();
        for (i32 i = 0; i < iters; ++i) {
            fn();
        }
        const u64 t1 = monotonic_ns();
        const f64 ms = as<f64>(t1 - t0) * 1.0e-6;
        if (ms >= 3.0 || iters >= (1 << 18)) {
            if (ms > 0.0) {
                const f64 scaled = as<f64>(iters) * (target_batch_ms / ms);
                iters = keel::max(i32{1}, keel::min(i32{1} << 20, as<i32>(scaled)));
            }
            break;
        }
        iters *= 4;
    }

    f64 samples[9];
    const i32 n_trials = keel::min(trials, i32{9});
    for (i32 t = 0; t < n_trials; ++t) {
        const u64 t0 = monotonic_ns();
        for (i32 i = 0; i < iters; ++i) {
            fn();
        }
        const u64 t1 = monotonic_ns();
        samples[t] = (as<f64>(t1 - t0) * 1.0e-3) / as<f64>(iters);
    }
    keel::sort(samples, samples + n_trials);
    return samples[n_trials >= 5 ? 1 : 0];
}

f64 c2c_gflops_from_us(usize total_elems, f64 log2_factor, f64 us) {
    if (total_elems <= 1 || us <= 0.0) return 0.0;
    const f64 ops = 5.0 * as<f64>(total_elems) * log2_factor;
    return ops / (us * 1.0e3);
}

f64 rfft_gflops_from_us(usize total_real_elems, f64 log2_factor, f64 us) {
    if (total_real_elems <= 1 || us <= 0.0) return 0.0;
    const f64 ops = 2.5 * as<f64>(total_real_elems) * log2_factor;
    return ops / (us * 1.0e3);
}

template <typename T>
void fill_complex_signal(MutArrayRef<Complex<T>> buf) {
    for (usize i = 0; i < buf.size(); ++i) {
        const f64 x = as<f64>(i % 65521) * 0.137;
        buf[i] = Complex<T>(as<T>(keel::cos(x)), as<T>(keel::sin(x * 1.7)));
    }
}

template <typename T>
void fill_real_signal(MutArrayRef<T> buf) {
    for (usize i = 0; i < buf.size(); ++i) {
        const f64 x = as<f64>(i % 65521) * 0.213;
        buf[i] = as<T>(keel::cos(x) + 0.5 * keel::sin(x * 0.33));
    }
}

template <typename T>
f64 max_rel_err_complex(ArrayRef<Complex<T>> a, ArrayRef<Complex<T>> b) {
    f64 max_diff = 0.0;
    f64 max_mag = 1.0e-30;
    for (usize i = 0; i < a.size(); ++i) {
        const f64 ar = as<f64>(a[i].re), ai = as<f64>(a[i].im);
        const f64 br = as<f64>(b[i].re), bi = as<f64>(b[i].im);
        max_diff = keel::max(max_diff, keel::hypot(ar - br, ai - bi));
        max_mag = keel::max(max_mag, keel::hypot(br, bi));
    }
    return max_diff / max_mag;
}

template <typename T>
[[maybe_unused]] f64 max_rel_err_real(ArrayRef<T> a, ArrayRef<T> b) {
    f64 max_diff = 0.0;
    f64 max_mag = 1.0e-30;
    for (usize i = 0; i < a.size(); ++i) {
        const f64 av = as<f64>(a[i]);
        const f64 bv = as<f64>(b[i]);
        max_diff = keel::max(max_diff, keel::abs(av - bv));
        max_mag = keel::max(max_mag, keel::abs(bv));
    }
    return max_diff / max_mag;
}

template <typename T>
void run_1d_c2c_suite(const FftwApi<T>& fw, u32 threads, bool with_measure) {
    constexpr const char* kTag = IsSame<T, f64> ? "f64" : "f32";
    const usize sizes[] = {
        64, 256, 1024, 4096, 16384, 65536, 262144, 1048576, 4194304,
        960, 15360, 750000,
        1792, 28672,
        1009, 65537
    };

    print("\n=== 1D C2C Forward %s (threads=%u) — ratio = keel_us / fftw_us (<1.00x means keel is faster) ===\n",
          kTag, threads);
    print("%9s | %10s | %9s | %10s | %8s | %10s | %8s | %9s\n",
          "N", "keel (us)", "keel GF/s", "EST (us)", "k / EST", "MEAS (us)", "k / MEAS", "rel_err");
    print("----------+------------+-----------+------------+----------+------------+----------+----------\n");

    for (usize idx = 0; idx < sizeof(sizes) / sizeof(sizes[0]); ++idx) {
        const usize n = sizes[idx];
        AlignedBuf<Complex<T>> in(n), out_k(n), out_f(n);

        auto plan_res = FftPlan1DT<T>::create(n);
        KEEL_ASSERT(plan_res.is_ok());
        const FftPlan1DT<T>& plan = *plan_res;

        FftwPlan p_est = nullptr;
        FftwPlan p_meas = nullptr;
        if (fw.available()) {
            fw.configure_threads(threads);
            p_est = fw.plan_dft_1d(as<i32>(n), in.data(), out_f.data(), kFftwForward, kFftwEstimate);
            if (with_measure && n <= 4194304) {
                p_meas = fw.plan_dft_1d(as<i32>(n), in.data(), out_f.data(), kFftwForward, kFftwMeasure);
            }
        }

        // Fill input AFTER FFTW_MEASURE planning (FFTW overwrites buffers during planning)
        fill_complex_signal<T>(in.mut_ref());

        keel::discard(plan.exec(in.ref(), FftDirection::Forward, FftNormalization::Backward, out_k.mut_ref()));
        f64 rel_err = 0.0;
        if (p_est) {
            fw.execute_dft(p_est, in.data(), out_f.data());
            rel_err = max_rel_err_complex<T>(out_k.ref(), out_f.ref());
        }

        const f64 batch_ms = (n >= 1048576) ? 40.0 : 16.0;
        const f64 k_us = bench_us([&]() {
            keel::discard(plan.exec(in.ref(), FftDirection::Forward, FftNormalization::Backward, out_k.mut_ref()));
            g_sink += as<f64>(out_k.data()[0].re);
        }, batch_ms);

        f64 est_us = 0.0;
        if (p_est) {
            est_us = bench_us([&]() {
                fw.execute_dft(p_est, in.data(), out_f.data());
                g_sink += as<f64>(out_f.data()[0].re);
            }, batch_ms);
            fw.destroy_plan(p_est);
        }

        f64 meas_us = 0.0;
        if (p_meas) {
            meas_us = bench_us([&]() {
                fw.execute_dft(p_meas, in.data(), out_f.data());
                g_sink += as<f64>(out_f.data()[0].re);
            }, batch_ms);
            fw.destroy_plan(p_meas);
        }

        const f64 gf = c2c_gflops_from_us(n, keel::log2(as<f64>(n)), k_us);
        print("%9zu | %10.2f | %9.2f | %10.2f | %7.2fx | %10.2f | %7.2fx | %9.2e\n",
              n, k_us, gf,
              est_us, (est_us > 0.0) ? (k_us / est_us) : 0.0,
              meas_us, (meas_us > 0.0) ? (k_us / meas_us) : 0.0,
              rel_err);
    }
}

template <typename T>
void run_1d_rfft_suite(const FftwApi<T>& fw, u32 threads, bool with_measure) {
    constexpr const char* kTag = IsSame<T, f64> ? "f64" : "f32";
    const usize sizes[] = {
        256, 1024, 4096, 16384, 65536, 262144, 1048576, 4194304,
        960, 15360, 750000, 3584, 57344
    };

    print("\n=== 1D RFFT Forward %s (threads=%u) — ratio = keel_us / fftw_us ===\n", kTag, threads);
    print("%9s | %10s | %9s | %10s | %8s | %10s | %8s | %9s\n",
          "N", "keel (us)", "keel GF/s", "EST (us)", "k / EST", "MEAS (us)", "k / MEAS", "rel_err");
    print("----------+------------+-----------+------------+----------+------------+----------+----------\n");

    for (usize idx = 0; idx < sizeof(sizes) / sizeof(sizes[0]); ++idx) {
        const usize n = sizes[idx];
        const usize half = n / 2 + 1;
        AlignedBuf<T> in(n);
        AlignedBuf<Complex<T>> out_k(half), out_f(half);

        auto plan_res = FftPlan1DT<T>::create(n);
        KEEL_ASSERT(plan_res.is_ok());
        const FftPlan1DT<T>& plan = *plan_res;

        FftwPlan p_est = nullptr;
        FftwPlan p_meas = nullptr;
        if (fw.available() && fw.plan_dft_r2c_1d) {
            fw.configure_threads(threads);
            p_est = fw.plan_dft_r2c_1d(as<i32>(n), in.data(), out_f.data(), kFftwEstimate);
            if (with_measure && n <= 4194304) {
                p_meas = fw.plan_dft_r2c_1d(as<i32>(n), in.data(), out_f.data(), kFftwMeasure);
            }
        }

        fill_real_signal<T>(in.mut_ref());

        keel::discard(plan.exec_rfft(in.ref(), FftNormalization::Backward, out_k.mut_ref()));
        f64 rel_err = 0.0;
        if (p_est) {
            fw.execute_dft_r2c(p_est, in.data(), out_f.data());
            rel_err = max_rel_err_complex<T>(out_k.ref(), out_f.ref());
        }

        const f64 batch_ms = (n >= 1048576) ? 40.0 : 16.0;
        const f64 k_us = bench_us([&]() {
            keel::discard(plan.exec_rfft(in.ref(), FftNormalization::Backward, out_k.mut_ref()));
            g_sink += as<f64>(out_k.data()[0].re);
        }, batch_ms);

        f64 est_us = 0.0;
        if (p_est) {
            est_us = bench_us([&]() {
                fw.execute_dft_r2c(p_est, in.data(), out_f.data());
                g_sink += as<f64>(out_f.data()[0].re);
            }, batch_ms);
            fw.destroy_plan(p_est);
        }

        f64 meas_us = 0.0;
        if (p_meas) {
            meas_us = bench_us([&]() {
                fw.execute_dft_r2c(p_meas, in.data(), out_f.data());
                g_sink += as<f64>(out_f.data()[0].re);
            }, batch_ms);
            fw.destroy_plan(p_meas);
        }

        const f64 gf = rfft_gflops_from_us(n, keel::log2(as<f64>(n)), k_us);
        print("%9zu | %10.2f | %9.2f | %10.2f | %7.2fx | %10.2f | %7.2fx | %9.2e\n",
              n, k_us, gf,
              est_us, (est_us > 0.0) ? (k_us / est_us) : 0.0,
              meas_us, (meas_us > 0.0) ? (k_us / meas_us) : 0.0,
              rel_err);
    }
}

template <typename T>
void run_batch_and_2d_suite(const FftwApi<T>& fw, u32 threads, bool with_measure) {
    constexpr const char* kTag = IsSame<T, f64> ? "f64" : "f32";
    print("\n=== Batched 1D & 2D Transforms %s (threads=%u) ===\n", kTag, threads);
    print("%-24s | %10s | %9s | %10s | %8s | %10s | %8s | %9s\n",
          "Workload", "keel (us)", "keel GF/s", "EST (us)", "k / EST", "MEAS (us)", "k / MEAS", "rel_err");
    print("-------------------------+------------+-----------+------------+----------+------------+----------+----------\n");

    struct BatchSpec {
        usize batch;
        usize n;
    };
    const BatchSpec batches[] = {
        {64, 1024},
        {256, 4096},
        {1024, 1024},
        {64, 16384},
        {256, 960},
    };

    for (usize idx = 0; idx < sizeof(batches) / sizeof(batches[0]); ++idx) {
        const usize b = batches[idx].batch;
        const usize n = batches[idx].n;
        const usize total = b * n;
        AlignedBuf<Complex<T>> in(total), out_k(total), out_f(total);

        auto plan_res = FftPlan1DT<T>::create(n);
        KEEL_ASSERT(plan_res.is_ok());
        const FftPlan1DT<T>& plan = *plan_res;
        const FftBatchLayout layout = FftBatchLayout::contiguous(b, n);

        const i32 rank_n[1] = {as<i32>(n)};
        FftwPlan p_est = nullptr;
        FftwPlan p_meas = nullptr;
        if (fw.available() && fw.plan_many_dft) {
            fw.configure_threads(threads);
            p_est = fw.plan_many_dft(1, rank_n, as<i32>(b),
                                     in.data(), nullptr, 1, as<i32>(n),
                                     out_f.data(), nullptr, 1, as<i32>(n),
                                     kFftwForward, kFftwEstimate);
            if (with_measure) {
                p_meas = fw.plan_many_dft(1, rank_n, as<i32>(b),
                                          in.data(), nullptr, 1, as<i32>(n),
                                          out_f.data(), nullptr, 1, as<i32>(n),
                                          kFftwForward, kFftwMeasure);
            }
        }

        fill_complex_signal<T>(in.mut_ref());
        keel::discard(plan.exec_batch(in.ref(), layout, FftDirection::Forward, FftNormalization::Backward, out_k.mut_ref()));
        f64 rel_err = 0.0;
        if (p_est) {
            fw.execute_dft(p_est, in.data(), out_f.data());
            rel_err = max_rel_err_complex<T>(out_k.ref(), out_f.ref());
        }

        const f64 k_us = bench_us([&]() {
            keel::discard(plan.exec_batch(in.ref(), layout, FftDirection::Forward, FftNormalization::Backward, out_k.mut_ref()));
            g_sink += as<f64>(out_k.data()[0].re);
        }, 25.0);

        f64 est_us = 0.0;
        if (p_est) {
            est_us = bench_us([&]() {
                fw.execute_dft(p_est, in.data(), out_f.data());
                g_sink += as<f64>(out_f.data()[0].re);
            }, 25.0);
            fw.destroy_plan(p_est);
        }

        f64 meas_us = 0.0;
        if (p_meas) {
            meas_us = bench_us([&]() {
                fw.execute_dft(p_meas, in.data(), out_f.data());
                g_sink += as<f64>(out_f.data()[0].re);
            }, 25.0);
            fw.destroy_plan(p_meas);
        }

        char label[64];
        keel::discard(format_buf(label, sizeof(label), "Batch %zux%zu C2C", b, n));
        const f64 gf = c2c_gflops_from_us(total, keel::log2(as<f64>(n)), k_us);
        print("%-24s | %10.2f | %9.2f | %10.2f | %7.2fx | %10.2f | %7.2fx | %9.2e\n",
              label, k_us, gf,
              est_us, (est_us > 0.0) ? (k_us / est_us) : 0.0,
              meas_us, (meas_us > 0.0) ? (k_us / meas_us) : 0.0,
              rel_err);
    }

    // Strided column-axis batch (axis 0 of [rows x cols] RowMajor = stride `cols`!)
    {
        const usize rows = 512, cols = 512;
        const usize total = rows * cols;
        AlignedBuf<Complex<T>> in(total), out_k(total), out_f(total);
        auto plan_res = FftPlan1DT<T>::create(rows);
        KEEL_ASSERT(plan_res.is_ok());
        const FftPlan1DT<T>& plan = *plan_res;
        const usize dims[2] = {rows, cols};
        const FftBatchLayout layout = *FftBatchLayout::from_row_major(ArrayRef<usize>(dims, 2), 0);

        const i32 rank_n[1] = {as<i32>(rows)};
        FftwPlan p_est = nullptr;
        FftwPlan p_meas = nullptr;
        if (fw.available() && fw.plan_many_dft) {
            fw.configure_threads(threads);
            p_est = fw.plan_many_dft(1, rank_n, as<i32>(cols),
                                     in.data(), nullptr, as<i32>(cols), 1,
                                     out_f.data(), nullptr, as<i32>(cols), 1,
                                     kFftwForward, kFftwEstimate);
            if (with_measure) {
                p_meas = fw.plan_many_dft(1, rank_n, as<i32>(cols),
                                          in.data(), nullptr, as<i32>(cols), 1,
                                          out_f.data(), nullptr, as<i32>(cols), 1,
                                          kFftwForward, kFftwMeasure);
            }
        }

        fill_complex_signal<T>(in.mut_ref());
        keel::discard(plan.exec_batch(in.ref(), layout, FftDirection::Forward, FftNormalization::Backward, out_k.mut_ref()));
        f64 rel_err = 0.0;
        if (p_est) {
            fw.execute_dft(p_est, in.data(), out_f.data());
            rel_err = max_rel_err_complex<T>(out_k.ref(), out_f.ref());
        }

        const f64 k_us = bench_us([&]() {
            keel::discard(plan.exec_batch(in.ref(), layout, FftDirection::Forward, FftNormalization::Backward, out_k.mut_ref()));
            g_sink += as<f64>(out_k.data()[0].re);
        }, 25.0);
        f64 est_us = 0.0, meas_us = 0.0;
        if (p_est) {
            est_us = bench_us([&]() {
                fw.execute_dft(p_est, in.data(), out_f.data());
                g_sink += as<f64>(out_f.data()[0].re);
            }, 25.0);
            fw.destroy_plan(p_est);
        }
        if (p_meas) {
            meas_us = bench_us([&]() {
                fw.execute_dft(p_meas, in.data(), out_f.data());
                g_sink += as<f64>(out_f.data()[0].re);
            }, 25.0);
            fw.destroy_plan(p_meas);
        }
        const f64 gf = c2c_gflops_from_us(total, keel::log2(as<f64>(rows)), k_us);
        print("%-24s | %10.2f | %9.2f | %10.2f | %7.2fx | %10.2f | %7.2fx | %9.2e\n",
              "Strided 512x512 axis0", k_us, gf,
              est_us, (est_us > 0.0) ? (k_us / est_us) : 0.0,
              meas_us, (meas_us > 0.0) ? (k_us / meas_us) : 0.0,
              rel_err);
    }

    const usize dims_2d[] = {256, 512, 1024, 2048};
    for (usize idx = 0; idx < sizeof(dims_2d) / sizeof(dims_2d[0]); ++idx) {
        const usize dim = dims_2d[idx];
        const usize total = dim * dim;
        AlignedBuf<Complex<T>> in(total), out_k(total), out_f(total);

        FftwPlan p_est = nullptr;
        FftwPlan p_meas = nullptr;
        if (fw.available() && fw.plan_dft_2d) {
            fw.configure_threads(threads);
            p_est = fw.plan_dft_2d(as<i32>(dim), as<i32>(dim), in.data(), out_f.data(), kFftwForward, kFftwEstimate);
            if (with_measure) {
                p_meas = fw.plan_dft_2d(as<i32>(dim), as<i32>(dim), in.data(), out_f.data(), kFftwForward, kFftwMeasure);
            }
        }

        fill_complex_signal<T>(in.mut_ref());
        keel::discard(fft_2d(RowMatRef<Complex<T>>(in.ref(), dim, dim),
                             FftDirection::Forward, FftNormalization::Backward,
                             MutRowMatRef<Complex<T>>(out_k.mut_ref(), dim, dim)));
        f64 rel_err = 0.0;
        if (p_est) {
            fw.execute_dft(p_est, in.data(), out_f.data());
            rel_err = max_rel_err_complex<T>(out_k.ref(), out_f.ref());
        }

        const f64 batch_ms = (dim >= 1024) ? 45.0 : 20.0;
        const f64 k_us = bench_us([&]() {
            keel::discard(fft_2d(RowMatRef<Complex<T>>(in.ref(), dim, dim),
                                 FftDirection::Forward, FftNormalization::Backward,
                                 MutRowMatRef<Complex<T>>(out_k.mut_ref(), dim, dim)));
            g_sink += as<f64>(out_k.data()[0].re);
        }, batch_ms);

        f64 est_us = 0.0, meas_us = 0.0;
        if (p_est) {
            est_us = bench_us([&]() {
                fw.execute_dft(p_est, in.data(), out_f.data());
                g_sink += as<f64>(out_f.data()[0].re);
            }, batch_ms);
            fw.destroy_plan(p_est);
        }
        if (p_meas) {
            meas_us = bench_us([&]() {
                fw.execute_dft(p_meas, in.data(), out_f.data());
                g_sink += as<f64>(out_f.data()[0].re);
            }, batch_ms);
            fw.destroy_plan(p_meas);
        }

        char label[64];
        keel::discard(format_buf(label, sizeof(label), "2D %zux%zu C2C", dim, dim));
        const f64 gf = c2c_gflops_from_us(total, 2.0 * keel::log2(as<f64>(dim)), k_us);
        print("%-24s | %10.2f | %9.2f | %10.2f | %7.2fx | %10.2f | %7.2fx | %9.2e\n",
              label, k_us, gf,
              est_us, (est_us > 0.0) ? (k_us / est_us) : 0.0,
              meas_us, (meas_us > 0.0) ? (k_us / meas_us) : 0.0,
              rel_err);

        // 2D RFFT on same dimension
        const usize h = dim / 2 + 1;
        AlignedBuf<T> rin(total);
        AlignedBuf<Complex<T>> rout_k(dim * h), rout_f(dim * h);

        FftwPlan pr_est = nullptr;
        FftwPlan pr_meas = nullptr;
        if (fw.available() && fw.plan_dft_r2c_2d) {
            fw.configure_threads(threads);
            pr_est = fw.plan_dft_r2c_2d(as<i32>(dim), as<i32>(dim), rin.data(), rout_f.data(), kFftwEstimate);
            if (with_measure) {
                pr_meas = fw.plan_dft_r2c_2d(as<i32>(dim), as<i32>(dim), rin.data(), rout_f.data(), kFftwMeasure);
            }
        }

        fill_real_signal<T>(rin.mut_ref());
        keel::discard(rfft_2d(RowMatRef<T>(rin.ref(), dim, dim),
                              FftNormalization::Backward,
                              MutRowMatRef<Complex<T>>(rout_k.mut_ref(), dim, h)));
        f64 r_err = 0.0;
        if (pr_est) {
            fw.execute_dft_r2c(pr_est, rin.data(), rout_f.data());
            r_err = max_rel_err_complex<T>(rout_k.ref(), rout_f.ref());
        }

        const f64 kr_us = bench_us([&]() {
            keel::discard(rfft_2d(RowMatRef<T>(rin.ref(), dim, dim),
                                  FftNormalization::Backward,
                                  MutRowMatRef<Complex<T>>(rout_k.mut_ref(), dim, h)));
            g_sink += as<f64>(rout_k.data()[0].re);
        }, batch_ms);

        f64 er_us = 0.0, mr_us = 0.0;
        if (pr_est) {
            er_us = bench_us([&]() {
                fw.execute_dft_r2c(pr_est, rin.data(), rout_f.data());
                g_sink += as<f64>(rout_f.data()[0].re);
            }, batch_ms);
            fw.destroy_plan(pr_est);
        }
        if (pr_meas) {
            mr_us = bench_us([&]() {
                fw.execute_dft_r2c(pr_meas, rin.data(), rout_f.data());
                g_sink += as<f64>(rout_f.data()[0].re);
            }, batch_ms);
            fw.destroy_plan(pr_meas);
        }

        keel::discard(format_buf(label, sizeof(label), "2D %zux%zu RFFT", dim, dim));
        const f64 rgf = rfft_gflops_from_us(total, 2.0 * keel::log2(as<f64>(dim)), kr_us);
        print("%-24s | %10.2f | %9.2f | %10.2f | %7.2fx | %10.2f | %7.2fx | %9.2e\n",
              label, kr_us, rgf,
              er_us, (er_us > 0.0) ? (kr_us / er_us) : 0.0,
              mr_us, (mr_us > 0.0) ? (kr_us / mr_us) : 0.0,
              r_err);
    }
}

void run_plan_creation_suite(const FftwApi<f64>& fw64, u32 threads) {
    const usize sizes[] = {1024, 65536, 1048576};
    print("\n=== Plan Creation Overhead f64 (threads=%u) ===\n", threads);
    print("%9s | %14s | %16s | %16s\n", "N", "keel::create", "FFTW_ESTIMATE", "FFTW_MEASURE");
    print("----------+----------------+------------------+------------------\n");

    for (usize idx = 0; idx < sizeof(sizes) / sizeof(sizes[0]); ++idx) {
        const usize n = sizes[idx];
        AlignedBuf<c64> in(n), out(n);

        const u64 tk0 = monotonic_ns();
        auto kp = FftPlan1D::create(n);
        KEEL_ASSERT(kp.is_ok());
        const f64 k_us = as<f64>(monotonic_ns() - tk0) * 1.0e-3;

        f64 est_us = 0.0, meas_us = 0.0;
        if (fw64.available()) {
            fw64.configure_threads(threads);
            const u64 te0 = monotonic_ns();
            FftwPlan pe = fw64.plan_dft_1d(as<i32>(n), in.data(), out.data(), kFftwForward, kFftwEstimate);
            est_us = as<f64>(monotonic_ns() - te0) * 1.0e-3;
            if (pe) fw64.destroy_plan(pe);

            const u64 tm0 = monotonic_ns();
            FftwPlan pm = fw64.plan_dft_1d(as<i32>(n), in.data(), out.data(), kFftwForward, kFftwMeasure);
            meas_us = as<f64>(monotonic_ns() - tm0) * 1.0e-3;
            if (pm) fw64.destroy_plan(pm);
        }
        print("%9zu | %11.2f us | %13.2f us | %13.2f us\n", n, k_us, est_us, meas_us);
    }
}

void configure_keel_fft_threads(u32 threads) {
#if defined(KEEL_FFT_HAS_THREAD_API)
    keel::fft::set_num_threads(threads);
#else
    keel::unused(threads);
#endif
}

u32 query_keel_fft_threads(u32 requested) {
#if defined(KEEL_FFT_HAS_THREAD_API)
    keel::unused(requested);
    return keel::fft::get_num_threads();
#else
    keel::unused(requested);
    return 1u;
#endif
}

} // namespace

int main(int argc, char** argv) {
    u32 threads = 1u;
    StringRef fftw_dir;
    StringRef suite("all");
    bool with_measure = true;

    for (i32 i = 1; i < as<i32>(argc); ++i) {
        StringRef arg(argv[i]);
        if (arg == "--threads" && i + 1 < as<i32>(argc)) {
            auto parsed = parse_u64(StringRef(argv[++i]));
            if (parsed.is_ok()) {
                threads = as<u32>(parsed.value());
            }
        } else if (arg == "--fftw-dir" && i + 1 < as<i32>(argc)) {
            fftw_dir = StringRef(argv[++i]);
        } else if (arg == "--suite" && i + 1 < as<i32>(argc)) {
            suite = StringRef(argv[++i]);
        } else if (arg == "--estimate-only") {
            with_measure = false;
        }
    }

    configure_keel_fft_threads(threads);
    const u32 keel_thr = query_keel_fft_threads(threads);
    const u32 fftw_thr = (threads == 0u) ? ((keel_thr > 1u) ? keel_thr : 12u) : threads;

    FftwApi<f64> fw64;
    FftwApi<f32> fw32;
    keel::discard(try_load_fftw(fw64, fftw_dir));
    keel::discard(try_load_fftw(fw32, fftw_dir));

    println("=== keel::fft vs FFTW3 Head-to-Head Benchmark ===");
    println("CPU arch: {} | requested threads: {} | keel::fft active threads: {} | FFTW threads: {}",
            sys_cpu_arch(), threads, keel_thr, fftw_thr);
    println("FFTW f64: {} (threads: {})",
            fw64.available() ? path_basename(fw64.loaded_core.as_ref()) : StringRef("not found"),
            fw64.has_threads() ? path_basename(fw64.loaded_threads.as_ref()) : StringRef("none"));
    println("FFTW f32: {} (threads: {})",
            fw32.available() ? path_basename(fw32.loaded_core.as_ref()) : StringRef("not found"),
            fw32.has_threads() ? path_basename(fw32.loaded_threads.as_ref()) : StringRef("none"));

    const bool all = (suite == "all");
    if (all || suite == "c2c64") run_1d_c2c_suite<f64>(fw64, fftw_thr, with_measure);
    if (all || suite == "c2c32") run_1d_c2c_suite<f32>(fw32, fftw_thr, with_measure);
    if (all || suite == "rfft64") run_1d_rfft_suite<f64>(fw64, fftw_thr, with_measure);
    if (all || suite == "rfft32") run_1d_rfft_suite<f32>(fw32, fftw_thr, with_measure);
    if (all || suite == "batch2d" || suite == "batch2d64") run_batch_and_2d_suite<f64>(fw64, fftw_thr, with_measure);
    if (all || suite == "batch2d" || suite == "batch2d32") run_batch_and_2d_suite<f32>(fw32, fftw_thr, with_measure);
    if (all || suite == "plan") run_plan_creation_suite(fw64, fftw_thr);

    return g_sink == 987654321.0 ? 1 : 0;
}
