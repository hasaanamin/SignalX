/* SignalX overlap-save adapter around the externally built srsRAN FFT
 * convolution routine. The plan callbacks bind to the caller's FFTW ABI. */
#include <stddef.h>
#include <stdint.h>
#include <math.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif
#ifdef _MSC_VER
#define restrict __restrict
#endif

typedef struct { float real, imag; } cf_t;
typedef void (*execute_fn)(uintptr_t);
typedef struct {
    uintptr_t handle;
    execute_fn execute;
    cf_t *product;
    const cf_t *extra_input, *extra_filter;
    uint32_t size;
} srsran_dft_plan_t;
typedef struct {
    srsran_dft_plan_t input_plan, output_plan;
    uint32_t output_len;
    cf_t *input_fft, *output_fft;
} srsran_conv_fft_cc_t;

static void srsran_dft_run_c(const srsran_dft_plan_t *plan, const cf_t *input, cf_t *output)
{
    /* The input spectrum is shared by all filters in the current tile.
     * FFTW's bound-array plan already refers to the appropriate scratch. */
    (void)input;
    (void)output;
    if (plan->handle) {
        /* Add the second polyphase product before the bound inverse FFT. */
        for (uint32_t j = 0; j < plan->size; ++j) {
            cf_t a = plan->extra_input[j], b = plan->extra_filter[j];
            plan->product[j].real += a.real*b.real - a.imag*b.imag;
            plan->product[j].imag += a.real*b.imag + a.imag*b.real;
        }
        plan->execute(plan->handle);
    }
}

static void srsran_vec_prod_ccc(const cf_t *restrict a, const cf_t *restrict b,
                                cf_t *restrict out, uint32_t size)
{
    for (uint32_t i = 0; i < size; ++i) {
        out[i].real = a[i].real*b[i].real - a[i].imag*b[i].imag;
        out[i].imag = a[i].real*b[i].imag + a[i].imag*b[i].real;
    }
}

#include "srsran_convolution_kernel.inc"

EXPORT void signalx_srsran_pss_fft_v1(const double *samples, double *powers,
    size_t count, size_t start, size_t capacity, size_t mirror, size_t pitch,
    size_t branches, uint32_t size, uint32_t overlap, const cf_t *kernels,
    cf_t *input, cf_t *odd_input, cf_t *spectrum, cf_t *odd_spectrum,
    cf_t *product, cf_t *correlation,
    uintptr_t forward, uintptr_t odd_forward, uintptr_t inverse, execute_fn execute)
{
    srsran_conv_fft_cc_t state = {{0}, {inverse, execute, product, odd_spectrum, NULL, size},
                                 size, spectrum, product};
    size_t stride = size - overlap;
    for (size_t offset = 0; offset < count; offset += stride) {
        size_t n = (count-offset < stride) ? count-offset : stride;
        double peak = 0.;
        for (size_t j = 0; j < 4*(n+overlap); ++j) {
            double value = fabs(samples[4*offset+j]);
            if (value > peak) peak = value;
        }
        double scale = (peak > 1.e12 || (peak > 0. && peak < 1.e-12)) ? peak : 1.;
        double inverse_scale = 1. / scale;
        for (size_t j = 0; j < n+overlap; ++j) {
            input[j].real = (float)(samples[4*(offset+j)] * inverse_scale);
            input[j].imag = (float)(samples[4*(offset+j)+1] * inverse_scale);
            odd_input[j].real = (float)(samples[4*(offset+j)+2] * inverse_scale);
            odd_input[j].imag = (float)(samples[4*(offset+j)+3] * inverse_scale);
        }
        for (size_t j = n+overlap; j < size; ++j)
            input[j] = odd_input[j] = (cf_t){0.f, 0.f};
        execute(forward);
        execute(odd_forward);
        double scale_squared = scale * scale;
        size_t position = (start+offset) % capacity;
        size_t first = (n < capacity-position) ? n : capacity-position;
        for (size_t branch = 0; branch < branches; ++branch) {
            double *row = powers + branch*pitch;
            const cf_t *a = kernels + 2*branch*size;
            /* Odd indices of the linear convolution are the sum of the
             * even/odd and odd/even polyphase products. Their valid samples
             * correspond to even full-rate PSS window starts. */
            state.output_plan.extra_filter = a+size;
            srsran_conv_fft_cc_run_opt(&state, input, a, correlation);
            size_t mirrored = position < mirror ? mirror-position : 0;
            if (mirrored > first) mirrored = first;
            for (size_t j = 0; j < mirrored; ++j) {
                cf_t v = correlation[overlap+j];
                double p = (v.real*(double)v.real + v.imag*(double)v.imag) * scale_squared;
                row[position+j] = row[position+j+capacity] = p;
            }
            for (size_t j = mirrored; j < first; ++j) {
                cf_t v = correlation[overlap+j];
                row[position+j] = (v.real*(double)v.real + v.imag*(double)v.imag) * scale_squared;
            }
            for (size_t j = first; j < n; ++j) {
                cf_t v = correlation[overlap+j];
                double p = (v.real*(double)v.real + v.imag*(double)v.imag) * scale_squared;
                row[j-first] = p;
                if (j-first < mirror) row[j-first+capacity] = p;
            }
        }
    }
}
