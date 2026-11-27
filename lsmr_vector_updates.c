#include <stddef.h>

void update_lsmr(size_t size, double *restrict x, double *restrict h,
                 double *restrict hbar, const double *restrict v,
                 double hbar_scale, double x_scale, double h_scale)
{
    for (size_t i = 0; i < size; ++i) {
        const double current_h = h[i];
        const double current_bar = hbar_scale * hbar[i] + current_h;
        x[i] += x_scale * current_bar;
        hbar[i] = current_bar;
        h[i] = h_scale * current_h + v[i];
    }
}

void update_adaptive(size_t size, double *restrict x, double *restrict h,
                     double *restrict hbar, const double *restrict v,
                     double *restrict correction, double hbar_scale,
                     double x_scale, double h_scale, double correction_scale,
                     double correction_step)
{
    if (correction_scale == 1.0) {
        for (size_t i = 0; i < size; ++i) {
            const double current_h = h[i];
            const double current_bar = hbar_scale * hbar[i] + current_h;
            x[i] += x_scale * current_bar;
            hbar[i] = current_bar;
            h[i] = h_scale * current_h + v[i];
            correction[i] += correction_step * current_bar;
        }
        return;
    }
    for (size_t i = 0; i < size; ++i) {
        const double current_h = h[i];
        const double current_bar = hbar_scale * hbar[i] + current_h;
        x[i] += x_scale * current_bar;
        hbar[i] = current_bar;
        h[i] = h_scale * current_h + v[i];
        correction[i] = correction_scale * correction[i] + correction_step * current_bar;
    }
}
