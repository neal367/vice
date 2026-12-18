#pragma once
#include "vice.h"

namespace vice {

// H11, opt-in PSF-aware reconstruction (waives the exact block-sum guarantee).
// Forward model: y = D·B_sigma·x (Gaussian lens blur in linear light at HR,
// then box decimation). No exact box projection: Dx = y is the wrong
// constraint once B != I. `sigma_lr` is declared in LR pixels; the engine
// blurs at sigma_lr*scale in the HR grid. Scale 8 fits through the 2->4
// stages and one bicubic 2x interpolation rather than a direct 16-pass 8x fit.
//
// R_edge overshoot penalty (eta2) default. The PSF forward model already
// constrains edge overshoot, so the box path's 0.50 penalty biases the
// deconvolution; 0.10 keeps nearly all of eta2=0's gain without its 2x
// ringing cost (see tools/eval/check-psf.mjs and README).
inline constexpr double PSF_ETA2_DEFAULT = 0.10;

int upscale_psf(const unsigned char* in, int w, int h, int ch, int scale,
                unsigned char* out, double sigma_lr, int iters, double eta2);
double psf_last_residual(void);

}  // namespace vice

extern "C" int vice_upscale_psf(const unsigned char* in, int w, int h, int ch, int scale,
                                unsigned char* out, double sigma_lr, int iters, double eta2);
extern "C" double vice_psf_last_residual(void);
