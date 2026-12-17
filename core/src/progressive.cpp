#include "progressive.h"
#include <stdexcept>
#include "forward.h"
#include "ibp.h"
#include "kernels.h"

namespace vice {

// Experiment hook E3: fixed pass allocation per stage. Defaults expand to the
// caller's `iters`, so a normal build runs 4 passes at every stage exactly as
// before. Variant builds pass -DVICE_STAGE_ITERS_2=n etc.
#ifndef VICE_STAGE_ITERS_2
#define VICE_STAGE_ITERS_2 iters
#endif
#ifndef VICE_STAGE_ITERS_4
#define VICE_STAGE_ITERS_4 iters
#endif
#ifndef VICE_STAGE_ITERS_8
#define VICE_STAGE_ITERS_8 iters
#endif

ProgressiveResult reconstruct_progressive(const std::vector<double>& y, int lw, int lh,
                                          int target_scale, int iters,
                                          const double* clamp_lo_hi,
                                          const DeblockParams* deblock,
                                          bool preserve_sublevel) {
  if (target_scale != 2 && target_scale != 4 && target_scale != 8)
    throw std::invalid_argument("target_scale must be 2, 4, or 8");
  if (lw <= 0 || lh <= 0 || iters < 0 || y.size() != (size_t)lw * lh)
    throw std::invalid_argument("bad dims");
  ProgressiveResult out;
  std::vector<double> prior;
  bool have_prior = false;
  // One scratch reused by every stage: maps and plans are recomputed for each
  // scale, but the large HR buffers are resized rather than reallocated.
  IbpScratch scratch;
  for (int s = 2;; s *= 2) {
    const int stage_iters = s == 2 ? VICE_STAGE_ITERS_2 : (s == 4 ? VICE_STAGE_ITERS_4 : VICE_STAGE_ITERS_8);
    const bool final_stage = s == target_scale;
    IbpResult r;
    if (!have_prior) {
      r = reconstruct_ibp(y, lw, lh, s, stage_iters, nullptr, clamp_lo_hi, deblock, scratch,
                          final_stage, preserve_sublevel);
    } else {
      auto init = upsample(prior, lw * (s / 2), lh * (s / 2), 2, kInitKernel);
      r = reconstruct_ibp(y, lw, lh, s, stage_iters, &init, clamp_lo_hi, deblock, scratch,
                          final_stage, preserve_sublevel);
    }
    StageReport st;
    st.scale = s;
    st.residual_vs_y = r.residuals.empty() ? forward_residual(r.x, lw * s, lh * s, y, lw, lh, s)
                                           : r.residuals.back();
    if (s == target_scale) {
      out.final = std::move(r.x);
      out.stages.push_back(std::move(st));
      return out;
    }
    // Only the immediate prior is needed to init the next stage; intermediate
    // planes are not retained (StageReport.x stays empty — see progressive.h).
    prior = std::move(r.x);
    out.stages.push_back(std::move(st));
    have_prior = true;
  }
}

}  // namespace vice
