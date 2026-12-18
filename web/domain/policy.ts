// User-facing processing policy that is pure data, not UI or engine state.
//
// The ISO mapping is deliberately conservative and easy to replace; keeping it
// here means the session, the dock copy and the gates can share one definition
// without importing the EXIF parser.

/**
 * sigma ≈ 0.20 * sqrt(ISO/100) levels; eps is the half-sigma the engine wants.
 *
 * k = 0.20 is the median fit from 12 real ISO-tagged camera JPEGs (ISO 200–12800,
 * three camera models; see tools/eval/manifests/iso-calibration.json and
 * tools/eval/calibrate-iso.mjs). Those are file-level JPEG measurements (camera
 * JPEG noise reduction already applied), so this is deliberately smaller than
 * the old 0.90 plausibility constant. Treat over-declaration as the risk to
 * avoid: it costs ~0.31 dB on a clean image, so the UI never auto-arms the mode
 * and always shows the eps it would apply.
 */
export const ISO_SIGMA_K = 0.20;
export function epsFromIso(iso: number): number {
  if (!Number.isFinite(iso) || iso <= 0) return 0;
  const sigma = ISO_SIGMA_K * Math.sqrt(iso / 100);
  return Math.min(24, Math.max(0, 0.5 * sigma));
}
