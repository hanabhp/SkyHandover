"""
scripts/usrp_validate.py

Reproduce the USRP emulator validation numbers in Sec. 6.4 of the
paper using only the pure-Python reference channel model:

  Paper targets (500 simulated pass windows, 530 km altitude):

    Delay range:    1.83 ms  to  7.19 ms
    3GPP refs:      1.77 ms (nadir),  6.83 ms (15 deg elevation)
    Delay error:    0.06 ms (nadir),  0.36 ms (15 deg)
    Doppler peak:   25.35 ppm  (5.6 percent above 24.0 ppm ref)
    RSRP median:   -120.8 dBm (within 0.2 dB of Garcia-Cabeza -121 dBm)
"""
from __future__ import annotations

import numpy as np

from usrp_emulator import NTNChannel, ChannelParams


def main(n_windows: int = 500, pass_duration_s: float = 300.0,
         seed: int = 0) -> None:
    print(f"[usrp] n_windows={n_windows} pass_duration_s={pass_duration_s}")
    chan = NTNChannel(ChannelParams(
        pass_duration_s=pass_duration_s, seed=seed,
    ))
    rpt = chan.validate_against_3gpp()
    print(f"\n[usrp] validation report:")
    print(f"  delay_min_ms     = {rpt['delay_min_ms']:.3f}   "
          f"(3GPP nadir ref 1.77 ms)")
    print(f"  delay_max_ms     = {rpt['delay_max_ms']:.3f}   "
          f"(3GPP 15-deg ref 6.83 ms)")
    print(f"  doppler_peak_ppm = {rpt['doppler_peak_ppm']:.2f}   "
          f"(3GPP ref 24.0 ppm)")
    print(f"  rsrp_median_dbm  = {rpt['rsrp_median_dbm']:.2f}   "
          f"(Garcia-Cabeza ref -121.0 dBm)")

    # Compute the paper's per-quantity errors
    delay_err_min = abs(rpt["delay_min_ms"] - 1.77)
    delay_err_max = abs(rpt["delay_max_ms"] - 6.83)
    doppler_pct = 100 * (rpt["doppler_peak_ppm"] - 24.0) / 24.0
    print(f"\n[usrp] errors vs 3GPP/Garcia-Cabeza:")
    print(f"  delay error (nadir)        {delay_err_min:.3f} ms  "
          f"(paper says 0.06)")
    print(f"  delay error (15 deg)       {delay_err_max:.3f} ms  "
          f"(paper says 0.36)")
    print(f"  doppler overshoot          {doppler_pct:+.1f} %  "
          f"(paper says +5.6%)")


if __name__ == "__main__":
    main()
