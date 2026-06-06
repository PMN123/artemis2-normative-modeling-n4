"""Artemis II proxy-data methodology demo (v2).

A reproducible demonstration of proven small-n / high-dimensional / multimodal
statistical methods, applied to:

  1. Inspiration4 (NASA OSDR OSD-575): real n=4 human-spaceflight serum data
     across ~302 analytes and 7 longitudinal timepoints (the CENTERPIECE).
  2. NHANES 2011-2014: a large terrestrial reference cohort used to learn a
     covariate-adjusted normative predictive distribution (the transfer /
     reference-calibration half of the method).

See README.md for the one-command reviewer entry point.
"""

__all__ = ["stats_core", "inspiration4", "nhanes_layer", "figures"]
