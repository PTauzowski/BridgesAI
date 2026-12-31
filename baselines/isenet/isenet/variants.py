"""Table 3 ablation variants (paper numbers in mm: Accuracy, Completeness, Overall)."""

VARIANTS = {
    "casmvsnet": dict(use_sf=False, use_ef=False, use_sh=False, use_eh=False),  # 0.325 0.385 0.355
    "sf": dict(use_sf=True, use_ef=False, use_sh=False, use_eh=False),          # 0.2515 0.3210 0.2863
    "sf_sh": dict(use_sf=True, use_ef=False, use_sh=True, use_eh=False),        # 0.2481 0.3090 0.2785
    "sf_eh": dict(use_sf=True, use_ef=False, use_sh=False, use_eh=True),        # 0.2393 0.3204 0.2798
    "isenet": dict(use_sf=True, use_ef=False, use_sh=True, use_eh=True),        # 0.2379 0.3154 0.2767 (best)
    "isenet_ef": dict(use_sf=True, use_ef=True, use_sh=True, use_eh=True),      # 0.2418 0.3237 0.2828
}


def needs_inputs(flags):
    """Which extra channels a variant reads: (sparse depth, edge map)."""
    return flags["use_sf"] or flags["use_sh"], flags["use_ef"] or flags["use_eh"]
