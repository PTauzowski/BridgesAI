"""Read-only diagnostics over a frozen Gaussian checkpoint (Project RGB Experiment 0).

Nothing in this package trains, optimizes, prunes, densifies, or writes back into
a checkpoint. Every function takes an already-loaded model and returns statistics.
The SH-truncation path exploits `gsplat`'s native `sh_degree` argument, which
selects how many SH bands are evaluated WITHOUT modifying the coefficient
tensors -- see `icshm.model.backend.rasterize_rgb`.
"""
