"""Shared infrastructure for external comparison baselines (NeRF, Gaussian Grouping, ...).

External methods are trained on an export of
the SAME training frames, cameras and initial point cloud as the paper's models
(`icshm.baselines.export`), render the SAME held-out cameras, and are scored by the SAME
evaluator (`scripts/evaluate_package.py`) after their renders are packed into the
package format (`icshm.baselines.package`). GPU jobs go through
`icshm.baselines.gpu_guard`, which refuses to start while the GPU is busy.
"""
