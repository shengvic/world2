"""world2: a customized world model built from photos of one place.

Pipeline: capture (COLMAP) -> recon (Gaussian splats) -> proxy (scene program) -> sim (MuJoCo)
-> render (splat compositor) -> jepa (latent predictor + planner) -> eval.
"""

__version__ = "0.1.0"
