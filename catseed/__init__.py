"""CatSeed-DETR: catalog-seeded detection of spectral regions in Roman
WFI grism images.  PyTorch-free inference distribution (ONNX Runtime).

Pipeline: catseed.stage1 (deterministic bright-trace subtraction and
channel generation) -> catseed.infer (ONNX sliding-window detection).
"""

__version__ = "0.1.0"

from .fieldgeom import FieldGeometry            # noqa: F401
