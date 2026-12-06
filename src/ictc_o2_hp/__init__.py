"""ICTC-O2 HP: standalone Cartesian O(2) tensor products."""

__version__ = "0.1.6.dev1"
__all__ = [
    "TensorProduct", "TupleTensorProduct", "ComponentMajorTensorProduct",
    "ReferenceTensorProduct", "UvuTensorProduct", "ReferenceUvuTensorProduct", "__version__",
    "RadialUvuTensorProduct",
    "TimeReversal", "TimeParityTensorProduct", "coupled_time_parity",
]


def __getattr__(name):
    # Importing the package/reference does not require the optional GPU runtime.
    if name in {"TimeReversal", "TimeParityTensorProduct", "coupled_time_parity"}:
        from . import time_reversal
        return getattr(time_reversal, name)
    if name == "ReferenceTensorProduct":
        from .reference import ReferenceTensorProduct
        return ReferenceTensorProduct
    if name == "RadialUvuTensorProduct":
        from .radial_uvu import RadialUvuTensorProduct
        return RadialUvuTensorProduct
    if name in {"UvuTensorProduct", "ReferenceUvuTensorProduct"}:
        from . import uvu_o2
        return getattr(uvu_o2, name)
    if name in {"TensorProduct", "TupleTensorProduct", "ComponentMajorTensorProduct"}:
        from . import api
        return getattr(api, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
