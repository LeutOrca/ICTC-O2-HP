"""ICTC-O2 HP: standalone Cartesian O(2) tensor products."""

__version__ = "0.1.6.dev0"
__all__ = [
    "TensorProduct", "TupleTensorProduct", "ComponentMajorTensorProduct",
    "ReferenceTensorProduct", "UvuTensorProduct", "ReferenceUvuTensorProduct", "__version__",
    "RadialUvuTensorProduct",
    "PeriodicGraph", "prepare_periodic",
    "prepare_v3_inference",
    "prepare_v3_training",
]


def __getattr__(name):
    # Importing the package/reference does not require the optional GPU runtime.
    if name == "PeriodicGraph":
        from .periodic_graph import PeriodicGraph
        return PeriodicGraph
    if name == "prepare_periodic":
        from .periodic import prepare_periodic
        return prepare_periodic
    if name == "prepare_v3_inference":
        from .frozen_v3 import prepare_v3_inference
        return prepare_v3_inference
    if name == "prepare_v3_training":
        from .training_v3 import prepare_v3_training
        return prepare_v3_training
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
