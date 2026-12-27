"""
Matrix Operations Library - Python Implementation

Vectors and matrices in plain Python, without dependencies.
"""

from .math42 import (
    Vector,
    Matrix,
    angle_cos,
    linear_combination,
    lerp,
    cross_product
)

__all__ = [
    'Vector',
    'Matrix',
    'angle_cos',
    'linear_combination',
    'lerp',
    'cross_product'
]

__version__ = '1.0.0'
