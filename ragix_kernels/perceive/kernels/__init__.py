"""perceive kernels — one Kernel subclass, `perceive_docling`.

The registry discovers kernels by walking the package, so every module here that defines a
Kernel registers independently. Adding one amends the pinned list in
`tests/perceive/test_docling_p0_family.py`: that edit is the point, not an obstacle to it.

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio
"""
