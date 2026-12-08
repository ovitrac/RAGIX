"""
perceive — the perception stage: a scanned PDF read by Docling in a subprocess, with provenance.

Author: Olivier Vitrac, PhD, HDR | olivier.vitrac@adservio.fr | Adservio | 2026-12-08

This package imports nothing heavy. Kernel discovery imports every module under
`ragix_kernels`, and other lanes import `perceive.raster` outside the scan environment,
so Docling, torch, OpenCV, pypdfium2 and Pillow are only ever imported inside the
functions (or the runner process) that need them.
"""
