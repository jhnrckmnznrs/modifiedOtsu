# Changes in 0.1.2

- Corrected the zero-background contrast case: windows with background mean 0
  and a nonzero foreground/background mean difference are no longer rejected.
- Kept the Park-style strict binarization rule: `image > threshold`.
- Corrected the public API documentation and `__all__` exports.
- Set the default window to `(3, 3, 3)` for volumetric use. For the exact
  Park-style 2D+time local-window form, use `(1, s, s)` explicitly.
- Validates finite, non-negative `delta` values.
- Documents the padding as symmetric edge-repeating padding.
- Adds a CLI with TIFF/NumPy input, optional recursive directory processing,
  and TIFF mask output.
- Removes stale generated files from the source distribution.
