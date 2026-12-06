Faster two-view RANSAC internals, with the same results to rounding:

- The five-point essential solver finds its real roots by Sturm bracketing of the action matrix's characteristic polynomial (QR iteration as fallback) and back-substitutes with a 6×5 solve: `find_essential` about 1.2× faster at 100 or more draws.
- The eight-point and DLT least-squares fits take their null vector by verified Rayleigh-quotient iteration instead of a full 9×9 eigendecomposition: fundamental RANSAC 1.06–1.15× faster with bit-identical decisions on the evaluation pairs.
- The 3×3 SVD behind the essential-matrix decomposition and projection uses allocation-free one-sided Jacobi rotations instead of faer.
- Local-optimization candidates are scored with the pruned scorer against their chain.
