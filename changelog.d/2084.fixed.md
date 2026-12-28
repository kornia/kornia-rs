`Tensor::element_wise_op` no longer calls `op` on unused storage slots in padded or overlapping layouts, or on any slot when an extent is zero. These layouts now return row-major strides.
