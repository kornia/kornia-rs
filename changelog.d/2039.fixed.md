The output of Python `ColorJitter` changes (#1978): the steps now run one after
another in the sampled order. Before, the brightness offset was scaled by the
contrast factor when the two steps were adjacent, and contrast after saturation
or hue used the mean of an earlier image. On RGB and grayscale images the result
of each step now equals the matching `Image.adjust_*` call, except saturation,
which can differ by 1 (2 on aarch64) from rounding. On RGBA and BGRA images
`ColorJitter` still leaves alpha unchanged, while `adjust_brightness` and
`adjust_contrast` also process it.
