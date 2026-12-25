"""Measure query time on a frame of 1,000 ORB descriptors."""
import numpy as np
from _bench import bench, compat_print
from kornia_rs.bow import OrbVocabulary

if __name__ == "__main__":
    rows = np.random.default_rng(17).integers(256, size=(1000, 32), dtype=np.uint8)
    vocab = OrbVocabulary.train(rows, max_depth=3)
    compat_print("transform", bench(lambda: vocab.transform(rows)))
    compat_print(
        "transform_with_direct_index", bench(lambda: vocab.transform_with_direct_index(rows))
    )
