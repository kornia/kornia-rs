import pickle
from threading import get_ident

import numpy as np
import pytest

import kornia_rs as K
from kornia_rs.bow import BoW, DirectIndex, OrbVocabulary


def test_orb_place_recognition():
    image = np.random.default_rng(42).integers(256, size=(160, 192), dtype=np.uint8)
    desc = K.features.orb_detect_and_compute(image, n_keypoints=128).descriptors
    vocab = K.bow.OrbVocabulary.train(desc, max_depth=2)
    bow = vocab.transform(desc)
    assert isinstance(bow, BoW)
    other = vocab.transform(desc.copy())
    assert bow.words().size > 1
    assert bow.l1_similarity(other) == pytest.approx(1)
    assert bow.score(other, metric="l2") == pytest.approx(1, abs=1e-12)
    assert bow.score(other) == bow.l1_similarity(other)
    restored = pickle.loads(pickle.dumps(vocab))
    indexed, index = restored.transform_with_direct_index(desc)
    assert dict(indexed) == dict(bow)
    assert sorted(i for group in index.values() for i in group) == list(range(len(desc)))


def descriptors(*values):
    return np.repeat(np.array(values, dtype=np.uint8)[:, None], 32, axis=1)


@pytest.fixture
def vocab(tmp_path):
    path = tmp_path / "ORBvoc.txt"
    # Two equally weighted words, a stop word and two extreme weights.
    words = [(0, 1), (255, 1), (15, 0), (240, 1e-40), (85, 3.4028235e38)]
    path.write_text("10 1 0 0\n" + "".join("0 1 " + f"{b} " * 32 + f"{w}\n" for b, w in words))
    return OrbVocabulary.from_orb_slam3(str(path))


def test_metrics_and_normalization(vocab):
    a = vocab.transform(descriptors(0, 255, 255, 255))
    b = vocab.transform(descriptors(255))
    assert a.l1_similarity(b) == pytest.approx(0.75)
    assert a @ b == a.score(b, "dot") == pytest.approx(0.75)
    assert a.score(b, "chi_square") == pytest.approx(2 * 0.75 / 1.75)
    assert a.score(b, "bhattacharyya") == pytest.approx(np.sqrt(0.75))
    expected = 1 - np.sqrt(1 - 3 / np.sqrt(10))
    assert a.l2_similarity(b) == b.score(a, "l2") == pytest.approx(expected)
    assert b.kl_divergence(a) == pytest.approx(np.log(4 / 3), abs=1e-14)
    missing = 0.25 * np.log(0.25 / float(np.finfo(np.float32).eps))
    assert a.kl_divergence(b) == pytest.approx(missing + 0.75 * np.log(0.75), abs=1e-14)
    assert b.kl_divergence(b) == 0
    for name in ("kl", "unknown"):
        with pytest.raises(ValueError):
            a.score(b, name)
    np.testing.assert_array_equal(a.weights(), [0.25, 0.75])
    a.normalize_l2()
    assert np.linalg.norm(a.weights()) == pytest.approx(1)
    a.normalize_l1()
    np.testing.assert_allclose(a.weights(), [0.25, 0.75])


def test_sparse_arrays(vocab):
    desc = descriptors(255, 255)
    desc.flags.writeable = False
    bow = vocab.transform(desc)
    words, weights = bow.words(), bow.weights()
    assert words.shape == weights.shape == (1,)
    assert words.dtype == np.uint32 and weights.dtype == np.float32
    words[0] = weights[0] = 0
    assert bow.words()[0] == bow.weights()[0] == 1


def test_zero_and_extreme_weights(vocab):
    bow = vocab.transform(descriptors(15, 0, 255))
    np.testing.assert_array_equal(bow.words(), [0, 1])
    np.testing.assert_array_equal(bow.weights(), [0.5, 0.5])
    empty = vocab.transform(descriptors(15))
    assert empty.words().size == 0 and empty.l2_similarity(bow) == 0
    assert empty.score(bow) == bow.l1_similarity(empty) == empty.score(empty) == 0
    assert np.isfinite(empty.kl_divergence(bow))

    # Finite input weights can still overflow during scoring or accumulation.
    a = vocab.transform(descriptors(240))
    b = vocab.transform(descriptors(0, 240))
    assert a.kl_divergence(b) == pytest.approx(-np.log(b.weights()[1]))
    with pytest.raises(ValueError, match="overflow"):
        vocab.transform(np.full((10, 32), 85, np.uint8))


def test_binary_vocabulary(tmp_path):
    path = tmp_path / f"vocab-{get_ident()}.bow"
    # One Hamming block of ten zero descriptors, one positive leaf and root 0.
    data = b"\x0a\x00\x01" + bytes(40) + b"\x01" + b"\x00\x00\x80\x3f" + bytes(37)
    path.write_bytes(data)
    assert OrbVocabulary.from_file(str(path)).transform(descriptors(0)).weights().tolist() == [1.0]
    for bad in (data[:-1], data[:-1] + b"\x01", b"\x0a\x00\x00\x00"):
        path.write_bytes(bad)
        with pytest.raises(ValueError):
            OrbVocabulary.from_file(str(path))


def test_vocabulary_requires_training_or_loading():
    with pytest.raises(TypeError):
        OrbVocabulary()


def test_invalid_vocabulary_files(tmp_path):
    path = tmp_path / f"bad-{get_ident()}"
    for load in (OrbVocabulary.from_file, OrbVocabulary.from_orb_slam3):
        path.unlink(missing_ok=True)
        with pytest.raises(ValueError):
            load(str(path))
        for data in (b"", b"\xff"):
            path.write_bytes(data)
            with pytest.raises(ValueError):
                load(str(path))
    for weight in ("nan", "inf", "-1"):
        path.write_text("10 1 0 0\n0 1 " + "0 " * 32 + weight)
        with pytest.raises(ValueError):
            OrbVocabulary.from_orb_slam3(str(path))


def test_descriptor_validation(vocab):
    desc = np.zeros((10, 32), dtype=np.uint8)
    for fn in (OrbVocabulary.train, vocab.transform, vocab.transform_with_direct_index):
        for bad in (desc.astype(float), desc[0], desc[..., None]):
            with pytest.raises(TypeError, match="uint8"):
                fn(bad)
        for bad in (desc[::-1], np.asfortranarray(desc), np.broadcast_to(desc[0], desc.shape)):
            with pytest.raises(ValueError, match="C-contiguous"):
                fn(bad)
        for bad in (desc[:0], np.zeros((10, 31), dtype=np.uint8)):
            with pytest.raises(ValueError):
                fn(bad)
    with pytest.raises(ValueError, match="at least 10"):
        OrbVocabulary.train(desc[:9])
    with pytest.raises(ValueError, match="max_depth"):
        OrbVocabulary.train(desc, max_depth=0)


def test_sparse_mappings(vocab):
    bow, index = vocab.transform_with_direct_index(descriptors(255, 255), level=1)
    for obj, value in [(bow, 1.0), (index, [0, 1])]:
        assert list(obj) == obj.keys() == [1]
        assert len(obj) == 1 and 1 in obj and 0 not in obj
        assert obj[1] == obj.get(1) == value
        assert obj.values() == [value] and obj.items() == [(1, value)]
        for key in (0, -1, 2**32, "missing"):
            assert key not in obj and obj.get(key) is None
            assert obj.get(key, "fallback") == "fallback"
            with pytest.raises(KeyError):
                obj[key]
    index[1].clear()
    assert index[1] == [0, 1]
    for obj in (bow, index, BoW(), DirectIndex()):
        assert dict(pickle.loads(pickle.dumps(obj))) == dict(obj)


def test_index_levels(vocab):
    rows = descriptors(15, 0, 255)
    _, root = vocab.transform_with_direct_index(rows, level=0)
    assert sorted(root[0]) == [0, 1, 2]
    bow, index = vocab.transform_with_direct_index(rows, level=1)
    assert dict(index) == {0: [1], 1: [2], 2: [0]}
    assert dict(bow) == {0: 0.5, 1: 0.5}
    for level in (-1, 2, 2**64):
        with pytest.raises(ValueError, match="level"):
            vocab.transform_with_direct_index(rows, level=level)
    with pytest.raises(TypeError):
        vocab.transform_with_direct_index(rows, level=1.5)
    trained = OrbVocabulary.train(np.zeros((10, 32), np.uint8), max_depth=2)
    with pytest.raises(ValueError, match="level"):
        trained.transform_with_direct_index(descriptors(255), level=3)


def test_level_exists_on_another_branch():
    # Binary block 10 is reachable via 0 -> 10 and 0 -> 1 -> 10. Its children are leaves.
    blocks = [bytes(40) + b"\x01" + bytes(40)] * 30
    blocks[0] = bytes(36) + bytes([1, 0, 0, 0, 0, 1])  # Slot 9 selects the shortcut.
    blocks[1] = bytes(41) + bytes([10])
    blocks[10] = bytes(41) + bytes([20])
    vocab = OrbVocabulary._from_bytes(bytes([10, 0, 30]) + b"".join(blocks) + bytes(1))
    assert not vocab.transform_with_direct_index(descriptors(255), level=4)[1]
    _, index = vocab.transform_with_direct_index(descriptors(255, 0), level=4)
    assert dict(index) == {200: [1]}
    with pytest.raises(ValueError, match="level"):
        vocab.transform_with_direct_index(descriptors(255), level=5)
    blocks[1] = bytes(41) + bytes([1])  # A cycle on the other path is bounded by the block count.
    cyclic = OrbVocabulary._from_bytes(bytes([10, 0, 30]) + b"".join(blocks) + bytes(1))
    assert not cyclic.transform_with_direct_index(descriptors(255), level=30)[1]


def test_pickle_validation(vocab, tmp_path):
    vocab = pickle.loads(pickle.dumps(vocab))
    data = vocab.__getstate__()
    restore, args = vocab.__reduce__()
    assert args == (data,)
    path = tmp_path / f"saved-{get_ident()}.bow"
    path.write_bytes(data)
    rows = descriptors(0, 255)
    assert dict(OrbVocabulary.from_file(str(path)).transform(rows)) == dict(vocab.transform(rows))
    huge = b"\x0a\x00\xfd" + b"\xff" * 8
    for bad in (b"", b"\xff", huge, data[:-1], data + b"x", data[:-1] + b"\x01"):
        with pytest.raises(ValueError):
            restore(bad)
    # Replace the first little-endian f32 weight of 1.0 with NaN.
    with pytest.raises(ValueError, match="weights"):
        restore(data.replace(b"\x00\x00\x80\x3f", b"\x00\x00\xc0\x7f", 1))
    for bad in (((0, float("nan")),), ((1, 1.0), (0, 1.0)), ((0, 0.5), (0, 0.5))):
        with pytest.raises(ValueError):
            BoW().__setstate__(bad)
    with pytest.raises(ValueError):
        DirectIndex().__setstate__(((1, []),))
