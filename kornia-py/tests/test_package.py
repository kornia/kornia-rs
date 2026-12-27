import kornia_rs as K

def test_smoke():
    assert len(K.__version__) > 0


def test_submodule_from_imports():
    from kornia_rs.algebra import Vec3F32
    from kornia_rs.apriltag import AprilTagDecoder
    from kornia_rs.apriltag.family import TagFamily
    from kornia_rs.augmentations import Compose
    from kornia_rs.bow import OrbVocabulary
    from kornia_rs.cpu import cpu_features
    from kornia_rs.depth import sample_depth
    from kornia_rs.features import match_smnn
    from kornia_rs.image import Image
    from kornia_rs.imgproc import resize
    from kornia_rs.io import read_image
    from kornia_rs.k3d import icp_vanilla
    from kornia_rs.pipeline import Preprocessor
    from kornia_rs.segmentation import rle_to_mask

    imported = (
        Vec3F32,
        AprilTagDecoder,
        TagFamily,
        Compose,
        OrbVocabulary,
        cpu_features,
        sample_depth,
        match_smnn,
        Image,
        resize,
        read_image,
        icp_vanilla,
        Preprocessor,
        rle_to_mask,
    )
    assert all(obj is not None for obj in imported)
