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


def test_submodule_and_class_module_names():
    import importlib
    import inspect
    import sys

    # Recursively walk from `kornia_rs` so any new submodule missing from
    # `sys.modules` or any new root/submodule class missing `module = "..."` fails.
    visited = {}
    stack = [("kornia_rs", K)]
    while stack:
        full_name, mod = stack.pop()
        if full_name in visited:
            continue
        visited[full_name] = mod
        for attr_name, obj in sorted(vars(mod).items()):
            if attr_name.startswith("_") or attr_name == "kornia_rs":
                continue
            if inspect.ismodule(obj):
                child_name = f"{full_name}.{attr_name}"
                assert obj.__name__ == child_name, (
                    f"{child_name} has __name__={obj.__name__!r}"
                )
                assert sys.modules.get(child_name) is obj, (
                    f"{child_name} is not registered as itself in sys.modules"
                )
                assert attr_name in mod.__all__, (
                    f"{attr_name!r} missing from {full_name}.__all__"
                )
                stack.append((child_name, obj))

    sys_submodules = {
        name: mod
        for name, mod in sys.modules.items()
        if name.startswith("kornia_rs.") and name != "kornia_rs.kornia_rs"
    }
    assert set(sys_submodules) == (set(visited) - {"kornia_rs"})

    seen_classes = 0
    seen_functions = 0
    for full_name, mod in sorted(visited.items()):
        assert mod.__name__ == full_name
        assert inspect.getmodule(mod) is mod
        assert sys.modules[mod.__name__] is mod
        assert importlib.import_module(full_name) is mod

        for attr_name, obj in sorted(vars(mod).items()):
            if attr_name.startswith("_"):
                continue
            if inspect.isclass(obj):
                seen_classes += 1
                assert obj.__module__.startswith("kornia_rs"), (
                    f"{full_name}.{attr_name} has __module__={obj.__module__!r}"
                )
                owner = sys.modules.get(obj.__module__)
                assert owner is not None, (
                    f"{full_name}.{attr_name}.__module__={obj.__module__!r} not in sys.modules"
                )
                assert getattr(owner, obj.__name__) is obj, (
                    f"{obj.__module__}.{obj.__name__} does not resolve back to {full_name}.{attr_name}"
                )
                assert inspect.getmodule(obj) is owner
            elif full_name != "kornia_rs" and inspect.isbuiltin(obj):
                seen_functions += 1
                assert obj.__module__ == full_name, (
                    f"{full_name}.{attr_name} has __module__={obj.__module__!r}"
                )

    assert seen_classes > 0
    assert seen_functions > 0


def test_pickle_behavior_with_qualified_modules():
    import pickle
    import re
    import numpy as np
    import pytest

    img = K.image.Image.from_numpy(np.zeros((2, 2, 3), dtype=np.uint8), "rgb")
    loaded_img = pickle.loads(pickle.dumps(img, protocol=pickle.HIGHEST_PROTOCOL))
    assert type(loaded_img).__module__ == "kornia_rs.image"
    assert np.array_equal(loaded_img.to_numpy(), img.to_numpy())

    loaded_cs = pickle.loads(
        pickle.dumps(K.image.ColorSpace.Rgb, protocol=pickle.HIGHEST_PROTOCOL)
    )
    assert loaded_cs == K.image.ColorSpace.Rgb
    assert type(loaded_cs).__module__ == "kornia_rs.image"

    for obj, expected_qual in [
        (K.imgproc.Sift(), "kornia_rs.imgproc.Sift"),
        (
            K.apriltag.family.TagFamilyKind.all()[0],
            "kornia_rs.apriltag.family.TagFamilyKind",
        ),
        (
            K.k3d.ICPConvergenceCriteria(10, 1e-4),
            "kornia_rs.k3d.ICPConvergenceCriteria",
        ),
        (K.k3d.PnPSolverMethod.P3P, "kornia_rs.k3d.PnPSolverMethod"),
        (K.augmentations.ColorJitter(), "kornia_rs.augmentations.ColorJitter"),
    ]:
        with pytest.raises(
            TypeError, match=re.escape(f"cannot pickle '{expected_qual}' object")
        ):
            pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
