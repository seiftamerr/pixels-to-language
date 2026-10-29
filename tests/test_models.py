import pytest

torch = pytest.importorskip("torch")

from src.models.classifier import build_classifier  # noqa: E402
from src.models.registry import available_encoders, build_encoder  # noqa: E402
from src.visualization.gradcam import GradCAM  # noqa: E402


def test_registry_lists_encoders():
    import src.models.classifier  # noqa: F401

    names = available_encoders()
    assert {"scratch_cnn", "resnet18", "resnet50"} <= set(names)
    with pytest.raises(KeyError):
        build_encoder("does_not_exist")


@pytest.mark.parametrize("residual", [True, False])
def test_scratch_encoder_shapes(residual):
    enc = build_encoder("scratch_cnn", width=8, blocks=(1, 1, 1, 1), residual=residual)
    x = torch.randn(2, 3, 64, 64)
    stages = enc.forward_stages(x)
    assert [s.shape[1] for s in stages] == enc.stage_channels
    assert [s.shape[-1] for s in stages] == [32, 16, 8, 4, 2]  # strides 2..32
    assert enc(x).shape == (2, enc.out_dim)


def test_resnet_encoder_matches_interface_without_downloading_weights():
    enc = build_encoder("resnet18", pretrained=False)
    x = torch.randn(1, 3, 64, 64)
    assert enc(x).shape == (1, 512)
    assert len(enc.forward_stages(x)) == 5


def test_classifier_forward_and_freezing():
    model = build_classifier({"encoder": "scratch_cnn", "encoder_args": {"width": 8}, "dropout": 0.1}, 7)
    assert model(torch.randn(3, 3, 64, 64)).shape == (3, 7)
    model.set_backbone_trainable(False)
    assert not any(p.requires_grad for p in model.encoder.parameters())
    assert all(p.requires_grad for p in model.head.parameters())


def test_gradcam_shape_range_and_works_with_frozen_backbone():
    model = build_classifier({"encoder": "scratch_cnn", "encoder_args": {"width": 8}}, 5)
    model.set_backbone_trainable(False)
    cam_engine = GradCAM(model)
    cams, logits, targets = cam_engine(torch.randn(4, 3, 64, 64))
    cam_engine.remove()
    assert cams.shape == (4, 64, 64)
    assert cams.min() >= 0 and cams.max() <= 1 + 1e-6
    assert logits.shape == (4, 5) and targets.shape == (4,)
