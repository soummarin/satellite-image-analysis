import pytest
import torch

from terrascope.change_detection.models import build_change_detector
from terrascope.classification.models import build_classifier, gradcam_layer, load_ssl4eo
from terrascope.explainability.gradcam import grad_cam
from terrascope.preprocessing.bands import BAND_SETS
from terrascope.segmentation.models import build_segmenter


@pytest.mark.parametrize("bands", ["rgb", "ms", "all"])
@pytest.mark.parametrize("arch", ["small_cnn", "resnet18", "efficientnet_b0"])
def test_classifiers(arch, bands):
    model = build_classifier(arch, BAND_SETS[bands], 10)
    assert model(torch.randn(2, len(BAND_SETS[bands]), 64, 64)).shape == (2, 10)


@pytest.mark.parametrize("arch", ["unet", "deeplabv3plus", "segformer_b0"])
def test_segmenters_keep_size_and_learn(arch):
    model = build_segmenter(arch, BAND_SETS["ms"], 9)
    out = model(torch.randn(2, 10, 96, 64))
    assert out.shape == (2, 9, 96, 64)
    out.mean().backward()
    assert all(p.grad is not None for p in model.parameters())


@pytest.mark.parametrize("arch", ["siamese_unet", "compact_changeformer"])
def test_change_detectors(arch):
    model = build_change_detector(arch, BAND_SETS["rgb"]).eval()
    a, b = torch.randn(2, 3, 96, 96), torch.randn(2, 3, 96, 96)
    assert model(a, b).shape == (2, 2, 96, 96)
    assert not torch.allclose(model(a, b), model(a, a))


def test_siamese_unet_ignores_date_order():
    model = build_change_detector("siamese_unet", BAND_SETS["rgb"]).eval()
    a, b = torch.randn(1, 3, 64, 64), torch.randn(1, 3, 64, 64)
    assert torch.allclose(model(a, b), model(b, a), atol=1e-5)


def test_pretrained_filters_follow_their_bands():
    from torchvision.models import resnet18

    donor = resnet18()
    state = donor.state_dict()
    state["conv1.weight"] = torch.arange(13.0)[None, :, None, None].expand(64, 13, 7, 7).clone()
    model = resnet18()
    model.conv1 = torch.nn.Conv2d(3, 64, 7, 2, 3, bias=False)
    load_ssl4eo(model, state, BAND_SETS["rgb"])
    assert model.conv1.weight[0, :, 0, 0].tolist() == [3, 2, 1]  # B04, B03, B02


@pytest.mark.parametrize("arch", ["small_cnn", "resnet18", "efficientnet_b0"])
def test_gradcam_follows_the_evidence(arch):
    model = build_classifier(arch, BAND_SETS["rgb"], 4)
    cam, chosen = grad_cam(model, gradcam_layer(arch, model), torch.randn(2, 3, 64, 64), target=1)
    assert cam.shape == (2, 64, 64) and chosen.tolist() == [1, 1]
    assert 0 <= cam.min() and cam.max() <= 1
