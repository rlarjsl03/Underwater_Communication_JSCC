import torch

from src.metrics import mse_per_image, psnr_per_image, ssim_per_image


def test_identical_images_have_zero_mse_and_unit_ssim():
    image = torch.rand(2, 3, 32, 32)
    assert torch.equal(mse_per_image(image, image), torch.zeros(2))
    assert torch.allclose(ssim_per_image(image, image), torch.ones(2), atol=1e-5)


def test_degradation_reduces_psnr_and_ssim():
    reference = torch.rand(2, 3, 32, 32)
    mild = (reference + 0.02 * torch.randn_like(reference)).clamp(0, 1)
    severe = (reference + 0.2 * torch.randn_like(reference)).clamp(0, 1)
    assert torch.all(psnr_per_image(reference, mild) > psnr_per_image(reference, severe))
    assert torch.all(ssim_per_image(reference, mild) > ssim_per_image(reference, severe))
