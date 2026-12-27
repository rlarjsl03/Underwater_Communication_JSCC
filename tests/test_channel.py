import math

import pytest
import torch

from src.channel import AcousticChannel, ChannelRuntimeConfig
from src.model import ConvDeepJSCC


def test_model_shape_and_gradient_through_random_multipath():
    torch.manual_seed(7)
    images = torch.rand(2, 3, 128, 128)
    model = ConvDeepJSCC(channel_uses=1024)
    channel = AcousticChannel()
    reconstruction = model(
        images,
        channel,
        ChannelRuntimeConfig(
            snr_db=10,
            mode="random_phase_multipath",
            realization_seed=77,
        ),
    )
    assert reconstruction.shape == images.shape
    ((reconstruction - images) ** 2).mean().backward()
    assert all(parameter.grad is not None for parameter in model.parameters())


@pytest.mark.parametrize(
    "mode",
    ["awgn", "fixed_multipath", "random_phase_multipath", "residual_doppler"],
)
def test_channel_preserves_shape_and_backpropagates(mode):
    real = torch.randn(2, 128, requires_grad=True)
    imaginary = torch.randn(2, 128, requires_grad=True)
    symbols = torch.complex(real, imaginary)
    channel = AcousticChannel()
    received = channel(
        symbols,
        ChannelRuntimeConfig(
            snr_db=10,
            mode=mode,
            speed_mps=1.0,
            realization_seed=9,
        ),
    )
    assert received.shape == symbols.shape
    received.abs().square().mean().backward()
    assert real.grad is not None
    assert imaginary.grad is not None
    assert torch.isfinite(real.grad).all()
    assert torch.isfinite(imaginary.grad).all()


def test_awgn_snr_is_exact_per_frame():
    symbols = torch.ones(4, 1600, dtype=torch.complex64)
    channel = AcousticChannel()
    received = channel(symbols, snr_db=10, mode="awgn", realization_seed=7)
    signal_power = symbols.abs().square().mean(dim=1)
    noise_power = (received - symbols).abs().square().mean(dim=1)
    actual_snr = 10 * torch.log10(signal_power / noise_power)
    assert torch.allclose(actual_snr, torch.full_like(actual_snr, 10.0), atol=1e-5)


def test_delay_milliseconds_convert_to_symbol_intervals():
    channel = AcousticChannel(symbol_rate=2000, delays_ms=[0, 4, 12])
    assert channel.delays == (0, 8, 24)
    assert channel.delays_ms == (0.0, 4.0, 12.0)
    with pytest.raises(ValueError, match="integer symbol delay"):
        AcousticChannel(symbol_rate=2000, delays_ms=[0, 0.25, 1])


def test_fixed_multipath_impulse_appears_at_configured_delays():
    channel = AcousticChannel(
        symbol_rate=2000,
        delays_ms=[0, 4, 12],
        relative_amplitudes=[1.0, 0.55, 0.3],
    )
    impulse = torch.zeros(1, 32, dtype=torch.complex64)
    impulse[:, 0] = 1
    propagated = channel.propagate(impulse, mode="fixed_multipath")
    nonzero_indices = torch.nonzero(propagated[0].abs() > 1e-7).flatten().tolist()
    assert nonzero_indices == [0, 8, 24]


def test_channel_realization_seed_is_reproducible():
    symbols = torch.ones(2, 512, dtype=torch.complex64)
    channel = AcousticChannel()
    first = channel(
        symbols,
        snr_db=5,
        mode="residual_doppler",
        speed_mps=1,
        realization_seed=2026,
    )
    second = channel(
        symbols,
        snr_db=5,
        mode="residual_doppler",
        speed_mps=1,
        realization_seed=2026,
    )
    different = channel(
        symbols,
        snr_db=5,
        mode="residual_doppler",
        speed_mps=1,
        realization_seed=2027,
    )
    assert torch.equal(first, second)
    assert not torch.equal(first, different)


def test_encoder_enforces_complex_symbol_power_constraint():
    images = torch.rand(2, 3, 128, 128)
    symbols = ConvDeepJSCC(1024).encode(images)
    frame_power = symbols.abs().square().mean(dim=1)
    assert torch.allclose(frame_power, torch.ones(2), atol=1e-5)


def test_runtime_mapping_interface():
    symbols = torch.ones(1, 64, dtype=torch.complex64)
    channel = AcousticChannel()
    received = channel(
        symbols,
        {
            "snr_db": 10,
            "mode": "awgn",
            "speed_mps": 0,
            "realization_seed": 1,
        },
    )
    assert received.shape == symbols.shape
