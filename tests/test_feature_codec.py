import torch
from torch import nn

from src.channel import AcousticChannel, ChannelRuntimeConfig
from src.feature_codec import FeatureJSCCCodec


def test_task_loss_reaches_semantic_encoder_through_feature_codec():
    torch.manual_seed(4)
    semantic_encoder = nn.Sequential(
        nn.Conv2d(8, 64, kernel_size=1),
        nn.PReLU(),
    )
    feature_codec = FeatureJSCCCodec(
        feature_channels=64,
        spatial_size=16,
        channel_uses=1024,
    )
    task_head = nn.Conv2d(64, 5, kernel_size=1)
    acoustic_channel = AcousticChannel()

    inputs = torch.rand(2, 8, 16, 16)
    targets = torch.randint(0, 5, (2, 16, 16))
    features = semantic_encoder(inputs)
    complex_symbols = feature_codec.encode(features)
    received_symbols = acoustic_channel(
        complex_symbols,
        ChannelRuntimeConfig(
            snr_db=10,
            mode="random_phase_multipath",
            realization_seed=123,
        ),
    )
    reconstructed_features = feature_codec.decode(received_symbols)
    logits = task_head(reconstructed_features)
    task_loss = nn.functional.cross_entropy(logits, targets)
    task_loss.backward()

    assert reconstructed_features.shape == features.shape
    assert all(parameter.grad is not None for parameter in semantic_encoder.parameters())
    assert all(parameter.grad is not None for parameter in feature_codec.parameters())
    assert all(parameter.grad is not None for parameter in task_head.parameters())


def test_feature_codec_power_and_configurable_shape():
    features = torch.rand(3, 32, 8, 8)
    codec = FeatureJSCCCodec(
        feature_channels=32,
        spatial_size=8,
        channel_uses=256,
        hidden=16,
    )
    symbols = codec.encode(features)
    reconstructed = codec.decode(symbols)
    assert symbols.shape == (3, 256)
    assert reconstructed.shape == features.shape
    assert torch.allclose(
        symbols.abs().square().mean(dim=1),
        torch.ones(3),
        atol=1e-5,
    )
