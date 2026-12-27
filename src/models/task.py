"""Clean mask prediction and the two task-level JSCC paths."""

from torch import nn

from src.feature_codec import FeatureJSCCCodec
from src.model import ConvDeepJSCC
from src.models.segmentation_head import PlainSegmentationHead, SegmentationHead
from src.models.semantic_encoder import PlainSemanticEncoder, SemanticEncoder


class CleanSegmentation(nn.Module):
    def __init__(self, architecture="unet"):
        super().__init__()
        if architecture == "unet":
            self.encoder = SemanticEncoder()
            self.head = SegmentationHead()
        elif architecture == "plain_cnn":
            self.encoder = PlainSemanticEncoder()
            self.head = PlainSegmentationHead()
        else:
            raise ValueError(f"unknown clean segmentation architecture: {architecture}")

    def forward(self, image):
        return self.head(self.encoder(image))


class SemanticJSCC(nn.Module):
    def __init__(self, k, clean=None, architecture="unet"):
        super().__init__()
        task = clean if clean is not None else CleanSegmentation(architecture)
        self.encoder = task.encoder
        self.head = task.head
        self.codec = FeatureJSCCCodec(channel_uses=k)

    def encode(self, image):
        return self.codec.encode(self.encoder(image))

    def decode(self, symbols):
        return self.head(self.codec.decode(symbols))

    def forward(self, image, channel):
        return self.decode(channel(self.encode(image)))


def build_jscc(model, k, clean, architecture="unet"):
    if model == "image":
        return ConvDeepJSCC(channel_uses=k)
    if model == "semantic":
        return SemanticJSCC(k, clean, architecture)
    raise ValueError(f"unsupported JSCC model: {model}")
