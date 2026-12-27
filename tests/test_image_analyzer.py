import numpy as np
from PIL import Image

from data_adapters.subpipe import analyze_subpipe


def test_subpipe_chunk_inventory_labels_and_duplicates(tmp_path):
    chunk = tmp_path / "DATA" / "Chunk0"
    images = chunk / "Cam0_images"
    masks = chunk / "Segmentation"
    images.mkdir(parents=True)
    masks.mkdir()
    rgb = np.zeros((12, 16, 3), dtype=np.uint8)
    rgb[..., 1] = 80
    Image.fromarray(rgb).save(images / "0001.jpg")
    Image.fromarray(rgb).save(images / "0002.jpg")
    mask = np.zeros((12, 16), dtype=np.uint8)
    mask[:, :4] = 1
    Image.fromarray(mask).save(masks / "0001_label.png")
    result = analyze_subpipe(tmp_path, pipeline_label=1)
    assert result["inventory"]["image_count"] == 2
    assert result["adapter"]["chunk_count"] == 1
    assert result["labels"]["pipeline_region_proportion"] == 0.25
    # JPEG encoders are deterministic for identical arrays in this test.
    assert result["duplicates_and_frame_similarity"]["exact_duplicate_group_count"] == 1
    assert "not an acoustic communication channel" in result["adapter"]["warning"]

