"""v7L's two ROI views and D4 averaging on CBDebug's frozen image encoder."""
from functools import lru_cache

import numpy as np
from PIL import Image
import torch

from armv3 import D4, mask_image
from armv7 import ring_zoom

MODEL = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
REVISION = "9f341de24bfb00180f1b847274256e9b65a3a32e"


@lru_cache(maxsize=1)
def backbone():
    import open_clip
    from huggingface_hub import snapshot_download

    checkpoint = snapshot_download(
        MODEL, revision=REVISION,
        allow_patterns=["open_clip_config.json", "open_clip_pytorch_model.bin"],
    )
    model, _, preprocess = open_clip.create_model_and_transforms(f"local-dir:{checkpoint}")
    norm = next(t for t in preprocess.transforms if type(t).__name__ == "Normalize")
    mean = torch.tensor(norm.mean, device="cuda").view(1, 3, 1, 1)
    std = torch.tensor(norm.std, device="cuda").view(1, 3, 1, 1)
    return model.cuda().eval(), mean, std


@torch.inference_mode()
def features(images, masks, batch=32):
    model, mean, std = backbone()
    result = []
    for start in range(0, len(images), batch):
        ims = images[start:start + batch]
        rois = masks[start:start + batch]
        masked = [mask_image(im, roi) for im, roi in zip(ims, rois)]
        zoom = [
            np.asarray(ring_zoom(im, roi).resize((224, 224), Image.BICUBIC))
            for im, roi in zip(ims, rois)
        ]
        views = []
        for view in (masked, zoom):
            x = torch.from_numpy(np.stack(view)).cuda().permute(0, 3, 1, 2).float() / 255
            x = (x - mean) / std
            views.append((sum(model.encode_image(transform(x)) for transform in D4) / len(D4)).cpu().numpy())
        result.append(np.concatenate(views, axis=1))
        if start % 256 == 0 or start + batch >= len(images):
            print(f"BioMedCLIP {min(start + batch, len(images))}/{len(images)}", flush=True)
    return np.concatenate(result)
