"""Real-ESRGAN (anime) upscaler for low-resolution manga/manhwa pages.

OCR is far more accurate on sharp text, so small pages are upscaled before
detection/OCR. Tiled inference keeps memory use around 1 GB.
"""

import numpy as np
from PIL import Image

from .config import resolve

# Default weights, downloaded once into the torch hub cache.
_WEIGHTS_URL = ("https://github.com/xinntao/Real-ESRGAN/releases/download/"
                "v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth")

# The anime model snaps near-white tones (about 240 and up) to pure white, which
# turns a light gradient into flat white with a hard edge. Darkening the input
# by this factor and brightening the output back keeps those tones out of the
# snapping range; mid tones and line art come out the same.
_HEADROOM = 0.92


def _best_device():
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Upscaler:
    """Lazy-loaded Real-ESRGAN upscaler."""

    def __init__(self, cfg, device=None):
        self.cfg = cfg
        self.device = device
        self.tile = cfg.upscale.tile
        self._model = None

    @property
    def model(self):
        if self._model is None:
            import torch
            from spandrel import ModelLoader

            self.device = self.device or _best_device()
            path = self.cfg.upscale.model
            if path:
                model = ModelLoader().load_from_file(resolve(path))
            else:
                state = torch.hub.load_state_dict_from_url(
                    _WEIGHTS_URL, map_location="cpu", progress=True
                )
                model = ModelLoader().load_from_state_dict(state)
            self._model = model.to(self.device).eval()
        return self._model

    def _upscale(self, pil_img):
        """Upscale by the model's native scale (x4), tiled."""
        import torch

        model = self.model
        scale = model.scale
        img = np.asarray(pil_img.convert("RGB"), dtype=np.float32) / 255.0
        h, w, _ = img.shape
        out = np.zeros((h * scale, w * scale, 3), dtype=np.float32)
        tile, overlap = self.tile, 16

        for y in range(0, h, tile):
            for x in range(0, w, tile):
                y0, x0 = max(0, y - overlap), max(0, x - overlap)
                y1, x1 = min(h, y + tile + overlap), min(w, x + tile + overlap)
                patch = torch.from_numpy(img[y0:y1, x0:x1]).permute(2, 0, 1)
                with torch.no_grad():
                    up = model(patch.unsqueeze(0).to(self.device) * _HEADROOM)
                up = (up / _HEADROOM).clamp(0, 1)
                up = up.squeeze(0).permute(1, 2, 0).cpu().numpy()
                ph = min(tile, h - y) * scale
                pw = min(tile, w - x) * scale
                top, left = (y - y0) * scale, (x - x0) * scale
                out[y * scale:y * scale + ph, x * scale:x * scale + pw] = \
                    up[top:top + ph, left:left + pw]

        return Image.fromarray((out * 255).round().clip(0, 255).astype("uint8"))

    def process(self, pil_img):
        """Upscale only if narrower than the configured target width."""
        if not self.cfg.upscale.enabled:
            return pil_img
        target = self.cfg.upscale.target_width
        if pil_img.width >= target:
            return pil_img
        big = self._upscale(pil_img)
        if big.width > target:
            ratio = target / big.width
            big = big.resize(
                (target, round(big.height * ratio)), Image.LANCZOS
            )
        return big
