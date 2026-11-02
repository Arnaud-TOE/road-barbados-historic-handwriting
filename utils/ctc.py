"""PP-OCRv6 (kraken 7.1.1) as a CTC "judge": per-frame log-posteriors of a line image and the CTC
log-likelihood of any candidate transcription under them (one forward pass per line image)."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from kraken.lib.dataset import ImageInputTransforms
from kraken.models.loaders import load_safetensors
from PIL import Image


class CTCJudge:
    def __init__(self, model_path: str, threads: int = 4):
        torch.set_num_threads(threads)
        self.model = load_safetensors(model_path)[0]
        self.model.eval()
        _, c, h, w = self.model.input
        self.transform = ImageInputTransforms(1, h, w, c, (16, 0), True, dtype=torch.float32)
        self.c2l = self.model.codec.c2l

    def log_posteriors(self, image_path: str) -> torch.Tensor:
        """(T, C) log-probabilities, blank = 0."""
        with torch.inference_mode():  # no autograd graph: same values, far less memory
            x = self.transform(Image.open(image_path)).unsqueeze(0)
            return self.model(x)[0][0, :, 0, :].T.float().log_softmax(-1)

    def score(self, lp: torch.Tensor, text: str) -> float:
        """log P_ctc(text | image); characters unknown to the model codec are skipped."""
        lab = [x for ch in text for x in self.c2l.get(ch, [])]
        if not lab:
            return -1e4
        return -float(F.ctc_loss(lp.unsqueeze(1), torch.tensor([lab]), torch.tensor([lp.shape[0]]),
                                 torch.tensor([len(lab)]), blank=0, reduction="sum", zero_infinity=True))
