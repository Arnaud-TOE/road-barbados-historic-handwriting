"""Beam-search n-best inference with a trained LoRA adapter, optionally joint VLM + CTC decoding.

Usage: python scripts/infer_vlm.py <config.json>          (from the package root; env CFG_JSON may override keys)

For each requested split and view (resolution / pre-processing) writes in out_dir:
  cands_<split>_<view>.csv  columns ID, rank, text, seq_score  (rank 0 = best beam)
  preds_<split>.csv         top-1 of the first view (ID, Pred)
  infer_log.json            configuration and timings
With ctc_fusion > 0 every beam step adds ctc_fusion * (PP-OCRv6 CTC prefix log-probability gain) to the VLM score
(hybrid CTC/attention decoding, Watanabe et al. 2017); the CTC log-posteriors come from scripts/dump_ctc.py.
"""
import json
import math
import os
import sys
import time

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")  # must be set before torch is imported
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from accelerate import init_empty_weights  # noqa: E402
from peft import PeftModel  # noqa: E402
from PIL import Image, ImageFilter  # noqa: E402
from rapidfuzz.distance import Levenshtein  # noqa: E402
from transformers import (AutoConfig, AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig,  # noqa: E402
                          LogitsProcessor, LogitsProcessorList)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = {
    "model_id": "Qwen/Qwen3.5-9B",
    "revision": None,              # Hugging Face commit of the base model (pinned in configs/)
    "dtype": "float16",
    "adapter_dir": "",             # trained LoRA adapter (models/<member>)
    "splits": ["test"],            # val = rows of folds.csv with fold == val_fold
    "val_fold": 0,
    "num_beams": 4,
    "num_return": 4,
    "batch_size": 8,
    "max_new_tokens": 96,
    "views": [{"name": "px200k", "pixel_budget": 200_000, "preprocess": "raw"}],
    "max_w": 2048,
    "max_h": 320,
    "single_gpu": False,
    "split_frac": 0.5,             # share of text layers on GPU0 (2-GPU split)
    "load_4bit": False,            # base loaded in NF4 (QLoRA adapters); the adapter is then not merged
    "ctc_fusion": 0.0,             # > 0: joint VLM + CTC beam search, score += ctc_fusion * PP-OCRv6 CTC log-prob
    "ctc_post": "outputs/ctc/ctc_post_{split}.npz",   # from scripts/dump_ctc.py
    "ctc_codec": "outputs/ctc/ctc_codec.json",
    "fusion_topk": 8,              # next tokens rescored per beam (the others are excluded)
    "out_dir": "outputs/predictions/run",
}
CFG.update(json.load(open(sys.argv[1], encoding="utf-8")))
if os.environ.get("CFG_JSON"):
    CFG.update(json.loads(os.environ["CFG_JSON"]))


def two_gpu_device_map(model_id, split_frac=0.5):
    """Explicit 2-GPU map: vision + embeddings + first half of the text layers on GPU0,
    second half + final norm + lm_head on GPU1 (avoids accelerate's CPU offload / imbalance)."""
    cfg = AutoConfig.from_pretrained(model_id, revision=CFG["revision"])
    tied = bool(getattr(cfg, "tie_word_embeddings", False) or getattr(getattr(cfg, "text_config", None), "tie_word_embeddings", False))
    with init_empty_weights():
        m = AutoModelForImageTextToText.from_config(cfg)
    mods = dict(m.named_modules())
    layers_name = next(n for n in mods if n.endswith("language_model.layers"))
    lm = layers_name.rsplit(".layers", 1)[0]
    n_layers = len(mods[layers_name])
    split = int(round(n_layers * split_frac))
    dm = {}
    for n, _ in mods[lm].named_children():
        if n == "layers":
            dm.update({f"{lm}.layers.{i}": (0 if i < split else 1) for i in range(n_layers)})
        else:
            dm[f"{lm}.{n}"] = 1 if n == "norm" else 0
    parent = lm.rsplit(".", 1)[0]
    for n, _ in mods[parent].named_children():
        if f"{parent}.{n}" != lm:
            dm[f"{parent}.{n}"] = 0
    for n, _ in m.named_children():
        if n != parent:
            dm[n] = 0 if (tied and n == "lm_head") else 1  # tied lm_head must sit with embed_tokens
    del m
    return dm


STOP_TOKENS = ["<|im_end|>", "<|endoftext|>"]
PROMPT = "Transcribe the handwritten text in this image exactly, preserving the original spelling."
OUT = CFG["out_dir"]
os.makedirs(OUT, exist_ok=True)
LOG = {"cfg": CFG}


def clean(t):
    return " ".join(str(t).split())


def cost(ref, pred):
    return Levenshtein.distance(ref.split(), pred.split()) / 12 + Levenshtein.distance(ref, pred) / 55


DATA_DIR = os.environ.get("DATA_DIR", f"{ROOT}/data")
IMG_DIR = os.environ.get("IMG_DIR", f"{DATA_DIR}/images")
folds = pd.read_csv(f"{DATA_DIR}/folds.csv")
folds["Target"] = folds.Target.map(clean)
test = pd.read_csv(f"{DATA_DIR}/Test.csv", encoding="utf-8-sig")
split_ids = {"val": folds[folds.fold == CFG["val_fold"]].ID.tolist(), "test": test.ID.tolist(),
             "train": folds.ID.tolist()}

os.environ.setdefault("MODELS_DIR", f"{ROOT}/models")  # configs refer to the weights as $MODELS_DIR/<member>
adapter_dir = os.path.expandvars(CFG["adapter_dir"])
assert os.path.exists(f"{adapter_dir}/adapter_config.json"), f"no adapter in {adapter_dir} (run download_weights.sh)"
LOG["adapter_dir"] = adapter_dir
print("adapter:", adapter_dir, flush=True)

dtype = getattr(torch, CFG["dtype"])
n_gpu = torch.cuda.device_count()
single_gpu = CFG["single_gpu"] or n_gpu < 2
if not CFG["single_gpu"] and n_gpu < 2:
    print(f"WARNING: config asks for the 2-GPU layer split but {n_gpu} GPU is visible: whole model on GPU 0", flush=True)
qkw = {}
if CFG["load_4bit"]:
    qkw["quantization_config"] = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype,
        bnb_4bit_use_double_quant=True, llm_int8_skip_modules=["visual", "lm_head"])
base = AutoModelForImageTextToText.from_pretrained(
    CFG["model_id"], revision=CFG["revision"], dtype=dtype, **qkw,
    device_map={"": 0} if single_gpu else two_gpu_device_map(CFG["model_id"], CFG.get("split_frac", 0.5)))
model = PeftModel.from_pretrained(base, adapter_dir)
if not CFG["load_4bit"]:
    model = model.merge_and_unload()
if os.path.exists(f"{adapter_dir}/vision_full.pt"):
    sd = torch.load(f"{adapter_dir}/vision_full.pt", map_location="cpu")
    missing = model.load_state_dict(sd, strict=False)
    LOG["vision_full_loaded"] = len(sd) - len([k for k in missing.unexpected_keys])
    print("loaded tuned vision weights:", LOG["vision_full_loaded"], "unexpected:", len(missing.unexpected_keys), flush=True)
model.eval()
processor = AutoProcessor.from_pretrained(CFG["model_id"], revision=CFG["revision"])
processor.tokenizer.padding_side = "left"
STOP_IDS = [processor.tokenizer.convert_tokens_to_ids(t) for t in STOP_TOKENS]
PT = processor.apply_chat_template(
    [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}],
    tokenize=False, add_generation_prompt=True, enable_thinking=False)


# ---- optional clean-up (same as scripts/train_vlm.py) ----
def _background(gray, radius_frac=0.35):
    w, h = gray.size
    k = max(3, int(round(min(h, 64) * 0.15)) | 1)
    no_ink = gray.filter(ImageFilter.MaxFilter(k))
    r = max(4, int(min(w, h) * radius_frac))
    return np.asarray(no_ink.filter(ImageFilter.GaussianBlur(r)), dtype=np.float32) + 1.0


def flatten_gray_contrast(im, lo=1.0, hi=99.0):
    arr = np.asarray(im.convert("RGB"), dtype=np.float32)
    flat = Image.fromarray(np.clip(arr / _background(im.convert("L"))[..., None] * 235.0, 0, 255).astype(np.uint8))
    g = np.asarray(flat.convert("L"), dtype=np.float32)
    a, b = np.percentile(g, lo), np.percentile(g, hi)
    return Image.fromarray(np.clip((g - a) / max(b - a, 1.0) * 255.0, 0, 255).astype(np.uint8)).convert("RGB")


def preprocess(im, mode):
    return flatten_gray_contrast(im) if mode == "flatten_gray_contrast" else im.convert("RGB")


def resize(im, budget):
    w, h = im.size
    s = min(math.sqrt(budget / (w * h)), CFG["max_w"] / w, CFG["max_h"] / h)
    return im.resize((max(32, round(w * s)), max(32, round(h * s))), Image.BICUBIC)


class CTCPrefixFusion(LogitsProcessor):
    """Joint decoding (hybrid CTC/attention, Watanabe et al. 2017): for the top-k next tokens of every beam, adds
    ctc_fusion * (log P_ctc(prefix + piece) - log P_ctc(prefix)), with the CTC prefix probability computed in closed
    form (log-cumsum-exp over frames); stop tokens get ctc_fusion * (log P_ctc(text) - log P_ctc(prefix)). A finished
    hypothesis thus scores log P_vlm + ctc_fusion * log P_ctc(text). Characters unknown to the CTC model are skipped.
    State of a prefix: (text, last label or None, r_nonblank[T], r_blank[T], log prefix probability)."""

    def __init__(self, posts, plen, beams):
        self.posts, self.plen, self.beams, self.cache = posts, plen, beams, {}

    def start(self, j):
        y, yc = self.posts[j]
        return ("", None, np.full(len(y), -np.inf), yc[:, 0].copy(), 0.0)

    def extend(self, j, st, c):
        y, yc = self.posts[j]
        text, last, rn_g, rb_g, _ = st
        phi = rb_g if c == last else np.logaddexp(rn_g, rb_g)
        q, b = yc[:, c], yc[:, 0]
        rn = np.empty_like(q)
        rn[0] = q[0] if last is None else -np.inf
        rn[1:] = q[1:] + np.logaddexp(0.0 if last is None else -np.inf, np.logaddexp.accumulate(phi - q)[:-1])
        rb = np.empty_like(q)
        rb[0] = -np.inf
        rb[1:] = b[1:] + np.logaddexp.accumulate(rn - b)[:-1]
        psi = rn[0] if len(q) == 1 else np.logaddexp(rn[0], np.logaddexp.reduce(phi[:-1] + y[1:, c]))
        return (text, c, rn, rb, float(psi))

    def add_text(self, j, st, add):
        for ch in add:
            if ch == " " and st[1] is None:   # no leading space
                continue
            for c in C2L.get(ch, []):
                st = self.extend(j, st, c)
        return st

    def rebuild(self, j, key):
        text = processor.tokenizer.decode(list(key), skip_special_tokens=True)
        return (text,) + self.add_text(j, self.start(j), text)[1:]

    def advance(self, j, key, st, t):
        new = processor.tokenizer.decode(list(key) + [t], skip_special_tokens=True)
        if "�" in new[len(st[0]):]:      # incomplete multi-byte character: wait for the next token
            return st
        if not new.startswith(st[0]):          # decoding rewrote earlier characters: rebuild the prefix
            return self.rebuild(j, list(key) + [t])
        return (new,) + self.add_text(j, st, new[len(st[0]):])[1:]

    def __call__(self, input_ids, scores):
        lp = torch.log_softmax(scores.float(), dim=-1)
        top = lp.topk(min(CFG["fusion_topk"], lp.shape[-1]), dim=-1).indices.tolist()
        rows, cols, vals = [], [], []
        for n in range(lp.shape[0]):
            j = n // self.beams
            key = tuple(input_ids[n, self.plen:].tolist())
            st = self.cache.get((j, key))
            if st is None:
                st = self.cache[(j, key)] = self.rebuild(j, key)
            for t in set(top[n]) | set(STOP_IDS):
                if t in STOP_IDS:
                    d = float(np.logaddexp(st[2][-1], st[3][-1])) - st[4]
                else:
                    st2 = self.cache.get((j, key + (t,)))
                    if st2 is None:
                        st2 = self.cache[(j, key + (t,))] = self.advance(j, key, st, t)
                    d = st2[4] - st[4]
                rows.append(n); cols.append(t); vals.append(CFG["ctc_fusion"] * d)
        out = torch.full_like(lp, -float("inf"))
        r, c = torch.tensor(rows, device=lp.device), torch.tensor(cols, device=lp.device)
        out[r, c] = lp[r, c] + torch.tensor(vals, device=lp.device, dtype=lp.dtype)
        return out


C2L, CTC_POST = {}, None
if CFG["ctc_fusion"] > 0:
    C2L = {ch: v for ch, v in json.load(open(CFG["ctc_codec"])).items() if len(ch) == 1}


@torch.inference_mode()
def nbest(ids, view):
    rows = []
    order = sorted(range(len(ids)), key=lambda k: Image.open(f"{IMG_DIR}/{ids[k]}.jpg").size[0])
    bs, R = CFG["batch_size"], CFG["num_return"]
    for b in range(0, len(ids), bs):
        idx = order[b:b + bs]
        imgs = [resize(preprocess(Image.open(f"{IMG_DIR}/{ids[k]}.jpg"), view.get("preprocess", "raw")), view["pixel_budget"]) for k in idx]
        inp = processor(text=[PT] * len(imgs), images=imgs, return_tensors="pt", padding=True).to(model.device)
        kw = {}
        if CFG["ctc_fusion"] > 0:
            posts = [(y, np.cumsum(y, axis=0)) for k in idx for y in [CTC_POST[ids[k]].astype(np.float64)]]
            kw["logits_processor"] = LogitsProcessorList([CTCPrefixFusion(posts, inp["input_ids"].shape[1], CFG["num_beams"])])
        g = model.generate(**inp, max_new_tokens=CFG["max_new_tokens"], do_sample=False,
                           num_beams=CFG["num_beams"], num_return_sequences=R,
                           output_scores=True, return_dict_in_generate=True,
                           eos_token_id=STOP_IDS, pad_token_id=processor.tokenizer.pad_token_id, **kw)
        txt = processor.batch_decode(g.sequences[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        sc = g.sequences_scores.float().cpu().numpy() if getattr(g, "sequences_scores", None) is not None \
            else np.zeros(len(txt))
        for j, k in enumerate(idx):
            for r in range(R):
                rows.append({"ID": ids[k], "rank": r, "text": clean(txt[j * R + r]), "seq_score": float(sc[j * R + r])})
        if b % (bs * 20) == 0:
            print(f"{view['name']} {b}/{len(ids)}", flush=True)
    return pd.DataFrame(rows)


for split in CFG["splits"]:
    if CFG["ctc_fusion"] > 0:   # (T, C) log-posteriors per line, read lazily batch by batch (1623 labels: large)
        CTC_POST = np.load(CFG["ctc_post"].format(split=split))
    for vi, view in enumerate(CFG["views"]):
        t0 = time.time()
        df = nbest(split_ids[split], view)
        df.to_csv(f"{OUT}/cands_{split}_{view['name']}.csv", index=False)
        LOG[f"minutes_{split}_{view['name']}"] = round((time.time() - t0) / 60, 1)
        if vi == 0:
            top = df[df["rank"] == 0][["ID", "text"]].rename(columns={"text": "Pred"})
            top.to_csv(f"{OUT}/preds_{split}.csv", index=False)
            if split == "val":
                m = folds.set_index("ID").loc[top.ID]
                c = np.mean([cost(r, p) for r, p in zip(m.Target, top.Pred)])
                LOG[f"val_score_top1_{view['name']}"] = round(1 - 0.5 * c, 5)
        json.dump(LOG, open(f"{OUT}/infer_log.json", "w"), indent=2, default=str)
        print(LOG, flush=True)
print("DONE", flush=True)
