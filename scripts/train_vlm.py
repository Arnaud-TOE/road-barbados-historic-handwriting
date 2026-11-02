"""LoRA fine-tuning of a vision-language model (Qwen3.5 / Qwen3-VL / Qwen2.5-VL) for line-level HTR, and the
Test (and validation) predictions made with the trained model.

Usage: python scripts/train_vlm.py <config.json>          (from the package root; env CFG_JSON may override keys)

Two modes, same code for the predictions:
  - training   (epochs > 0): trains the LoRA adapter on the training folds (val_fold = -1: all 4098 lines),
                evaluates the held-out fold after each epoch, saves <out_dir>/adapter, then predicts;
  - prediction (epochs = 0, init_adapter = trained adapter dir): loads the trained adapter exactly as it is at the
                end of training (unmerged LoRA, float32 adapter weights) and only predicts.
Outputs in out_dir:
  adapter/          LoRA weights (+ vision_full.pt when the vision tower is fully fine-tuned)    [training only]
  val_preds_epK.csv greedy predictions on the held-out fold after epoch K                         [training only]
  cands_val.csv / cands_test.csv   beam n-best (ID, rank, text, seq_score)                         [final_nbest]
  test_preds.csv    Test top-1 (ID, Target)                                                        [predict_test]
  log.json          configuration, per-epoch metrics, timings
"""
import json
import math
import os
import random
import re
import sys
import time

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")  # must be set before torch is imported
import bitsandbytes as bnb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from accelerate import init_empty_weights  # noqa: E402
from peft import LoraConfig, PeftModel, get_peft_model  # noqa: E402
from PIL import Image, ImageEnhance, ImageFilter  # noqa: E402
from rapidfuzz.distance import Levenshtein  # noqa: E402
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = {
    "model_id": "Qwen/Qwen3.5-4B",
    "revision": None,              # Hugging Face commit of the base model (pinned in configs/)
    "dtype": "float16",            # T4: float16
    "val_fold": 0,                 # -1 = train on all folds
    "epochs": 3,                   # 0 = prediction only (requires init_adapter)
    "init_adapter": "",            # trained adapter directory (prediction mode)
    "lr": 2e-4,
    "warmup_ratio": 0.05,
    "batch_size": 8,
    "grad_accum": 2,
    "lora_r": 32,
    "lora_alpha": 64,
    "lora_dropout": 0.05,
    "train_vision": False,         # also put LoRA on the vision tower
    "vision_full_ft": False,       # fully fine-tune the vision tower (fp32 master weights)
    "vision_lr": 2e-5,
    "pixel_budget": 200_000,       # target pixels per line image (~pixel_budget/1024 visual tokens)
    "max_w": 2048,
    "max_h": 320,
    "exclude_ids": [],             # documented mislabelled rows (none used)
    "extra_train_csv": "",         # csv (ID, Target, path) of synthetic training lines (StackMix) with their own images
    "extra_per_epoch": 0,          # >0: number of synthetic lines drawn (without replacement, fresh each epoch)
    "max_train": 0,                # >0: subsample the real training lines (smoke tests)
    "augment": False,
    "preprocess": "raw",           # raw | flatten_gray_contrast
    "eval_every_epoch": True,
    "num_beams": 1,
    "max_new_tokens": 96,
    "predict_test": False,
    "final_nbest": True,           # after training: beam n-best on val (if any) and test
    "nbest_beams": 3,
    "nbest_bs": 4,
    "seed": 42,
    "out_dir": "outputs/train/run",
    "split_frac": 0.5,             # share of text layers on GPU0 (2-GPU split)
    "single_gpu": False,
    "load_4bit": False,            # QLoRA: NF4 language model (vision tower and lm_head kept in bf16)
    "optim_8bit": False,           # bitsandbytes PagedAdamW8bit (saves optimizer memory for large models)
    "pred_bs": 16,                 # batch size of greedy validation / test prediction
}
CFG.update(json.load(open(sys.argv[1], encoding="utf-8")))
if os.environ.get("CFG_JSON"):
    CFG.update(json.loads(os.environ["CFG_JSON"]))
os.environ.setdefault("MODELS_DIR", f"{ROOT}/models")  # configs refer to the weights as $MODELS_DIR/<member>
CFG["init_adapter"] = os.path.expandvars(CFG["init_adapter"])
assert not CFG["init_adapter"] or CFG["epochs"] == 0, "prediction mode (init_adapter) needs epochs = 0"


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
EOS = "<|im_end|>"
OUT = CFG["out_dir"]
os.makedirs(OUT, exist_ok=True)
LOG = {"cfg": CFG, "epochs": []}


def save_log():
    json.dump(LOG, open(f"{OUT}/log.json", "w"), indent=2, default=str)


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def cost(ref, pred):
    return Levenshtein.distance(ref.split(), pred.split()) / 12 + Levenshtein.distance(ref, pred) / 55


def score(refs, preds):
    return 1 - 0.5 * float(np.mean([cost(r, p) for r, p in zip(refs, preds)]))


def clean(t):
    return " ".join(str(t).split())


# ---------------- data ----------------
seed_all(CFG["seed"])
DATA_DIR = os.environ.get("DATA_DIR", f"{ROOT}/data")
IMG_DIR = os.environ.get("IMG_DIR", f"{DATA_DIR}/images")
folds = pd.read_csv(f"{DATA_DIR}/folds.csv")
folds["Target"] = folds.Target.map(clean)
test = pd.read_csv(f"{DATA_DIR}/Test.csv", encoding="utf-8-sig")
trn = folds[(folds.fold != CFG["val_fold"]) & (~folds.ID.isin(CFG["exclude_ids"]))].reset_index(drop=True)
val = folds[folds.fold == CFG["val_fold"]].reset_index(drop=True) if CFG["val_fold"] >= 0 else None
if CFG["max_train"]:
    trn = trn.sample(CFG["max_train"], random_state=CFG["seed"]).reset_index(drop=True)
PATHS = {}                                     # ID -> image path for lines outside IMG_DIR (synthetic)
syn = None
if CFG["extra_train_csv"] and CFG["epochs"] > 0:
    syn = pd.read_csv(CFG["extra_train_csv"], keep_default_na=False)
    syn["Target"] = syn.Target.map(clean)
    PATHS.update(dict(zip(syn.ID, syn.path)))
    LOG["extra_train"] = {"file": CFG["extra_train_csv"], "n": len(syn), "per_epoch": CFG["extra_per_epoch"] or len(syn)}
    print("synthetic lines:", len(syn), "per epoch:", CFG["extra_per_epoch"] or len(syn), flush=True)
print(f"train={len(trn)} val={0 if val is None else len(val)} test={len(test)}", flush=True)


def img_path(i):
    return PATHS.get(i, f"{IMG_DIR}/{i}.jpg")


# ---- optional clean-up: flat-field correction + grey levels + contrast stretch ----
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


def resize(im):
    w, h = im.size
    s = math.sqrt(CFG["pixel_budget"] / (w * h))
    s = min(s, CFG["max_w"] / w, CFG["max_h"] / h)
    return im.resize((max(32, round(w * s)), max(32, round(h * s))), Image.BICUBIC)


def augment(im):
    if random.random() < 0.5:
        im = ImageEnhance.Contrast(im).enhance(random.uniform(0.7, 1.3))
    if random.random() < 0.5:
        im = ImageEnhance.Brightness(im).enhance(random.uniform(0.8, 1.2))
    if random.random() < 0.2:
        im = im.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.0)))
    if random.random() < 0.3:
        im = im.rotate(random.uniform(-1.5, 1.5), resample=Image.BICUBIC, expand=False, fillcolor=(235, 225, 205))
    return im


def load(i, train=False):
    im = preprocess(Image.open(img_path(i)), CFG["preprocess"])
    if train and CFG["augment"]:
        im = augment(im)
    return resize(im)


# ---------------- model ----------------
dtype = getattr(torch, CFG["dtype"])
n_gpu = torch.cuda.device_count()
single_gpu = CFG["single_gpu"] or n_gpu < 2
if not CFG["single_gpu"] and n_gpu < 2:
    print(f"WARNING: config asks for the 2-GPU layer split but {n_gpu} GPU is visible: whole model on GPU 0", flush=True)
    if CFG["epochs"] > 0 and n_gpu == 1 and torch.cuda.get_device_properties(0).total_memory < 30 * 2**30:
        # recipe trained on 2 x 16 GB: on one smaller GPU, half the micro-batch with twice the accumulation keeps the
        # effective batch (batch_size * grad_accum = 16) and fits in 24 GB
        CFG["batch_size"], CFG["grad_accum"] = max(1, CFG["batch_size"] // 2), CFG["grad_accum"] * 2
        LOG["single_gpu_fallback"] = {"batch_size": CFG["batch_size"], "grad_accum": CFG["grad_accum"]}
        print(f"single GPU < 30 GB: micro-batch {CFG['batch_size']} x accumulation {CFG['grad_accum']}", flush=True)
t0 = time.time()
qkw = {}
if CFG["load_4bit"]:
    qkw["quantization_config"] = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype,
        bnb_4bit_use_double_quant=True,
        llm_int8_skip_modules=["visual", "vision_tower", "multi_modal_projector", "lm_head"])  # vision stays bf16
model = AutoModelForImageTextToText.from_pretrained(
    CFG["model_id"], revision=CFG["revision"], dtype=dtype, **qkw,
    device_map={"": 0} if single_gpu else two_gpu_device_map(CFG["model_id"], CFG.get("split_frac", 0.5)))
processor = AutoProcessor.from_pretrained(CFG["model_id"], revision=CFG["revision"])
tok = processor.tokenizer
STOP_IDS = [tok.convert_tokens_to_ids(t) for t in STOP_TOKENS]
LOG["load_seconds"] = round(time.time() - t0, 1)
LOG["hardware"] = [torch.cuda.get_device_name(d) for d in range(n_gpu)]
PT = processor.apply_chat_template(
    [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}],
    tokenize=False, add_generation_prompt=True, enable_thinking=False)
LOG["prompt"] = PT

scope = r".*" if CFG["train_vision"] else r".*language_model.*"
linear_names = [n for n, m in model.named_modules()
                if isinstance(m, torch.nn.Linear) and re.match(scope, n) and "lm_head" not in n]
suffixes = sorted({n.split(".")[-1] for n in linear_names})
if any(s.isdigit() for s in suffixes):
    # numbered Linear layers (e.g. Qwen2.5-VL patch merger: mlp.0 / mlp.2) would make the suffix regex also match
    # whole blocks ("blocks.2", "layers.0"): target the Linear modules by their full names instead
    target = linear_names
else:
    target = scope + r"\.(" + "|".join(map(re.escape, suffixes)) + r")"
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
model.config.use_cache = False
if CFG["init_adapter"]:  # prediction mode: the trained adapter, trainable flags as during training (fp32 casts below)
    print(f"PREDICTION MODE (epochs = 0, no training): trained adapter {CFG['init_adapter']}", flush=True)
    model = PeftModel.from_pretrained(model, CFG["init_adapter"], is_trainable=True)
    LOG["init_adapter"] = CFG["init_adapter"]
else:
    model = get_peft_model(model, LoraConfig(r=CFG["lora_r"], lora_alpha=CFG["lora_alpha"],
                                             lora_dropout=CFG["lora_dropout"], target_modules=target))
VIS_NAMES = []
if CFG["vision_full_ft"]:
    for n, p in model.named_parameters():
        if ".visual." in n and "lora_" not in n:
            p.data = p.data.float(); p.requires_grad = True; VIS_NAMES.append(n)
vis_set = set(VIS_NAMES)
params = [p for p in model.parameters() if p.requires_grad]
for p in params:
    p.data = p.data.float()
lora_params = [p for n, p in model.named_parameters() if p.requires_grad and n not in vis_set]
vis_params = [p for n, p in model.named_parameters() if n in vis_set]
if CFG["init_adapter"] and VIS_NAMES:  # fully tuned vision tower of the trained model (saved in fp16)
    sd = torch.load(f"{CFG['init_adapter']}/vision_full.pt", map_location="cpu")
    res = model.base_model.model.load_state_dict(sd, strict=False)
    assert not res.unexpected_keys, f"unexpected vision keys: {res.unexpected_keys[:5]}"
    LOG["vision_full_loaded"] = len(sd)
    print("loaded tuned vision weights:", len(sd), flush=True)
LOG["trainable_M"] = round(sum(p.numel() for p in params) / 1e6, 1)
print("trainable M", LOG["trainable_M"], flush=True)


@torch.inference_mode()
def predict(ids, bs=CFG["pred_bs"]):
    model.eval()
    tok.padding_side = "left"
    model.config.use_cache = True
    order = sorted(range(len(ids)), key=lambda k: Image.open(f"{IMG_DIR}/{ids[k]}.jpg").size[0])
    out = [None] * len(ids)
    for b in range(0, len(ids), bs):
        idx = order[b:b + bs]
        imgs = [load(ids[k]) for k in idx]
        inp = processor(text=[PT] * len(imgs), images=imgs, return_tensors="pt", padding=True).to(model.device)
        gen = model.generate(**inp, max_new_tokens=CFG["max_new_tokens"], do_sample=False,
                             num_beams=CFG["num_beams"], eos_token_id=STOP_IDS, pad_token_id=tok.pad_token_id)
        txt = processor.batch_decode(gen[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        for k, t in zip(idx, txt):
            out[k] = clean(t)
    model.config.use_cache = False
    return out


@torch.inference_mode()
def predict_nbest(ids, beams, bs):
    """Beam search keeping the `beams` best candidates per line -> rows (ID, rank, text, seq_score)."""
    model.eval()
    tok.padding_side = "left"
    model.config.use_cache = True
    order = sorted(range(len(ids)), key=lambda k: Image.open(f"{IMG_DIR}/{ids[k]}.jpg").size[0])
    rows = []
    for b in range(0, len(ids), bs):
        idx = order[b:b + bs]
        imgs = [load(ids[k]) for k in idx]
        inp = processor(text=[PT] * len(imgs), images=imgs, return_tensors="pt", padding=True).to(model.device)
        g = model.generate(**inp, max_new_tokens=CFG["max_new_tokens"], do_sample=False, num_beams=beams,
                           num_return_sequences=beams, output_scores=True, return_dict_in_generate=True,
                           eos_token_id=STOP_IDS, pad_token_id=tok.pad_token_id)
        txt = processor.batch_decode(g.sequences[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        sc = g.sequences_scores.float().cpu().numpy()
        for j, k in enumerate(idx):
            for r in range(beams):
                rows.append({"ID": ids[k], "rank": r, "text": clean(txt[j * beams + r]), "seq_score": float(sc[j * beams + r])})
    model.config.use_cache = False
    return pd.DataFrame(rows)


def make_batch(rows):
    imgs = [load(i, train=True) for i in rows.ID]
    full = [PT + t + EOS for t in rows.Target]
    tok.padding_side = "right"
    enc = processor(text=full, images=imgs, return_tensors="pt", padding=True)
    labels = enc["input_ids"].clone()
    for j, im in enumerate(imgs):
        L = len(processor(text=[PT], images=[im], return_tensors="pt")["input_ids"][0])
        labels[j, :L] = -100
    labels[enc["attention_mask"] == 0] = -100
    enc["labels"] = labels
    return {k: v.to(model.device) for k, v in enc.items()}


# ---------------- train ----------------
if CFG["epochs"] > 0:
    bs, ga = CFG["batch_size"], CFG["grad_accum"]
    n_syn = 0 if syn is None else min(len(syn), CFG["extra_per_epoch"] or len(syn))
    steps_per_epoch = math.ceil((len(trn) + n_syn) / (bs * ga))
    total = steps_per_epoch * CFG["epochs"]
    warm = max(1, int(total * CFG["warmup_ratio"]))
    groups = [{"params": lora_params, "lr": CFG["lr"]}]
    if vis_params:
        groups.append({"params": vis_params, "lr": CFG["vision_lr"]})
    if CFG["optim_8bit"]:
        opt = bnb.optim.PagedAdamW8bit(groups, weight_decay=0.0)
    else:
        opt = torch.optim.AdamW(groups, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    scaler = torch.amp.GradScaler("cuda", enabled=(CFG["dtype"] == "float16"))
    _aspect = {}

    def aspect(i):
        if i not in _aspect:
            with Image.open(img_path(i)) as im:
                _aspect[i] = im.size[0] / im.size[1]
        return _aspect[i]

    step = 0
    for ep in range(CFG["epochs"]):
        model.train()
        ep_trn = trn[["ID", "Target"]]
        if n_syn:
            ep_trn = pd.concat([ep_trn, syn.sample(n_syn, random_state=CFG["seed"] + ep)[["ID", "Target"]]], ignore_index=True)
        widths = ep_trn.ID.map(aspect).values
        # length-grouped shuffling: shuffle, then sort within chunks of 32*bs by aspect ratio
        perm = np.random.permutation(len(ep_trn))
        chunks = [sorted(perm[c:c + 32 * bs], key=lambda k: widths[k]) for c in range(0, len(perm), 32 * bs)]
        batches = [ch[b:b + bs] for ch in chunks for b in range(0, len(ch), bs)]
        random.shuffle(batches)
        t_ep = time.time(); losses = []
        for bi, b in enumerate(batches):
            enc = make_batch(ep_trn.iloc[b])
            with torch.autocast("cuda", dtype=dtype):
                loss = model(**enc).loss / ga
            if not torch.isfinite(loss):
                print(f"non-finite loss at ep {ep} batch {bi}; skipping", flush=True)
                opt.zero_grad(set_to_none=True); continue
            scaler.scale(loss).backward()
            losses.append(float(loss) * ga)
            if (bi + 1) % ga == 0 or bi == len(batches) - 1:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
                sched.step(); step += 1
            if bi % 50 == 0:
                print(f"ep {ep} batch {bi}/{len(batches)} loss {np.mean(losses[-50:]):.4f} "
                      f"lr {sched.get_last_lr()[0]:.2e} {time.time() - t_ep:.0f}s", flush=True)
        rec = {"epoch": ep, "train_loss": float(np.mean(losses)), "train_minutes": round((time.time() - t_ep) / 60, 1)}
        if val is not None and (CFG["eval_every_epoch"] or ep == CFG["epochs"] - 1):
            t1 = time.time()
            p = predict(val.ID.tolist())
            rec["val_score"] = round(score(val.Target, p), 5)
            rec["val_by_batch"] = {k: round(score(g.Target, [p[i] for i in g.index]), 5) for k, g in val.groupby("batch")}
            rec["infer_minutes"] = round((time.time() - t1) / 60, 1)
            val.assign(Pred=p).to_csv(f"{OUT}/val_preds_ep{ep}.csv", index=False)
        LOG["epochs"].append(rec); save_log()
        print("[EPOCH]", rec, flush=True)
        model.save_pretrained(f"{OUT}/adapter_ep{ep}")  # checkpoint: an interrupted host loses at most one epoch

    model.save_pretrained(f"{OUT}/adapter")
    if VIS_NAMES:  # fully tuned vision weights, keyed like the plain (unwrapped) base model
        sd = {n.replace("base_model.model.", "", 1): p.detach().half().cpu() for n, p in model.named_parameters() if n in vis_set}
        torch.save(sd, f"{OUT}/adapter/vision_full.pt")

# ---------------- predictions ----------------
if CFG["final_nbest"] and val is not None:
    t1 = time.time()
    cv = predict_nbest(val.ID.tolist(), CFG["nbest_beams"], CFG["nbest_bs"])
    cv.to_csv(f"{OUT}/cands_val.csv", index=False)
    top = cv[cv["rank"] == 0].set_index("ID").loc[val.ID, "text"].tolist()
    LOG["val_score_beam_top1"] = round(score(val.Target, top), 5)
    LOG["val_nbest_minutes"] = round((time.time() - t1) / 60, 1)
    save_log(); print("[VAL beam top1]", LOG["val_score_beam_top1"], flush=True)
if CFG["predict_test"]:
    t1 = time.time()
    if CFG["final_nbest"]:
        ct = predict_nbest(test.ID.tolist(), CFG["nbest_beams"], CFG["nbest_bs"])
        ct.to_csv(f"{OUT}/cands_test.csv", index=False)
        p = ct[ct["rank"] == 0].set_index("ID").loc[test.ID, "text"].tolist()
    else:
        p = predict(test.ID.tolist())
    pd.DataFrame({"ID": test.ID, "Target": p}).to_csv(f"{OUT}/test_preds.csv", index=False)
    LOG["test_minutes"] = round((time.time() - t1) / 60, 1)
LOG["status"] = "OK"; save_log()
print("DONE", flush=True)
