"""Captioning task (Task 2.2): train, evaluate, predict. Same function names as classification.py.

The visual encoder is FROZEN (as the brief asks): only the decoder learns to map the encoder's
latent grid to words. Model selection uses a validation caption metric (greedy decoding), never test.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from src.data.captioning import build_caption_data
from src.data.transforms import build_eval_transform
from src.data.vocab import Vocabulary
from src.evaluation.caption_metrics import caption_metrics, cider_d
from src.models.captioner import build_captioner
from src.models.loading import encoder_arch, encoder_arch_cfg
from src.training.base_trainer import BaseTrainer
from src.training import tuning
from src.training.tracking import build_tracker
from src.utils import ensure_dir, get_device, load_json, save_json, seed_everything, with_overrides
from src.visualization import plots
from src.visualization.captioning import plot_attention, plot_caption_examples


def run_dir_for(cfg: dict) -> Path:
    return Path(cfg.get("output_dir", "outputs/runs")) / cfg.get("experiment", "caption")


def caption_loss(logits, targets, pad_id: int, label_smoothing: float = 0.0):
    return F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=pad_id,
                           label_smoothing=label_smoothing)


@torch.no_grad()
def generate_for_loader(model, loader, dataset, vocab: Vocabulary, device, beam: int = 1, max_len: int = 30,
                        amp: bool = False, keep: int = 0, max_batches: int | None = None):
    """Decode every image of a loader. Returns metrics, per-image records and a few examples for figures."""
    model.eval()
    hyps, refs, records, examples, idxs = [], [], [], [], []
    tf_loss, tf_n = 0.0, 0
    for b, batch in enumerate(loader):
        if max_batches is not None and b >= max_batches:
            break
        x = batch["images"].to(device)
        with torch.autocast(device_type=device.type, enabled=amp):
            seqs = model.beam_search(x, vocab.sos, vocab.eos, beam, max_len)
            # teacher-forced loss on the first reference: the validation curve next to the training loss
            ref_tokens = [torch.tensor(vocab.encode(dataset.references(i)[0], max_len)) for i in batch["index"]]
            tok = torch.nn.utils.rnn.pad_sequence(ref_tokens, batch_first=True, padding_value=vocab.pad).to(device)
            logits, _ = model(x, tok[:, :-1])
        tf_loss += caption_loss(logits, tok[:, 1:], vocab.pad).item() * x.size(0)
        tf_n += x.size(0)
        for i, (idx, s) in enumerate(zip(batch["index"], seqs.tolist())):
            text = vocab.decode(s)
            hyps.append(text)
            refs.append(dataset.references(idx))
            idxs.append(idx)
            if len(examples) < keep:
                examples.append({"image": batch["images"][i], "pred": text, "refs": dataset.references(idx)})
    m = caption_metrics(hyps, refs)
    m["loss"] = tf_loss / max(tf_n, 1)
    per_image = cider_d([h.split() for h in hyps], [[r.split() for r in rs] for rs in refs])[1]
    records = [{"index": i, "generated": h, "references": r, "cider": c}
               for i, h, r, c in zip(idxs, hyps, refs, per_image)]
    for ex, rec in zip(examples, records):
        ex["score"] = rec["cider"]
    return m, records, examples


class CaptionTrainer(BaseTrainer):
    def __init__(self, model, loaders, datasets, vocab, cfg, device, tracker, run_dir, enc_info):
        self.vocab, self.datasets, self.enc_info = vocab, datasets, enc_info
        self.max_len = int(cfg["data"].get("max_len", 30))
        self.smoothing = float(cfg["train"].get("label_smoothing", 0.0))
        monitor = cfg["train"].get("monitor", "cider")
        super().__init__(model, loaders, cfg, device, tracker, run_dir, monitor=monitor, mode="max")

    def param_groups(self):
        lr = float(self.t.get("lr", 4e-4))
        groups = [{"params": self.model.decoder_parameters(), "lr": lr}]
        if not self.model.freeze_encoder:
            mult = float(self.t.get("encoder_lr_mult", 0.1))
            groups.append({"params": list(self.model.encoder.parameters()), "lr": lr * mult})
        return groups

    def compute_loss(self, batch):
        x = batch["images"].to(self.device, non_blocking=True)
        tok = batch["tokens"].to(self.device, non_blocking=True)
        logits, aux = self.model(x, tok[:, :-1], repeat=batch["k"])
        ce = caption_loss(logits, tok[:, 1:], self.vocab.pad, self.smoothing)
        return ce + aux.float(), {"ce": ce.item(), "att_reg": float(aux.detach())}

    def validate(self):
        mb = self.t.get("val_max_batches")
        m, _, _ = generate_for_loader(self.model, self.loaders["val"], self.datasets["val"], self.vocab, self.device,
                                      beam=1, max_len=self.max_len, amp=self.amp, max_batches=mb)
        return {k: m[k] for k in ("loss", "bleu1", "bleu4", "rougeL", "cider", "mean_length")}

    def checkpoint_extra(self):
        return {"task": "caption", "vocab": self.vocab.itos, "encoder_arch": encoder_arch(self.enc_info)}


def train(cfg: dict, run_name: str | None = None) -> dict:
    seed_everything(cfg.get("seed", 42))
    device = get_device(cfg.get("device", "auto"))
    data = build_caption_data(cfg)
    vocab = data["vocab"]
    model, enc_info = build_captioner(cfg["model"], len(vocab), vocab.pad)
    run_dir = ensure_dir(run_dir_for(cfg))
    vocab.save(run_dir / "vocab.json")
    run_name = run_name or cfg.get("experiment", "caption")
    n_params = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    train_caps = [c for cs in data["datasets"]["train"].captions.values() for c in cs]
    val_caps = [c for cs in data["datasets"]["val"].captions.values() for c in cs]
    vocab_info = {"size": len(vocab), "min_freq": cfg["data"].get("min_freq", 5),
                  "train_token_coverage": vocab.coverage(train_caps), "val_token_coverage": vocab.coverage(val_caps)}
    print(f"[train] {run_name}: decoder={cfg['model'].get('decoder')} encoder={enc_info.get('encoder')} "
          f"params={n_params / 1e6:.2f}M trainable={n_train / 1e6:.2f}M vocab={vocab_info} device={device}")

    tracker = build_tracker(cfg.get("tracking"), run_dir)
    tracker.start(run_name, {**cfg, "n_params": n_params, "n_trainable": n_train, "encoder_info": enc_info,
                             "vocab": vocab_info}, tags=cfg.get("tags"))
    trainer = CaptionTrainer(model, data["loaders"], data["datasets"], vocab, cfg, device, tracker, run_dir,
                             enc_info)
    res = trainer.fit()

    ckpt = torch.load(res.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    ev = cfg.get("eval", {})
    beam, max_len = int(ev.get("beam_size", 3)), int(cfg["data"].get("max_len", 30))
    test, records, examples = generate_for_loader(model, data["loaders"]["test"], data["datasets"]["test"], vocab,
                                                  device, beam, max_len, trainer.amp, keep=9)
    summary = {"run": run_name, "task": "caption", "decoder": cfg["model"].get("decoder"), "encoder": enc_info,
               "vocab": vocab_info, f"best_val_{trainer.monitor}": res.best_score, "best_epoch": res.best_epoch,
               "epochs_run": res.epochs_run, "train_seconds": res.seconds, "n_params": n_params,
               "n_trainable": n_train, "checkpoint": res.checkpoint, "beam_size": beam, "test": test}
    _write_outputs(run_dir, "test", test, records, examples, run_name)
    plots.plot_metric_curves(res.history, [("train_ce", "val_loss"), ("val_bleu4", "val_rougeL"), ("val_cider",)],
                             run_dir / "curves.png", run_name)
    _attention_figure(model, data["datasets"]["test"], vocab, device, run_dir / "attention_test.png", max_len)
    save_json(summary, run_dir / "summary.json")
    tracker.log_summary({f"best_val_{trainer.monitor}": res.best_score, **{f"test/{k}": v for k, v in test.items()}})
    for f in ("curves.png", "test_examples.png"):
        tracker.log_file(run_dir / f)
    tracker.finish()
    return summary


def _write_outputs(out: Path, split: str, metrics: dict, records: list[dict], examples: list[dict], name: str):
    save_json(metrics, out / f"{split}_metrics.json")
    save_json(records, out / f"{split}_captions.json")
    plot_caption_examples(examples, out / f"{split}_examples.png", f"Generated vs reference captions ({split}): {name}")
    worst = sorted(records, key=lambda r: r["cider"])[:6]
    save_json(worst, out / f"{split}_worst.json")


def _attention_figure(model, dataset, vocab, device, path, max_len: int):
    """Only the LSTM decoder exposes per-word attention; the Transformer figure is skipped."""
    if len(dataset) == 0:
        return
    img, _ = dataset[0]
    x = img.unsqueeze(0).to(device)
    seq, att = model.greedy(x, vocab.sos, vocab.eos, max_len, return_attention=True)
    if att is None:
        return
    fmap = model.encoder.forward_map(x)
    plot_attention(img, attention_labels(seq[0], vocab), att[0], tuple(fmap.shape[-2:]), path)


def attention_labels(seq, vocab: Vocabulary) -> list[str]:
    """One label per decoding step (the word produced at that step), up to and including <eos>."""
    out = []
    for i in seq.tolist():
        out.append(vocab.itos[i])
        if i == vocab.eos:
            break
    return out


# ------------------------------------------------------------- inference ---
def load_model(checkpoint: str | Path, device):
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg, vocab = ckpt["cfg"], Vocabulary(ckpt["vocab"])
    mcfg = {**cfg["model"], **encoder_arch_cfg(ckpt["encoder_arch"])}
    model, _ = build_captioner(mcfg, len(vocab), vocab.pad)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), cfg, vocab


def evaluate(checkpoint: str, split: str = "test", overrides: dict | None = None, out_dir: str | None = None,
             beam_size: int | None = None) -> dict:
    device = get_device("auto")
    model, cfg, vocab = load_model(checkpoint, device)
    cfg = with_overrides(cfg, overrides or {})
    data = build_caption_data(cfg, vocab=vocab)  # the checkpoint's vocabulary, not a rebuilt one
    beam = beam_size or int(cfg.get("eval", {}).get("beam_size", 3))
    m, records, examples = generate_for_loader(model, data["loaders"][split], data["datasets"][split], vocab, device,
                                               beam, int(cfg["data"].get("max_len", 30)), keep=9)
    m["beam_size"] = beam
    out = ensure_dir(out_dir or Path(checkpoint).parent)
    _write_outputs(out, f"{split}_beam{beam}", m, records, examples, Path(checkpoint).parent.name)
    return m


@torch.no_grad()
def predict_image(checkpoint: str, image_path: str, beam_size: int = 3, out_path: str | None = None) -> dict:
    device = get_device("auto")
    model, cfg, vocab = load_model(checkpoint, device)
    tf = build_eval_transform(cfg["data"].get("image_size", 224))
    img = tf(Image.open(image_path).convert("RGB"))
    x = img.unsqueeze(0).to(device)
    max_len = int(cfg["data"].get("max_len", 30))
    caption = vocab.decode(model.beam_search(x, vocab.sos, vocab.eos, beam_size, max_len)[0])
    result = {"caption": caption, "beam_size": beam_size}
    if out_path:
        seq, att = model.greedy(x, vocab.sos, vocab.eos, max_len, return_attention=True)
        if att is not None:
            fmap = model.encoder.forward_map(x)
            result["attention_figure"] = plot_attention(img, attention_labels(seq[0], vocab), att[0],
                                                        tuple(fmap.shape[-2:]), out_path)
        else:
            result["figure"] = plot_caption_examples([{"image": img, "pred": caption, "refs": []}], out_path,
                                                     "Generated caption")
    return result


def compare_runs(run_dirs: list[str], out_dir: str | Path) -> list[dict]:
    out = ensure_dir(out_dir)
    rows = []
    for d in run_dirs:
        s = load_json(Path(d) / "summary.json")
        rows.append({"name": Path(d).name, "decoder": s["decoder"], "encoder": s["encoder"].get("encoder"),
                     "trainable_M": s["n_trainable"] / 1e6, "beam": s["beam_size"],
                     **{k: s["test"][k] for k in ("bleu1", "bleu4", "rougeL", "cider", "mean_length")}})
    save_json(rows, out / "caption_comparison.json")
    plots.plot_model_comparison(rows, ["bleu1", "bleu4", "rougeL", "cider"], out / "caption_comparison.png",
                                "Captioning: test-set comparison", ylim=None)
    return rows


def tune(cfg: dict, method: str = "optuna") -> dict:
    """Tune captioning hyperparameters using validation CIDEr only.

    The training/validation data and vocabulary are built once and shared
    across trials. The test split is never loaded.
    """
    tcfg = cfg["tuning"]
    seed = int(cfg.get("seed", 42))
    seed_everything(seed)

    # Build the same training/validation split and vocabulary once.
    data = build_caption_data(cfg, include_test=False)
    vocab = data["vocab"]
    loaders = data["loaders"]
    datasets = data["datasets"]

    out_dir = ensure_dir(
        Path(tcfg.get("output_dir", "outputs/tuning"))
        / f"{cfg.get('experiment', 'caption')}_{method}"
    )
    group = f"tuning-{cfg.get('experiment', 'caption')}-{method}"

    def objective(params: dict, trial: int) -> float:
        # Reproducible but independently initialized model for each trial.
        seed_everything(seed + trial)

        trial_cfg = with_overrides(cfg, params)
        trial_cfg["train"]["epochs"] = int(tcfg.get("budget_epochs", 3))
        trial_cfg["train"]["early_stopping_patience"] = 0
        trial_cfg["train"]["monitor"] = "cider"

        # Fresh model for every trial; same pretrained ResNet-50 checkpoint.
        model, enc_info = build_captioner(
            trial_cfg["model"], len(vocab), vocab.pad
        )

        trial_dir = ensure_dir(out_dir / f"trial_{trial}")
        tracker = build_tracker(
            {"backend": "none"}, trial_dir
        )

        trainer = None
        try:
            tracker.start(
                f"{group}-t{trial}",
                trial_cfg,
                group=group,
                tags=cfg.get("tags")
            )

            trainer = CaptionTrainer(
                model,
                loaders,
                datasets,
                vocab,
                trial_cfg,
                get_device(cfg.get("device", "auto")),
                tracker,
                trial_dir,
                enc_info
            )

            # No model checkpoint is saved during tuning.
            result = trainer.fit(save_checkpoint=False)

            if result.best_score is None:
                raise RuntimeError("Trial did not produce a validation CIDEr score.")

            score = float(result.best_score)
            tracker.log_summary({
                "best_val_cider": score,
                "best_epoch": result.best_epoch,
                "epochs_run": result.epochs_run
            })
            return score

        finally:
            tracker.finish()
            del trainer, model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    strategy = tuning.build_strategy(method, tcfg, seed=seed)
    summary = tuning.run_search(strategy, objective, out_dir)

    if summary["best_params"] is None:
        raise RuntimeError("All captioning tuning trials failed.")

    return summary
