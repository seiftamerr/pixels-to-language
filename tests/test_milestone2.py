"""Milestone 2 tests: Lab round trip, metrics, vocabulary, decoders, beam search, and an end-to-end
smoke run (train -> evaluate -> predict -> compare) of colorization and captioning on SYNTHETIC data,
including re-using a Milestone 1 classifier checkpoint as the encoder."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("datasets")

from src.utils import with_overrides  # noqa: E402


# ------------------------------------------------------------------ units ---
def test_lab_round_trip():
    from src.data.color import lab_to_rgb, rgb_to_lab

    rgb = torch.rand(2, 3, 16, 16)
    lab = rgb_to_lab(rgb)
    assert lab[:, 0].min() >= -1e-3 and lab[:, 0].max() <= 100 + 1e-3
    assert torch.allclose(lab_to_rgb(lab), rgb, atol=2e-3)
    white = rgb_to_lab(torch.ones(1, 3, 1, 1))[0, :, 0, 0]
    assert torch.allclose(white, torch.tensor([100.0, 0.0, 0.0]), atol=0.1)


def test_gray_input_has_no_colour():
    from src.data.color import gray_rgb_from_L, rgb_to_lab

    g = gray_rgb_from_L(rgb_to_lab(torch.rand(3, 8, 8))[:1])
    assert torch.allclose(g[0], g[1], atol=1e-3) and torch.allclose(g[1], g[2], atol=1e-3)


def test_colorization_metrics():
    from src.evaluation.colorization_metrics import psnr, ssim

    x = torch.rand(2, 3, 32, 32)
    assert torch.all(psnr(x, x) > 60)
    assert torch.allclose(ssim(x, x), torch.ones(2), atol=1e-4)
    assert torch.all(psnr(x, x.flip(-1)) < psnr(x, (x + 0.01).clamp(0, 1)))


def test_caption_metrics_perfect_and_bad():
    from src.evaluation.caption_metrics import caption_metrics, rouge_l

    refs = [["this bird has a red crown and black wings", "a small bird with a red crown"],
            ["a large white bird with a long orange bill", "white bird with orange beak"]]
    perfect = caption_metrics([refs[0][0], refs[1][0]], refs)
    bad = caption_metrics(["the the the", "green green"], refs)
    assert perfect["bleu4"] > 0.99 and perfect["rougeL"] > 0.99
    assert perfect["cider"] > bad["cider"] and bad["bleu1"] < 0.3
    assert rouge_l("a b c".split(), ["a x c".split()]) == pytest.approx(2 / 3, abs=1e-6)


def test_vocabulary():
    from src.data.vocab import Vocabulary

    v = Vocabulary.build(["a red bird", "a blue bird", "a red wing"], min_freq=2)
    assert v.itos[:4] == ["<pad>", "<sos>", "<eos>", "<unk>"] and "red" in v.stoi and "blue" not in v.stoi
    ids = v.encode("a blue bird")
    assert ids[0] == v.sos and ids[-1] == v.eos and v.unk in ids
    assert v.decode(ids) == "a <unk> bird"


@pytest.mark.parametrize("decoder", ["lstm_attention", "transformer"])
def test_captioner_shapes_and_decoding(decoder):
    from src.models.captioner import build_captioner

    cfg = {"encoder": "scratch_cnn", "encoder_args": {"width": 8, "blocks": [1, 1, 1, 1]}, "decoder": decoder,
           "decoder_args": {"embed_dim": 16, "hidden": 32, "att_dim": 16, "d_model": 32, "n_heads": 4,
                            "n_layers": 1, "ff_dim": 64}}
    model, _ = build_captioner(cfg, vocab_size=20)
    x = torch.randn(2, 3, 64, 64)
    tok = torch.randint(4, 20, (6, 7))
    logits, aux = model(x, tok, repeat=3)
    assert logits.shape == (6, 7, 20) and aux.dim() == 0
    assert not any(p.requires_grad for p in model.encoder.parameters())      # frozen encoder
    g = model.greedy(x, 1, 2, max_len=5)
    b = model.beam_search(x, 1, 2, beam=3, max_len=5)
    assert g.shape[0] == 2 and b.shape[0] == 2 and g.shape[1] <= 6 and b.shape[1] <= 6


def test_unet_shapes_all_encoders():
    from src.models.unet import build_colorizer

    for enc in [{"encoder": "scratch_cnn", "encoder_args": {"width": 8, "blocks": [1, 1, 1, 1]}},
                {"encoder": "resnet18", "pretrained": False}]:
        model, _ = build_colorizer({**enc, "decoder_channels": [32, 16, 16, 8, 8]})
        y = model(torch.randn(2, 3, 64, 64))
        assert y.shape == (2, 2, 64, 64) and y.abs().max() <= 1


# ------------------------------------------------------------ end to end ---
def _base(tmp_path, experiment):
    return {
        "experiment": experiment, "seed": 0, "device": "cpu", "output_dir": str(tmp_path / "runs"),
        "data": {"source": "synthetic", "synthetic_classes": 4, "synthetic_per_class": 12, "image_size": 64,
                 "val_fraction": 0.25, "split_dir": str(tmp_path / "splits"), "batch_size": 8, "num_workers": 0,
                 "captions_per_image": 2, "min_freq": 1, "max_len": 12},
        "train": {"epochs": 2, "lr": 0.003, "warmup_epochs": 1, "amp": False, "early_stopping_patience": 0},
        "tracking": {"backend": "none"},
        "eval": {"beam_size": 2},
    }


def _m1_checkpoint(tmp_path):
    from src.tasks import classification

    cfg = _base(tmp_path, "cls")
    cfg["data"]["augmentation"] = "light"
    cfg["model"] = {"encoder": "scratch_cnn", "encoder_args": {"width": 8, "blocks": [1, 1, 1, 1]}, "dropout": 0.1}
    cfg["train"].update({"optimizer": "adamw", "weight_decay": 0.0, "label_smoothing": 0.0})
    s = classification.train(cfg)
    return s["checkpoint"]


def test_colorization_end_to_end(tmp_path):
    from PIL import Image

    from src.tasks import colorization

    ckpt = _m1_checkpoint(tmp_path)
    cfg = _base(tmp_path, "color")
    cfg["model"] = {"encoder_checkpoint": ckpt, "freeze_encoder": False, "decoder_channels": [32, 16, 16, 8, 8]}
    s = colorization.train(cfg)
    assert s["encoder"]["source"] == "checkpoint"
    assert s["test"]["psnr"] > 5 and s["test_gray_baseline"]["psnr"] > 5
    run = tmp_path / "runs" / "color"
    for f in ["best.pt", "summary.json", "curves.png", "test_examples.png", "metrics.jsonl"]:
        assert (run / f).exists(), f
    m = colorization.evaluate(str(run / "best.pt"), "val", {"data.num_workers": 0})
    assert "psnr" in m["model"]
    Image.new("RGB", (80, 60), (200, 30, 30)).save(tmp_path / "bird.jpg")
    out = colorization.predict_image(str(run / "best.pt"), str(tmp_path / "bird.jpg"), str(tmp_path / "c.png"))
    assert (tmp_path / "c.png").exists() and (tmp_path / "c_only.png").exists() and out["figure"]

    cfg2 = with_overrides(cfg, {"experiment": "color_frozen", "model.freeze_encoder": True})
    colorization.train(cfg2)
    rows = colorization.compare_runs([str(run), str(tmp_path / "runs" / "color_frozen")], tmp_path / "cmp")
    assert len(rows) == 3  # two runs + the gray baseline


@pytest.mark.parametrize("decoder", ["lstm_attention", "transformer"])
def test_caption_end_to_end(tmp_path, decoder):
    from PIL import Image

    from src.tasks import captioning

    ckpt = _m1_checkpoint(tmp_path)
    cfg = _base(tmp_path, f"cap_{decoder}")
    cfg["model"] = {"encoder_checkpoint": ckpt, "freeze_encoder": True, "decoder": decoder,
                    "decoder_args": {"embed_dim": 32, "hidden": 64, "att_dim": 32, "d_model": 32, "n_heads": 4,
                                     "n_layers": 1, "ff_dim": 64}}
    cfg["train"]["optimizer"] = "adam"
    s = captioning.train(cfg)
    run = tmp_path / "runs" / f"cap_{decoder}"
    assert 0 <= s["test"]["bleu4"] <= 1 and s["test"]["n_images"] > 0
    for f in ["best.pt", "vocab.json", "summary.json", "curves.png", "test_examples.png", "test_captions.json"]:
        assert (run / f).exists(), f
    if decoder == "lstm_attention":
        assert (run / "attention_test.png").exists()
    m = captioning.evaluate(str(run / "best.pt"), "val", {"data.num_workers": 0}, beam_size=1)
    assert m["beam_size"] == 1 and "cider" in m
    Image.new("RGB", (80, 60), (200, 30, 30)).save(tmp_path / "bird.jpg")
    r = captioning.predict_image(str(run / "best.pt"), str(tmp_path / "bird.jpg"), 2, str(tmp_path / "a.png"))
    assert isinstance(r["caption"], str) and (tmp_path / "a.png").exists()


def test_cli_dispatch_lists_all_tasks():
    from src.cli import build_parser

    args = build_parser().parse_args(["predict", "--task", "caption", "--checkpoint", "x", "--image", "y"])
    assert args.task == "caption" and args.beam_size == 3
