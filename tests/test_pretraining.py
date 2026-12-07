"""Tests for HuBERT pretraining: input masking, positional info, iteration-2 targets."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from models.seismic_hubert import (  # noqa: E402
    SeismicHubert,
    SeismicHubertConfig,
    SeismicHubertForPreTraining,
)
from models.hidden_unit_labels import (  # noqa: E402
    CONFIG_CHECKPOINT_KEY,
    HiddenUnitLabelGenerator,
    load_teacher_from_checkpoint,
)


def tiny_config(**overrides) -> SeismicHubertConfig:
    kwargs = dict(
        num_channels=1,
        waveform_length=1024,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        conv_dim=(16, 16, 16),
        conv_stride=(2, 2, 2),
        conv_kernel=(4, 4, 4),
        num_clusters=8,
        pos_conv_kernel=5,
        pos_conv_groups=4,
    )
    kwargs.update(overrides)
    return SeismicHubertConfig(**kwargs)


def replace_projected_features(model: SeismicHubert, fn):
    """Hook that rewrites the projected frame features before masking."""
    return model.layer_norm.register_forward_hook(lambda m, i, out: fn(out))


@pytest.fixture
def model():
    torch.manual_seed(0)
    return SeismicHubert(tiny_config()).eval()


def test_frame_count_matches_config(model):
    x = torch.randn(2, 1, 1024)
    out = model(x, attention_mask=torch.ones(2, 1024, dtype=torch.long))
    frames = out["last_hidden_state"].shape[1]
    assert frames == model.config.num_frames
    # All frames are real (no padding) for a full-length attention mask
    assert out["feature_mask"].shape == (2, frames)
    assert out["feature_mask"].all()


def test_masked_frames_are_hidden_from_model(model):
    """Changing the content of masked frames must not change any output."""
    x = torch.randn(2, 1, 1024)
    frames = model.config.num_frames
    mask = torch.zeros(2, frames, dtype=torch.bool)
    mask[:, 10:20] = True

    ref = model(x, mask_time_indices=mask)["last_hidden_state"]

    def scramble_masked(out):
        out = out.clone()
        out[mask] = torch.randn_like(out[mask]) * 10
        return out

    handle = replace_projected_features(model, scramble_masked)
    try:
        perturbed = model(x, mask_time_indices=mask)["last_hidden_state"]
    finally:
        handle.remove()
    torch.testing.assert_close(ref, perturbed)

    # Sanity: without a mask the same perturbation does change outputs
    handle = replace_projected_features(model, scramble_masked)
    try:
        unmasked = model(x)["last_hidden_state"]
    finally:
        handle.remove()
    assert not torch.allclose(model(x)["last_hidden_state"], unmasked)


def test_masked_positions_use_learned_embedding(model):
    x = torch.randn(1, 1, 1024)
    mask = torch.zeros(1, model.config.num_frames, dtype=torch.bool)
    mask[0, 3] = True
    with torch.no_grad():
        model.masked_spec_embed.zero_()
    a = model(x, mask_time_indices=mask)["last_hidden_state"]
    with torch.no_grad():
        model.masked_spec_embed.fill_(1.0)
    b = model(x, mask_time_indices=mask)["last_hidden_state"]
    assert not torch.allclose(a, b)


def test_model_is_sensitive_to_frame_order(model):
    """Without positional info a transformer is permutation-equivariant."""
    x = torch.randn(1, 1, 1024)
    ref = model(x)["last_hidden_state"]
    handle = replace_projected_features(model, lambda out: out.flip(1))
    try:
        flipped = model(x)["last_hidden_state"]
    finally:
        handle.remove()
    # A permutation-equivariant model would give exactly ref.flip(1)
    assert not torch.allclose(flipped, ref.flip(1), atol=1e-4)


def test_output_hidden_states_and_num_layers(model):
    x = torch.randn(2, 1, 1024)
    out = model(x, output_hidden_states=True)
    assert len(out["hidden_states"]) == model.config.num_hidden_layers + 1
    torch.testing.assert_close(out["hidden_states"][-1], out["last_hidden_state"])

    partial = model(x, output_hidden_states=True, num_layers=1)
    assert len(partial["hidden_states"]) == 2
    torch.testing.assert_close(partial["hidden_states"][1], out["hidden_states"][1])


def test_pretraining_smoke_loss_decreases():
    """A few optimizer steps on a fixed batch should reduce masked-prediction loss."""
    torch.manual_seed(0)
    cfg = tiny_config()
    model = SeismicHubertForPreTraining(cfg)
    x = torch.randn(4, 1, 1024)
    frames = cfg.num_frames
    labels = torch.randint(0, cfg.num_clusters, (4, frames))
    mask = torch.zeros(4, frames, dtype=torch.bool)
    mask[:, 20:40] = True
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    losses = []
    for _ in range(80):
        out = model(x, labels=labels, mask_time_indices=mask)
        opt.zero_grad()
        out["loss"].backward()
        opt.step()
        losses.append(out["loss"].item())
    assert losses[-1] < losses[0] * 0.8
    assert model.hubert.masked_spec_embed.grad is not None


def _fake_loader(n_batches=3, batch_size=4, length=1024):
    g = torch.Generator().manual_seed(1)
    return [
        {
            "input_values": torch.randn(batch_size, 1, length, generator=g),
            "attention_mask": torch.ones(batch_size, length, dtype=torch.long),
        }
        for _ in range(n_batches)
    ]


def test_hidden_unit_labels_fit_predict_and_roundtrip(tmp_path):
    torch.manual_seed(0)
    cfg = tiny_config()
    teacher_lightning_like = {"state_dict": {}, CONFIG_CHECKPOINT_KEY: None}
    pretrain = SeismicHubertForPreTraining(cfg)
    from dataclasses import asdict
    teacher_lightning_like["state_dict"] = {
        f"model.{k}": v for k, v in pretrain.state_dict().items()
    }
    teacher_lightning_like[CONFIG_CHECKPOINT_KEY] = asdict(cfg)
    ckpt = tmp_path / "iter1.ckpt"
    torch.save(teacher_lightning_like, ckpt)

    teacher = load_teacher_from_checkpoint(ckpt)
    torch.testing.assert_close(
        teacher.masked_spec_embed, pretrain.hubert.masked_spec_embed
    )

    gen = HiddenUnitLabelGenerator.from_checkpoint(ckpt, layer=1, n_clusters=5)
    gen.fit(_fake_loader(), max_samples=8, verbose=False)

    wav = torch.randn(3, 1, 1024)
    labels = gen.get_labels(wav)
    assert labels.shape == (3, cfg.num_frames)
    assert labels.dtype == torch.int64
    assert 0 <= labels.min() and labels.max() < 5

    # Torch assignment agrees with sklearn
    feats, _ = gen.extract_features(wav)
    sk = gen.kmeans.predict(feats.reshape(-1, cfg.hidden_size).numpy())
    assert (labels.reshape(-1).numpy() == sk).mean() > 0.99

    path = tmp_path / "kmeans.pkl"
    gen.save(path)
    loaded = HiddenUnitLabelGenerator.load(path)
    assert loaded.layer == 1
    assert torch.equal(loaded.get_labels(wav), labels)


def test_teacher_rejects_incomplete_checkpoint(tmp_path):
    cfg = tiny_config()
    state = SeismicHubert(cfg).state_dict()
    state.pop("masked_spec_embed")
    ckpt = tmp_path / "old.ckpt"
    torch.save({"state_dict": {f"model.hubert.{k}": v for k, v in state.items()}}, ckpt)
    with pytest.raises(RuntimeError):
        load_teacher_from_checkpoint(ckpt, config=cfg)


def test_invalid_layer_rejected():
    with pytest.raises(ValueError):
        HiddenUnitLabelGenerator(SeismicHubert(tiny_config()), layer=3)


def test_two_iteration_pipeline_smoke(tmp_path):
    """Iteration 1 on handcrafted targets -> checkpoint -> iteration 2 on hidden units."""
    pl = pytest.importorskip("pytorch_lightning")
    from torch.utils.data import DataLoader
    from data import ClusterLabelGenerator
    from train import SeismicHubertLightning

    torch.manual_seed(0)
    cfg = tiny_config(mask_prob=0.2, mask_length=3)
    batches = _fake_loader(n_batches=2, batch_size=4)
    loader = DataLoader(batches, batch_size=None)

    def trainer():
        return pl.Trainer(
            max_steps=2, accelerator="cpu", devices=1, logger=False,
            enable_checkpointing=False, enable_progress_bar=False,
            enable_model_summary=False, default_root_dir=str(tmp_path),
        )

    # Iteration 1: spectrogram K-means targets
    gen1 = ClusterLabelGenerator(n_clusters=cfg.num_clusters, feature_dim=8, hop_length=8)
    gen1.fit(batches, max_samples=8, verbose=False)
    it1 = SeismicHubertLightning(cfg, gen1, warmup_steps=1, max_steps=2)
    t1 = trainer()
    t1.fit(it1, train_dataloaders=loader)
    ckpt = tmp_path / "iter1.ckpt"
    t1.save_checkpoint(ckpt)

    # Iteration 2: K-means on layer 1 of the iteration-1 model (config read from ckpt)
    gen2 = HiddenUnitLabelGenerator.from_checkpoint(ckpt, layer=1, n_clusters=6)
    gen2.fit(batches, max_samples=8, verbose=False)
    cfg2 = tiny_config(mask_prob=0.2, mask_length=3, num_clusters=6)
    it2 = SeismicHubertLightning(cfg2, gen2, warmup_steps=1, max_steps=2)
    t2 = trainer()
    t2.fit(it2, train_dataloaders=loader)
    assert torch.isfinite(t2.callback_metrics["train_loss"])
    # The teacher must not leak into the student's parameters
    n_student = sum(p.numel() for p in SeismicHubertForPreTraining(cfg2).parameters())
    assert sum(p.numel() for p in it2.parameters()) == n_student
