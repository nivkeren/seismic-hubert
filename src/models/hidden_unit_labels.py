"""
HuBERT iteration-2 targets: K-means on a trained model's intermediate features.

HuBERT trains in rounds. Round 1 predicts K-means clusters of handcrafted
features (here: spectrogram / STA-LTA / band energy, see
``data.clustering.ClusterLabelGenerator``). Round 2 re-clusters the hidden
states of an intermediate transformer layer of the round-1 model and trains a
fresh model to predict those clusters. Audio HuBERT-Base uses layer 6 of 12
with 500 clusters.

``HiddenUnitLabelGenerator`` wraps a frozen round-1 "teacher" model plus a
fitted K-means, and exposes the same ``fit`` / ``get_labels`` / ``save`` /
``load`` interface as ``ClusterLabelGenerator``. Labels come out at the CNN
frame rate, so they line up 1:1 with the student's frames.
"""

from __future__ import annotations

import pickle
from dataclasses import asdict, fields
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans
from tqdm import tqdm

from .seismic_hubert import SeismicHubert, SeismicHubertConfig

CONFIG_CHECKPOINT_KEY = "seismic_hubert_config"


def config_from_dict(data: dict) -> SeismicHubertConfig:
    """Build a SeismicHubertConfig from a dict, ignoring unknown keys."""
    known = {f.name for f in fields(SeismicHubertConfig)}
    kwargs = {k: v for k, v in data.items() if k in known}
    for key in ("conv_dim", "conv_stride", "conv_kernel"):
        if key in kwargs:
            kwargs[key] = tuple(kwargs[key])
    return SeismicHubertConfig(**kwargs)


def load_teacher_from_checkpoint(
    checkpoint_path: str | Path,
    config: Optional[SeismicHubertConfig] = None,
) -> SeismicHubert:
    """
    Load the base ``SeismicHubert`` from a pretraining checkpoint.

    Accepts a Lightning checkpoint from ``train.py`` (keys ``model.hubert.*``)
    or a plain state dict of ``SeismicHubert``. The architecture is taken from
    the config stored in the checkpoint when present, else from ``config``.
    """
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt

    if isinstance(ckpt, dict) and CONFIG_CHECKPOINT_KEY in ckpt:
        config = config_from_dict(ckpt[CONFIG_CHECKPOINT_KEY])
    if config is None:
        raise ValueError(
            f"{checkpoint_path} has no stored model config; pass `config` explicitly"
        )

    prefix = "model.hubert."
    if any(k.startswith(prefix) for k in state_dict):
        state_dict = {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}

    model = SeismicHubert(config)
    # strict: a teacher missing weights (e.g. an old checkpoint trained without
    # masking or positional embeddings) would give meaningless clusters.
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


class HiddenUnitLabelGenerator:
    """
    K-means targets from an intermediate layer of a frozen teacher model.

    Deliberately not an ``nn.Module``: the teacher must not be registered as a
    submodule of the student's LightningModule (it would end up in the
    optimizer, checkpoints and DDP). It is moved to the input's device lazily.
    """

    def __init__(
        self,
        teacher: SeismicHubert,
        layer: int = 6,
        n_clusters: int = 100,
        teacher_checkpoint: str | None = None,
    ):
        num_layers = teacher.config.num_hidden_layers
        if not 1 <= layer <= num_layers:
            raise ValueError(f"layer must be in [1, {num_layers}], got {layer}")
        self.teacher = teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.layer = layer
        self.n_clusters = n_clusters
        self.teacher_checkpoint = teacher_checkpoint
        self.kmeans: Optional[MiniBatchKMeans] = None
        self._fitted = False
        # Torch copy of the centroids for fast on-device assignment
        self._centroids: Optional[torch.Tensor] = None

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        layer: int = 6,
        n_clusters: int = 100,
        config: Optional[SeismicHubertConfig] = None,
    ) -> "HiddenUnitLabelGenerator":
        teacher = load_teacher_from_checkpoint(checkpoint_path, config)
        return cls(teacher, layer=layer, n_clusters=n_clusters,
                   teacher_checkpoint=str(checkpoint_path))

    @torch.no_grad()
    def extract_features(
        self,
        waveforms: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Teacher hidden states at ``self.layer``: (batch, frames, hidden)."""
        device = waveforms.device
        if next(self.teacher.parameters()).device != device:
            self.teacher.to(device)
        self.teacher.eval()
        out = self.teacher(
            waveforms, attention_mask, output_hidden_states=True, num_layers=self.layer
        )
        return out["hidden_states"][self.layer].float(), out["feature_mask"]

    def fit(
        self,
        dataloader: Iterable[dict],
        max_samples: int = 10000,
        device: str | torch.device = "cpu",
        verbose: bool = True,
        max_frames_per_sample: int | None = None,
    ) -> "HiddenUnitLabelGenerator":
        """Fit K-means on teacher features from up to ``max_samples`` waveforms."""
        rng = np.random.default_rng(0)
        chunks = []
        n_samples = 0
        it = tqdm(dataloader, desc=f"Teacher layer {self.layer} features") if verbose else dataloader
        for batch in it:
            wav = batch["input_values"].to(device)
            mask = batch.get("attention_mask")
            mask = mask.to(device) if mask is not None else None
            feats, fmask = self.extract_features(wav, mask)
            for i in range(feats.shape[0]):
                f = feats[i] if fmask is None else feats[i][fmask[i]]
                f = f.cpu().numpy()
                if max_frames_per_sample is not None and len(f) > max_frames_per_sample:
                    f = f[rng.choice(len(f), max_frames_per_sample, replace=False)]
                chunks.append(f)
                n_samples += 1
                if n_samples >= max_samples:
                    break
            if n_samples >= max_samples:
                break

        all_features = np.concatenate(chunks, axis=0)
        if verbose:
            print(f"Fitting K-means (k={self.n_clusters}) on {len(all_features)} frames...")
        self.kmeans = MiniBatchKMeans(
            n_clusters=self.n_clusters,
            batch_size=10000,
            n_init=3,
            random_state=42,
            verbose=verbose,
        )
        self.kmeans.fit(all_features)
        self._set_fitted()
        return self

    def _set_fitted(self) -> None:
        self._centroids = torch.from_numpy(self.kmeans.cluster_centers_).float()
        self._fitted = True

    @torch.no_grad()
    def get_labels(
        self,
        waveforms: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Cluster ids at CNN frame rate, shape (batch, frames), on the input's device."""
        if not self._fitted:
            raise RuntimeError("HiddenUnitLabelGenerator not fitted. Call fit() first.")
        feats, _ = self.extract_features(waveforms, attention_mask)
        centroids = self._centroids.to(feats.device)
        b, t, d = feats.shape
        dists = torch.cdist(feats.reshape(b * t, d), centroids)
        return dists.argmin(dim=-1).reshape(b, t)

    def save(self, path: str | Path) -> None:
        """Save K-means + teacher reference (and teacher weights, so it is self-contained)."""
        with open(path, "wb") as f:
            pickle.dump({
                "kind": "hidden_units",
                "layer": self.layer,
                "n_clusters": self.n_clusters,
                "teacher_checkpoint": self.teacher_checkpoint,
                "teacher_config": asdict(self.teacher.config),
                "teacher_state_dict": {k: v.cpu() for k, v in self.teacher.state_dict().items()},
                "kmeans": self.kmeans,
            }, f)

    @classmethod
    def load(cls, path: str | Path) -> "HiddenUnitLabelGenerator":
        with open(path, "rb") as f:
            data = pickle.load(f)
        teacher = SeismicHubert(config_from_dict(data["teacher_config"]))
        teacher.load_state_dict(data["teacher_state_dict"])
        inst = cls(teacher, layer=data["layer"], n_clusters=data["n_clusters"],
                   teacher_checkpoint=data.get("teacher_checkpoint"))
        inst.kmeans = data["kmeans"]
        inst._set_fitted()
        return inst
