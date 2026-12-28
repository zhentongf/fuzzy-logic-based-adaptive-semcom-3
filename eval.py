"""Adaptive evaluation: fuzzy selection between Deep-JSCC and direct image transmission."""
from __future__ import annotations

from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from channel import NakagamiChannel
from fuzzy_controller import FuzzyTransmissionController
from model import DeepJSCC
from train import get_device, set_seed
from train_classifier_svhn import SVHNClassifier


DISTANCE_BAND_METERS = 5.0
DISTANCE_BAND_COUNT = 80
PATH_LOSS_EXPONENTS_CSV = Path(__file__).with_name("list_e.csv")


def load_path_loss_exponents(path: Path = PATH_LOSS_EXPONENTS_CSV) -> tuple[list[float], list[float]]:
    """Load the 80 direct and semantic path-loss exponents from ``list_e.csv``."""
    try:
        exponent_frame = pd.read_csv(path)
    except FileNotFoundError as error:
        raise FileNotFoundError(f"Path-loss exponent CSV not found: {path}") from error

    required_columns = {"e_dir", "e_sem"}
    if not required_columns.issubset(exponent_frame.columns):
        raise ValueError(
            f"{path} must contain columns {sorted(required_columns)}; "
            f"got {list(exponent_frame.columns)}"
        )
    if len(exponent_frame) != DISTANCE_BAND_COUNT:
        raise ValueError(
            f"{path} must contain {DISTANCE_BAND_COUNT} rows for "
            f"{DISTANCE_BAND_METERS:g} m distance bands; got {len(exponent_frame)}."
        )

    direct = pd.to_numeric(exponent_frame["e_dir"], errors="raise").to_numpy(dtype=float)
    semantic = pd.to_numeric(exponent_frame["e_sem"], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(direct).all() or not np.isfinite(semantic).all() or (direct <= 0.0).any() or (semantic <= 0.0).any():
        raise ValueError("All path-loss exponents in list_e.csv must be finite and positive.")
    return direct.tolist(), semantic.tolist()


def path_loss_exponent_for_distance(exponents: list[float], distance_m: float) -> tuple[float, int]:
    """Select a path-loss exponent for one of the 5 m distance bands.

    The supplied 80 values cover 0--400 m. Values outside that interval use
    the nearest endpoint band, so evaluation remains defined for all inputs.
    """
    if len(exponents) != DISTANCE_BAND_COUNT:
        raise ValueError(
            f"path-loss exponent lists must contain {DISTANCE_BAND_COUNT} values "
            f"for {DISTANCE_BAND_METERS:g} m bands; got {len(exponents)}."
        )
    if any(float(exponent) <= 0.0 for exponent in exponents):
        raise ValueError("path-loss exponents must all be positive.")
    band_index = min(max(int(float(distance_m) // DISTANCE_BAND_METERS), 0), DISTANCE_BAND_COUNT - 1)
    return float(exponents[band_index]), band_index


def psnr(reference: torch.Tensor, reconstruction: torch.Tensor) -> float:
    mse = torch.mean((reference - reconstruction).square()).item()
    return 10.0 * np.log10(1.0 / max(mse, 1e-12))


def _checkpoint_path(base_checkpoint: Path, channel_uses: int) -> Path:
    """Return the per-channel-use checkpoint path used by ``train.py``."""
    return base_checkpoint.with_name(
        f"{base_checkpoint.stem}_c{channel_uses}{base_checkpoint.suffix}"
    )


def _load_classifier(checkpoint_path: Path, device: torch.device) -> SVHNClassifier:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"SVHN classifier checkpoint not found: {checkpoint_path}. "
            "Run train_classifier_svhn.py before evaluation."
        )
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    classifier = SVHNClassifier().to(device)
    classifier.load_state_dict(checkpoint["model_state"])
    classifier.eval()
    return classifier


def distance_based_probabilities(
    distance_m: float,
    midpoint_m: float = 100.0,
    steepness_per_m: float = 0.05,
) -> tuple[float, float]:
    """Return direct and semantic probabilities from a distance sigmoid."""
    values = (distance_m, midpoint_m, steepness_per_m)
    if not all(np.isfinite(float(value)) for value in values):
        raise ValueError("Distance-based probability parameters must be finite.")
    if steepness_per_m < 0.0:
        raise ValueError("distance_based.steepness_per_m must be non-negative.")
    # Stable sigmoid evaluation avoids overflow for distances far from midpoint.
    z = float(steepness_per_m) * (float(distance_m) - float(midpoint_m))
    p_semantic = float(1.0 / (1.0 + np.exp(-np.clip(z, -700.0, 700.0))))
    return float(1.0 - p_semantic), p_semantic


def evaluate(config: dict) -> dict[int, pd.DataFrame]:
    """Evaluate every configured channel-use model and save one CSV per model."""
    set_seed(int(config["run"]["seed"]))
    device = get_device(config["run"].get("device", "auto"))
    data_cfg, model_cfg, channel_cfg = config["data"], config["model"], config["channel"]
    max_bandwidth_snr_penalty_db = float(channel_cfg.get("max_bandwidth_snr_penalty_db", 1.0))
    if not np.isfinite(max_bandwidth_snr_penalty_db) or max_bandwidth_snr_penalty_db < 0.0:
        raise ValueError("channel.max_bandwidth_snr_penalty_db must be finite and non-negative.")
    conditions = pd.read_csv(data_cfg["eval_csv"])
    required = {"snr_db", "distance_m", "bandwidth_bps"}
    if not required.issubset(conditions.columns):
        raise ValueError(f"CSV must contain columns {sorted(required)}; got {list(conditions.columns)}")
    limit = int(data_cfg.get("eval_samples", 100))
    test_set = datasets.SVHN(data_cfg["root"], split="test", download=True, transform=transforms.ToTensor())
    images, _ = next(iter(DataLoader(Subset(test_set, range(limit)), batch_size=limit, shuffle=False)))
    images = images.to(device)
    # SVHN stores the digit zero as label 10 in its raw labels.
    image_labels = torch.as_tensor(test_set.labels[:limit].copy(), dtype=torch.long, device=device)
    image_labels[image_labels == 10] = 0

    channel_uses_values = model_cfg.get("channel_uses")
    if not isinstance(channel_uses_values, list) or not channel_uses_values:
        raise ValueError("model.channel_uses must be a non-empty list of positive integers.")
    channel_uses_values = [int(value) for value in channel_uses_values]
    if any(value <= 0 for value in channel_uses_values):
        raise ValueError("model.channel_uses must contain only positive integers.")
    if len(set(channel_uses_values)) != len(channel_uses_values):
        raise ValueError("model.channel_uses must not contain duplicate values.")

    base_checkpoint = Path(model_cfg["checkpoint"])
    checkpoint_paths = {
        channel_uses: _checkpoint_path(base_checkpoint, channel_uses)
        for channel_uses in channel_uses_values
    }
    missing_checkpoints = [str(path) for path in checkpoint_paths.values() if not path.exists()]
    if missing_checkpoints:
        raise FileNotFoundError(
            "Missing per-channel-use checkpoints: " + ", ".join(missing_checkpoints)
            + ". Set run.train=true or provide all trained models."
        )

    controller = FuzzyTransmissionController(config["fuzzy"].get("semantic_threshold", 0.5))
    classifier_cfg = config.get("classifier", {})
    classifier = _load_classifier(
        Path(classifier_cfg.get("checkpoint", "outputs/checkpoints/classifier_svhn.pt")), device
    )
    distance_cfg = config.get("distance_based", {})
    distance_midpoint = float(distance_cfg.get("midpoint_m", 100.0))
    distance_steepness = float(distance_cfg.get("steepness_per_m", 0.05))
    # Validate settings once before evaluating any link conditions.
    distance_based_probabilities(distance_midpoint, distance_midpoint, distance_steepness)
    direct_exponents, semantic_exponents = load_path_loss_exponents()
    output_dir = Path(config["output"]["directory"])
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    evaluated_frames: dict[int, pd.DataFrame] = {}

    for channel_uses, checkpoint_path in checkpoint_paths.items():
        # Reset the random stream so all model variants see comparable channel noise.
        set_seed(int(config["run"]["seed"]))
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        checkpoint_channel_uses = int(checkpoint["channel_uses"])
        if checkpoint_channel_uses != channel_uses:
            raise ValueError(
                f"Checkpoint {checkpoint_path} contains channel_uses={checkpoint_channel_uses}, "
                f"but channel_uses={channel_uses} was requested."
            )
        model = DeepJSCC(channel_uses).to(device)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()

        # Channel Bandwidth Ratio (CBR) is the number of transmitted real-valued semantic
        # features divided by the number of values in the uncompressed RGB image.
        with torch.no_grad():
            encoded_example = model.encoder(images[:1])
        semantic_cbr = encoded_example.numel() / images[:1].numel()

        rng = np.random.default_rng(int(config["run"]["seed"]))
        distance_rng = np.random.default_rng(int(config["run"]["seed"]) + 1)
        results: list[dict] = []
        with torch.no_grad():
            for index, condition in enumerate(conditions.to_dict("records")):
                decision = controller.decide(float(condition["snr_db"]), float(condition["distance_m"]),
                                             float(condition["bandwidth_bps"]))
                p_direct, p_semantic = distance_based_probabilities(
                    float(condition["distance_m"]), distance_midpoint, distance_steepness
                )
                # Model lower available bitrates with a bounded SNR penalty.
                bandwidth_snr_penalty_db = max_bandwidth_snr_penalty_db * (
                    1.0 - float(decision["bandwidth_normalized"])
                )
                channel_snr_db = float(condition["snr_db"]) - bandwidth_snr_penalty_db
                methods = {
                    "adaptive": decision["method"],
                    "all_direct": "direct",
                    "all_semantic": "semantic",
                    "random_switching": "direct" if rng.random() < 0.5 else "semantic",
                    "distance_based_probabilistic": (
                        "direct" if distance_rng.random() < p_direct else "semantic"
                    ),
                }
                # Share the same channel realization across policies choosing the same method.
                outcomes = {}
                for method in ("direct", "semantic"):
                    path_loss_exponent, distance_band = path_loss_exponent_for_distance(
                        semantic_exponents if method == "semantic" else direct_exponents,
                        float(condition["distance_m"]),
                    )
                    channel = NakagamiChannel(channel_snr_db, channel_cfg["nakagami_m"],
                                              path_loss_exponent,
                                              channel_cfg["reference_distance_m"]).to(device)
                    if method == "semantic":
                        received = model(images, channel, float(condition["distance_m"]))
                        cbr = semantic_cbr
                    else:
                        received = channel(images, float(condition["distance_m"])).clamp(0.0, 1.0)
                        cbr = 1.0
                    image_mse = (images - received).square().mean(dim=(1, 2, 3))
                    image_psnr = 10.0 * torch.log10(1.0 / image_mse.clamp_min(1e-12))
                    predicted_labels = classifier(received.clamp(0.0, 1.0)).argmax(dim=1)
                    classification_accuracy = (predicted_labels == image_labels).float().mean().item()
                    outcomes[method] = {"sample_id": int(condition.get("sample_id", index)), **condition, **decision,
                           "channel_uses": channel_uses,
                           "method": method,
                           "cbr": cbr,
                           "distance_band": distance_band,
                           "path_loss_exponent": path_loss_exponent,
                           "bandwidth_snr_penalty_db": bandwidth_snr_penalty_db,
                           "channel_snr_db": channel_snr_db,
                           "effective_snr_db": channel.effective_snr_db(float(condition["distance_m"])),
                           "transmitted_images": limit, "mean_mse": image_mse.mean().item(),
                           "mean_psnr_db": image_psnr.mean().item(),
                           "classification_accuracy": classification_accuracy}
                for mode, method in methods.items():
                    policy_fields = ({
                        "direct_selection_probability": p_direct,
                        "semantic_selection_probability": p_semantic,
                    } if mode == "distance_based_probabilistic" else {})
                    results.append({**outcomes[method], **policy_fields, "transmission_mode": mode})

        result_frame = pd.DataFrame(results)
        result_path = output_dir / f"adaptive_evaluation_c{channel_uses}_{timestamp}.csv"
        result_frame.to_csv(result_path, index=False, float_format="%.6f")
        evaluated_frames[channel_uses] = result_frame
        print(f"Evaluated channel_uses={channel_uses}: {len(conditions)} link conditions × "
              f"{result_frame.transmission_mode.nunique()} transmission modes × {limit} images.")
        print(f"Semantic Channel Bandwidth Ratio (CBR): {semantic_cbr:.6f}")
        print(f"Mean condition PSNR: {result_frame.mean_psnr_db.mean():.4f} dB")
        print(f"Saved per-condition results: {result_path}")

    return evaluated_frames
