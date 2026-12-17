"""
SimSiam Self-Supervised Pretraining and Feature Extraction Pipeline
-------------------------------------------------------------------
This script trains a SimSiam contrastive CNN encoder on satellite image
patches and extracts fixed-length feature embeddings from the pretrained
backbone for downstream urbanicity modelling.

Usage:
1. Update the relative paths under Configuration Parameters.
2. Run pretraining and/or feature extraction from the repository root:
       python pretraining/simsiam_pipeline.py
"""

# ============================================================
# Imports
# ============================================================

from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from tqdm import tqdm


# ============================================================
# Configuration Parameters
# ============================================================

# Training hyperparameters
AUTO = tf.data.AUTOTUNE
BATCH_SIZE = 64
EXTRACT_BATCH_SIZE = 256
EPOCHS = 50
CROP_SIZE = 224
SEED = 26
INITIAL_LR = 0.001
DECAY_STEPS = 500
MOMENTUM = 0.6
WEIGHT_DECAY = 0.0005

# Relative directories containing PNG satellite patches for pretraining
IMAGE_DIRECTORIES = [
    Path("data/png/tel13"),
    Path("data/png/tel15"),
    Path("data/png/tel17"),
    Path("data/png/tel19"),
    Path("data/png/tel21"),
    Path("data/png/tel22"),
    Path("data/png/tel23"),
]

# Model weight and diagnostic plot paths
PROJECTION_WEIGHTS_PATH = Path("weights/projection_weights.h5")
PREDICTION_WEIGHTS_PATH = Path("weights/prediction_weights.h5")
OUTPUT_PLOTS_DIR = Path("outputs/plots")

# Feature extraction paths (update per year as required)
METADATA_CSV_PATH = Path("data/tel22_lat_lons.csv")
EXTRACT_IMAGES_DIR = Path("data/png/tel22")
FEATURES_OUTPUT_CSV = Path("data/features/2022_features.csv")

SUPPORTED_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


# ============================================================
# Hardware Configuration
# ============================================================

def configure_gpu(visible_device: str | None = None) -> None:
    """
    Configure TensorFlow GPU visibility and memory growth.

    Parameters
    ----------
    visible_device : str or None, optional
        Specific GPU index to expose via ``CUDA_VISIBLE_DEVICES``
    """

    if visible_device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = visible_device

    tf.keras.backend.clear_session()
    devices = tf.config.list_physical_devices("GPU")
    for gpu in devices:
        tf.config.experimental.set_memory_growth(gpu, True)

    print(f"Detected GPUs: {devices}")


# ============================================================
# Data Loading and Augmentations
# ============================================================

def collect_image_paths(directories: list[Path]) -> list[str]:
    """
    Collect all supported image file paths across one or more directories.

    Parameters
    ----------
    directories : list[Path]
        Directories containing satellite image patches

    Returns
    -------
    list[str]
        Sorted list of image file paths
    """

    image_paths: list[str] = []
    for directory in directories:
        if not directory.exists():
            print(f"Warning: directory not found, skipping: {directory}")
            continue

        for path in sorted(directory.iterdir()):
            if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
                image_paths.append(str(path))

    print(f"Collected {len(image_paths)} images from {len(directories)} directories.")
    return image_paths


@tf.function
def random_apply(
    func: Callable[[tf.Tensor], tf.Tensor],
    x: tf.Tensor,
    probability: float,
) -> tf.Tensor:
    """
    Apply a TensorFlow transformation with a given probability.

    Parameters
    ----------
    func : callable
        Transformation function accepting and returning a tensor
    x : tf.Tensor
        Input image tensor
    probability : float
        Probability of applying ``func`` in ``[0, 1]``

    Returns
    -------
    tf.Tensor
        Transformed or original tensor
    """

    if tf.random.uniform([], minval=0.0, maxval=1.0) < probability:
        return func(x)
    return x


@tf.function
def augment_view_one(image: tf.Tensor, crop_size: int = CROP_SIZE) -> tf.Tensor:
    """
    Apply the first stochastic augmentation pipeline for SimSiam view 1.

    Parameters
    ----------
    image : tf.Tensor
        Input RGB image tensor
    crop_size : int, optional
        Square crop height and width in pixels

    Returns
    -------
    tf.Tensor
        Augmented image tensor
    """

    image = tf.image.adjust_brightness(image, delta=0.075)
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_crop(image, (crop_size, crop_size, 3))
    image = random_apply(lambda img: tf.image.rot90(img, k=1), image, 0.7)
    image = random_apply(lambda img: tf.image.adjust_saturation(img, 1.25), image, 0.7)
    image = random_apply(lambda img: tf.image.adjust_contrast(img, 1.75), image, 0.7)
    image = random_apply(lambda img: tf.image.adjust_hue(img, -0.01), image, 0.7)
    return image


@tf.function
def augment_view_two(image: tf.Tensor, crop_size: int = CROP_SIZE) -> tf.Tensor:
    """
    Apply the second stochastic augmentation pipeline for SimSiam view 2.

    Parameters
    ----------
    image : tf.Tensor
        Input RGB image tensor
    crop_size : int, optional
        Square crop height and width in pixels

    Returns
    -------
    tf.Tensor
        Augmented image tensor
    """

    image = tf.image.adjust_brightness(image, delta=0.075)
    image = tf.image.random_flip_up_down(image)
    image = tf.image.random_crop(image, (crop_size, crop_size, 3))
    image = random_apply(lambda img: tf.image.rot90(img, k=2), image, 0.8)
    image = random_apply(lambda img: tf.image.adjust_saturation(img, 0.75), image, 0.8)
    image = random_apply(lambda img: tf.image.adjust_contrast(img, 2.5), image, 0.8)
    image = random_apply(lambda img: tf.image.adjust_hue(img, 0.01), image, 0.8)
    return image


def decode_and_augment(
    image_path: tf.Tensor,
    augment_fn: Callable[[tf.Tensor], tf.Tensor],
) -> tf.Tensor:
    """
    Read, decode, and augment an image from disk.

    Parameters
    ----------
    image_path : tf.Tensor
        Scalar string tensor pointing to an image file
    augment_fn : callable
        Augmentation function to apply after decoding

    Returns
    -------
    tf.Tensor
        Augmented 3-channel image tensor
    """

    raw_bytes = tf.io.read_file(image_path)
    image = tf.io.decode_image(raw_bytes, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    return augment_fn(image)


def build_contrastive_datasets(
    image_paths: list[str],
    batch_size: int = BATCH_SIZE,
    seed: int = SEED,
) -> tuple[tf.data.Dataset, tf.data.Dataset]:
    """
    Build paired TensorFlow datasets with matching shuffle order for SimSiam.

    Parameters
    ----------
    image_paths : list[str]
        List of image file paths
    batch_size : int, optional
        Mini-batch size
    seed : int, optional
        Shared shuffle seed so paired batches align image-for-image

    Returns
    -------
    tuple[tf.data.Dataset, tf.data.Dataset]
        Paired augmented datasets ``(dataset_one, dataset_two)``
    """

    dataset_one = (
        tf.data.Dataset.from_tensor_slices(image_paths)
        .shuffle(1024, seed=seed)
        .map(lambda p: decode_and_augment(p, augment_view_one), num_parallel_calls=AUTO)
        .batch(batch_size)
        .prefetch(AUTO)
    )

    dataset_two = (
        tf.data.Dataset.from_tensor_slices(image_paths)
        .shuffle(1024, seed=seed)
        .map(lambda p: decode_and_augment(p, augment_view_two), num_parallel_calls=AUTO)
        .batch(batch_size)
        .prefetch(AUTO)
    )

    return dataset_one, dataset_two


def save_augmentation_preview(
    dataset: tf.data.Dataset,
    output_path: Path,
    grid_size: int = 4,
) -> None:
    """
    Save a grid preview of augmented satellite patches.

    Parameters
    ----------
    dataset : tf.data.Dataset
        Batched image dataset
    output_path : Path
        Destination image path
    grid_size : int, optional
        Rows and columns in the preview grid
    """

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sample_batch = next(iter(dataset))
    n_images = min(grid_size * grid_size, int(sample_batch.shape[0]))

    fig, axes = plt.subplots(grid_size, grid_size, figsize=(12, 12))
    for idx, ax in enumerate(axes.flat):
        if idx < n_images:
            ax.imshow(sample_batch[idx].numpy().astype("uint8"))
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# Model Architecture
# ============================================================

def build_encoder(
    input_shape: tuple[int, int, int] = (224, 224, 3),
    weight_decay: float = WEIGHT_DECAY,
    leaky_relu_alpha: float = 0.2,
) -> tf.keras.Model:
    """
    Construct the convolutional backbone and projection head for SimSiam.

    Layer names are preserved so pretrained ``.h5`` weights load consistently.

    Parameters
    ----------
    input_shape : tuple[int, int, int], optional
        Input image dimensions ``(height, width, channels)``
    weight_decay : float, optional
        L2 regularisation coefficient for projection dense layers
    leaky_relu_alpha : float, optional
        Negative slope for LeakyReLU activations

    Returns
    -------
    tf.keras.Model
        Base encoder with 2048-dimensional projection output
    """

    inputs = tf.keras.layers.Input(input_shape, name="Inputs_BaseEncoder")
    reg = tf.keras.regularizers.l2(weight_decay)

    def conv_block(
        x: tf.Tensor,
        filters: int,
        n_layers: int,
        conv_start: int,
        pool_idx: int,
    ) -> tf.Tensor:
        for offset in range(n_layers):
            idx = conv_start + offset
            x = tf.keras.layers.Conv2D(
                filters,
                (3, 3),
                padding="same",
                activation=tf.keras.layers.LeakyReLU(alpha=leaky_relu_alpha),
                name=f"Conv{idx}_BaseEncoder",
            )(x)
            x = tf.keras.layers.BatchNormalization(name=f"BN_BaseEncoder{idx}")(x)
        return tf.keras.layers.MaxPooling2D(
            pool_size=(2, 2), name=f"Pool{pool_idx}_BaseEncoder"
        )(x)

    x = conv_block(inputs, filters=64, n_layers=2, conv_start=1, pool_idx=1)
    x = conv_block(x, filters=128, n_layers=2, conv_start=3, pool_idx=2)
    x = conv_block(x, filters=256, n_layers=4, conv_start=5, pool_idx=3)
    x = conv_block(x, filters=512, n_layers=4, conv_start=9, pool_idx=4)
    x = conv_block(x, filters=1024, n_layers=4, conv_start=13, pool_idx=5)

    # Global average pooling followed by the 3-layer projection MLP
    x = tf.keras.layers.GlobalAveragePooling2D(name="GAP_BaseEncoder")(x)
    x = tf.keras.layers.Dense(
        2048,
        activation=tf.keras.layers.LeakyReLU(alpha=leaky_relu_alpha),
        name="Dense1_BaseEncoder",
        use_bias=False,
        kernel_regularizer=reg,
    )(x)
    x = tf.keras.layers.BatchNormalization(name="BN_BaseEncoder17")(x)
    x = tf.keras.layers.Dense(
        1024,
        activation=tf.keras.layers.LeakyReLU(alpha=leaky_relu_alpha),
        name="Dense2_BaseEncoder",
        use_bias=False,
        kernel_regularizer=reg,
    )(x)
    x = tf.keras.layers.BatchNormalization(name="BN_BaseEncoder18")(x)
    z = tf.keras.layers.Dense(
        2048,
        name="Dense3_BaseEncoder",
        use_bias=False,
        kernel_regularizer=reg,
    )(x)
    z = tf.keras.layers.BatchNormalization(name="BN_BaseEncoder19")(z)

    return tf.keras.Model(inputs, z, name="BaseEncoder")


def build_predictor(
    latent_dim: int = 2048,
    hidden_dim: int = 512,
    weight_decay: float = WEIGHT_DECAY,
) -> tf.keras.Model:
    """
    Construct the SimSiam bottleneck predictor MLP.

    Parameters
    ----------
    latent_dim : int, optional
        Input and output embedding dimensionality
    hidden_dim : int, optional
        Bottleneck layer width
    weight_decay : float, optional
        L2 regularisation coefficient

    Returns
    -------
    tf.keras.Model
        SimSiam predictor network
    """

    inputs = tf.keras.layers.Input((latent_dim,), name="Input_Predictor")
    x = tf.keras.layers.Dense(
        hidden_dim,
        activation="relu",
        name="Dense1_Predictor",
        use_bias=False,
        kernel_regularizer=tf.keras.regularizers.l2(weight_decay),
    )(inputs)
    x = tf.keras.layers.BatchNormalization(name="BN_Predictor")(x)
    outputs = tf.keras.layers.Dense(latent_dim, name="Dense2_Predictor")(x)

    return tf.keras.Model(inputs, outputs, name="Predictor")


def build_feature_extractor(
    weights_path: str | Path,
    layer_name: str = "GAP_BaseEncoder",
) -> tf.keras.Model:
    """
    Load pretrained encoder weights and return the backbone feature extractor.

    Parameters
    ----------
    weights_path : str or Path
        Path to saved encoder weights (``.h5``)
    layer_name : str, optional
        Layer whose output is used as the feature embedding

    Returns
    -------
    tf.keras.Model
        Truncated encoder outputting 1024-dimensional pooled embeddings
    """

    encoder = build_encoder()
    encoder.load_weights(str(weights_path))
    feature_layer = encoder.get_layer(layer_name).output
    return tf.keras.Model(encoder.input, feature_layer, name="FeatureExtractor")


# ============================================================
# SimSiam Training
# ============================================================

def simsiam_loss(p: tf.Tensor, z: tf.Tensor) -> tf.Tensor:
    """
    Compute negative cosine similarity loss with stop-gradient on target ``z``.

    Parameters
    ----------
    p : tf.Tensor
        Predictor output tensor
    z : tf.Tensor
        Target projection tensor

    Returns
    -------
    tf.Tensor
        Scalar negative cosine similarity loss
    """

    z = tf.stop_gradient(z)
    p = tf.math.l2_normalize(p, axis=1)
    z = tf.math.l2_normalize(z, axis=1)
    return -tf.reduce_mean(tf.reduce_sum(p * z, axis=1))


@tf.function
def train_step(
    ds_one: tf.Tensor,
    ds_two: tf.Tensor,
    encoder: tf.keras.Model,
    predictor: tf.keras.Model,
    optimizer: tf.keras.optimizers.Optimizer,
) -> tf.Tensor:
    """
    Execute a single symmetrised SimSiam gradient update step.

    Parameters
    ----------
    ds_one : tf.Tensor
        Batch of augmented view 1 images
    ds_two : tf.Tensor
        Batch of augmented view 2 images
    encoder : tf.keras.Model
        Encoder + projection head
    predictor : tf.keras.Model
        Predictor head
    optimizer : tf.keras.optimizers.Optimizer
        Optimiser instance

    Returns
    -------
    tf.Tensor
        Scalar batch loss
    """

    with tf.GradientTape() as tape:
        z1, z2 = encoder(ds_one, training=True), encoder(ds_two, training=True)
        p1, p2 = predictor(z1, training=True), predictor(z2, training=True)
        loss = 0.5 * simsiam_loss(p1, z2) + 0.5 * simsiam_loss(p2, z1)

    learnable_params = encoder.trainable_variables + predictor.trainable_variables
    gradients = tape.gradient(loss, learnable_params)
    optimizer.apply_gradients(zip(gradients, learnable_params))
    return loss


def train_simsiam(
    encoder: tf.keras.Model,
    predictor: tf.keras.Model,
    dataset_one: tf.data.Dataset,
    dataset_two: tf.data.Dataset,
    optimizer: tf.keras.optimizers.Optimizer,
    epochs: int = EPOCHS,
) -> tuple[list[float], tf.keras.Model, tf.keras.Model]:
    """
    Train the SimSiam encoder and predictor across multiple epochs.

    Parameters
    ----------
    encoder : tf.keras.Model
        Encoder network
    predictor : tf.keras.Model
        Predictor network
    dataset_one : tf.data.Dataset
        First augmented view dataset
    dataset_two : tf.data.Dataset
        Second augmented view dataset
    optimizer : tf.keras.optimizers.Optimizer
        Optimiser instance
    epochs : int, optional
        Number of training epochs

    Returns
    -------
    tuple[list[float], tf.keras.Model, tf.keras.Model]
        Epoch loss history, trained encoder, and trained predictor
    """

    epoch_losses: list[float] = []

    for epoch in tqdm(range(epochs), desc="SimSiam pretraining"):
        step_losses = [
            float(train_step(batch_one, batch_two, encoder, predictor, optimizer))
            for batch_one, batch_two in zip(dataset_one, dataset_two)
        ]
        mean_loss = float(np.mean(step_losses))
        epoch_losses.append(mean_loss)

        if epoch % 5 == 0:
            print(f"Epoch {epoch + 1}/{epochs} | loss: {mean_loss:.4f}")

    return epoch_losses, encoder, predictor


def run_pretraining(
    image_directories: list[Path] = IMAGE_DIRECTORIES,
    projection_weights_path: Path = PROJECTION_WEIGHTS_PATH,
    prediction_weights_path: Path = PREDICTION_WEIGHTS_PATH,
    plots_dir: Path = OUTPUT_PLOTS_DIR,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
) -> list[float]:
    """
    Run the full SimSiam pretraining pipeline and save weights and loss curve.

    Parameters
    ----------
    image_directories : list[Path], optional
        Directories containing training satellite patches
    projection_weights_path : Path, optional
        Output path for encoder weights
    prediction_weights_path : Path, optional
        Output path for predictor weights
    plots_dir : Path, optional
        Output directory for diagnostic plots
    epochs : int, optional
        Number of training epochs
    batch_size : int, optional
        Mini-batch size

    Returns
    -------
    list[float]
        Mean training loss per epoch
    """

    image_paths = collect_image_paths(image_directories)
    dataset_one, dataset_two = build_contrastive_datasets(
        image_paths, batch_size=batch_size, seed=SEED
    )

    save_augmentation_preview(dataset_one, plots_dir / "aug_view1.png")
    save_augmentation_preview(dataset_two, plots_dir / "aug_view2.png")

    lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=INITIAL_LR,
        decay_steps=DECAY_STEPS,
    )
    optimizer = tf.keras.optimizers.SGD(learning_rate=lr_schedule, momentum=MOMENTUM)

    encoder = build_encoder()
    predictor = build_predictor()

    epoch_losses, encoder, predictor = train_simsiam(
        encoder=encoder,
        predictor=predictor,
        dataset_one=dataset_one,
        dataset_two=dataset_two,
        optimizer=optimizer,
        epochs=epochs,
    )

    # Save training loss plot
    plots_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epoch_losses)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("SimSiam Loss")
    ax.set_title("Contrastive Pretraining Loss")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(plots_dir / "contrastive_loss.png", dpi=200)
    plt.close(fig)

    # Save trained weights
    projection_weights_path.parent.mkdir(parents=True, exist_ok=True)
    prediction_weights_path.parent.mkdir(parents=True, exist_ok=True)
    encoder.save_weights(str(projection_weights_path))
    predictor.save_weights(str(prediction_weights_path))

    print(f"Pretraining finished. Weights saved to {projection_weights_path}")
    return epoch_losses


# ============================================================
# Feature Extraction
# ============================================================

def extract_features_to_csv(
    metadata_csv: str | Path = METADATA_CSV_PATH,
    images_dir: str | Path = EXTRACT_IMAGES_DIR,
    weights_path: str | Path = PROJECTION_WEIGHTS_PATH,
    output_csv: str | Path = FEATURES_OUTPUT_CSV,
    batch_size: int = EXTRACT_BATCH_SIZE,
) -> pd.DataFrame:
    """
    Extract backbone embeddings for all images listed in a metadata CSV.

    Parameters
    ----------
    metadata_csv : str or Path, optional
        CSV with columns ``filename``, ``cellname``, ``year``, ``lat``, ``lon``
    images_dir : str or Path, optional
        Directory containing the corresponding PNG image files
    weights_path : str or Path, optional
        Path to pretrained encoder weights (``.h5``)
    output_csv : str or Path, optional
        Destination CSV path for metadata plus extracted feature columns
    batch_size : int, optional
        Number of images processed per forward pass

    Returns
    -------
    pandas.DataFrame
        DataFrame containing image metadata and extracted embeddings
    """

    images_dir = Path(images_dir)
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(metadata_csv)
    print(f"Loaded {len(df)} metadata records from {metadata_csv}")

    feature_extractor = build_feature_extractor(weights_path)
    records: list[list[object]] = []

    for start in tqdm(range(0, len(df), batch_size), desc="Extracting features"):
        batch_df = df.iloc[start : start + batch_size]
        batch_images: list[tf.Tensor] = []
        valid_rows: list[pd.Series] = []

        for _, row in batch_df.iterrows():
            image_path = images_dir / str(row["filename"])
            if not image_path.exists():
                print(f"Warning: image not found, skipping: {image_path}")
                continue

            raw_bytes = tf.io.read_file(str(image_path))
            image = tf.image.decode_png(raw_bytes, channels=3)
            batch_images.append(image)
            valid_rows.append(row)

        if not batch_images:
            continue

        batch_tensor = tf.stack(batch_images, axis=0)
        embeddings = feature_extractor(batch_tensor, training=False).numpy()

        for row, embedding in zip(valid_rows, embeddings):
            records.append(
                [
                    row["filename"],
                    row["cellname"],
                    row["year"],
                    row["lat"],
                    row["lon"],
                ]
                + embedding.tolist()
            )

    if not records:
        raise RuntimeError(f"No valid images found in {images_dir}")

    n_features = len(records[0]) - 5
    columns = ["filename", "cellname", "year", "lat", "lon"] + [
        f"feature_{i}" for i in range(n_features)
    ]

    with open(output_csv, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(columns)
        writer.writerows(records)

    print(f"Saved {len(records)} feature vectors ({n_features} dims) to {output_csv}")
    return pd.DataFrame(records, columns=columns)


# ============================================================
# Main Execution
# ============================================================

if __name__ == "__main__":

    configure_gpu()

    # Step 1: Train SimSiam encoder on satellite imagery
    run_pretraining()

    # Step 2: Extract image embeddings for downstream urbanicity analysis
    extract_features_to_csv()
