"""
BER Experiments on CIFAR10 - Testing Multiple Configurations

This script tests various combinations of:
- Different pretrained models (ResNet18, ResNet50, EfficientNet, MobileNet)
- Different image preprocessing (resolution)
- Different k values for k-NN
- MPS acceleration where possible

Goal: Find the configuration that gives the best (lowest) BER estimate.
"""

import time
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torchvision import models
import numpy as np
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm
from scipy.stats import mode


def get_device():
    """Get the best available device (MPS > CUDA > CPU)."""
    if torch.backends.mps.is_available():
        try:
            # Test if MPS actually works with a simple operation
            device = torch.device("mps")
            test_tensor = torch.tensor([1.0]).to(device)
            _ = test_tensor * 2
            return device, "mps"
        except Exception as e:
            print(f"MPS available but failed test: {e}")
            return torch.device("cpu"), "cpu"
    elif torch.cuda.is_available():
        return torch.device("cuda"), "cuda"
    else:
        return torch.device("cpu"), "cpu"


def get_embedding_model(model_name, device):
    """
    Load a pretrained model and remove the final classification layer.

    Returns model and whether MPS is compatible.
    """
    print(f"  Loading {model_name}...")

    try:
        if model_name == "resnet18":
            model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            model = nn.Sequential(*list(model.children())[:-1])
        elif model_name == "resnet50":
            model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
            model = nn.Sequential(*list(model.children())[:-1])
        elif model_name == "efficientnet_b0":
            model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
            # EfficientNet structure: features + avgpool + classifier
            model = nn.Sequential(model.features, model.avgpool, nn.Flatten())
        elif model_name == "mobilenet_v3_large":
            model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V1)
            # MobileNet structure: features + avgpool + classifier
            model = nn.Sequential(model.features, model.avgpool, nn.Flatten())
        else:
            raise ValueError(f"Unknown model: {model_name}")

        model.eval()
        model = model.to(device)

        # Test if model works on this device
        test_input = torch.randn(1, 3, 224, 224).to(device)
        with torch.no_grad():
            _ = model(test_input)

        return model, True

    except Exception as e:
        print(f"  Failed to load {model_name} on {device}: {e}")
        if device.type == "mps":
            print(f"  Falling back to CPU for {model_name}")
            return get_embedding_model(model_name, torch.device("cpu"))
        raise


def compute_embeddings(model, dataloader, device):
    """Compute embeddings for all samples in the dataset."""
    embeddings = []
    labels = []

    with torch.no_grad():
        for images, targets in tqdm(dataloader, desc="  Computing embeddings"):
            try:
                images = images.to(device)
                emb = model(images)
                emb = emb.view(emb.size(0), -1)
                embeddings.append(emb.cpu().numpy())
                labels.append(targets.numpy())
            except Exception as e:
                print(f"  Error during embedding computation: {e}")
                raise

    embeddings = np.vstack(embeddings)
    labels = np.concatenate(labels)

    return embeddings, labels


def _knn_lowerbound(value: float, classes: int, k: int) -> float:
    """
    Compute BER lower bound based on the paper:
    'Learning to Bound the Multi-class Bayes Error'
    """
    EPSILON = 1e-10

    if value <= EPSILON:
        return 0.0

    if classes == 2 and k != 1:
        if k > 5:
            # Property 2 (Devroye, 1981)
            alpha = 0.3399
            beta = 0.9749
            a_k = alpha * np.sqrt(k) / (k - 3.25) * (1 + beta / (np.sqrt(k - 3)))
            return value / (1 + a_k)
        if k > 2:
            return value / (1 + (1 / np.sqrt(k)))
        # k == 2:
        return value / 2

    # Multi-class case
    return float(((classes - 1) / classes) * (1 - np.sqrt(max(0, 1 - ((classes / (classes - 1)) * value)))))


def compute_ber(embeddings, labels, k=1, num_classes=10):
    """
    Compute Bayes Error Rate using k-nearest neighbors.
    Returns both upper and lower bounds.
    """
    # Fit k-NN model (k+1 because the first neighbor is the point itself)
    nbrs = NearestNeighbors(n_neighbors=k+1, algorithm='auto', n_jobs=-1)
    nbrs.fit(embeddings)

    # Find neighbors for all points
    distances, indices = nbrs.kneighbors(embeddings)

    # For each point, get neighbor labels and do majority vote
    neighbor_labels = labels[indices[:, 1:k+1]]  # Skip first neighbor (itself)

    # Majority vote using scipy.stats.mode
    if k == 1:
        predicted_labels = neighbor_labels.squeeze()
    else:
        predicted_labels = mode(neighbor_labels, axis=1, keepdims=False).mode

    # Count misclassifications
    misclassified = np.count_nonzero(predicted_labels != labels)

    # Compute bounds
    upper_bound = float(misclassified / len(labels))
    lower_bound = _knn_lowerbound(upper_bound, num_classes, k)

    return upper_bound, lower_bound


def run_experiment(model_name, image_size, k_value, trainloader, device_name):
    """Run a single BER experiment with given configuration."""

    config_str = f"{model_name} | {image_size}x{image_size} | k={k_value}"
    print(f"\n{'='*70}")
    print(f"Experiment: {config_str}")
    print(f"{'='*70}")

    try:
        # Get device
        if device_name == "force_cpu":
            device = torch.device("cpu")
            actual_device = "cpu"
        else:
            device, actual_device = get_device()

        print(f"  Device: {actual_device}")

        # Load model
        start_time = time.time()
        model, success = get_embedding_model(model_name, device)

        if not success:
            return None

        # Compute embeddings
        embeddings, labels = compute_embeddings(model, trainloader, device)
        embed_time = time.time() - start_time

        print(f"  Embedding shape: {embeddings.shape}")
        print(f"  Embedding time: {embed_time:.2f}s")

        # Compute BER
        ber_start = time.time()
        upper_bound, lower_bound = compute_ber(embeddings, labels, k=k_value, num_classes=10)
        ber_time = time.time() - ber_start

        total_time = time.time() - start_time

        # Results
        print(f"\n  RESULTS:")
        print(f"  Upper bound (BER): {upper_bound:.5f}")
        print(f"  Lower bound (BER): {lower_bound:.5f}")
        print(f"  Baseline accuracy: {1-upper_bound:.5f} (= 1 - upper_bound)")
        print(f"  BER computation time: {ber_time:.2f}s")
        print(f"  Total time: {total_time:.2f}s")

        return {
            'model': model_name,
            'image_size': image_size,
            'k': k_value,
            'device': actual_device,
            'upper_bound': upper_bound,
            'lower_bound': lower_bound,
            'baseline_accuracy': 1 - upper_bound,
            'embed_time': embed_time,
            'ber_time': ber_time,
            'total_time': total_time
        }

    except Exception as e:
        print(f"  FAILED: {e}")
        return None


def main():
    print("="*70)
    print("BER EXPERIMENTS ON CIFAR10")
    print("="*70)

    # Test device
    device, device_name = get_device()
    print(f"\nBest available device: {device_name}")

    # Define experiments to run
    # Start with most promising configurations
    experiments = [
        # Expected best: 224x224 with modern models and larger k
        ("resnet50", 224, 7),
        ("resnet50", 224, 5),
        ("efficientnet_b0", 224, 7),
        ("efficientnet_b0", 224, 5),

        # ResNet18 at proper resolution with better k
        ("resnet18", 224, 7),
        ("resnet18", 224, 5),

        # Original configuration for comparison
        ("resnet18", 64, 1),

        # MobileNet (might be faster)
        ("mobilenet_v3_large", 224, 5),
    ]

    results = []

    for model_name, image_size, k_value in experiments:
        # Create dataloader for this image size
        transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])

        trainset = torchvision.datasets.CIFAR10(
            root='./data',
            train=True,
            download=False,  # Already downloaded
            transform=transform
        )

        trainloader = torch.utils.data.DataLoader(
            trainset,
            batch_size=256 if device_name != "cpu" else 128,
            shuffle=False,
            num_workers=4
        )

        # Run experiment
        result = run_experiment(model_name, image_size, k_value, trainloader, device_name)
        if result is not None:
            results.append(result)

    # Print summary
    print("\n" + "="*70)
    print("SUMMARY OF ALL EXPERIMENTS")
    print("="*70)
    print(f"{'Model':<20} {'Size':<6} {'k':<4} {'Upper':<8} {'Lower':<8} {'Acc':<8} {'Time':<8}")
    print("-"*70)

    for r in results:
        print(f"{r['model']:<20} {r['image_size']:<6} {r['k']:<4} "
              f"{r['upper_bound']:<8.5f} {r['lower_bound']:<8.5f} "
              f"{r['baseline_accuracy']:<8.5f} {r['total_time']:<8.1f}s")

    # Find best result
    if results:
        best = min(results, key=lambda x: x['upper_bound'])
        print("\n" + "="*70)
        print("BEST CONFIGURATION")
        print("="*70)
        print(f"Model: {best['model']}")
        print(f"Image size: {best['image_size']}x{best['image_size']}")
        print(f"k value: {best['k']}")
        print(f"Upper bound (BER): {best['upper_bound']:.5f}")
        print(f"Lower bound (BER): {best['lower_bound']:.5f}")
        print(f"Baseline accuracy: {best['baseline_accuracy']:.5f}")
        print(f"Total time: {best['total_time']:.1f}s")
        print("="*70)


if __name__ == "__main__":
    main()
