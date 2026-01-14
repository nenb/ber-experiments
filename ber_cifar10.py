"""
BER (Bayes Error Rate) Computation on CIFAR10

This script computes the Bayes Error Rate using ResNet18 embeddings on CIFAR10.
BER represents the baseline training accuracy achievable with the given embedding.
"""

import time
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torchvision.models import resnet18, ResNet18_Weights
import numpy as np
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm


def get_embedding_model():
    """Load ResNet18 and remove the final classification layer."""
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    # Remove the final fully connected layer
    model = nn.Sequential(*list(model.children())[:-1])
    model.eval()
    return model


def compute_embeddings(model, dataloader, device='cpu'):
    """Compute embeddings for all samples in the dataset."""
    embeddings = []
    labels = []

    print("Computing embeddings...")
    with torch.no_grad():
        for images, targets in tqdm(dataloader):
            images = images.to(device)
            # Get embeddings
            emb = model(images)
            # Flatten the embeddings
            emb = emb.view(emb.size(0), -1)
            embeddings.append(emb.cpu().numpy())
            labels.append(targets.numpy())

    embeddings = np.vstack(embeddings)
    labels = np.concatenate(labels)

    return embeddings, labels


def compute_ber(embeddings, labels, k=1):
    """
    Compute Bayes Error Rate using k-nearest neighbors.

    For each sample, we find its k nearest neighbors (excluding itself)
    and check if the majority class matches the sample's true label.
    The error rate gives us an estimate of the BER.
    """
    print(f"\nComputing BER using {k}-NN...")

    # Fit k-NN model (k+1 because the first neighbor is the point itself)
    nbrs = NearestNeighbors(n_neighbors=k+1, algorithm='auto', n_jobs=-1)
    nbrs.fit(embeddings)

    # Find neighbors for all points
    distances, indices = nbrs.kneighbors(embeddings)

    # For each point, check if nearest neighbors have the same label
    errors = 0
    for i in range(len(labels)):
        # Skip the first neighbor (itself) and take next k neighbors
        neighbor_labels = labels[indices[i, 1:k+1]]

        # Majority vote (for k=1, just check if neighbor label matches)
        predicted_label = np.bincount(neighbor_labels).argmax()

        if predicted_label != labels[i]:
            errors += 1

    ber = errors / len(labels)
    return ber


def main():
    print("=" * 60)
    print("BER Computation on CIFAR10 with ResNet18 Embeddings")
    print("=" * 60)

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")

    # Data preprocessing: upscale to 64x64 and normalize for ImageNet
    transform = transforms.Compose([
        transforms.Resize(64),  # Upscale to 64x64
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])

    # Load CIFAR10 training set
    print("\nLoading CIFAR10 dataset...")
    trainset = torchvision.datasets.CIFAR10(
        root='./data',
        train=True,
        download=True,
        transform=transform
    )

    # Use larger batch size for faster embedding computation
    trainloader = torch.utils.data.DataLoader(
        trainset,
        batch_size=256,
        shuffle=False,
        num_workers=4
    )

    print(f"Dataset size: {len(trainset)} samples")
    print(f"Number of classes: 10")

    # Load embedding model
    print("\nLoading ResNet18 (without final layer)...")
    model = get_embedding_model().to(device)

    # Compute embeddings
    start_time = time.time()
    embeddings, labels = compute_embeddings(model, trainloader, device)
    embed_time = time.time() - start_time

    print(f"\nEmbedding shape: {embeddings.shape}")
    print(f"Time to compute embeddings: {embed_time:.2f} seconds")

    # Compute BER using 1-nearest neighbor
    ber_start = time.time()
    ber = compute_ber(embeddings, labels, k=1)
    ber_time = time.time() - ber_start

    total_time = time.time() - start_time

    # Results
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"BER (Bayes Error Rate): {ber:.5f}")
    print(f"Baseline Train Accuracy: {1-ber:.5f} (= 1 - BER)")
    print(f"\nTime breakdown:")
    print(f"  - Embedding computation: {embed_time:.2f} seconds")
    print(f"  - BER computation: {ber_time:.2f} seconds")
    print(f"  - Total time: {total_time:.2f} seconds")
    print("\n" + "=" * 60)
    print("INTERPRETATION")
    print("=" * 60)
    print(f"The BER value of {ber:.5f} represents the theoretical minimum")
    print(f"error rate achievable in this embedding space.")
    print(f"This suggests a baseline training accuracy of {1-ber:.5f}.")
    print(f"\nFor comparison, CNNs typically achieve:")
    print(f"  - Train accuracy: ~1.0 (near perfect)")
    print(f"  - Test accuracy: ~0.95")
    print("=" * 60)


if __name__ == "__main__":
    main()
