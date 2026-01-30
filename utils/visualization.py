# utils/visualization.py
import numpy as np
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt


def plot_tsne(features, labels, save_path="tsne_result.png", title=None):
    if len(features) > 10000:
        indices = np.random.choice(len(features), 10000, replace=False)
        features = features[indices]
        labels = labels[indices]

    tsne = TSNE(n_components=2, random_state=42, init='pca', perplexity=30)
    proj = tsne.fit_transform(features)

    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(proj[:, 0], proj[:, 1], c=labels, cmap='tab20', s=20, alpha=0.6)
    plt.colorbar(scatter)

    if title:
        plt.title(title)
    else:
        plt.title("t-SNE Visualization")

    plt.xlabel("t-SNE 1")
    plt.ylabel("t-SNE 2")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"t-SNE plot saved to {save_path}")


def plot_clustering_results(results, save_path="clustering_results.png"):
    metrics = ['ACC', 'NMI', 'ARI', 'F1']
    methods = list(results.keys())

    x = np.arange(len(metrics))
    width = 0.2

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, method in enumerate(methods):
        values = [results[method][metric] for metric in metrics]
        ax.bar(x + i * width - width * (len(methods) - 1) / 2, values, width, label=method)

    ax.set_xlabel('Metrics')
    ax.set_ylabel('Score')
    ax.set_title('Clustering Performance Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()