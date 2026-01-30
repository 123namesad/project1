import os
import numpy as np
import random
from PIL import Image
from models.clip_encoder import CLIPEncoder
from utils.visualization import plot_tsne, plot_clustering_results
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score, f1_score
from sklearn.metrics.pairwise import cosine_similarity
from scipy.optimize import linear_sum_assignment
import matplotlib.pyplot as plt

def generate_semantic_text(class_name, method='inferred'):

    class_name_lower = class_name.lower().replace('_', ' ')
    if method == 'inferred':
        food_keywords = {
            # 主食
            'pizza': 'flatbread with toppings',
            'burger': 'sandwich with patty',
            'pasta': 'noodle dish',
            'rice': 'grain-based dish',
            'bread': 'baked flour product',

            # 肉类
            'steak': 'grilled meat',
            'chicken': 'poultry dish',
            'fish': 'seafood',
            'pork': 'meat dish',
            'lamb': 'red meat',

            # 甜点
            'cake': 'sweet baked dessert',
            'ice cream': 'frozen dairy dessert',
            'pie': 'baked pastry',
            'chocolate': 'sweet confection',
            'cookie': 'small baked sweet',

            # 其他
            'salad': 'mixed vegetable dish',
            'soup': 'liquid food',
            'sandwich': 'bread with filling',
            'curry': 'spiced sauce dish',
            'taco': 'filled tortilla'
        }

        for key, description in food_keywords.items():
            if key in class_name_lower:
                return description
        words = class_name_lower.split()
        if len(words) >= 2:
            return f"{words[1]} made with {words[0]}"
        return "a prepared food item"

    elif method == 'ingredient_focused':
        ingredients = class_name_lower.split()
        if len(ingredients) > 0:
            main_ingredient = ingredients[0]
            return f"dish featuring {main_ingredient}"
        return "food dish"

    elif method == 'cooking_method':
        cooking_methods = ['baked', 'fried', 'grilled', 'steamed', 'roasted',
                           'stir-fried', 'boiled', 'sauteed', 'braised']
        return f"{random.choice(cooking_methods)} food"

    return "a photo of food"


class OptimizedFeatureFusion:

    @staticmethod
    def confidence_weighted_fusion(img_features, txt_features, true_labels=None):
        img_norm = normalize(img_features, axis=1)
        txt_norm = normalize(txt_features, axis=1)
        if true_labels is not None and len(np.unique(true_labels)) > 1:
            img_confidence = []
            unique_labels = np.unique(true_labels)
            for label in unique_labels:
                indices = np.where(true_labels == label)[0]
                if len(indices) > 1:
                    features = img_norm[indices]
                    centroid = np.mean(features, axis=0)
                    similarities = cosine_similarity(features, [centroid]).flatten()
                    img_confidence.append(np.mean(similarities))
            img_conf_score = np.mean(img_confidence) if img_confidence else 0.5
        else:
            img_conf_score = 0.6

        txt_diversity = np.mean(1 - cosine_similarity(txt_norm))
        txt_conf_score = min(0.4, txt_diversity * 2)
        total = img_conf_score + txt_conf_score + 1e-8
        img_weight = img_conf_score / total
        txt_weight = txt_conf_score / total
        print(f"动态权重 - 图像: {img_weight:.3f} (置信度: {img_conf_score:.3f}), "
              f"文本: {txt_weight:.3f} (置信度: {txt_conf_score:.3f})")
        fused = img_weight * img_norm + txt_weight * txt_norm
        return normalize(fused, axis=1)

    @staticmethod
    def cluster_adaptive_fusion(img_features, txt_features, true_labels=None, n_clusters=None):
        from sklearn.cluster import KMeans
        if n_clusters is None and true_labels is not None:
            n_clusters = len(np.unique(true_labels))
        elif n_clusters is None:
            n_clusters = min(10, len(img_features) // 10)
        img_norm = normalize(img_features, axis=1)
        txt_norm = normalize(txt_features, axis=1)
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=5)
        cluster_labels = kmeans.fit_predict(img_norm)
        fused_features = []
        for cluster_id in range(n_clusters):
            mask = cluster_labels == cluster_id
            if np.sum(mask) < 5:
                fused_features.append(img_norm[mask])
                continue
            cluster_img = img_norm[mask]
            centroid = np.mean(cluster_img, axis=0)
            img_similarities = cosine_similarity(cluster_img, [centroid]).flatten()
            img_quality = np.mean(img_similarities)
            cluster_txt = txt_norm[mask]
            txt_quality = np.mean(cosine_similarity(cluster_txt))
            if img_quality > 0.7 and txt_quality < 0.3:
                alpha = 0.8
            elif txt_quality > 0.6:
                alpha = 0.4
            else:
                alpha = 0.6

            cluster_fused = alpha * cluster_img + (1 - alpha) * cluster_txt
            cluster_fused = normalize(cluster_fused, axis=1)
            fused_features.append(cluster_fused)
        return np.vstack(fused_features)

    @staticmethod
    def cross_attention_fusion(img_features, txt_features):
        img_norm = normalize(img_features, axis=1)
        txt_norm = normalize(txt_features, axis=1)
        attention_scores = cosine_similarity(img_norm, txt_norm)
        img_to_txt_attention = normalize(attention_scores, norm='l1', axis=1)
        txt_to_img_attention = normalize(attention_scores, norm='l1', axis=0).T
        img_enhanced = np.dot(img_to_txt_attention, txt_norm)
        txt_enhanced = np.dot(txt_to_img_attention, img_norm)
        fused = 0.5 * img_norm + 0.3 * img_enhanced + 0.2 * txt_enhanced
        return normalize(fused, axis=1)


def clustering_accuracy(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_pred = y_pred - y_pred.min()
    y_true = y_true - y_true.min()
    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1
    row_ind, col_ind = linear_sum_assignment(w.max() - w)
    acc = w[row_ind, col_ind].sum() / y_pred.size
    return acc


def evaluate_clustering(true_labels, pred_labels, name=""):
    acc = clustering_accuracy(true_labels, pred_labels)
    nmi = normalized_mutual_info_score(true_labels, pred_labels)
    ari = adjusted_rand_score(true_labels, pred_labels)
    pred_labels_adj = pred_labels - pred_labels.min()
    true_labels_adj = true_labels - true_labels.min()
    D = max(pred_labels_adj.max(), true_labels_adj.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(pred_labels_adj.size):
        w[pred_labels_adj[i], true_labels_adj[i]] += 1

    row_ind, col_ind = linear_sum_assignment(w.max() - w)
    cluster_to_true = {row: col for row, col in zip(row_ind, col_ind)}
    pred_aligned = np.array([cluster_to_true.get(label, 0) for label in pred_labels_adj])
    f1 = f1_score(true_labels_adj, pred_aligned, average='macro')

    if name:
        print(f"{name:25} ACC: {acc:.4f} | NMI: {nmi:.4f} | ARI: {ari:.4f} | F1: {f1:.4f}")

    return {"ACC": acc, "NMI": nmi, "ARI": ari, "F1": f1}


def main():
    print("=" * 70)
    print("Food-101 多视图聚类实验")
    print("=" * 70)
    data_root = "./data/food-101"
    image_dir = os.path.join(data_root, "images")
    meta_dir = os.path.join(data_root, "meta")
    classes_file = os.path.join(meta_dir, "classes.txt")
    with open(classes_file, "r") as f:
        classes = [line.strip() for line in f.readlines()]
    print(f"共加载 {len(classes)} 个食物类别")
    N_PER_CLASS = 10
    MAX_CLASSES = 30
    MAX_SAMPLES = 300
    sample_data = []
    for label_idx, class_name in enumerate(classes[:MAX_CLASSES]):
        class_path = os.path.join(image_dir, class_name)
        if not os.path.isdir(class_path):
            continue

        image_files = [f for f in os.listdir(class_path)
                       if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

        if len(image_files) < N_PER_CLASS:
            continue

        selected_files = random.sample(image_files, N_PER_CLASS)

        for img_file in selected_files:
            img_path = os.path.join(class_path, img_file)
            try:
                image = Image.open(img_path).convert("RGB")
                text = generate_semantic_text(class_name, method='inferred')
                sample_data.append({
                    "image": image,
                    "text": text,
                    "true_label": label_idx,
                    "class_name": class_name
                })
            except Exception as e:
                print(f"跳过损坏图像: {img_path}")
    random.shuffle(sample_data)
    if len(sample_data) > MAX_SAMPLES:
        sample_data = sample_data[:MAX_SAMPLES]
    print(f"准备就绪：共 {len(sample_data)} 个样本")
    unique_labels = set([item["true_label"] for item in sample_data])
    n_clusters = len(unique_labels)
    print(f"实际涉及类别数: {n_clusters}")
    print("\n开始特征提取...")
    encoder = CLIPEncoder()
    X_img, X_txt = [], []
    true_labels = []
    texts = []
    for i, item in enumerate(sample_data):
        if (i + 1) % 50 == 0:
            print(f"  编码进度: {i + 1}/{len(sample_data)}")
        try:
            img_feat = encoder.encode_image_from_pil(item["image"])
            txt_feat = encoder.encode_text(item["text"])
            X_img.append(img_feat)
            X_txt.append(txt_feat)
            true_labels.append(item["true_label"])
            texts.append(item["text"])
        except Exception as e:
            print(f"编码失败: {e}")
            continue
    X_img = np.array(X_img)
    X_txt = np.array(X_txt)
    true_labels = np.array(true_labels)
    print(f"特征提取完成: 图像 {X_img.shape}, 文本 {X_txt.shape}")
    print("\n特征分析")
    print("-" * 40)
    unique_texts = set(texts)
    print(f"生成的文本描述数量: {len(unique_texts)}")
    print(f"示例文本: {list(unique_texts)[:5]}")
    img_norm = normalize(X_img, axis=1)
    txt_norm = normalize(X_txt, axis=1)
    img_sim = np.mean(cosine_similarity(img_norm))
    txt_sim = np.mean(cosine_similarity(txt_norm))
    cross_sim = np.mean(cosine_similarity(img_norm, txt_norm))

    print(f"图像特征平均相似度: {img_sim:.4f}")
    print(f"文本特征平均相似度: {txt_sim:.4f}")
    print(f"图文交叉平均相似度: {cross_sim:.4f}")

    print(f"\n聚类簇数: {n_clusters}")
    results = {}
    # 1. 仅图像
    print("\n[1/6] 仅图像特征...")
    X_img_norm = normalize(X_img, axis=1)
    kmeans_img = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels_img = kmeans_img.fit_predict(X_img_norm)
    results["Image-only"] = evaluate_clustering(true_labels, labels_img, "Image-only")

    # 2. 仅文本
    print("\n[2/6] 仅文本特征...")
    X_txt_norm = normalize(X_txt, axis=1)
    kmeans_txt = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels_txt = kmeans_txt.fit_predict(X_txt_norm)
    results["Text-only"] = evaluate_clustering(true_labels, labels_txt, "Text-only")

    # 3. 简单加权融合
    print("\n[3/6] 简单加权融合...")
    X_simple = 0.7 * X_img_norm + 0.3 * X_txt_norm
    X_simple = normalize(X_simple, axis=1)
    kmeans_simple = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels_simple = kmeans_simple.fit_predict(X_simple)
    results["Simple-Fusion"] = evaluate_clustering(true_labels, labels_simple, "Simple-Fusion")

    # 4. 置信度加权融合
    print("\n[4/6] 置信度加权融合...")
    X_conf = OptimizedFeatureFusion.confidence_weighted_fusion(X_img, X_txt, true_labels)
    kmeans_conf = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels_conf = kmeans_conf.fit_predict(X_conf)
    results["Confidence-Fusion"] = evaluate_clustering(true_labels, labels_conf, "Confidence-Fusion")

    # 5. 簇自适应融合
    print("\n[5/6] 簇自适应融合...")
    X_cluster = OptimizedFeatureFusion.cluster_adaptive_fusion(X_img, X_txt, true_labels, n_clusters)
    kmeans_cluster = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels_cluster = kmeans_cluster.fit_predict(X_cluster)
    results["Cluster-Fusion"] = evaluate_clustering(true_labels, labels_cluster, "Cluster-Fusion")

    # 6. 交叉注意力融合
    print("\n[6/6] 交叉注意力融合...")
    X_attention = OptimizedFeatureFusion.cross_attention_fusion(X_img, X_txt)
    kmeans_attention = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels_attention = kmeans_attention.fit_predict(X_attention)
    results["Attention-Fusion"] = evaluate_clustering(true_labels, labels_attention, "Attention-Fusion")

    # === 结果汇总 ===
    print("\n" + "=" * 70)
    print("实验结果汇总")
    print("=" * 70)

    print("\n{:<25} {:<8} {:<8} {:<8} {:<8}".format(
        "Method", "ACC", "NMI", "ARI", "F1"))
    print("-" * 65)
    for method, res in results.items():
        print("{:<25} {:<8.4f} {:<8.4f} {:<8.4f} {:<8.4f}".format(
            method, res["ACC"], res["NMI"], res["ARI"], res["F1"]))
    best_method = max(results.items(), key=lambda x: x[1]["ACC"])
    print(f"\n最佳方法: {best_method[0]} (ACC: {best_method[1]['ACC']:.4f})")
    print("\n生成可视化图...")
    plot_tsne(X_img_norm, true_labels, "tsne_image_optimized.png", "Image Features")
    plot_tsne(X_txt_norm, true_labels, "tsne_text_optimized.png", "Text Features")
    if best_method[0] == "Confidence-Fusion":
        plot_tsne(X_conf, labels_conf, "tsne_best_fusion_optimized.png", "Best Fusion (Confidence)")
    elif best_method[0] == "Cluster-Fusion":
        plot_tsne(X_cluster, labels_cluster, "tsne_best_fusion_optimized.png", "Best Fusion (Cluster)")
    elif best_method[0] == "Attention-Fusion":
        plot_tsne(X_attention, labels_attention, "tsne_best_fusion_optimized.png", "Best Fusion (Attention)")
    elif best_method[0] == "Simple-Fusion":
        plot_tsne(X_simple, labels_simple, "tsne_best_fusion_optimized.png", "Best Fusion (Simple)")
    elif best_method[0] == "Image-only":
        plot_tsne(X_img_norm, labels_img, "tsne_best_fusion_optimized.png", "Best Method (Image-only)")
    elif best_method[0] == "Text-only":
        plot_tsne(X_txt_norm, labels_txt, "tsne_best_fusion_optimized.png", "Best Method (Text-only)")
    plot_clustering_results(results, "clustering_comparison_optimized.png")

    print("\n" + "=" * 70)
    print("错误分析")
    print("=" * 70)
    if best_method[0] in results:
        best_labels = None
        if best_method[0] == "Image-only":
            best_labels = labels_img
        elif best_method[0] == "Text-only":
            best_labels = labels_txt
        elif best_method[0] == "Simple-Fusion":
            best_labels = labels_simple
        elif best_method[0] == "Confidence-Fusion":
            best_labels = labels_conf
        elif best_method[0] == "Cluster-Fusion":
            best_labels = labels_cluster
        elif best_method[0] == "Attention-Fusion":
            best_labels = labels_attention

        if best_labels is not None:
            class_accuracies = {}
            for true_label in np.unique(true_labels):
                mask = true_labels == true_label
                if np.sum(mask) > 0:
                    pred_labels_subset = best_labels[mask]
                    unique, counts = np.unique(pred_labels_subset, return_counts=True)
                    majority_label = unique[np.argmax(counts)]
                    accuracy = np.sum(pred_labels_subset == majority_label) / len(pred_labels_subset)
                    class_accuracies[true_label] = accuracy
            hardest_classes = sorted(class_accuracies.items(), key=lambda x: x[1])[:5]
            print(f"\n最难区分的5个类别:")
            for class_id, acc in hardest_classes:
                class_name = classes[class_id] if class_id < len(classes) else f"Class_{class_id}"
                print(f"  {class_name}: {acc:.2%}")
    print("\n" + "=" * 70)
    print("food101实验完成！")
    print("=" * 70)


if __name__ == "__main__":
    main()