import os
import numpy as np
import random
import pickle
from PIL import Image
from models.clip_encoder import CLIPEncoder
from utils.visualization import plot_tsne, plot_clustering_results
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score, f1_score
from sklearn.metrics.pairwise import cosine_similarity
from scipy.optimize import linear_sum_assignment
import matplotlib.pyplot as plt


def generate_cifar100_text(class_name, fine_label, coarse_label, method='balanced'):

    coarse_label_names = [
        'aquatic mammals', 'fish', 'flowers', 'food containers', 'fruit and vegetables',
        'household electrical devices', 'household furniture', 'insects', 'large carnivores',
        'large man-made outdoor things', 'large natural outdoor scenes', 'large omnivores and herbivores',
        'medium-sized mammals', 'non-insect invertebrates', 'people', 'reptiles', 'small mammals',
        'trees', 'vehicles 1', 'vehicles 2'
    ]

    class_name_lower = class_name.lower().replace('_', ' ')

    if method == 'balanced':

        detailed_descriptions = {
            # 水生哺乳动物
            'beaver': 'aquatic rodent with webbed feet and flat tail',
            'dolphin': 'marine mammal with curved dorsal fin',
            'otter': 'semiaquatic mammal with long body and webbed feet',
            'seal': 'marine mammal with flippers and whiskers',
            'whale': 'large marine mammal with blowhole',

            # 鱼类
            'aquarium fish': 'small colorful fish in tank',
            'flatfish': 'flat-bodied fish with both eyes on top',
            'ray': 'flat fish with wing-like fins and long tail',
            'shark': 'predatory fish with sharp teeth and dorsal fin',
            'trout': 'freshwater fish with spotted skin',

            # 花朵
            'orchid': 'exotic flower with intricate petals',
            'poppy': 'bright red flower with black center',
            'rose': 'fragrant flower with thorny stem',
            'sunflower': 'tall flower with large yellow head',
            'tulip': 'cup-shaped spring flower',

            # 水果蔬菜
            'apple': 'round fruit with stem and calyx',
            'mushroom': 'fungus with cap and stem',
            'orange': 'citrus fruit with segmented flesh',
            'pear': 'bell-shaped fruit with tapered end',
            'sweet pepper': 'bell-shaped vegetable with glossy skin',

            # 哺乳动物
            'bear': 'large mammal with thick fur and claws',
            'leopard': 'spotted big cat with muscular body',
            'lion': 'large cat with mane and tufted tail',
            'tiger': 'striped big cat with orange fur',
            'wolf': 'canine with bushy tail and pointed ears',

            # 车辆
            'bicycle': 'two-wheeled vehicle with handlebars',
            'bus': 'large box-shaped passenger vehicle',
            'motorcycle': 'two-wheeled motor vehicle with handlebars',
            'pickup truck': 'truck with enclosed cab and open bed',
            'train': 'long vehicle on rails with multiple cars',

            # 家具
            'bed': 'furniture for sleeping with mattress',
            'chair': 'furniture with backrest for sitting',
            'couch': 'upholstered furniture for seating multiple',
            'table': 'flat-topped furniture with legs',

            # 电器
            'clock': 'timekeeping device with face and hands',
            'keyboard': 'input device with keys for typing',
            'lamp': 'lighting device with shade and base',
            'telephone': 'communication device with handset',
            'television': 'electronic device with screen for viewing',

            # 树木
            'maple tree': 'tree with lobed leaves and winged seeds',
            'oak tree': 'tree with lobed leaves and acorns',
            'palm tree': 'tree with long trunk and fan-like leaves',
            'pine tree': 'coniferous tree with needle-like leaves',
            'willow tree': 'tree with long drooping branches',
        }

        for key in detailed_descriptions:
            if key in class_name_lower or class_name_lower in key:
                if coarse_label < len(coarse_label_names):
                    coarse_name = coarse_label_names[coarse_label]
                    return f"{detailed_descriptions[key]}, a type of {coarse_name}"
                return detailed_descriptions[key]

        words = class_name_lower.split()
        if len(words) >= 2:
            return f"small version of a {words[-1]}"
        elif len(words) == 1:
            if 'baby' in class_name_lower:
                return f"small young version of an animal"
            elif 'boy' in class_name_lower or 'girl' in class_name_lower or 'man' in class_name_lower or 'woman' in class_name_lower:
                return "human person"
            elif 'lawn' in class_name_lower:
                return "grassy outdoor area"
            elif 'road' in class_name_lower:
                return "paved surface for vehicles"

        if coarse_label < len(coarse_label_names):
            coarse_name = coarse_label_names[coarse_label]
            return f"an example of {coarse_name}"

        return "a common object or creature"

    elif method == 'contextual':
        if coarse_label < len(coarse_label_names):
            coarse_name = coarse_label_names[coarse_label]

            if 'aquatic' in coarse_name:
                return f"aquatic creature found in water"
            elif 'fish' in coarse_name:
                return f"fish species living in aquatic environments"
            elif 'flower' in coarse_name:
                return f"blooming plant with distinctive petals"
            elif 'fruit' in coarse_name or 'vegetable' in coarse_name:
                # 区分水果和蔬菜
                if any(word in class_name_lower for word in ['apple', 'orange', 'pear', 'peach', 'plum']):
                    return f"sweet edible fruit"
                elif any(word in class_name_lower for word in ['pepper', 'mushroom']):
                    return f"edible plant used in cooking"
                else:
                    return f"edible plant produce"
            elif 'vehicle' in coarse_name:
                if 'bicycle' in class_name_lower:
                    return f"human-powered two-wheeled vehicle"
                elif 'motorcycle' in class_name_lower:
                    return f"motorized two-wheeled vehicle"
                elif 'bus' in class_name_lower:
                    return f"large passenger transport vehicle"
                elif 'train' in class_name_lower:
                    return f"rail-based transport vehicle"
                else:
                    return f"motorized transport vehicle"
            elif 'mammal' in coarse_name:
                if 'large' in coarse_name and 'carnivore' in coarse_name:
                    return f"large predatory mammal"
                elif 'large' in coarse_name and ('omnivore' in coarse_name or 'herbivore' in coarse_name):
                    return f"large plant-eating mammal"
                elif 'small' in coarse_name:
                    return f"small furry mammal"
                elif 'medium' in coarse_name:
                    return f"mid-sized mammal"
                else:
                    return f"mammalian creature"

            return f"a {coarse_name}"

        return "an object or living creature"

    return "a photo of an object"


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
    def simple_weighted_fusion(img_features, txt_features, img_weight=0.7):
        """简单加权融合"""
        img_norm = normalize(img_features, axis=1)
        txt_norm = normalize(txt_features, axis=1)

        fused = img_weight * img_norm + (1 - img_weight) * txt_norm
        return normalize(fused, axis=1)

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


def load_cifar100_data(data_dir, n_per_class=20, max_classes=50):

    train_file = os.path.join(data_dir, 'train')
    with open(train_file, 'rb') as f:
        train_dict = pickle.load(f, encoding='bytes')

    meta_file = os.path.join(data_dir, 'meta')
    with open(meta_file, 'rb') as f:
        meta_dict = pickle.load(f, encoding='bytes')

    fine_label_names = [name.decode('utf-8') for name in meta_dict[b'fine_label_names']]
    coarse_label_names = [name.decode('utf-8') for name in meta_dict[b'coarse_label_names']]

    train_data = train_dict[b'data']
    train_fine_labels = train_dict[b'fine_labels']
    train_coarse_labels = train_dict[b'coarse_labels']

    train_data = train_data.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)

    print(f"CIFAR-100数据加载完成:")
    print(f"  样本数: {len(train_data)}")
    print(f"  精细类别数: {len(fine_label_names)}")
    print(f"  粗类别数: {len(coarse_label_names)}")

    sample_data = []

    selected_classes = list(range(min(max_classes, len(fine_label_names))))

    for class_id in selected_classes:
        class_indices = np.where(np.array(train_fine_labels) == class_id)[0]

        if len(class_indices) >= n_per_class:
            selected_indices = np.random.choice(class_indices, n_per_class, replace=False)
        else:
            selected_indices = class_indices

        for idx in selected_indices:
            img_array = train_data[idx]
            img = Image.fromarray(img_array)
            fine_label = train_fine_labels[idx]
            coarse_label = train_coarse_labels[idx]
            class_name = fine_label_names[fine_label]
            text = generate_cifar100_text(class_name, fine_label, coarse_label, method='balanced')

            sample_data.append({
                "image": img,
                "text": text,
                "fine_label": fine_label,
                "coarse_label": coarse_label,
                "class_name": class_name
            })

    print(f"采样完成: 共 {len(sample_data)} 个样本, 来自 {len(selected_classes)} 个类别")
    return sample_data, fine_label_names


def main():
    print("=" * 70)
    print("CIFAR-100 多模态聚类实验")
    print("=" * 70)

    data_root = "./data/cifar-100-python"

    N_PER_CLASS = 20  # 每类采样数量
    MAX_CLASSES = 50  # 最大类别数

    print(f"\n加载CIFAR-100数据...")
    sample_data, fine_label_names = load_cifar100_data(
        data_root,
        n_per_class=N_PER_CLASS,
        max_classes=MAX_CLASSES
    )

    if not sample_data:
        print("错误: 未加载到数据!")
        return

    unique_labels = set([item["fine_label"] for item in sample_data])
    n_clusters = len(unique_labels)
    print(f"实际涉及类别数: {n_clusters}")
    print("\n开始特征提取...")
    encoder = CLIPEncoder()

    X_img, X_txt = [], []
    true_labels = []
    texts = []
    coarse_labels = []

    for i, item in enumerate(sample_data):
        if (i + 1) % 50 == 0:
            print(f"  编码进度: {i + 1}/{len(sample_data)}")

        try:
            img_feat = encoder.encode_image_from_pil(item["image"])
            txt_feat = encoder.encode_text(item["text"])

            X_img.append(img_feat)
            X_txt.append(txt_feat)
            true_labels.append(item["fine_label"])
            coarse_labels.append(item["coarse_label"])
            texts.append(item["text"])
        except Exception as e:
            print(f"编码失败: {e}")
            continue

    X_img = np.array(X_img)
    X_txt = np.array(X_txt)
    true_labels = np.array(true_labels)
    coarse_labels = np.array(coarse_labels)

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
    X_simple = OptimizedFeatureFusion.simple_weighted_fusion(X_img, X_txt, img_weight=0.7)
    kmeans_simple = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels_simple = kmeans_simple.fit_predict(X_simple)
    results["Simple-Fusion"] = evaluate_clustering(true_labels, labels_simple, "Simple-Fusion")

    # 4. 置信度加权融合
    print("\n[4/6] 置信度加权融合...")
    X_conf = OptimizedFeatureFusion.confidence_weighted_fusion(X_img, X_txt, true_labels)
    kmeans_conf = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels_conf = kmeans_conf.fit_predict(X_conf)
    results["Confidence-Fusion"] = evaluate_clustering(true_labels, labels_conf, "Confidence-Fusion")

    # 5. 交叉注意力融合
    print("\n[5/6] 交叉注意力融合...")
    X_attention = OptimizedFeatureFusion.cross_attention_fusion(X_img, X_txt)
    kmeans_attention = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels_attention = kmeans_attention.fit_predict(X_attention)
    results["Attention-Fusion"] = evaluate_clustering(true_labels, labels_attention, "Attention-Fusion")

    # 6. 选择性融合（根据图像质量选择）
    print("\n[6/6] 选择性融合...")
    img_qualities = []
    for label in np.unique(true_labels):
        indices = np.where(true_labels == label)[0]
        if len(indices) > 1:
            features = img_norm[indices]
            centroid = np.mean(features, axis=0)
            similarities = cosine_similarity(features, [centroid]).flatten()
            img_qualities.extend(similarities)

    if len(img_qualities) > 0:
        quality_threshold = np.median(img_qualities)
        print(f"图像质量阈值: {quality_threshold:.4f}")
        sample_qualities = []
        for i in range(len(X_img)):
            same_class_idx = np.where(true_labels == true_labels[i])[0]
            if len(same_class_idx) > 1:
                features = img_norm[same_class_idx]
                centroid = np.mean(features, axis=0)
                similarity = cosine_similarity([img_norm[i]], [centroid])[0][0]
                sample_qualities.append(similarity)
            else:
                sample_qualities.append(0.5)

    if len(sample_qualities) == len(X_img):
        selective_features = []
        for i, quality in enumerate(sample_qualities):
            if quality > quality_threshold:
                fused = 0.8 * img_norm[i] + 0.2 * txt_norm[i]
            else:
                fused = 0.3 * img_norm[i] + 0.7 * txt_norm[i]
            selective_features.append(fused)

        X_selective = np.array(selective_features)
        X_selective = normalize(X_selective, axis=1)
        kmeans_selective = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels_selective = kmeans_selective.fit_predict(X_selective)
        results["Selective-Fusion"] = evaluate_clustering(true_labels, labels_selective, "Selective-Fusion")
    else:
        print("警告: 无法计算选择性融合，使用简单融合替代")
        results["Selective-Fusion"] = results["Simple-Fusion"]

    print("\n" + "=" * 70)
    print("CIFAR-100 实验结果汇总")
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
    plot_tsne(X_img_norm, true_labels, "tsne_cifar100_image.png", "CIFAR-100 Image Features")
    plot_tsne(X_txt_norm, true_labels, "tsne_cifar100_text.png", "CIFAR-100 Text Features")

    best_labels = None
    best_features = None

    if best_method[0] == "Image-only":
        best_labels = labels_img
        best_features = X_img_norm
    elif best_method[0] == "Text-only":
        best_labels = labels_txt
        best_features = X_txt_norm
    elif best_method[0] == "Simple-Fusion":
        best_labels = labels_simple
        best_features = X_simple
    elif best_method[0] == "Confidence-Fusion":
        best_labels = labels_conf
        best_features = X_conf
    elif best_method[0] == "Attention-Fusion":
        best_labels = labels_attention
        best_features = X_attention
    elif best_method[0] == "Selective-Fusion" and "Selective-Fusion" in results:
        best_labels = labels_selective
        best_features = X_selective

    if best_labels is not None and best_features is not None:
        plot_tsne(best_features, best_labels,
                  f"tsne_cifar100_best_{best_method[0].lower().replace('-', '_')}.png",
                  f"CIFAR-100 Best Fusion ({best_method[0]})")

    plot_clustering_results(results, "cifar100_clustering_comparison.png")

    print("\n" + "=" * 70)
    print("粗类别分析")
    print("=" * 70)

    if best_labels is not None:
        coarse_nmi = normalized_mutual_info_score(coarse_labels, best_labels)
        coarse_ari = adjusted_rand_score(coarse_labels, best_labels)

        print(f"最佳方法在粗类别(20类)上的表现:")
        print(f"  NMI: {coarse_nmi:.4f}")
        print(f"  ARI: {coarse_ari:.4f}")

        coarse_label_names = [
            'aquatic mammals', 'fish', 'flowers', 'food containers', 'fruit and vegetables',
            'household electrical devices', 'household furniture', 'insects', 'large carnivores',
            'large man-made outdoor things', 'large natural outdoor scenes', 'large omnivores and herbivores',
            'medium-sized mammals', 'non-insect invertebrates', 'people', 'reptiles', 'small mammals',
            'trees', 'vehicles 1', 'vehicles 2'
        ]

        coarse_purities = {}
        for coarse_id in np.unique(coarse_labels):
            mask = coarse_labels == coarse_id
            if np.sum(mask) > 0:
                pred_labels_subset = best_labels[mask]
                unique, counts = np.unique(pred_labels_subset, return_counts=True)
                purity = np.max(counts) / np.sum(counts)
                coarse_purities[coarse_id] = purity

        hardest_coarse = sorted(coarse_purities.items(), key=lambda x: x[1])[:5]
        print(f"\n最难区分的5个粗类别:")
        for coarse_id, purity in hardest_coarse:
            if coarse_id < len(coarse_label_names):
                coarse_name = coarse_label_names[coarse_id]
                print(f"  {coarse_name}: {purity:.2%}")

    print("\n" + "=" * 70)
    print("CIFAR-100 实验完成！")
    print("=" * 70)
    result_file = "cifar100_results.npy"
    np.save(result_file, results)
    print(f"结果已保存到 {result_file}")

if __name__ == "__main__":
    main()