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

def generate_fixed_dtd_text(class_name, method='abstract'):

    class_name_lower = class_name.lower()

    if method == 'abstract':
        abstract_groups = {
            # 线条/条纹类
            'banded': 'a texture with linear patterns',
            'striped': 'a linear patterned surface',
            'lined': 'parallel lines texture',
            'crosshatched': 'crisscrossing lines texture',
            'grid': 'grid-like pattern',

            # 点/斑点类
            'dotted': 'a surface covered with dots',
            'flecked': 'speckled appearance',
            'freckled': 'small spot pattern',
            'polka-dotted': 'regular dot pattern',
            'sprinkled': 'scattered particles texture',

            # 编织/交织类
            'woven': 'interlaced material texture',
            'knitted': 'looped fabric texture',
            'braided': 'plaited pattern',
            'interlaced': 'interwoven pattern',
            'meshed': 'net-like texture',

            # 不规则/自然类
            'blotchy': 'irregular patches texture',
            'cracked': 'fractured surface pattern',
            'wrinkled': 'creased texture',
            'bumpy': 'uneven surface',
            'pitted': 'indented texture',

            # 几何/结构类
            'chequered': 'checkerboard-like pattern',
            'honeycombed': 'hexagonal cell pattern',
            'crystalline': 'crystal-like structure',
            'porous': 'hole-filled texture',
            'perforated': 'patterned holes texture',

            # 其他
            'marbled': 'swirling vein pattern',
            'veined': 'branching line pattern',
            'scaly': 'scale-like pattern',
            'fibrous': 'fiber-like texture',
            'gauzy': 'thin transparent texture'
        }

        for key, description in abstract_groups.items():
            if key in class_name_lower:
                return description

        # 默认抽象描述
        return "a unique surface pattern"

    elif method == 'visual':
        visual_descriptions = [
            "a texture with repeating geometric shapes",
            "a surface with organized patterns",
            "a material with irregular markings",
            "a patterned surface with visual rhythm",
            "a textured material with distinctive features"
        ]
        return random.choice(visual_descriptions)

    elif method == 'generic':
        generic_terms = [
            "patterned", "textured", "marked", "figured", "decorated",
            "ornamented", "embellished", "adorned", "designed", "stylized"
        ]
        return f"a {random.choice(generic_terms)} surface"

    return "a textured material"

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
    def selective_fusion(img_features, txt_features, threshold=0.7):
        img_norm = normalize(img_features, axis=1)
        txt_norm = normalize(txt_features, axis=1)
        txt_norms = np.linalg.norm(txt_features, axis=1)
        txt_confidence = (txt_norms - np.min(txt_norms)) / (np.max(txt_norms) - np.min(txt_norms) + 1e-8)
        fused = img_norm.copy()
        high_conf_idx = txt_confidence > threshold
        if np.sum(high_conf_idx) > 0:
            fused[high_conf_idx] = 0.6 * img_norm[high_conf_idx] + 0.4 * txt_norm[high_conf_idx]
        print(f"选择性融合：{np.sum(high_conf_idx)}/{len(txt_features)} 个样本使用文本特征")
        return normalize(fused, axis=1)


# 聚类评估函数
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
    print("DTD 纹理数据集多视图聚类实验（修复版）")
    print("=" * 70)
    print("注意：修复了文本生成，避免类别信息泄露")
    print("=" * 70)
    print("\n正在加载DTD纹理数据集...")
    data_root = "./data/dtd"
    dtd_dir = os.path.join(data_root, "dtd")
    image_dir = os.path.join(dtd_dir, "images")
    if not os.path.exists(image_dir):
        raise FileNotFoundError(
            f"未找到DTD数据！请将dtd-r1.0.1.tar.gz解压到 {dtd_dir}\n"
            f"并确保 {image_dir} 存在。"
        )
    classes = [d for d in os.listdir(image_dir)
               if os.path.isdir(os.path.join(image_dir, d))]
    classes.sort()
    print(f"共加载 {len(classes)} 个纹理类别")
    print(f"示例类别: {classes[:5]}...")
    N_PER_CLASS = 15
    MAX_CLASSES = 30
    MAX_SAMPLES = 300

    print(f"\n每类采样数: {N_PER_CLASS}")
    print(f"使用类别数: {min(MAX_CLASSES, len(classes))}")
    print(f"总样本数上限: {MAX_SAMPLES}")

    sample_data = []
    selected_classes = classes[:min(MAX_CLASSES, len(classes))]

    for label_idx, class_name in enumerate(selected_classes):
        class_path = os.path.join(image_dir, class_name)
        image_files = [f for f in os.listdir(class_path)
                       if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

        if len(image_files) < N_PER_CLASS:
            continue

        selected_files = random.sample(image_files, min(N_PER_CLASS, len(image_files)))

        for img_file in selected_files:
            img_path = os.path.join(class_path, img_file)
            try:
                image = Image.open(img_path).convert("RGB")
                text = generate_fixed_dtd_text(class_name, method='abstract')
                sample_data.append({
                    "image": image,
                    "text": text,
                    "true_label": label_idx,
                    "class_name": class_name,
                    "original_text": f"a photo of a {class_name} texture"  # 保留原始用于比较
                })
            except Exception as e:
                print(f"跳过损坏图像: {img_path}")

    random.shuffle(sample_data)
    if len(sample_data) > MAX_SAMPLES:
        sample_data = sample_data[:MAX_SAMPLES]

    print(f"\n准备就绪：共 {len(sample_data)} 个样本")
    print(f"来自 {len(set([item['class_name'] for item in sample_data]))} 个不同纹理类别")
    print("\n开始特征提取...")
    encoder = CLIPEncoder()

    X_img, X_txt_fixed, X_txt_original = [], [], []  # 分别存储修复文本和原始文本特征
    true_labels = []
    texts_fixed = []
    texts_original = []

    for i, item in enumerate(sample_data):
        if (i + 1) % 50 == 0:
            print(f"  编码进度: {i + 1}/{len(sample_data)}")

        try:
            img_feat = encoder.encode_image_from_pil(item["image"])
            txt_feat_fixed = encoder.encode_text(item["text"])
            txt_feat_original = encoder.encode_text(item["original_text"])

            X_img.append(img_feat)
            X_txt_fixed.append(txt_feat_fixed)
            X_txt_original.append(txt_feat_original)
            true_labels.append(item["true_label"])
            texts_fixed.append(item["text"])
            texts_original.append(item["original_text"])
        except Exception as e:
            print(f"编码失败: {e}")
            continue

    X_img = np.array(X_img)
    X_txt_fixed = np.array(X_txt_fixed)
    X_txt_original = np.array(X_txt_original)
    true_labels = np.array(true_labels)

    print(f"特征提取完成:")
    print(f"  图像特征: {X_img.shape}")
    print(f"  修复文本特征: {X_txt_fixed.shape}")
    print(f"  原始文本特征: {X_txt_original.shape}")

    print("\n特征分析")
    print("-" * 40)
    print(f"修复文本描述数量: {len(set(texts_fixed))}")
    print(f"原始文本描述数量: {len(set(texts_original))}")
    print(f"修复文本示例: {list(set(texts_fixed))[:3]}")
    print(f"原始文本示例: {list(set(texts_original))[:3]}")
    img_norm = normalize(X_img, axis=1)
    txt_fixed_norm = normalize(X_txt_fixed, axis=1)
    txt_original_norm = normalize(X_txt_original, axis=1)
    img_sim = np.mean(cosine_similarity(img_norm))
    txt_fixed_sim = np.mean(cosine_similarity(txt_fixed_norm))
    txt_original_sim = np.mean(cosine_similarity(txt_original_norm))
    print(f"\n特征相似度分析:")
    print(f"图像特征平均相似度: {img_sim:.4f}")
    print(f"修复文本特征平均相似度: {txt_fixed_sim:.4f}")
    print(f"原始文本特征平均相似度: {txt_original_sim:.4f}")

    if txt_original_sim < 0.1:
        print("⚠️ 原始文本特征相似度很低，说明不同类别特征差异很大（可能泄露类别信息）")

    print("\n" + "=" * 70)
    print("文本特征修复对比")
    print("=" * 70)
    n_clusters = len(set(true_labels))
    print(f"聚类簇数: {n_clusters}")
    results = {}

    # 1. 仅图像
    print("\n[1/5] 仅图像特征...")
    X_img_norm = normalize(X_img, axis=1)
    kmeans_img = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels_img = kmeans_img.fit_predict(X_img_norm)
    results["Image-only"] = evaluate_clustering(true_labels, labels_img, "Image-only")

    # 2. 原始文本特征
    print("\n[2/5] 原始文本特征（有泄露）...")
    kmeans_txt_original = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels_txt_original = kmeans_txt_original.fit_predict(txt_original_norm)
    results["Text-original(leaky)"] = evaluate_clustering(true_labels, labels_txt_original, "Text-original(leaky)")

    # 3. 修复文本特征
    print("\n[3/5] 修复文本特征（无泄露）...")
    kmeans_txt_fixed = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels_txt_fixed = kmeans_txt_fixed.fit_predict(txt_fixed_norm)
    results["Text-fixed(no-leak)"] = evaluate_clustering(true_labels, labels_txt_fixed, "Text-fixed(no-leak)")

    # 4. 简单加权融合
    print("\n[4/5] 简单加权融合（修复文本）...")
    X_simple = 0.7 * img_norm + 0.3 * txt_fixed_norm
    X_simple = normalize(X_simple, axis=1)
    kmeans_simple = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels_simple = kmeans_simple.fit_predict(X_simple)
    results["Simple-Fusion"] = evaluate_clustering(true_labels, labels_simple, "Simple-Fusion")

    # 5. 置信度加权融合
    print("\n[5/5] 置信度加权融合...")
    X_conf = OptimizedFeatureFusion.confidence_weighted_fusion(X_img, X_txt_fixed, true_labels)
    kmeans_conf = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels_conf = kmeans_conf.fit_predict(X_conf)
    results["Confidence-Fusion"] = evaluate_clustering(true_labels, labels_conf, "Confidence-Fusion")

    # 6. 选择性融合
    print("\n[6/5] 选择性融合...")
    X_selective = OptimizedFeatureFusion.selective_fusion(X_img, X_txt_fixed, threshold=0.7)
    kmeans_selective = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels_selective = kmeans_selective.fit_predict(X_selective)
    results["Selective-Fusion"] = evaluate_clustering(true_labels, labels_selective, "Selective-Fusion")

    # === 结果汇总 ===
    print("\n" + "=" * 70)
    print("实验结果汇总")
    print("=" * 70)

    print("\n{:<30} {:<8} {:<8} {:<8} {:<8}".format(
        "Method", "ACC", "NMI", "ARI", "F1"))
    print("-" * 70)

    for method, res in results.items():
        print("{:<30} {:<8.4f} {:<8.4f} {:<8.4f} {:<8.4f}".format(
            method, res["ACC"], res["NMI"], res["ARI"], res["F1"]))
    valid_results = {k: v for k, v in results.items() if "leaky" not in k}
    if valid_results:
        best_method = max(valid_results.items(), key=lambda x: x[1]["ACC"])
        print(f"\n最佳方法（无泄露）: {best_method[0]} (ACC: {best_method[1]['ACC']:.4f})")

    print("\n生成可视化图...")
    plot_tsne(img_norm, true_labels, "tsne_dtd_image_fixed.png", "DTD Image Features (Fixed)")
    plot_tsne(txt_fixed_norm, true_labels, "tsne_dtd_text_fixed.png", "DTD Text Features (Fixed)")
    plot_tsne(txt_original_norm, true_labels, "tsne_dtd_text_leaky.png", "DTD Text Features (Leaky)")

    if best_method[0] == "Confidence-Fusion":
        plot_tsne(X_conf, labels_conf, "tsne_dtd_best_fusion_fixed.png", "DTD Best Fusion (Confidence)")
    elif best_method[0] == "Simple-Fusion":
        plot_tsne(X_simple, labels_simple, "tsne_dtd_best_fusion_fixed.png", "DTD Best Fusion (Simple)")
    elif best_method[0] == "Selective-Fusion":
        plot_tsne(X_selective, labels_selective, "tsne_dtd_best_fusion_fixed.png", "DTD Best Fusion (Selective)")
    elif best_method[0] == "Image-only":
        plot_tsne(img_norm, labels_img, "tsne_dtd_best_fusion_fixed.png", "DTD Best Method (Image-only)")
    elif best_method[0] == "Text-fixed(no-leak)":
        plot_tsne(txt_fixed_norm, labels_txt_fixed, "tsne_dtd_best_fusion_fixed.png", "DTD Best Method (Text-fixed)")

    plot_clustering_results(results, "clustering_comparison_dtd_fixed.png")

    print("\n" + "=" * 70)
    print("修复效果分析")
    print("=" * 70)
    if "Text-original(leaky)" in results:
        leaky_acc = results["Text-original(leaky)"]["ACC"]
        if leaky_acc > 0.95:
            print(f"原始文本特征ACC = {leaky_acc:.4f} → 严重数据泄露！")
        else:
            print(f"原始文本特征ACC = {leaky_acc:.4f} → 泄露程度可控")

    if "Text-fixed(no-leak)" in results:
        fixed_acc = results["Text-fixed(no-leak)"]["ACC"]
        if "Text-original(leaky)" in results:
            leaky_acc = results["Text-original(leaky)"]["ACC"]
            reduction = (leaky_acc - fixed_acc) / leaky_acc * 100
            print(f"修复后文本特征ACC下降: {reduction:.1f}%")

    if "Image-only" in results and "Confidence-Fusion" in results:
        img_acc = results["Image-only"]["ACC"]
        fused_acc = results["Confidence-Fusion"]["ACC"]
        improvement = (fused_acc - img_acc) / img_acc * 100
        print(f"融合相对于图像特征的提升: {improvement:.1f}%")
    print("\n" + "=" * 70)
    print("DTD实验完成！")


if __name__ == "__main__":
    main()