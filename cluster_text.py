import pandas as pd
import jieba
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
import argparse

# 参数配置
def parse_args():
    parser = argparse.ArgumentParser(description='Maglev Train Fault Text Clustering')
    parser.add_argument('--csv', type=str, default='MMS-01_cleaned.csv', help='Path to input CSV file')
    parser.add_argument('--col', type=int, default=6, help='Text column index (0-based)')
    parser.add_argument('--clusters', type=int, default=6, help='Number of clusters')
    parser.add_argument('--output', type=str, default='MMS-01_clustered.csv', help='Output CSV file')
    return parser.parse_args()


def read_texts(csv_path, col):
    df = pd.read_csv(csv_path, header=None)
    # 只提取文本列，填空缺为''，去掉空白
    texts = df[col].fillna('').astype(str)
    return df, texts


def chinese_tokenize(texts):
    # 用结巴分词处理所有文本
    return [' '.join(jieba.lcut(text)) for text in texts]


def tfidf_vectorize(texts_cut, max_features=2000):
    vectorizer = TfidfVectorizer(max_features=max_features)
    X = vectorizer.fit_transform(texts_cut)
    return X, vectorizer


def cluster_texts(X, n_clusters):
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    kmeans.fit(X)
    return kmeans


def main():
    args = parse_args()

    # 1. 读文本字段
    df, texts = read_texts(args.csv, args.col)
    print(f'Read {len(texts)} records.')

    # 2. 分词
    texts_cut = chinese_tokenize(texts)
    print('Chinese tokenization complete.')

    # 3. 向量化
    X, vectorizer = tfidf_vectorize(texts_cut)
    print(f'TF-IDF feature matrix shape: {X.shape}')

    # 4. 聚类
    kmeans = cluster_texts(X, args.clusters)
    print(f'KMeans clustering complete. Cluster count = {args.clusters}')

    # 5. 保存结果
    df["Cluster_Label"] = kmeans.labels_
    df.to_csv(args.output, encoding='utf-8-sig', header=False, index=False)
    print(f'Cluster labels written to: {args.output}')

    # 6. 输出每类代表关键词
    terms = vectorizer.get_feature_names_out()
    order_centroids = kmeans.cluster_centers_.argsort()[:, ::-1]
    with open("cluster_keywords.txt", "w", encoding="utf-8") as f:
        for i in range(args.clusters):
            top_terms = [terms[ind] for ind in order_centroids[i, :10]]
            msg = f"聚类类别 {i} 代表词: {', '.join(top_terms)}"
            print(msg)
            f.write(msg + "\n")
    print("Top keywords for each cluster saved in cluster_keywords.txt")

if __name__ == '__main__':
    main()
