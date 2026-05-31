'''
此部分代码负责构建向量数据库
1、读取文本
2、语义切分
3、加载 Embedding 模型
4、生成句子向量
5、构建 FAISS索引
6、保存索引和原始文本映射
'''
import os
import pickle
import faiss
import numpy as np
import re

from sentence_transformers import SentenceTransformer


# =====================================
# 配置
# =====================================

# 原始文本
DATA_PATH = "./example_data.txt"

# 向量索引保存路径
INDEX_PATH = "./vector_db.index"

# 文本映射保存路径
TEXT_PATH = "./vector_texts.pkl"

# 中文效果较好的Embedding模型
MODEL_NAME = "BAAI/bge-small-zh-v1.5"


# =====================================
# 读取文本
# =====================================
def split_to_chunks(text):
    """
    按中文句号切分（语义切分）

    返回:
        List[str]
    """

    sentences = re.split(r"[。！？]", text)

    chunks = []

    for sentence in sentences:

        sentence = sentence.strip()

        if len(sentence) > 5:
            chunks.append(sentence)

    return chunks

def load_documents(file_path):
    """
    读取文本文件

    先按段落读取
    再按句子切分

    返回:
        List[str]
    """

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")

    docs = []

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue
            chunks = split_to_chunks(line)
            docs.extend(chunks)

    return docs


# =====================================
# 构建向量库
# =====================================

def build_vector_database():

    #加载预训练的 BAAI/bge-small-zh-v1.5 模型，该模型能将中文句子编码为固定维度的向量（默认 512 维）
    print("加载Embedding模型...")
    model = SentenceTransformer(MODEL_NAME)

    print("读取文档...")
    documents = load_documents(DATA_PATH)
    print(f"共读取 {len(documents)} 条文本")

    print("生成向量...")
    embeddings = model.encode(
        documents,
        show_progress_bar=True
    )
    embeddings = np.array(
        embeddings,
        dtype=np.float32
    )
    dimension = embeddings.shape[1]
    print(f"向量维度: {dimension}")

    # 建立FAISS索引
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    print(f"成功写入 {index.ntotal} 条向量")

    # 保存索引
    faiss.write_index(
        index,
        INDEX_PATH
    )

    # 保存文本
    with open(TEXT_PATH, "wb") as f:
        pickle.dump(documents, f)

    print("向量数据库构建完成")
    print(f"索引文件: {INDEX_PATH}")
    print(f"文本文件: {TEXT_PATH}")


# =====================================
# 主函数
# =====================================

if __name__ == "__main__":
    build_vector_database()