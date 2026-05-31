'''
此部分实现rag检索
1、用户查询 
2、同一 Embedding 模型编码为向量
3、在 FAISS 索引中执行 L2 距离搜索 
4、根据返回的索引 ID 从文本映射列表中取出原始文本 
5、返回最相关的 top_k 个文本
'''
import pickle
import faiss
import numpy as np

from sentence_transformers import SentenceTransformer


# ==========================
# 配置
# ==========================

INDEX_PATH = "./vector_db.index"
TEXT_PATH = "./vector_texts.pkl"

MODEL_NAME = "BAAI/bge-small-zh-v1.5"


class VectorRetriever:

    def __init__(self):

        print("加载Embedding模型...")
        self.model = SentenceTransformer(MODEL_NAME)

        print("加载FAISS索引...")
        self.index = faiss.read_index(INDEX_PATH)

        print("加载文本映射...")
        with open(TEXT_PATH, "rb") as f:
            self.documents = pickle.load(f)

        print("向量检索器初始化完成")

    def search(
        self,
        query: str,
        top_k: int = 3
    ):
        """
        检索最相关文档

        参数:
            query: 用户问题

            top_k: 返回前k条结果

        返回:
            List[str]
        """

        # 先Embedding
        query_embedding = self.model.encode(
            [query]
        )
        query_embedding = np.array(
            query_embedding,
            dtype=np.float32
        )
        
        # 查询向量与每个结果向量的 L2 距离，这些结果向量在索引中的整数编号（即位置）
        distances, indices = self.index.search(
            query_embedding,
            top_k
        )

        #根据索引取出原始文本
        results = []
        for idx in indices[0]:
            if idx < len(self.documents):

                results.append(
                    self.documents[idx]
                )

        return results


if __name__ == "__main__":

    retriever = VectorRetriever()

    query = "支付宝是谁运营的"

    results = retriever.search(
        query,
        top_k=3
    )

    print("\n===== 检索结果 =====")

    for i, doc in enumerate(results):

        print(f"{i+1}. {doc}")