'''
此部分代码实现知识图谱+rag混合检索
1、用户提问题
2、实体抽取
3、KG查询
4、RAG查询
5、将kg查询和rag查询送给LLM，生成答案
'''
import kuzu
from langchain.prompts import PromptTemplate
from typing import List, Dict, Tuple, Optional
from Models.LLM_Models import build_model
import networkx as nx
import matplotlib.pyplot as plt
import os
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK JP']
plt.rcParams['axes.unicode_minus'] = False

from Models.model_utils import llm_generate
from DataBase.prompt_utils import build_graph_prompt
from DataBase.config import kuzu_db_path, default_graph_config
from Prompts.prompt_graph import system_prompt
from main_vector_retriever import VectorRetriever


class KnowledgeGraphRetriever:
    '''知识图谱检索器，用于实体关系提取、查询和回答生成（已适配 Kùzu）'''

    def __init__(self):
        """初始化知识图谱检索器，连接 Kùzu 图数据库"""
        # 连接 Kùzu 数据库（嵌入式，无需外部服务）
        self.db = kuzu.Database(kuzu_db_path)
        self.conn = kuzu.Connection(self.db)

        self.default_graph_config = default_graph_config
        self.default_system_prompt = system_prompt

    def generate_entity_relation(self, llm_model=None,
                                 input_text=None,
                                 entity_type=None,
                                 system_prompt=None,
                                 extract_parameters=None):
        """生成实体关系（与原来完全一致）"""
        if extract_parameters is None:
            extract_parameters = self.default_graph_config

        prompt = build_graph_prompt(
            input_text,
            entity_types=entity_type,
            system_prompt=system_prompt,
            extract_parameters=extract_parameters
        )

        if llm_model is None or input_text is None:
            raise ValueError('请提供有效的语言模型和输入文本！')

        response = llm_generate(llm_model=llm_model, prompt=prompt)
        return response

    def parse_from_generate_entity_relation(self, data):
        """解析实体关系字符串为实体列表和关系列表"""
        tuple_delimiter = self.default_graph_config['tuple_delimiter']
        record_delimiter = self.default_graph_config['record_delimiter']
        completion_delimiter = self.default_graph_config['completion_delimiter']

        cleaned_data = data.rstrip(completion_delimiter)
        records = cleaned_data.split(record_delimiter)

        entities = []
        relationships = []

        for record in records:
            record = record.strip()
            if not record:
                continue

            if record.startswith(("(entity", "(relationship")):
                content = record[1:-1]
                parts = [part.strip() for part in content.split(tuple_delimiter)]

                if "entity" in record:
                    entities.append({
                        "entity_name": parts[1].strip("'\""),
                        "entity_type": parts[2].strip("'\""),
                        "entity_description": parts[3].strip("'\"")
                    })
                elif "relationship" in record:
                    relationships.append({
                        "source_entity": parts[1].strip("'\""),
                        "target_entity": parts[2].strip("'\""),
                        "relationship_description": parts[3].strip("'\""),
                        "relationship_strength": float(parts[4].strip("'\""))
                    })

        return entities, relationships

    def query2entity_relation(self, llm_model=None,
                              input_text=None,
                              entity_type=None,
                              system_prompt=None,
                              extract_parameters=None):
        '''提取实体和关系列表'''
        if llm_model is None or input_text is None:
            raise Exception('llm_model和input_text都必须有值，请核对！')

        data_response = self.generate_entity_relation(
            llm_model=llm_model,
            input_text=input_text,
            entity_type=entity_type,
            system_prompt=system_prompt if system_prompt is not None else self.default_system_prompt,
            extract_parameters=extract_parameters
        )
        print(data_response)

        entities, relationships = self.parse_from_generate_entity_relation(data_response)
        return entities, relationships

    def query_neo4j_by_entity(self, entity_name: str, max_depth: int = 1):
        query = """
        MATCH (a:Entity)-[r]-(b:Entity)
        WHERE a.name = $entity_name OR b.name = $entity_name

        RETURN
            a.name AS source_name,
            a.type AS source_type,
            b.name AS target_name,
            b.type AS target_type,
            r.relationship AS relationship_desc
        """

        try:
            result = self.conn.execute(
                query,
                {"entity_name": entity_name}
            )

            results = []

            while result.has_next():
                row = result.get_next()

                results.append({
                    "source_name": row[0],
                    "source_type": row[1],
                    "target_name": row[2],
                    "target_type": row[3],
                    "relationship_desc": row[4]
                })

            return results

        except Exception as e:
            print("Kuzu 查询错误:", e)
            return []        
        
    def retrieve_rag_context(
        self,
        vector_retriever,
        question,
        top_k=3
    ):
        """
        向量检索
        """

        docs = vector_retriever.search(
            question,
            top_k=top_k
        )

        return "\n".join(docs)

    def generate_answer(self, llm_model, question: str, entity_name: str, kg_info: List[Dict] , rag_context:str="") -> str:
        """优化后的回答生成方法"""
        if not kg_info and not rag_context:
            return "未检索到相关知识。"
        if not kg_info:
            kg_context = "未检索到知识图谱信息"
        else:
            kg_context = str(kg_info)
        if not rag_context:
            rag_context = "未检索到相关向量知识"

        answer_prompt = PromptTemplate(
             template="""
        你是一名知识问答助手。

        知识图谱检索结果：

        {kg_context}

        向量检索结果：

        {rag_context}

        用户问题：

        {question}

        要求：

        1. 优先使用知识图谱结果回答
        2. 当知识图谱信息不足时参考向量检索结果
        3. 不要编造事实
        4. 回答简洁准确
        """,
    input_variables=[
        "kg_context",
        "rag_context",
        "question"
    ]
        )

        prompt = answer_prompt.format(kg_context=kg_context,rag_context=rag_context, question=question)
        return llm_generate(llm_model=llm_model, prompt=prompt)

    def _extract_keywords(self, text: str) -> List[str]:
        """简单提取问题中的名词和动词作为关键词"""
        import jieba
        import jieba.posseg as pseg

        allowed_pos = {'n', 'v', 'vn'}
        words = pseg.cut(text)
        return [word for word, pos in words if pos in allowed_pos]

    def _filter_kg_info(self, kg_info: List[Dict], keywords: List[str]) -> List[Dict]:
        """根据关键词过滤并排序知识图谱信息"""
        if not keywords:
            return kg_info

        scored_info = []
        for item in kg_info:
            score = 0
            if 'relationship_desc' in item and item['relationship_desc']:
                for kw in keywords:
                    if kw in item['relationship_desc']:
                        score += 2
            if 'target_name' in item and item['target_name']:
                for kw in keywords:
                    if kw in item['target_name']:
                        score += 1
            scored_info.append((item, score))

        return [item for item, score in sorted(scored_info, key=lambda x: x[1], reverse=True) if score > 0]

    def _build_kg_context(self, kg_info: List[Dict]) -> str:
        """将知识图谱信息格式化为易读的上下文"""
        context_parts = []
        for i, item in enumerate(kg_info, 1):
            if 'mid_name' in item:
                part = (f"{i}. 间接关联: {item['source_name']}({item['source_type']}) "
                        f"通过{item['relationship_type']}({item['relationship_desc']})与{item['mid_name']}({item['mid_type']})关联，"
                        f"再通过{item['second_relationship_type']}({item['second_relationship_desc']})与{item['target_name']}({item['target_type']})关联")
            else:
                part = (f"{i}. 直接关联: {item['source_name']}({item['source_type']}) "
                        f"通过{item['relationship_type']}({item['relationship_desc']})与{item['target_name']}({item['target_type']})关联")
            context_parts.append(part)
        return "\n".join(context_parts)
    
    def visualize_graph(self):
        """
        可视化整个知识图谱
        """
        query = """
        MATCH (a:Entity)-[r]->(b:Entity)
        RETURN
            a.name AS source,
            b.name AS target,
            r.relationship AS relation
        """

        result = self.conn.execute(query)

        G = nx.DiGraph()

        while result.has_next():
            row = result.get_next()

            source = row[0]
            target = row[1]
            relation = row[2]

            G.add_node(source)
            G.add_node(target)
            G.add_edge(source, target, label=relation)

        plt.figure(figsize=(18, 12))

        pos = nx.spring_layout(G, k=2.0, iterations=100, seed=42)

        nx.draw(
            G,
            pos,
            with_labels=True,
            node_size=2200,
            font_size=8,
            arrows=True
        )

        edge_labels = nx.get_edge_attributes(G, 'label')

        nx.draw_networkx_edge_labels(
            G,
            pos,
            edge_labels=edge_labels,
            font_size=8
        )

        plt.title("Knowledge Graph Visualization")
        # 创建 result 文件夹
        os.makedirs("./result", exist_ok=True)
        # 保存图片
        plt.savefig("./result/knowledge_graph.png", dpi=300, bbox_inches='tight')
        print("知识图谱图片已保存到 ./result/knowledge_graph.png")


def graph_rag_qa(
    question,
    kg_retriever,
    vector_retriever,
    llm_model
):

    entities, relationships = kg_retriever.query2entity_relation(
        llm_model=llm_model,
        input_text=question,
        entity_type="组织、人物、产品、技术"
    )

    kg_info = []

    for e in entities:
        info = kg_retriever.query_neo4j_by_entity(
            entity_name=e["entity_name"]
        )
        kg_info.extend(info)

    rag_docs = vector_retriever.search(
        question,
        top_k=3
    )

    rag_context = "\n".join(rag_docs)

    answer = kg_retriever.generate_answer(
        llm_model=llm_model,
        question=question,
        entity_name=entities[0]["entity_name"] if entities else "未知实体",
        kg_info=kg_info,
        rag_context=rag_context
    )

    if kg_info:
        kg_context = "\n".join(
            [
                f"{item['source_name']} --[{item['relationship_desc']}]--> {item['target_name']}"
                for item in kg_info
            ]
        )
    else:
        kg_context = "未检索到知识图谱信息"

    return answer, kg_context, rag_context

        

# 使用示例
if __name__ == "__main__":
    # 1. 初始化知识图谱检索器（已自动连接 Kùzu）和rag检索器
    kg_retriever = KnowledgeGraphRetriever()
    vector_retriever = VectorRetriever()

    # 2. 定义问题和加载LLM模型
    query = "支付宝是谁运营的"
    #query = "谁开发了ChatGPT？"
    llm_model = build_model(mode="ollama")

    # 3. 从问题中提取实体和关系
    entities, relationships = kg_retriever.query2entity_relation(
        llm_model=llm_model,
        input_text=query,
        entity_type="组织、人物、产品、技术、平台、模型、公司"
    )

    # 4. 基于核心实体查询知识图谱
    kg_retriever_info = []
    for i, e in enumerate(entities):
        target_entity = e['entity_name']
        e_info = kg_retriever.query_neo4j_by_entity(
            entity_name=target_entity,
            max_depth=1
        )
        print('第{}个实体：{}，检索内容：{}'.format(i+1, target_entity, e_info))
        kg_retriever_info.append(e_info)

    # 5.rag查询
    rag_context = kg_retriever.retrieve_rag_context(
        vector_retriever,
        query,
        top_k=3
    )

    print("\n===== RAG结果 =====")
    print(rag_context)


    # 6. 生成回答
    answer = kg_retriever.generate_answer(
        llm_model=llm_model,
        question=query,
        entity_name=target_entity,
        kg_info=kg_retriever_info,
        rag_context=rag_context
    )

    print("\n=== 生成的回答 ===")
    print(answer)
    # 6. 图谱可视化
    kg_retriever.visualize_graph()