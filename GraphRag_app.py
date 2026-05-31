'''
此部分代码为web网页展示
'''
import gradio as gr

from Models.LLM_Models import build_model

from main_GraphRagRetriever import (
    KnowledgeGraphRetriever,
    graph_rag_qa
)

from main_vector_retriever import VectorRetriever


# ============================
# 初始化
# ============================

llm_model = build_model(mode="ollama")

kg_retriever = KnowledgeGraphRetriever()

vector_retriever = VectorRetriever()


# ============================
# 问答函数
# ============================

def answer_question(question):

    answer, kg_context, rag_context = graph_rag_qa(
        question=question,
        kg_retriever=kg_retriever,
        vector_retriever=vector_retriever,
        llm_model=llm_model
    )

    return (
        kg_context,
        rag_context,
        answer
    )


# ============================
# Gradio UI
# ============================

demo = gr.Interface(
    fn=answer_question,

    inputs=gr.Textbox(
        lines=2,
        label="请输入问题"
    ),

    outputs=[
        gr.Textbox(
            label="知识图谱检索结果"
        ),

        gr.Textbox(
            label="RAG检索结果"
        ),

        gr.Textbox(
            label="最终回答"
        )
    ],

    title="GraphRAG 智能问答系统",

    description="""
    基于：

    • Kùzu Knowledge Graph

    • FAISS Vector Database

    • BGE Embedding

    • Ollama Local LLM

    的知识增强问答系统
    """
)

demo.launch(share=True)