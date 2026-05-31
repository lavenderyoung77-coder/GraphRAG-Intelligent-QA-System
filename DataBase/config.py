TUPLE_DELIMITER, RECORD_DELIMITER, COMPLETION_DELIMITER = "##;", "###;", "<|COMPLETE|>"

default_graph_config = {
    "entity_types": "组织、人物、日期",
    "tuple_delimiter": TUPLE_DELIMITER,
    "record_delimiter": RECORD_DELIMITER,
    "completion_delimiter": COMPLETION_DELIMITER,
    "input_text": ""
}

# ===== 用 Kùzu 替代 Neo4j =====
# 原 neo4j_config 可以删除或注释掉
# neo4j_config = {
#     'uri': "neo4j://192.168.10.22:18802",
#     'user': "neo4j",
#     'password': "neo4jrag",
#     'database': "neo4j"
# }

# 新增 Kùzu 数据库路径（会在项目根目录生成 kuzu_db 文件夹）
kuzu_db_path = "./kuzu_db"