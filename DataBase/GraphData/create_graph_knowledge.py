import kuzu
import json
from pathlib import Path
from DataBase.config import TUPLE_DELIMITER, RECORD_DELIMITER, COMPLETION_DELIMITER, kuzu_db_path

# ------------------ 原始测试数据（保持不变）------------------
raw_data = ['''
(entity{tuple_delimiter}费鲁扎巴德{tuple_delimiter}地理{tuple_delimiter}费鲁扎巴德将奥雷利亚人作为人质扣押)  
{record_delimiter}  
(entity{tuple_delimiter}奥雷利亚{tuple_delimiter}地理{tuple_delimiter}寻求释放人质的国家)  
{record_delimiter}  
(entity{tuple_delimiter}昆塔拉{tuple_delimiter}地理{tuple_delimiter}这里是我修改的内容，第二次修改)  
{record_delimiter}  
{record_delimiter}  
(entity{tuple_delimiter}蒂鲁齐亚{tuple_delimiter}地理{tuple_delimiter}费鲁扎巴德的首都，奥雷利亚人被关押的地方)  
{record_delimiter}  
(entity{tuple_delimiter}克罗哈拉{tuple_delimiter}地理{tuple_delimiter}昆塔拉的首都城市)  
{record_delimiter}  
(entity{tuple_delimiter}卡申{tuple_delimiter}地理{tuple_delimiter}奥雷利亚的首都城市)  
{record_delimiter}  
(entity{tuple_delimiter}萨缪尔·纳马拉{tuple_delimiter}人物{tuple_delimiter}曾在蒂鲁齐亚的阿尔哈米亚监狱服刑的奥雷利亚人)  
{record_delimiter}  
(entity{tuple_delimiter}阿尔哈米亚监狱{tuple_delimiter}地理{tuple_delimiter}位于蒂鲁齐亚的监狱)  
{record_delimiter}  
(entity{tuple_delimiter}杜尔克·巴塔格拉尼{tuple_delimiter}人物{tuple_delimiter}曾被扣为人质的奥雷利亚记者)  
{record_delimiter}  
(entity{tuple_delimiter}梅吉·塔兹巴{tuple_delimiter}人物{tuple_delimiter}布拉蒂纳斯国民和曾被扣为人质的环保主义者)  
{record_delimiter}  
(relationship{tuple_delimiter}费鲁扎巴德{tuple_delimiter}奥雷利亚{tuple_delimiter}费鲁扎巴德与奥雷利亚进行了人质交换谈判{tuple_delimiter}0.2)  
{record_delimiter}  
(relationship{tuple_delimiter}昆塔拉{tuple_delimiter}奥雷利亚{tuple_delimiter}昆塔拉促成了费鲁扎巴德和奥雷利亚之间的人质交换{tuple_delimiter}0.2)  
{record_delimiter}  
(relationship{tuple_delimiter}昆塔拉{tuple_delimiter}费鲁扎巴德{tuple_delimiter}昆塔拉促成了费鲁扎巴德和奥雷利亚之间的人质交换{tuple_delimiter}0.2)  
{record_delimiter}  
(relationship{tuple_delimiter}萨缪尔·纳马拉{tuple_delimiter}阿尔哈米亚监狱{tuple_delimiter}萨缪尔·纳马拉是阿尔哈米亚监狱的囚犯{tuple_delimiter}0.8)  
{record_delimiter}  
(relationship{tuple_delimiter}萨缪尔·纳马拉{tuple_delimiter}梅吉·塔兹巴{tuple_delimiter}萨缪尔·纳马拉和梅吉·塔兹巴在同一次人质释放中被交换{tuple_delimiter}0.2)  
{record_delimiter}  
(relationship{tuple_delimiter}萨缪尔·纳马拉{tuple_delimiter}杜尔克·巴塔格拉尼{tuple_delimiter}萨缪尔·纳马拉和杜尔克·巴塔格拉尼在同一次人质释放中被交换{tuple_delimiter}0.2)  
{record_delimiter}  
(relationship{tuple_delimiter}梅吉·塔兹巴{tuple_delimiter}杜尔克·巴塔格拉尼{tuple_delimiter}梅吉·塔兹巴和杜尔克·巴塔格拉尼在同一次人质释放中被交换{tuple_delimiter}0.2)  
{record_delimiter}  
(relationship{tuple_delimiter}萨缪尔·纳马拉{tuple_delimiter}费鲁扎巴德{tuple_delimiter}萨缪尔·纳马拉是费鲁扎巴德的人质{tuple_delimiter}0.2)  
{record_delimiter}  
(relationship{tuple_delimiter}梅吉·塔兹巴{tuple_delimiter}费鲁扎巴德{tuple_delimiter}梅吉·塔兹巴是费鲁扎巴德的人质{tuple_delimiter}0.2)  
{record_delimiter}  
(relationship{tuple_delimiter}杜尔克·巴塔格拉尼{tuple_delimiter}费鲁扎巴德{tuple_delimiter}杜尔克·巴塔格拉尼是费鲁扎巴德的人质{tuple_delimiter}0.2)  
{completion_delimiter}
'''.format(tuple_delimiter=TUPLE_DELIMITER, record_delimiter=RECORD_DELIMITER, completion_delimiter=COMPLETION_DELIMITER),
'''
(entity{tuple_delimiter}TECHGLOBAL{tuple_delimiter}组织{tuple_delimiter}TechGlobal 是目前在环球交易所上市的一只股票，它为85%的高端智能手机提供动力)
{record_delimiter}
(entity{tuple_delimiter}VISION HOLDINGS{tuple_delimiter}组织{tuple_delimiter}Vision Holdings 是一家之前拥有 TechGlobal 的公司)
{record_delimiter}
(relationship{tuple_delimiter}TECHGLOBAL{tuple_delimiter}VISION HOLDINGS{tuple_delimiter}Vision Holdings 从2014年至今曾拥有 TechGlobal{tuple_delimiter}0.5)
{completion_delimiter}
'''.format(tuple_delimiter=TUPLE_DELIMITER, record_delimiter=RECORD_DELIMITER, completion_delimiter=COMPLETION_DELIMITER)
]


# ------------------ 三元组解析器（保持不变）------------------
class TripleDataParser:
    def __init__(self, tuple_delimiter, record_delimiter, completion_delimiter):
        self.completion_delimiter = completion_delimiter
        self.record_delimiter = record_delimiter
        self.tuple_delimiter = tuple_delimiter
        self.batch_count = 0
        self._buffer = []
        self.fail_records = []

    def parse_data(self, data_lst):
        entities = []
        relationships = []
        for item in data_lst:
            metadata = {f"entity_{k}": v for k, v in item.items() if k != "graph_text"}
            raw_text = item["graph_text"].replace(self.completion_delimiter, "")
            records = filter(None, (r.strip() for r in raw_text.split(self.record_delimiter)))
            for record in records:
                content = record.strip()[1:-1] if record.strip().startswith('(') else record.strip()
                parts = [
                    p.strip().replace("###", "")
                    for p in content.split(self.tuple_delimiter)
                ]
                if not parts:
                    continue
                prefix = parts[0].strip().lower()
                if prefix == "entity":
                    try:
                        entity = {
                            "entity_name": parts[1],
                            "entity_type": parts[2],
                            "entity_description": parts[3],
                            **metadata
                        }
                        entities.append(entity)
                    except:
                        self.fail_records.append(parts)
                        print("{}-->写入实体失败！".format(parts))
                elif prefix == "relationship":
                    try:
                        relationship = {
                            "source_entity": parts[1],
                            "target_entity": parts[2],
                            "relationship_description": parts[3],
                            "relationship_strength": float(json.loads(parts[4]))
                        }
                        relationships.append(relationship)
                    except:
                        self.fail_records.append(parts)
                        print("{}-->写入关系失败！".format(parts))
        return entities, relationships

    def batch_parse_data(self, item, batch=4):
        self._buffer.append(item)
        if len(self._buffer) >= batch:
            entities, relationships = self.parse_data(self._buffer)
            self._buffer = []
            self.batch_count += 1
            return entities, relationships
        return None, None

    def flush(self):
        if self._buffer:
            entities, relationships = self.parse_data(self._buffer)
            self._buffer = []
            self.batch_count += 1
            return entities, relationships
        return None, None

    def check_failed_extract(self):
        if self.fail_records:
            print("部分未写入，其记录如下：\n")
            print(self.fail_records)
        else:
            print('全部写入，提取成功！')


# ------------------ Kùzu 图谱操作类（替代 Neo4jGraphData）------------------
class KuzuGraph:
    def __init__(self, db_path: str):
        self.db_path = Path(db_path)
        self.db = kuzu.Database(str(self.db_path))
        self.conn = kuzu.Connection(self.db)
        self._create_schema()

    def _create_schema(self):
        """创建节点表和关系表（如果不存在）"""
        # 节点表：Entity，主键 name
        self.conn.execute("""
            CREATE NODE TABLE IF NOT EXISTS Entity(
                name STRING,
                type STRING,
                description STRING,
                PRIMARY KEY (name)
            )
        """)
        # 关系表：RELATION，从 Entity 到 Entity，额外属性 relationship 和 strength
        self.conn.execute("""
            CREATE REL TABLE IF NOT EXISTS RELATION(
                FROM Entity TO Entity,
                relationship STRING,
                strength DOUBLE
            )
        """)

    def write_entities_and_relationships(self, entities=None, relationships=None):
        """写入实体和关系，与原来方法保持兼容"""
        if entities is not None and len(entities) > 0:
            self._write_entities(entities)
        if relationships is not None and len(relationships) > 0:
            self._write_relationships(relationships)
        if entities or relationships:
            print("✅ 实体和关系已成功写入 Kùzu")

    def _write_entities(self, entities):
        """批量写入实体，使用 MERGE 避免重复"""
        for e in entities:
            name = e["entity_name"]
            etype = e.get("entity_type", "")
            desc = e.get("entity_description", "")
            # 转义单引号，避免 Cypher 语法错误
            safe_name = name.replace("'", "\\'")
            safe_type = etype.replace("'", "\\'")
            safe_desc = desc.replace("'", "\\'")
            # 使用 MERGE，若已存在则不更新（可根据需要改为 ON MATCH SET）
            self.conn.execute(
                f"""
                MERGE (n:Entity {{name: '{safe_name}'}})
                ON CREATE SET n.type = '{safe_type}', n.description = '{safe_desc}'
                """
            )

    def _write_relationships(self, relationships):
        """写入关系，确保头尾实体存在后 MERGE 关系"""
        for r in relationships:
            src = r["source_entity"].replace("'", "\\'")
            tgt = r["target_entity"].replace("'", "\\'")
            rel_desc = r["relationship_description"].replace("'", "\\'")
            strength = r.get("relationship_strength", 1.0)
            # 确保实体存在（如果之前未创建，则建空节点）
            self.conn.execute(f"MERGE (a:Entity {{name: '{src}'}})")
            self.conn.execute(f"MERGE (b:Entity {{name: '{tgt}'}})")
            self.conn.execute(
                f"""
                MATCH (a:Entity {{name: '{src}'}}), (b:Entity {{name: '{tgt}'}})
                MERGE (a)-[r:RELATION {{relationship: '{rel_desc}'}}]->(b)
                SET r.strength = {strength}
                """
            )

    def close(self):
        """Kùzu 嵌入式数据库无需手动关闭连接，但保留接口以便兼容"""
        pass


# ------------------ 构建测试入口（修改后）------------------
def write_graph(batch=4):
    dataparse = TripleDataParser(TUPLE_DELIMITER, RECORD_DELIMITER, COMPLETION_DELIMITER)
    # 使用 Kùzu 替换 Neo4j
    graph = KuzuGraph(kuzu_db_path)

    data_demo = [
        {"graph_text": raw_data[0], "page": "20", "import": "增加"},
        {"graph_text": raw_data[1], "page": "20"},
    ]

    for extract_graph_text in data_demo:
        entities, relationships = dataparse.batch_parse_data(extract_graph_text, batch=batch)
        graph.write_entities_and_relationships(entities, relationships)

    # 处理缓冲区剩余数据
    if dataparse._buffer:
        entities, relationships = dataparse.flush()
        graph.write_entities_and_relationships(entities, relationships)

    graph.close()


if __name__ == "__main__":
    write_graph(batch=4)