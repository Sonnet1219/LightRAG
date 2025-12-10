Phase 0 目标定义
输入

query: str

LightRAG 已构建的 document-KG

现有 embedding 能力（你已经有）

现有 text chunk 检索器（可复用）

输出

一组 top-K triples

每条 triple 附带分数与元数据

用于拼进现有 _build_query_context 的结构化 context

约束

不训练（MLP 暂时不做）

不改 KG 构建逻辑

最小侵入 LightRAG pipeline

添加可控开关，便于你做对照/消融

Phase 0 核心思想（工程化版本）

把 LightRAG 现有“KG 邻居拼接”改成：

Topic entities（从 query 抽并对齐到 KG）

Rough candidate pool（围绕 topic 2-hop/3-hop 收候选 triples）

Heuristic triple scorer

score_sem: query ↔ triple 文本的语义相似度

score_struct: triple 中 head/tail 距 topic 的有向 hop 近似

score = α*score_sem + β*score_struct

取 top-K triples → 作为 Subgraph-style evidence

你要加的代码模块（文件级规划）

建议新增 2 个文件 + 1 个小改动：

1) lightrag/retrievers/subgraph_triple_retriever.py

负责：

topic 获取

候选 triples 构造

调 scorer

输出 top-K

2) lightrag/scorers/heuristic_triple_scorer.py

负责：

语义分

结构分（简化 DDE）

融合策略

3) 在 Query 参数/配置里加开关（最小改动）

enable_subgraph_retriever: bool = False

subgraph_hops: int = 2

subgraph_top_k: int = 80

subgraph_alpha: float = 0.7

subgraph_beta: float = 0.3

关键数据结构设计
Triple 表示

用你现有 KG 的三元组结构（如果没有统一结构，建议统一成：

@dataclass
class Triple:
    h: str
    r: str
    t: str
    # 可选：triple_id / source_chunk_ids 等

评分输出
@dataclass
class ScoredTriple:
    triple: Triple
    score_sem: float
    score_struct: float
    score: float
    meta: dict  # e.g., {"d_h": 1, "d_t": 2, "topics": [...]}

实现步骤（可直接任务分解给 AI coder）
Step A：Topic entity 获取（复用现有能力）

目标：把 query 中实体对齐到 KG node。

A1. 复用你已有的实体抽取

如果 LightRAG 已有 extract_entities(query) 就直接复用

如果没有，用最简单的 LLM/规则版本先顶上

A2. 对齐到 KG

优先级：

exact match

case-insensitive

embedding 相似度 top-1 / top-3

失败就丢弃

输出：

topics: list[str]  # KG node labels


Phase 0 的质量高度依赖这个，但我们先不做增强，保持最小侵入。

Step B：构造 Rough Candidate Pool

目标：不评分全 KG，只在 topic 周围收候选。

B1. 实现一个 BFS 收集器

输入：topics, hops

输出：候选 triples 列表

伪代码：

def collect_candidate_triples(kg, topics, hops=2,
                              cap_nodes=2000,
                              cap_edges=5000):
    visited = set(topics)
    frontier = list(topics)
    all_triples = []

    for _ in range(hops):
        next_frontier = []
        for node in frontier:
            # 取出 node 的出边/入边 triples
            nbr_triples = kg.get_incident_triples(node)
            for tr in nbr_triples:
                all_triples.append(tr)

                # 记录邻居节点
                for v in (tr.h, tr.t):
                    if v not in visited and len(visited) < cap_nodes:
                        visited.add(v)
                        next_frontier.append(v)

            if len(all_triples) >= cap_edges:
                break

        frontier = next_frontier
        if not frontier or len(all_triples) >= cap_edges:
            break

    # 去重
    return dedup_triples(all_triples)

B2. 一定要加 cap

因为你的 KG 来自文档抽取，密度可能不稳定。

Step C：语义分 score_sem

目标：快速可用，缓存友好。

C1. triple 文本化
def triple_to_text(tr: Triple) -> str:
    return f"{tr.h} {tr.r} {tr.t}"

C2. embedding

q_emb = embed(query)

tr_emb = embed(triple_text)

优化建议（Phase 0 就能做）：

对候选 triples 的 embedding 做 LRU 缓存 或写入本地缓存文件
因为同一 KG 上会反复 query。

C3. 余弦分数
score_sem = cosine(q_emb, tr_emb)

Step D：结构分 score_struct（简化 DDE 精神）

目标：不实现论文 DDE，先用“有向 hop 距离”。

D1. 预计算/按需计算 topic → node 的最短 hop

实现一个轻量函数：

def min_directed_hop(kg, topics, node, max_hop=3):
    # 多源 BFS：从 topics 同时出发
    # 只沿有向边走
    # 找不到就返回 max_hop+1（或一个大值）

D2. 对三元组计算 d_h, d_t
d_h = min_directed_hop(kg, topics, tr.h, max_hop=hops)
d_t = min_directed_hop(kg, topics, tr.t, max_hop=hops)

D3. 结构分定义

最简单可用版本：

score_struct = - (d_h + d_t)


你也可以加一个“桥梁偏好（比较题特化）”但先不硬依赖路由器：

# 可选增强（Phase 0.5）
if len(topics) >= 2:
    # 如果某实体同时接近多个 topic，给 bonus
    bridge_bonus = check_bridge_like(tr, topics)
    score_struct += bridge_bonus

Step E：融合 + 取 Top-K
score = alpha * score_sem + beta * score_struct
top = select_top_k(scored_triples, k=subgraph_top_k)


默认：

alpha=0.7

beta=0.3

Step F：接入 LightRAG context builder（最小侵入）

你要做一个 if 开关：

def _build_query_context(..., param: QueryParam):
    chunk_ctx = build_text_context(...)

    if not param.enable_subgraph_retriever:
        kg_ctx = build_kg_context_original(...)
    else:
        triples = subgraph_retriever.retrieve(
            query,
            top_k=param.subgraph_top_k,
            hops=param.subgraph_hops,
            alpha=param.subgraph_alpha,
            beta=param.subgraph_beta,
        )
        kg_ctx = format_triples_for_prompt(triples)

    return merge(chunk_ctx, kg_ctx)

F1. triples prompt 格式（建议）

用紧凑的、LLM 易读的形式：

[KG Triples]
1) (h, r, t)  score=...
2) ...

你要补的最基础单测/脚本（为了你之后写论文）
Test 1：候选池不炸

给一个小 KG fixture

topics=1

hops=2

assert edges <= cap_edges

Test 2：结构分排序合理

构造一个 toy graph：

A → X → Y
A → Z

query topics = {A}

triple(A, r, X) 应该比 triple(Y, r, Q) 分高

Test 3：对比开关输出差异

你现在的 compare 测试脚本可以加：

enable_subgraph_retriever = True/False

只看 only_need_context=True
把两份 triples context dump 出来

一个贯穿式示例（从 query 到 top-K）
Toy KG

(A, influenced_by, X)

(B, influenced_by, X)

(X, member_of, Y)

(A, genre, G1)

(B, genre, G2)

(C, unrelated, D)

Query

“比较 A 和 B 的风格差异，并说明共同受谁影响？”

过程

topics = {A, B}

rough candidates（2-hop）
→ 会包含 A/B/X/Y/G1/G2 等相关边

semantic

“A influenced_by X” / “B influenced_by X” 与 query 高相似

structural

X 同时离 A 和 B 近

相关 triples 的 d_h + d_t 更小

top-K

桥梁证据自然靠前：

(A, influenced_by, X)

(B, influenced_by, X)

(X, member_of, Y)

(A, genre, G1)

(B, genre, G2)

这就是你要的 Phase 0 立竿见影提升点：
桥梁实体 X/关键机制边更容易被“结构 + 语义”共同顶上来。

性能与工程优化（Phase 0 就值得做）

embedding cache

triple_text → vector

query 只算一次

候选池缓存

topics + hops 的 rough candidates

若你的 KG 不变，这个可复用

并行计算 score_sem

候选 1k~5k tri 的相似度可以批量算

Phase 0 的 Done 标准（你可以用作验收清单）

 新增 enable_subgraph_retriever 开关

 不影响旧 pipeline（True/False 可切换）

 在你的 multi-hop/compare demo 上
context 的 triples 更集中、更像证据链

 cap 参数有效防止候选爆炸

 至少 3 个单测通过

 你的对照脚本能输出两套 context