"""Qdrant：混合向量索引集合与语义缓存集合的管理（SPEC §1.4 / §4）。

集合：
- errata_children : 子块混合索引
    * dense  : 稠密向量 (维度 = EMBEDDING_DIM, Cosine)
    * sparse : 稀疏向量 (modifier=IDF，由 Qdrant 服务端计算 IDF，配合客户端 TF 权重构成 BM25)
    * payload 索引: chip_model(租户级硬隔离) / doc_id / parent_id / module / errata_id
- query_cache     : 双重校验语义缓存
    * dense  : 查询向量 (维度 = EMBEDDING_DIM, Cosine)
    * payload 索引: chip_model / created_at(unix 秒, 用于 TTL 清理)

注意：本模块文件名与第三方包 qdrant_client 同名，请始终以 `src.db.qdrant_client`
方式导入，切勿把 src/db 目录加入 sys.path。
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from typing import Any, Optional, Union

from qdrant_client import AsyncQdrantClient, models

from src.config import get_settings

# 命名向量键：后续入库 / 检索模块统一引用这些常量
DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"

PayloadIndexSchema = Union[models.PayloadSchemaType, models.KeywordIndexParams]

CHILDREN_PAYLOAD_INDEXES: dict[str, PayloadIndexSchema] = {
    # chip_model 是检索阶段的硬隔离过滤键，声明为 tenant 索引以按芯片型号组织存储
    "chip_model": models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD, is_tenant=True),
    "doc_id": models.PayloadSchemaType.KEYWORD,
    "parent_id": models.PayloadSchemaType.KEYWORD,  # 块级增量：按 parent_id 精确删除子块
    "module": models.PayloadSchemaType.KEYWORD,
    "errata_id": models.PayloadSchemaType.KEYWORD,
}

CACHE_PAYLOAD_INDEXES: dict[str, PayloadIndexSchema] = {
    "chip_model": models.PayloadSchemaType.KEYWORD,  # 缓存双重校验 + 按芯片失效
    "created_at": models.PayloadSchemaType.INTEGER,  # unix 秒，TTL 过期清理
}


class CollectionSchemaMismatch(RuntimeError):
    """已存在集合的向量结构与当前配置不一致（如 EMBEDDING_DIM 被修改）。"""


# =============================================================================
# 客户端
# =============================================================================
@lru_cache(maxsize=1)
def get_qdrant_client() -> AsyncQdrantClient:
    s = get_settings()
    return AsyncQdrantClient(host=s.qdrant_host, port=s.qdrant_port, timeout=s.qdrant_timeout)


async def close_qdrant_client() -> None:
    if get_qdrant_client.cache_info().currsize:
        await get_qdrant_client().close()
        get_qdrant_client.cache_clear()


async def check_qdrant_connection() -> str:
    """连通性检查，返回 Qdrant 服务端版本号。"""
    client = get_qdrant_client()
    await client.get_collections()
    info_fn = getattr(client, "info", None)
    if info_fn is not None:
        info = await info_fn()
        return str(getattr(info, "version", "unknown"))
    return "unknown"


# =============================================================================
# 集合定义
# =============================================================================
def _dense_params() -> models.VectorParams:
    return models.VectorParams(
        size=get_settings().embedding_dim,
        distance=models.Distance.COSINE,
    )


def _children_spec() -> dict[str, Any]:
    return {
        "vectors_config": {DENSE_VECTOR_NAME: _dense_params()},
        "sparse_vectors_config": {
            SPARSE_VECTOR_NAME: models.SparseVectorParams(
                index=models.SparseIndexParams(on_disk=False),
                modifier=models.Modifier.IDF,
            )
        },
    }


def _cache_spec() -> dict[str, Any]:
    return {"vectors_config": {DENSE_VECTOR_NAME: _dense_params()}}


# =============================================================================
# 创建 / 校验
# =============================================================================
async def _ensure_payload_indexes(
    client: AsyncQdrantClient, name: str, indexes: dict[str, PayloadIndexSchema]
) -> None:
    info = await client.get_collection(name)
    existing = set((info.payload_schema or {}).keys())
    for field, schema in indexes.items():
        if field not in existing:
            await client.create_payload_index(
                collection_name=name, field_name=field, field_schema=schema, wait=True
            )


def _validate_vectors(name: str, info: models.CollectionInfo, expect_sparse: bool) -> None:
    dim = get_settings().embedding_dim
    vectors = info.config.params.vectors
    if not isinstance(vectors, dict) or DENSE_VECTOR_NAME not in vectors:
        raise CollectionSchemaMismatch(f"集合 {name} 缺少命名稠密向量 '{DENSE_VECTOR_NAME}'")
    dense = vectors[DENSE_VECTOR_NAME]
    if dense.size != dim or dense.distance != models.Distance.COSINE:
        raise CollectionSchemaMismatch(
            f"集合 {name} 稠密向量为 size={dense.size}/{dense.distance}，"
            f"与当前配置 EMBEDDING_DIM={dim}/Cosine 不一致；请使用 init_db.py --reset 重建"
        )
    if expect_sparse:
        sparse = info.config.params.sparse_vectors or {}
        if SPARSE_VECTOR_NAME not in sparse:
            raise CollectionSchemaMismatch(f"集合 {name} 缺少稀疏向量 '{SPARSE_VECTOR_NAME}'")


async def _ensure_collection(
    client: AsyncQdrantClient,
    name: str,
    spec: dict[str, Any],
    indexes: dict[str, PayloadIndexSchema],
    recreate: bool,
) -> bool:
    """确保集合存在且结构正确；返回本次是否新建。"""
    exists = await client.collection_exists(name)
    if exists and recreate:
        await client.delete_collection(name)
        exists = False

    created = False
    if not exists:
        await client.create_collection(collection_name=name, **spec)
        created = True

    _validate_vectors(name, await client.get_collection(name), "sparse_vectors_config" in spec)
    await _ensure_payload_indexes(client, name, indexes)
    return created


async def ensure_children_collection(recreate: bool = False) -> bool:
    s = get_settings()
    return await _ensure_collection(
        get_qdrant_client(), s.qdrant_children_collection, _children_spec(),
        CHILDREN_PAYLOAD_INDEXES, recreate,
    )


async def ensure_cache_collection(recreate: bool = False) -> bool:
    s = get_settings()
    return await _ensure_collection(
        get_qdrant_client(), s.qdrant_cache_collection, _cache_spec(),
        CACHE_PAYLOAD_INDEXES, recreate,
    )


async def init_qdrant(recreate: bool = False) -> dict[str, bool]:
    """创建 errata_children 与 query_cache 两个集合（幂等）。返回 {集合名: 是否新建}。"""
    s = get_settings()
    return {
        s.qdrant_children_collection: await ensure_children_collection(recreate),
        s.qdrant_cache_collection: await ensure_cache_collection(recreate),
    }


# =============================================================================
# 子块写入 / 精确删除（块级增量同步使用）
# =============================================================================
def _match_any(key: str, values: Sequence[str]) -> models.Filter:
    return models.Filter(must=[models.FieldCondition(key=key, match=models.MatchAny(any=list(values)))])


async def upsert_children(points: Sequence[models.PointStruct], batch_size: int = 64) -> int:
    """批量写入子块（point id 为确定性 uuid5，重复写入即幂等覆盖）。返回写入点数。"""
    client, name = get_qdrant_client(), get_settings().qdrant_children_collection
    for i in range(0, len(points), batch_size):
        await client.upsert(name, points=list(points[i:i + batch_size]), wait=True)
    return len(points)


async def delete_children_by_parent_ids(parent_ids: Sequence[str]) -> None:
    """按 parent_id 精确删除子块（父块修改 / 删除时调用）。"""
    if parent_ids:
        await get_qdrant_client().delete(
            get_settings().qdrant_children_collection,
            points_selector=models.FilterSelector(filter=_match_any("parent_id", parent_ids)),
            wait=True,
        )


async def delete_children_by_doc_id(doc_id: str) -> None:
    """删除整份文档的全部子块（Markdown 文件被移除时调用）。"""
    await get_qdrant_client().delete(
        get_settings().qdrant_children_collection,
        points_selector=models.FilterSelector(filter=_match_any("doc_id", [doc_id])),
        wait=True,
    )


async def set_children_payload(parent_id: str, payload: dict[str, Any]) -> None:
    """仅更新子块元数据（如页码漂移），不触发向量重算。"""
    await get_qdrant_client().set_payload(
        get_settings().qdrant_children_collection,
        payload=payload,
        points=models.FilterSelector(filter=_match_any("parent_id", [parent_id])),
        wait=True,
    )


async def invalidate_cache_for_chips(chip_models: Sequence[str]) -> None:
    """清理指定芯片的语义缓存（该芯片勘误内容发生变化后，旧答案不再可信）。"""
    if chip_models:
        await get_qdrant_client().delete(
            get_settings().qdrant_cache_collection,
            points_selector=models.FilterSelector(filter=_match_any("chip_model", chip_models)),
            wait=True,
        )


# =============================================================================
# 语义缓存集合 query_cache（在线问答使用）
# =============================================================================
async def search_cache(vector: list[float], chips: Sequence[str], min_created_at: int,
                       score_threshold: float, limit: int = 3) -> list[models.ScoredPoint]:
    """向量近邻检索缓存：按 chip_model 预过滤 + TTL 过滤 + 相似度阈值。"""
    flt = models.Filter(must=[
        models.FieldCondition(key="chip_model", match=models.MatchAny(any=list(chips))),
        models.FieldCondition(key="created_at", range=models.Range(gte=min_created_at)),
    ])
    res = await get_qdrant_client().query_points(
        get_settings().qdrant_cache_collection, query=vector, using=DENSE_VECTOR_NAME, query_filter=flt,
        limit=limit, score_threshold=score_threshold, with_payload=True,
    )
    return list(res.points)


async def upsert_cache_point(point_id: str, vector: list[float], payload: dict[str, Any]) -> None:
    await get_qdrant_client().upsert(
        get_settings().qdrant_cache_collection, wait=True,
        points=[models.PointStruct(id=point_id, vector={DENSE_VECTOR_NAME: vector}, payload=payload)],
    )


async def cache_points_exist(point_ids: Sequence[str]) -> set[str]:
    if not point_ids:
        return set()
    recs = await get_qdrant_client().retrieve(get_settings().qdrant_cache_collection, ids=list(point_ids),
                                              with_payload=False, with_vectors=False)
    return {str(r.id) for r in recs}


async def delete_cache(chips: Optional[Sequence[str]] = None, created_before: Optional[int] = None) -> None:
    """清理语义缓存：全部 / 指定芯片 / 过期条目。"""
    must: list[models.Condition] = []
    if chips:
        must.append(models.FieldCondition(key="chip_model", match=models.MatchAny(any=list(chips))))
    if created_before is not None:
        must.append(models.FieldCondition(key="created_at", range=models.Range(lt=created_before)))
    await get_qdrant_client().delete(
        get_settings().qdrant_cache_collection,
        points_selector=models.FilterSelector(filter=models.Filter(must=must)),
        wait=True,
    )


async def count_points(collection: str, query_filter: Optional[models.Filter] = None) -> int:
    result = await get_qdrant_client().count(collection, count_filter=query_filter, exact=True)
    return int(result.count)


async def describe_collection(name: str) -> dict[str, Any]:
    """集合结构摘要：向量配置、payload 索引、点数与状态。"""
    info = await get_qdrant_client().get_collection(name)
    vectors = info.config.params.vectors if isinstance(info.config.params.vectors, dict) else {}
    sparse = info.config.params.sparse_vectors or {}
    return {
        "status": str(getattr(info.status, "value", info.status)),
        "points_count": info.points_count,
        "dense": {
            k: {"size": v.size, "distance": str(getattr(v.distance, "value", v.distance))}
            for k, v in vectors.items()
        },
        "sparse": {
            k: {"modifier": str(getattr(v.modifier, "value", v.modifier))} for k, v in sparse.items()
        },
        "payload_indexes": {
            k: str(getattr(v.data_type, "value", v.data_type))
            for k, v in (info.payload_schema or {}).items()
        },
    }
