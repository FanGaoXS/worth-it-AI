from abc import ABC

from asyncpg import DuplicateTableError
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_postgres import PGVectorStore, PGEngine
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy.exc import ProgrammingError
from sqlalchemy.ext.asyncio import create_async_engine

from environment.environment import Env
from logger.logger import Logger


class Retriever(ABC):

    async def save_documents(self, raw_text: str, metadata: dict = None) -> int:
        pass

    async def search_documents(self, query: str, top_k: int = 3) -> list[Document]:
        pass

    def as_retriever(self, top_k: int = 3) -> VectorStoreRetriever:
        pass


class PostgresRetriever(Retriever):
    _vector_store: PGVectorStore
    _text_splitter: RecursiveCharacterTextSplitter
    _distance_threshold: float

    def __init__(self, env: Env, vector_store: PGVectorStore):
        self._vector_store = vector_store
        self._text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
        )
        self._distance_threshold = env.embd_distance_threshold

    async def save_documents(self, raw_text: str, metadata: dict = None) -> int:
        """
        核心写入方法：简单的切片，直接一句话写入 DB
        """
        if not raw_text or not raw_text.strip():
            return 0

        # 1. 切碎文本
        chunks = self._text_splitter.split_text(raw_text)
        if not chunks:
            return 0

        # 2. 包装为标准的 Document（安全地进行元数据浅拷贝）
        base_meta = metadata or {}
        documents = []
        for i, chunk in enumerate(chunks):
            chunk_meta = base_meta.copy()
            chunk_meta["chunk_index"] = i
            documents.append(Document(page_content=chunk, metadata=chunk_meta))

        try:
            await self._vector_store.aadd_documents(documents)

            return len(documents)

        except Exception as e:
            raise e

    async def search_documents(self, query: str, top_k: int = 3) -> list[Document]:
        docs_with_scores = await self._vector_store.asimilarity_search_with_score(query, k=top_k)

        valid_docs = []
        for doc, distance in docs_with_scores:
            # 🟢 工业级硬截断：余弦距离越小越好。
            # 0.4 是一个很好的初始黄金阈值，你可以根据测试 case 调整（如 0.35 或 0.45）
            if distance < self._distance_threshold:
                valid_docs.append(doc)

        return valid_docs

    def as_retriever(self, top_k: int = 3) -> VectorStoreRetriever:
        """
        向外暴露标准的 LangChain Retriever 对象。
        适用于需要直接对接 LangChain 链或 LangGraph 组件的场景。
        """
        return self._vector_store.as_retriever(search_kwargs={"k": top_k})


async def new(
        env: Env,
        embeddings: Embeddings,
        logger: Logger,
) -> Retriever:
    table_name = "knowledge_vectors"
    dsn = env.dsn.replace("postgres://", "postgresql+asyncpg://").replace("sslmode=disable", "")
    engine = create_async_engine(
        dsn,
        pool_size=10,
        max_overflow=5
    )
    pg_engine = PGEngine.from_engine(engine)
    try:
        await pg_engine.ainit_vectorstore_table(
            table_name=table_name,
            vector_size=1024,
        )
    except (ProgrammingError, DuplicateTableError) as e:
        if "already exists" in str(e):
            logger.info(f"vector store: {table_name} already exists, do nothing")
        else:
            raise e
    vector_store = await PGVectorStore.create(
        engine=pg_engine,
        table_name=table_name,
        embedding_service=embeddings,
    )
    return PostgresRetriever(
        env=env,
        vector_store=vector_store,
    )
