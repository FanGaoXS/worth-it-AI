from abc import ABC, abstractmethod
from typing import Optional

from psycopg_pool import AsyncConnectionPool

from domain.user import UserProfile
from environment.environment import Env


class Storage(ABC):
    """用户数据存储接口"""

    @abstractmethod
    async def save_profile(self, profile: UserProfile):
        """保存或更新用户画像"""
        pass

    @abstractmethod
    async def get_profile(self, user_id: str) -> UserProfile:
        """获取用户画像，不存在则返回 None"""
        pass


class PostgresStorage(Storage):
    _pool: AsyncConnectionPool

    def __init__(self, env: Env, pool: AsyncConnectionPool):
        self._pool = pool

    async def setup(self) -> None:
        """私有的建表逻辑，仅供内部或工厂函数初始化时使用"""
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute("""
                    CREATE TABLE IF NOT EXISTS user_profiles (
                        user_id VARCHAR(255) PRIMARY KEY,
                        consumption_level VARCHAR(255) NOT NULL,
                        core_concern VARCHAR(255) NOT NULL,
                        role_identity VARCHAR(255) NOT NULL
                    );
                """)
                print("🚀 [PostgresStorage] 数据库表校验与初始化成功。")

    async def save_profile(self, profile: UserProfile):
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute("""
                    INSERT INTO user_profiles (user_id, consumption_level, core_concern, role_identity)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (user_id) DO UPDATE SET
                        consumption_level = EXCLUDED.consumption_level,
                        core_concern = EXCLUDED.core_concern,
                        role_identity = EXCLUDED.role_identity;
                """, (
                    profile.user_id,  # 🟢 点号自动提示，拒绝拼写错误
                    profile.consumption_level,
                    profile.core_concern,
                    profile.role_identity
                ))

    async def get_profile(self, user_id: str) -> Optional[UserProfile]:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT user_id, consumption_level, core_concern, role_identity
                    FROM user_profiles WHERE user_id = %s;
                    """,
                    (user_id,)
                )

                row = await cur.fetchone()
                if not row:
                    return None

                # 🟢 将数据库元组（Tuple）优雅地实例化为强类型对象
                return UserProfile(
                    user_id=row["user_id"],
                    role_identity=row["role_identity"],
                    consumption_level=row["consumption_level"],
                    core_concern=row["core_concern"],
                )


async def new(
        env: Env,
        pool: AsyncConnectionPool,
) -> Storage:
    storage = PostgresStorage(env, pool)
    await storage.setup()
    return storage
