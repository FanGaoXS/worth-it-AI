import asyncio

from environment.environment import get as get_env
from llm.embedding import new as new_embedding
from logger.logger import new as new_logger
from storage.retriever import new as new_retriever


async def seed_knowledge_base():
    ## init environment variables & logger
    env = get_env()
    logger = new_logger(env)

    ## init retriever
    embedding = new_embedding(env)
    retriever = await new_retriever(env, embedding, logger)

    # 3. 准备大段的业务原始文本（模拟长文或抓取到的网页内容：山姆会员与库存核心业务知识）
    raw_text = (
        "山姆会员系统采用严格的主副卡关联架构。主卡（Primary Card）拥有独立结算账户，"
        "当主卡升级为卓越会员（Executive Membership）后，副卡（Affiliate Card）在全网"
        "或线下门店的消费流水将自动合并计算至主卡的 2% 消费返利（Cashback）池中，但副卡自身无权提现。"
        "在多前置仓（Dark Store）与门店库存架构中，商品库存执行‘多级分布式锁机制’。"
        "当线上 App 用户下单冷链商品（如冰鲜牛肉）时，系统会优先锁定制冷区域对应的 local_stock 计数器，"
        "若单笔订单触发高并发减库存失败（扣减后为负数），系统将自动降级路由至‘同城备用仓’并触发异步库存调拨。"
        "此业务逻辑旨在防止多终端高并发抢购时导致的物理库存超卖与冷链履约超时。"
    )

    # 4. 准备这篇长文的通用元数据（Sam's Club 业务元数据）
    metadata = {
        "source": "sams_club_architecture_manual_2026",
        "category": "retail_inventory_and_membership",
        "author": "backend_system_guard",
        "target_table": "knowledge_vectors"
    }

    # 5. 调用你写好的核心写入方法
    total_chunks = await retriever.save_documents(
        raw_text=raw_text,
        metadata=metadata
    )

    logger.info(f"🏁 灌注流水线结束。生成的 UUID 列表: {total_chunks}")


if __name__ == "__main__":
    asyncio.run(seed_knowledge_base())
