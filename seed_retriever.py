import asyncio

from environment.environment import get as get_env
from llm.embedding import new as new_embedding
from logger.logger import new as new_logger
from storage.retriever import new as new_retriever

test_data_packages = [
    {
        "raw_text": (
            "2026款极氪001全面升级了智能驾驶全栈自研算法，配备双激光雷达与双英伟达Orin-X高算力芯片，"
            "支持全场景城市NZP领航辅助。重点攻克了高架匝道汇入、无保护左转与强行变道博弈等核心痛点，"
            "但在雨雪恶劣天气下，感知融合层偶现零星的幽灵刹车与偶发性的车道线丢失，智驾依然需要人类司机随时接管。"
        ),
        "metadata": {
            "source": "zeekr_001_ev_review_2026",
            "category": "automotive_tech",
            "author": "automotive_geek",
            "target_table": "knowledge_vectors"
        }
    },
    {
        "raw_text": (
            "在现代微服务架构中，Redis集群常作为分布式锁（Distributed Lock）的核心中间件。"
            "当多个Pod节点同时争抢同一个库存单元（SKU）时，系统会执行 SETNX 抢占式加锁指令并设置合理的过期时间（TTL）。"
            "为防止由于网络抖动引发的锁提前过期引发超卖，通常需要引入‘红锁（Redlock）’算法或异步守护线程（看门狗机制）进行锁续期。"
            "此举能在大促高并发秒杀场景下，有效规避单点故障、死锁以及缓存击穿等高危系统风险。"
        ),
        "metadata": {
            "source": "redis_high_concurrency_handbook",
            "category": "backend_system_infrastructure",
            "author": "backend_system_guard",
            "target_table": "knowledge_vectors"
        }
    },
    {
        "raw_text": (
            "家庭自制正宗广式生滚牛肉粥，关键在于牛肉的码味和底粥的熬制。选用新鲜牛里脊肉，切薄片后"
            "加入少许生抽、花生油、白胡椒粉以及少许生粉抓匀锁水，腌制15分钟。大米需提前用油盐搅拌浸泡半小时，"
            "大火烧开后转小火慢熬直至米粒开花、粥体绵软。最后在关火前30秒，将腌好的牛肉片迅速散落滑入沸腾的粥底中，"
            "利用余温将其烫至刚断生即可，此时牛肉口感最滑嫩，出锅前撒上一把葱丝与生菜碎最为出彩。"
        ),
        "metadata": {
            "source": "guangdong_gourmet_recipe",
            "category": "lifestyle_cooking",
            "author": "foodie_chef",
            "target_table": "knowledge_vectors"
        }
    },
    {
        "raw_text": (
            "高复购率的零售商（如开市客Costco、山姆会员店）其核心护城河并非来自商品差价，而是基于‘付费会员制’带来的高黏性。"
            "通过精准控制SKU总量（通常保持在4000个左右），极大地提升了供应链的单一商品采购议价权，"
            "将综合毛利率压低至10%~14%之间，几乎仅能维持门店日常运营成本。企业的净利润几乎完全由每年收取的固定会员费支撑，"
            "这种独特的飞轮效应迫使商家必须持续输出高性价比的爆款商品以吸引用户续费。"
        ),
        "metadata": {
            "source": "retail_business_model_analysis",
            "category": "retail_inventory_and_membership",
            "author": "market_analyst",
            "target_table": "knowledge_vectors"
        }
    },
    {
        "raw_text": (
            "美联储在考虑是否降息或加息时，最核心的参考指标并非单一的GDP增长率，而是核心个人消费支出平减指数（Core PCE）。"
            "该指数剔除了波动剧烈的食品与能源价格，能更精准地反映美国长期的潜在通货膨胀趋势。"
            "如果 Core PCE 同比持续高于2%的警戒线，表明劳动力市场仍然过热，美联储为了防止经济硬着陆，"
            "倾向于维持长期的倒挂高利率政策（Higher for longer），这会在短期内对全球新兴市场的资本流动带来剧烈冲击。"
        ),
        "metadata": {
            "source": "macroeconomic_fed_report",
            "category": "finance_macroeconomics",
            "author": "financial_observer",
            "target_table": "knowledge_vectors"
        }
    }
]


async def seed_knowledge_base():
    ## init environment variables & logger
    env = get_env()
    logger = new_logger(env)

    ## init retriever
    embedding = new_embedding(env)
    retriever = await new_retriever(env, embedding, logger)

    success_count = 0
    for data in test_data_packages:
        count = await retriever.save_documents(
            raw_text=data["raw_text"],
            metadata=data["metadata"]
        )
        success_count += count
    print(f"🎉 成功批量灌入 {success_count} 条多维噪声数据！")


if __name__ == "__main__":
    asyncio.run(seed_knowledge_base())
