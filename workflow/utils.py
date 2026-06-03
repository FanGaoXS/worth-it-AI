import tiktoken


def local_token_counter(messages: list) -> int:
    """
    使用本地 tiktoken 库估算整个消息数组的 Token 数量
    彻底摆脱大模型 API 是否支持 get_num_tokens_from_messages 的限制
    """
    try:
        # 获取标准的 cl100k_base 编码器（GPT-3.5/GPT-4/大部分国内模型分词算法高度相似）
        encoding = tiktoken.get_encoding("cl100k_base")
    except Exception:
        encoding = tiktoken.encoding_for_model("gpt-4")

    total_tokens = 0
    for msg in messages:
        # 加上每条消息的元数据基础开销（系统开销大约每条消息 4 tokens）
        total_tokens += 4
        # 计算文本本身的 token
        total_tokens += len(encoding.encode(msg.content))
    return total_tokens
