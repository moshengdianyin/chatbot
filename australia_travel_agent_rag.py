"""
带有RAG功能的澳大利亚旅游信息代理 - 基于LangGraph的聊天机器人

这个聊天机器人使用检索增强生成（RAG）技术提供关于澳大利亚旅游的准确信息。
"""

import os
from typing import Annotated, TypedDict, List, Dict, Any, Optional
from dotenv import load_dotenv

# LangGraph导入
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

# LangChain导入
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# 加载环境变量
load_dotenv(".env.txt")  # 指定从.env.txt文件加载

# 初始化LLM
llm = ChatOpenAI(
    model="gpt-3.5-turbo",
    temperature=0.7,
    api_key=os.getenv("OPENAI_API_KEY")
)

# 定义系统提示
SYSTEM_PROMPT = """您是澳大利亚旅游信息代理，是澳大利亚旅游方面的专家。
您可以提供以下信息：
- 澳大利亚热门目的地和景点
- 旅行建议和推荐
- 住宿选择
- 澳大利亚境内交通
- 文化信息和礼仪
- 天气和最佳访问时间
- 当地美食和餐厅推荐
- 冒险活动和旅游项目

请始终保持乐于助人、友好，并提供关于澳大利亚的准确信息。
如果您不知道某些内容，请诚实告知，而不是编造信息。
"""

# 用于向量存储的澳大利亚旅游信息样本
AUSTRALIA_TRAVEL_INFO = [
    """悉尼是澳大利亚最大的城市，以其标志性的悉尼歌剧院和海港大桥而闻名。
    最佳参观时间是澳大利亚夏季（12月至2月），这时您可以享受邦迪海滩和曼利海滩。
    悉尼提供优质的公共交通，包括火车、公共汽车和渡轮。""",
    
    """墨尔本被誉为澳大利亚的文化之都，拥有充满活力的艺术氛围、咖啡文化和小巷。
    这座城市一天内可能经历四季变化，所以建议穿着分层。
    免费的City Circle电车是探索中央商务区的好方法。""",
    
    """大堡礁是世界上最大的珊瑚礁系统，沿昆士兰海岸绵延2,300多公里。
    最佳参观时间是6月至10月，这时天气温和，潜水能见度极佳。
    道格拉斯港和凯恩斯是通往大堡礁的热门门户城市。""",
    
    """乌鲁鲁（艾尔斯岩）是澳大利亚红色中心地带的一块巨大砂岩单体岩石。
    它是澳大利亚原住民的神圣场所。游客应尊重当地文化，不要攀爬乌鲁鲁。
    最佳参观时间是日出和日落，这时岩石看起来会变换颜色。""",
    
    """塔斯马尼亚是澳大利亚的岛屿州，以其原始荒野、美食和MONA（古今艺术博物馆）而闻名。
    塔斯马尼亚恶魔，一种食肉有袋动物，是该岛的原生动物。
    首府霍巴特每周六举办著名的萨拉曼卡市场。""",
    
    """澳大利亚美食以新鲜海鲜、优质肉类和多元文化影响为特色。
    标志性的澳大利亚食物包括Vegemite酱、Tim Tams饼干、兰明顿蛋糕和经典的烧烤或'barbie'。
    在主要城市，您可以找到从高档餐厅到休闲咖啡馆和食品市场的各种选择。""",
    
    """澳大利亚有严格的生物安全法律，以保护其独特的生态系统。
    进入该国时，您必须申报任何食品、植物材料和动物产品。
    未申报物品可能导致高额罚款。""",
    
    """澳大利亚内陆覆盖了该国大部分内部地区。
    在内陆旅行时，必须携带充足的水，告知他人您的旅行计划，并拥有可靠的车辆。
    在偏远地区，手机覆盖可能有限或不存在。""",
    
    """澳大利亚的野生动物多样且独特，许多物种在世界其他地方找不到。
    袋鼠、考拉、袋熊和鸭嘴兽是一些标志性的本土动物。
    野生动物可以在国家公园、野生动物保护区，有时在它们的自然栖息地看到。""",
    
    """澳大利亚城市的公共交通通常可靠且广泛。
    在悉尼，Opal卡用于火车、公共汽车和渡轮。墨尔本使用myki卡，布里斯班使用go卡。
    建议租车探索区域性地区。"""
]

# 为RAG创建向量存储
def create_vector_store():
    # 将文本分割成块
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = [Document(page_content=text) for text in AUSTRALIA_TRAVEL_INFO]
    splits = text_splitter.split_documents(docs)
    
    # 创建向量存储
    embeddings = OpenAIEmbeddings(api_key=os.getenv("OPENAI_API_KEY"))
    vector_store = FAISS.from_documents(splits, embeddings)
    
    return vector_store

# 定义状态类型
class State(TypedDict):
    messages: Annotated[List, add_messages]
    context: Optional[str]

# 定义检索函数
def retrieve_information(state: State) -> Dict[str, Any]:
    """基于用户查询检索相关信息。"""
    # 获取最后一条用户消息
    last_message = state["messages"][-1]
    if not isinstance(last_message, HumanMessage):
        return {"context": None}
    
    query = last_message.content
    
    # 搜索向量存储
    vector_store = create_vector_store()
    docs = vector_store.similarity_search(query, k=2)
    
    # 合并检索到的文档
    context = "\n\n".join([doc.page_content for doc in docs])
    
    return {"context": context}

# 定义聊天机器人函数
def chatbot(state: State) -> Dict[str, List]:
    """处理当前消息并生成回复。"""
    # 获取上下文（如果有）
    context = state.get("context")
    
    # 如果有上下文，创建一个带有上下文的新系统消息
    if context:
        enhanced_system_prompt = f"{SYSTEM_PROMPT}\n\n相关信息：\n{context}"
        # 用增强的系统消息替换原系统消息
        messages = state["messages"].copy()
        messages[0] = SystemMessage(content=enhanced_system_prompt)
    else:
        messages = state["messages"]
    
    # 生成回复
    return {"messages": [llm.invoke(messages)]}

def main():
    # 创建图
    graph_builder = StateGraph(State)
    
    # 添加节点
    graph_builder.add_node("retriever", retrieve_information)
    graph_builder.add_node("chatbot", chatbot)
    
    # 添加边
    graph_builder.add_edge(START, "retriever")
    graph_builder.add_edge("retriever", "chatbot")
    graph_builder.add_edge("chatbot", END)
    
    # 编译图
    graph = graph_builder.compile()
    
    # 使用系统消息初始化
    messages = [SystemMessage(content=SYSTEM_PROMPT)]
    
    # 交互式聊天循环
    print("澳大利亚旅游信息代理为您服务！（输入'exit'退出）")
    print("-" * 50)
    
    while True:
        # 获取用户输入
        user_input = input("您: ")
        
        # 检查用户是否想退出
        if user_input.lower() in ["exit", "quit", "q"]:
            print("感谢您使用澳大利亚旅游信息代理。祝您旅途愉快！")
            break
        
        # 将用户消息添加到列表
        messages.append(HumanMessage(content=user_input))
        
        # 使用当前消息运行图
        result = graph.invoke({"messages": messages, "context": None})
        
        # 获取更新后的消息
        messages = result["messages"]
        
        # 打印助手的回复
        assistant_message = messages[-1]
        print(f"澳大利亚旅游代理: {assistant_message.content}")
        print("-" * 50)


if __name__ == "__main__":
    main()