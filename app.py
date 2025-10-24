# app.py —— DashScope 原生 + 记忆（长/短）+ RAG（FAISS）+ Trace
from typing import TypedDict, List, Optional
import os, json, time, re
from pathlib import Path


try:
    from dotenv import load_dotenv; load_dotenv()
except Exception:
    pass

from langgraph.graph import StateGraph, START, END
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage

# ---- LLM（阿里云原生）----
try:
    from langchain_community.chat_models.tongyi import ChatTongyi
except Exception:
    from langchain_community.chat_models import ChatTongyi

# ---- RAG 相关 ----
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

TRACE = os.getenv("TRACE", "1").lower() in {"1","true","yes"}
MODEL_NAME = os.getenv("MODEL_NAME", "qwen-plus")
THREAD_ID  = os.getenv("THREAD_ID", "user-1")

API_KEY = os.getenv("DASHSCOPE_API_KEY")
if not API_KEY:
    raise RuntimeError("未检测到 DASHSCOPE_API_KEY")

# ========= 长期记忆（文件） =========
MEM_PATH = Path("memory_bank.json")
def _load_mem_bank() -> list:
    if MEM_PATH.exists():
        try: return json.loads(MEM_PATH.read_text("utf-8"))
        except Exception: return []
    return []
def _save_mem_bank(items: list):
    MEM_PATH.write_text(json.dumps(items, ensure_ascii=False, indent=2), "utf-8")
def _normalize(s: str) -> str:
    return re.sub(r"\s+", "", s.strip().lower())
def char_ngrams(s: str, n=2) -> set:
    s = _normalize(s); 
    if len(s)<=n: return {s}
    return {s[i:i+n] for i in range(len(s)-n+1)}
def jaccard(a: set, b: set) -> float:
    if not a or not b: return 0.0
    inter=len(a&b); union=len(a|b)
    return inter/union if union else 0.0
def remember(entries: list[dict]):
    if not entries: return
    bank=_load_mem_bank(); now=int(time.time())
    for e in entries:
        d=(e.get("detail") or "").strip()
        if not d: continue
        topic=e.get("topic","general"); strength=int(e.get("strength",1))
        key=_normalize(d); found=False
        for b in bank:
            if _normalize(b.get("detail",""))==key:
                b["strength"]=max(b.get("strength",1), strength)
                b["updated_at"]=now; found=True; break
        if not found: bank.append({"topic":topic,"detail":d,"strength":strength,"updated_at":now})
    _save_mem_bank(bank)
def recall_relevant(query: str, topk: int=5) -> list[dict]:
    bank=_load_mem_bank()
    if not bank: return []
    qn=_normalize(query); q2=char_ngrams(qn,2)
    hits=[]
    for it in bank:
        d=(it.get("detail") or ""); dn=_normalize(d); d2=char_ngrams(dn,2)
        s=jaccard(q2,d2) + (1.0 if (qn in dn or dn in qn) else 0.0) + 0.000001*it.get("updated_at",0) + 0.1*it.get("strength",1)
        hits.append({"detail":d,"score":round(s,4),"topic":it.get("topic",""),"raw":it})
    hits.sort(key=lambda x:x["score"], reverse=True)
    return hits[:min(topk,len(hits))]

# ========= LLM =========
llm = ChatTongyi(model=MODEL_NAME)

# ========= 尝试加载 RAG 向量库 =========
retriever = None
try:
    from langchain_community.embeddings import HuggingFaceEmbeddings
    emb = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5", encode_kwargs={"normalize_embeddings": True})
    retriever = FAISS.load_local("vs", emb, allow_dangerous_deserialization=True).as_retriever(search_kwargs={"k":4})

    print("✅ RAG 已启用（vs/）")
except Exception as e:
    print("ℹ️ 未找到向量库 vs/，RAG 功能关闭。可运行 `python ingest.py` 构建后自动启用。详情：", e)

# ========= 状态 =========
class State(TypedDict):
    messages: List[BaseMessage]
    summary: str
    long_mem: str
    memory_hits: List[dict]
    last_prompt_preview: str
    new_mem_candidates: Optional[List[dict]]

    # RAG 状态
    needs_rag: bool
    context: str
    citations: List[str]
    rag_hits: List[dict]

SYSTEM_BASE = (
    "你是一个严谨的一致性助手。优先基于【长期记忆】、【会话摘要】与（如有）【知识库上下文】回答；"
    "不得编造；如信息不足请明确说明并给出下一步建议。"
)

# ========= 节点：长期记忆召回 =========
def recall_node(state: State) -> dict:
    user_last = state["messages"][-1].content if state.get("messages") else ""
    hits = recall_relevant(user_last, topk=5)
    long_mem = "\n".join(f"- {h['detail']} (score={h['score']})" for h in hits) if hits else ""
    if TRACE:
        print("\n=== TRACE: Memory Hits ===")
        if not hits: print("(no hit)")
        else:
            for i,h in enumerate(hits,1): print(f"[{i}] {h['detail']}  score={h['score']}")
    return {"long_mem": long_mem, "memory_hits": hits}

# ========= 节点：是否需要 RAG 路由 =========
ROUTER_SYSTEM = (
    "你是路由器。判断用户最新问题是否需要从结构化资料库（课程/旅行等官方文档）查询再回答。"
    "若问题涉及具体事实、政策、条款、地点/时间/流程等，输出 true；闲聊或纯偏好型问题输出 false。"
    "仅输出 JSON：{\"needs_rag\": true|false}"
)
def route_node(state: State) -> dict:
    if retriever is None:
        return {"needs_rag": False}
    q = state["messages"][-1].content
    msgs = [SystemMessage(content=ROUTER_SYSTEM), HumanMessage(content=q)]
    ai = llm.invoke(msgs)
    text = (ai.content or "").strip().lower()
    needs = "true" in text
    if TRACE:
        print(f"\n=== TRACE: Router ===\ninput: {q}\nneeds_rag: {needs}")
    return {"needs_rag": needs}

# ========= 节点：RAG 检索 =========
# --- RAG: 取回文档 ---
def rag_retrieve_node(state):
    msgs = state["messages"]
    question = getattr(msgs[-1], "content", "") if msgs else ""

    docs = retriever.invoke(question)   # ✅

    context_texts, sources = [], []
    for i, d in enumerate(docs, 1):
        context_texts.append(f"[{i}] {d.page_content}")
        src = d.metadata.get("source") or d.metadata.get("file_path") or ""
        if src: sources.append(src)

    return {"rag_context": "\n\n".join(context_texts), "rag_sources": sources}



# ========= 节点：回答（融合 记忆+摘要+RAG） =========
def answer_node(state: State) -> dict:
    summary = state.get("summary","")
    long_mem = state.get("long_mem","")
    ctx = state.get("context","")
    cits = state.get("citations",[])

    blocks = []
    if long_mem: blocks.append(f"【长期记忆（命中）】\n{long_mem}")
    if summary:  blocks.append(f"【会话摘要】\n{summary}")
    if ctx:      blocks.append(f"【知识库上下文】\n{ctx}")

    guide = "请基于以上信息回答用户问题；若引用了知识库内容，在句末用 [编号] 标注。"
    sys = SystemMessage(content=SYSTEM_BASE + ("\n\n" + "\n\n".join(blocks) if blocks else "") + "\n\n" + guide)

    history = state.get("messages", [])[-6:]
    msgs = [sys] + history

    prompt_preview = "----- SYSTEM -----\n" + sys.content + "\n\n----- HISTORY -----\n"
    for m in history:
        role = "USER" if isinstance(m, HumanMessage) else ("ASSISTANT" if isinstance(m, AIMessage) else "OTHER")
        prompt_preview += f"[{role}] {m.content}\n"
    if TRACE:
        print("\n=== TRACE: Final Prompt Preview ===")
        print(prompt_preview[:2000] + ("...\n(截断展示)" if len(prompt_preview)>2000 else ""))

    ai = llm.invoke(msgs)
    tail = ("\n\n参考资料：\n" + "\n".join(cits)) if cits else ""
    return {"messages":[AIMessage(content=ai.content + tail)], "last_prompt_preview": prompt_preview}

# ========= 节点：反思写长期记忆 =========
MEM_EXTRACT = (
    "从对话中抽取【稳定、长期有效】的用户信息（称呼、偏好、目标、限制等）。"
    "仅在确有价值时输出，严格返回 JSON 数组，每项形如："
    '{"topic":"profile|preference|goal|constraint","detail":"...", "strength":1|2|3}。'
)
def reflect_node(state: State) -> dict:
    last_msgs = state["messages"][-2:] if len(state.get("messages",[]))>=2 else state.get("messages",[])
    ai = llm.invoke([SystemMessage(content=MEM_EXTRACT)] + last_msgs)
    text = (ai.content or "").strip()
    try:
        arr = json.loads(text)
        if isinstance(arr,list):
            remember(arr); return {"new_mem_candidates":arr}
    except Exception:
        m=re.search(r"\[[\s\S]*\]", text)
        if m:
            try:
                arr=json.loads(m.group(0))
                if isinstance(arr,list):
                    remember(arr); return {"new_mem_candidates":arr}
            except Exception: pass
    return {"new_mem_candidates":[]}

# ========= 节点：短期摘要 =========
def summarize_node(state: State) -> dict:
    prev = state.get("summary","")
    recent = state.get("messages", [])[-3:]
    msgs=[SystemMessage(content="把对话总结到<=120字，突出身份/偏好/开放TODO。")]
    if prev: msgs.append(HumanMessage(content=f"旧摘要：{prev}"))
    msgs.append(HumanMessage(content="最近对话：\n" + "\n".join(m.content for m in recent)))
    ai = llm.invoke(msgs)
    return {"summary": (ai.content or "").strip()}

# ========= 组图 =========
graph = StateGraph(State)
graph.add_node("recall", recall_node)
graph.add_node("route", route_node)
graph.add_node("rag_retrieve", rag_retrieve_node)
graph.add_node("answer", answer_node)
graph.add_node("reflect", reflect_node)
graph.add_node("summarize", summarize_node)

graph.add_edge(START, "recall")
graph.add_edge("recall", "route")
graph.add_conditional_edges("route", lambda s: "rag_retrieve" if s.get("needs_rag") else "answer")
graph.add_edge("rag_retrieve", "answer")
graph.add_edge("answer", "reflect")
graph.add_edge("reflect", "summarize")
graph.add_edge("summarize", END)

# ✅ 启用 SqliteSaver（老版本自动回退）
try:
    from langgraph.checkpoint.sqlite import SqliteSaver
    checkpointer = SqliteSaver.from_conn_string("state.sqlite")
    print("✅ 使用 SqliteSaver：state.sqlite")
except Exception as e:
    from langgraph.checkpoint.memory import MemorySaver
    checkpointer = MemorySaver()
    print("ℹ️ 回退内存记忆（若要持久化请升级 langgraph）。详情：", e)

app = graph.compile(checkpointer=checkpointer)

# ========= 命令行 =========
HELP = (
    "命令：/mem 查看长期记忆；/trace 查看上次 Prompt；"
    "/remember <文本> 强制写入记忆；/forget <关键词>；/forget_all；/help；quit 退出。"
)
def show_mem()->str:
    bank=_load_mem_bank()
    if not bank: return "(长期记忆为空)"
    return "\n".join([f"[{i+1}] {x['detail']} (topic={x.get('topic')}, strength={x.get('strength',1)})" for i,x in enumerate(bank)])

def forget_mem(keyword:str)->int:
    bank=_load_mem_bank()
    if not bank: return 0
    kw=keyword.strip().lower()
    new=[b for b in bank if kw not in b.get("detail","").lower()]
    _save_mem_bank(new); return len(bank)-len(new)

if __name__ == "__main__":
    print(f"RAG+Memory Chatbot ready (model={MODEL_NAME}). 输入 /help 查看命令。")
    cfg={"configurable":{"thread_id":THREAD_ID}}
    state: State = {"messages":[], "summary":"", "long_mem":"", "memory_hits":[], "last_prompt_preview":"",
                    "new_mem_candidates":[], "needs_rag":False, "context":"", "citations":[], "rag_hits":[]}
    while True:
        q=input("You: ").strip()
        if q.lower() in {"quit","exit"}: break
        if q=="/help": print(HELP); continue
        if q=="/mem": print(show_mem()); continue
        if q=="/trace": print(state.get("last_prompt_preview","(no prompt yet)")); continue
        if q.startswith("/remember "): remember([{"topic":"manual","detail":q.replace("/remember ","",1).strip(),"strength":3}]); print("✅ 已写入"); continue
        if q.startswith("/forget_all"): _save_mem_bank([]); print("✅ 已清空长期记忆"); continue
        if q.startswith("/forget "): n=forget_mem(q.replace("/forget","",1).strip()); print(f"✅ 已删除 {n} 条"); continue

        state = app.invoke({"messages":[HumanMessage(content=q)]}, config=cfg)
        print("Bot:", state["messages"][-1].content)
