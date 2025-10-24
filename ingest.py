# ingest.py —— 从 docs/ 读取 PDF/MD/TXT/JSON，切块嵌入到 FAISS 向量库
import json, re, pathlib
from typing import List
from langchain_community.document_loaders import PyPDFLoader, TextLoader
# 兼容新老版本的导入
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter  # 新包（推荐）
except Exception:
    from langchain.text_splitter import RecursiveCharacterTextSplitter  # 旧路径

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

DOC_DIR = pathlib.Path("docs")
DOC_DIR.mkdir(exist_ok=True)

KEY_CANDIDATES = ["content","text","body","markdown","html","article","answer","context","summary"]

# --- 解析 Markdown front-matter，提取 url 等元信息 ---
try:
    import yaml
except Exception:
    yaml = None

def parse_md_front_matter(text: str):
    """返回 (clean_text, meta_dict)。若无 front-matter 或未安装 PyYAML，则 meta_dict 为空。"""
    if not text.startswith("---"):
        return text, {}
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", text, flags=re.S)
    if not m:
        return text, {}
    meta_raw, body = m.group(1), m.group(2)
    if yaml:
        try:
            meta = yaml.safe_load(meta_raw) or {}
            if not isinstance(meta, dict): meta = {}
        except Exception:
            meta = {}
    else:
        meta = {}
    return body, meta

def load_markdown(path: pathlib.Path) -> List[Document]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    clean, meta = parse_md_front_matter(text)
    source = meta.get("url") or meta.get("source") or str(path)
    return [Document(page_content=clean, metadata={"source": source})]

def extract_from_json(obj, out: List[str]):
    """从任意结构里尽量抽出可用的文本字段。"""
    if isinstance(obj, dict):
        # 优先抽取常见字段
        for k in KEY_CANDIDATES + ["title","url"]:
            v = obj.get(k)
            if isinstance(v, str) and k != "url":
                out.append(v)
        # 继续递归
        for v in obj.values():
            extract_from_json(v, out)
    elif isinstance(obj, list):
        for it in obj:
            extract_from_json(it, out)

def load_json(path: pathlib.Path) -> List[Document]:
    texts = []
    source = str(path)
    try:
        # 兼容 JSONL
        if path.suffix.lower() == ".jsonl":
            with path.open(encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if not line: continue
                    data = json.loads(line)
                    # 尽量记住 url
                    if isinstance(data, dict) and "url" in data and isinstance(data["url"], str):
                        source = data["url"]
                    buf: List[str] = []
                    extract_from_json(data, buf)
                    if not buf:
                        buf = [json.dumps(data, ensure_ascii=False)]
                    texts.append(("\n\n".join(buf), source))
        else:
            data = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
            if isinstance(data, dict) and "url" in data and isinstance(data["url"], str):
                source = data["url"]
            buf: List[str] = []
            extract_from_json(data, buf)
            if not buf:
                buf = [json.dumps(data, ensure_ascii=False)]
            texts.append(("\n\n".join(buf), source))
    except Exception:
        # 兜底：当作纯文本
        texts.append((path.read_text(encoding="utf-8", errors="ignore"), source))

    docs = [Document(page_content=t, metadata={"source": s or str(path)}) for t, s in texts if t.strip()]
    return docs

# --------- 聚合加载 ---------
docs: List[Document] = []
for p in DOC_DIR.rglob("*"):
    if p.is_dir(): 
        continue
    suf = p.suffix.lower()
    try:
        if suf == ".pdf":
            docs += PyPDFLoader(str(p)).load()
        elif suf in {".md"}:
            docs += load_markdown(p)
        elif suf in {".txt"}:
            docs += TextLoader(str(p), encoding="utf-8").load()
        elif suf in {".json", ".jsonl"}:
            docs += load_json(p)
    except Exception as e:
        print(f"跳过文件（解析失败）: {p} -> {e}")

if not docs:
    raise SystemExit("⚠️ docs/ 里还没有可读的 PDF/MD/TXT/JSON，请先放资料。")

# --------- 切块 & 向量化 ---------

from langchain_text_splitters import RecursiveCharacterTextSplitter  

print(f"📄 原始文档数 = {len(docs)}")
splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
splits = splitter.split_documents(docs)
print(f"🔹切块数 = {len(splits)}")

# 跑通：限制最大切块数，可根据机器调整
MAX_SPLITS = 4000
if len(splits) > MAX_SPLITS:
    print(f"⚠️ 仅处理前 {MAX_SPLITS} 个切块（可在代码中改 MAX_SPLITS）")
    splits = splits[:MAX_SPLITS]

# ------ 嵌入模型（小模型，更快）------
from langchain_community.embeddings import HuggingFaceEmbeddings

emb = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5",   
    model_kwargs={"device": "cpu"},
    encode_kwargs={
        "normalize_embeddings": True,
        "batch_size": 16,                  
     
    },
)


# ------ 构建向量库 ------
from langchain_community.vectorstores import FAISS
vs = FAISS.from_documents(splits, emb)
vs.save_local("vs")
print(f"✅ 向量库已生成：vs/  文档块数={len(splits)}")
