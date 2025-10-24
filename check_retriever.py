from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

emb = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5",
    encode_kwargs={"normalize_embeddings": True},
)

vs = FAISS.load_local("vs", emb, allow_dangerous_deserialization=True)
retriever = vs.as_retriever(search_kwargs={"k": 4})

q = "Opal card daily cap"
docs = retriever.invoke(q)

print("hits:", len(docs))
for i, d in enumerate(docs, 1):
    print(i, d.metadata.get("source"), "len=", len(d.page_content))
    print(d.page_content[:200].replace("\n", " "), "\n---")
