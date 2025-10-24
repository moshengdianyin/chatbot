# crawl_site.py —— 抓取 australia.com 子站所有正文为 Markdown 和 JSONL
import os, time, json, re, hashlib, urllib.parse, pathlib, xml.etree.ElementTree as ET
import requests
from bs4 import BeautifulSoup

try:
    import trafilatura
except ImportError:
    trafilatura = None

# ====== 配置======
START_DOMAIN   = "https://www.australia.com"     # 根域
ALLOWED_PREFIX = "https://www.australia.com/en"  # 只抓英文区，可换成你需要的前缀
OUT_DIR        = pathlib.Path("docs")            # 输出目录（和 app.py 同级）
OUT_JSONL      = pathlib.Path("docs/site_dump.jsonl")
MAX_PAGES      = 2000                            # 上限，防炸
SLEEP_SEC      = 0.5                             # 礼貌限速
TIMEOUT        = 20
USER_AGENT     = "UNSW-Student-Crawler/1.0 (+contact: your_email@example.com)"
# =================================

OUT_DIR.mkdir(exist_ok=True, parents=True)

def slugify(url: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9\-_.]+", "-", urllib.parse.urlparse(url).path.strip("/"))
    if not safe:
        safe = "index"
    if len(safe) > 140:
        h = hashlib.md5(url.encode("utf-8")).hexdigest()[:8]
        safe = safe[:120] + "-" + h
    return safe

def safe_get(url: str) -> requests.Response | None:
    try:
        r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=TIMEOUT)
        if r.status_code == 200:
            return r
    except Exception:
        return None
    return None

def find_sitemaps(base: str) -> list[str]:
    # 1) 先从 robots.txt 找
    robots = urllib.parse.urljoin(base, "/robots.txt")
    r = safe_get(robots)
    urls = []
    if r:
        for line in r.text.splitlines():
            if line.lower().startswith("sitemap:"):
                sm = line.split(":",1)[1].strip()
                urls.append(sm)
    # 2) 常见备用路径
    for p in ["/sitemap.xml", "/sitemap_index.xml", "/sitemap-index.xml"]:
        urls.append(urllib.parse.urljoin(base, p))
    # 去重
    seen = []
    for u in urls:
        if u not in seen:
            seen.append(u)
    return seen

def parse_sitemap(url: str) -> list[str]:
    """解析单个 sitemap（支持 sitemapindex 递归）"""
    r = safe_get(url)
    if not r:
        return []
    try:
        root = ET.fromstring(r.content)
    except ET.ParseError:
        return []
    nsfix = lambda t: t.split("}")[-1]  # 去命名空间
    tag = nsfix(root.tag)
    urls = []
    if tag == "sitemapindex":
        for sm in root.findall(".//{*}sitemap/{*}loc"):
            child = sm.text.strip()
            urls += parse_sitemap(child)
    elif tag == "urlset":
        for loc in root.findall(".//{*}url/{*}loc"):
            u = (loc.text or "").strip()
            urls.append(u)
    return urls

def extract_main(url: str, html: str) -> dict:
    """优先 trafilatura 提取正文；失败就用 BeautifulSoup 做降级"""
    title = ""
    text_md = ""
    if trafilatura:
        downloaded = html  # trafilatura.fetch_url(url) 也可，但我们已抓过
        try:
            # markdown 提取：新版本 trafilatura 用 output_format="markdown"
            result = trafilatura.extract(downloaded, include_links=True, include_formatting=True, output_format="markdown")
            if result:
                text_md = result
            # 元数据再抓一下
            meta = trafilatura.extract_metadata(downloaded) if hasattr(trafilatura, "extract_metadata") else None
            if meta and getattr(meta, "title", ""):
                title = meta.title
        except Exception:
            pass
    if not text_md:
        
        soup = BeautifulSoup(html, "lxml")
        for tag in soup(["script","style","noscript","header","footer","nav"]):
            tag.decompose()
        title = (soup.title.string.strip() if soup.title and soup.title.string else "")
        text = soup.get_text("\n", strip=True)
        # 粗转 markdown（段落+标题）
        text_md = f"# {title}\n\n{text}" if title else text
    return {"title": title or "", "markdown": text_md.strip()}

def save_markdown(url: str, data: dict):
    name = slugify(url) + ".md"
    p = OUT_DIR / name
    fm = []
    fm.append("---")
    fm.append(f"url: {url}")
    fm.append(f"title: {data.get('title','').replace(':',' -')}")
    fm.append("---\n")
    p.write_text("\n".join(fm) + data.get("markdown",""), encoding="utf-8")
    return p.name

def crawl():
    # 1) 枚举 URL：优先 sitemap；若没有 URL，提示改用站内 BFS
    smaps = find_sitemaps(START_DOMAIN)
    all_urls = set()
    for sm in smaps:
        urls = parse_sitemap(sm)
        for u in urls:
            if u.startswith(ALLOWED_PREFIX):
                all_urls.add(u)
            # 如果你的站点没有语言前缀，改成：if u.startswith(START_DOMAIN): all_urls.add(u)

    if not all_urls:
        print("⚠️ 未从 sitemap 找到可抓取的 URL。可以改 ALLOWED_PREFIX 或实现 BFS。")
        return

    # 去掉明显的图片/文件
    filtered = []
    for u in all_urls:
        path = urllib.parse.urlparse(u).path.lower()
        if any(path.endswith(ext) for ext in [".jpg",".jpeg",".png",".webp",".gif",".svg",".ico",".pdf",".zip",".mp4",".mp3"]):
            continue
        filtered.append(u)

    filtered = sorted(set(filtered))
    print(f"共发现 {len(filtered)} 个候选页面（按前缀过滤）。开始抓取...")

    count = 0
    with OUT_JSONL.open("w", encoding="utf-8") as f:
        for url in filtered:
            count += 1
            if count > MAX_PAGES:
                print(f"到达 MAX_PAGES={MAX_PAGES}，提前停止。")
                break
            r = safe_get(url)
            if not r:
                print(f"[{count}/{len(filtered)}] 跳过（抓取失败）：{url}")
                continue
            data = extract_main(url, r.text)
            if not data.get("markdown"):
                print(f"[{count}] 空正文：{url}")
                continue
            md_name = save_markdown(url, data)
            # 写 JSONL 方便做数据集/调试
            item = {
                "url": url,
                "title": data.get("title",""),
                "markdown": data.get("markdown",""),
                "source": url,
                "saved_as": md_name,
            }
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            print(f"[{count}] OK -> {md_name}")
            time.sleep(SLEEP_SEC)

    print("✅ 完成。Markdown 写入 docs/，汇总 JSONL 写入 docs/site_dump.jsonl")

if __name__ == "__main__":
    crawl()
