"""Build SI Part 2: every issue and pull request thread of this repository, with the
prompts given to the AI tools and the outputs they posted.

    python paper/si_part2/build_si_part2.py

Needs gh (logged in), pandoc and Google Chrome. Writes paper/si_part2.pdf.
"""
import html
import json
import re
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = "AccelerationConsortium/indophenine-bo"
CHROME = "C:/Program Files/Google/Chrome/Application/chrome.exe"
HERE = Path(__file__).resolve().parent
AGENTS = {"Copilot": "GitHub Copilot", "copilot-swe-agent[bot]": "GitHub Copilot",
          "copilot-pull-request-reviewer[bot]": "GitHub Copilot code review",
          "github-actions[bot]": "Claude Code (GitHub Action)", "claude[bot]": "Claude Code (GitHub Action)"}
PEOPLE = {"sgbaird": "S. G. Baird", "XZaitzeff": "X. Zaitzeff", "DeLucaS9": "S. De Luca",
          "nipunupta0092": "N. K. Gupta", "JBerbigier": "J. Faleiro Berbigier"}


def api(path):
    out = subprocess.run(["gh", "api", "--paginate", "--slurp", f"repos/{REPO}/{path}"],
                         capture_output=True, check=True).stdout
    return [x for page in json.loads(out) for x in page]


redactions = Counter()


def redact(text):
    for name, rx in [
        ("share link", r"https?://(?:www\.)?(?:dropbox\.com|docs\.google\.com|drive\.google\.com|1drv\.ms|[\w-]+\.sharepoint\.com)[^\s<>\"')\]]*"),
        ("e-mail address", r"(?:mailto:)?[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}"),
        ("token", r"\b(?:gh[pousr]_\w{30,}|github_pat_\w{30,}|sk-[\w-]{30,}|AIza[\w-]{35})"),
    ]:
        text, n = re.subn(rx, f"[{name} removed]", text)
        redactions[name] += n
    return text


def render(text):
    text = redact(re.sub(r"(?s)<!--.*?-->", "", text or "").replace("\r\n", "\n"))
    text = re.sub(r"!\[([^\]]*)\]\((\S+?)\)", lambda m: f"[Image: {m[1] or 'no caption'}]({m[2]})", text)
    text = re.sub(r"<img\b[^>]*?src=[\"']([^\"']+)[^>]*>", r'<a href="\1">Image</a>', text)
    text = re.sub(r"</?(?:details|picture|source)\b[^>]*>", "", text)
    text = re.sub(r"<(/?)summary>", r"<\1b>", text)
    return subprocess.run(["pandoc", "-f", "gfm", "-t", "html", "--mathml", "--no-highlight", "--shift-heading-level-by=3"],
                          input=text.encode(), capture_output=True, check=True).stdout.decode()


threads = {i["number"]: {"title": i["title"], "kind": "Pull request" if "pull_request" in i else "Issue",
                         "url": i["html_url"], "posts": [("Opening post", i)]}
           for i in api("issues?state=all&per_page=100")}
for c in api("issues/comments?per_page=100"):
    threads[int(c["issue_url"].split("/")[-1])]["posts"].append(("Comment", c))
for c in api("pulls/comments?per_page=100"):
    threads[int(c["pull_request_url"].split("/")[-1])]["posts"].append((f"Review comment on {c['path']}", c))
for n, t in threads.items():
    if t["kind"] == "Pull request":
        for r in api(f"pulls/{n}/reviews?per_page=100"):
            if r["body"]:
                t["posts"].append(("Review", {**r, "created_at": r["submitted_at"]}))

with ThreadPoolExecutor(8) as pool:
    everything = [p for t in threads.values() for _, p in t["posts"]]
    rendered = dict(zip([p["html_url"] for p in everything], pool.map(lambda p: render(p["body"]), everything)))

posts = Counter()
toc, body = [], []
for n in sorted(threads):
    t = threads[n]
    t["posts"].sort(key=lambda p: p[1]["created_at"])
    toc.append(f'<tr><td>#{n}</td><td><a href="#t{n}">{html.escape(t["title"])}</a></td><td>{t["kind"]}</td>'
               f'<td>{t["posts"][0][1]["created_at"][:10]}</td><td>{len(t["posts"])}</td></tr>')
    body.append(f'<h2 id="t{n}">#{n} {html.escape(t["title"])}</h2><p class="m">{t["kind"]}, <a href="{t["url"]}">{t["url"]}</a></p>')
    for label, p in t["posts"]:
        login = p["user"]["login"]
        ai = login in AGENTS
        # posts from a person's account that say an AI tool wrote or drafted them
        drafted = not ai and re.search(r"Drafted with Claude Code|Generated with \[Claude Code\]", p["body"] or "")
        posts["AI tool" if ai else "person, AI-drafted" if drafted else "person"] += 1
        who = AGENTS.get(login) or PEOPLE.get(login, login)
        when = p["created_at"].replace("T", " ")[:16]
        body.append(f'<div class="{"ai" if ai or drafted else "person"}"><p class="h"><b>{who}</b>{" (drafted with Claude Code)" if drafted else ""} · '
                    f'{label} · {when} UTC · <a href="{p["html_url"]}">link</a></p>{rendered[p["html_url"]] or "<p><i>No text.</i></p>"}</div>')

# prompts and replies of the local Claude Code session, with private details already removed
session = (HERE / "claude_session.html").read_text(encoding="utf8")
front = (HERE / "front.html").read_text(encoding="utf8")
last = max(p["created_at"] for t in threads.values() for _, p in t["posts"])[:10]
values = {"threads": len(threads), "posts": sum(posts.values()), "ai": posts["AI tool"], "drafted": posts["person, AI-drafted"],
          "person": posts["person"], "last": last, "toc": "".join(toc), "css": (HERE / "style.css").read_text(encoding="utf8")}
page = re.sub(r"\{\{(\w+)\}\}", lambda m: str(values[m[1]]), front) + "".join(body) + session + "</body></html>"
out = HERE / "build"
out.mkdir(exist_ok=True)
(out / "si_part2.html").write_text(page, encoding="utf8")
subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--generate-pdf-document-outline", "--no-pdf-header-footer",
                f"--print-to-pdf={HERE.parent / 'si_part2.pdf'}", (out / "si_part2.html").as_uri()], check=True, capture_output=True)
print(dict(posts), dict(redactions), "threads", len(threads))
