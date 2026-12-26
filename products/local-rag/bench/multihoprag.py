"""MultiHop-RAG (Tang and Yang, 2024): 2,556 questions over 609 news articles from 2023, ODC-BY.

Source files (registry.SOURCES["multihoprag"]): corpus.json (title, author, source, published_at, category, url,
body) and MultiHopRAG.json (query, answer, question_type, evidence_list of {title, url, ..., fact}).

Conversion rules:
- One document per article. Its text is the article body, unchanged, so gold spans index the body. Title, outlet,
  author, category, publication time and URL are kept as metadata.
- Each evidence fact is located in the body of the article its URL names: as a plain substring (first occurrence)
  when possible, otherwise with align.locate under RULES. A question is dropped when any of its facts cannot be
  located; the report counts drops by reason and facts that occur more than once in their article.
- Null queries (no evidence; the expected answer is "Insufficient information.") are kept with answerable = false
  and no spans.
- Split group: the sorted set of the question's evidence articles (null queries: the question itself). A split by
  single article is not possible, because shared articles link most questions into one connected group; the report
  gives the size of that group and how many articles serve both development and test questions.
"""
from dataclasses import asdict
from pathlib import Path

from . import split
from .align import Haystack, Rules
from .common import CHECKED, read_records, snippets
from .corpus import CorpusWriter, Doc
from .fetch import local
from .registry import SOURCES

NAME = "multihoprag"
SOURCE = "MultiHop-RAG"
LICENSE = "ODC-BY"
RULES = Rules()


def components(groups):
    """(number of linked article groups, articles in the largest, questions in the largest) for lists of article IDs."""
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for docs in groups:
        for d in docs:  # every article is registered, also when a question uses only one
            parent[find(docs[0])] = find(d)
    roots = {}
    for d in list(parent):
        roots.setdefault(find(d), set()).add(d)
    if not roots:
        return 0, 0, 0
    root, members = max(roots.items(), key=lambda kv: len(kv[1]))
    return len(roots), len(members), sum(1 for docs in groups if docs and find(docs[0]) == root)


def convert(raw, out, seed=split.SEED, dev_fraction=split.DEV_FRACTION):
    articles = read_records(local(raw, NAME, "corpus.json"))
    questions = read_records(local(raw, NAME, "MultiHopRAG.json"))
    out = Path(out) / NAME
    writer = CorpusWriter(out / "corpus", NAME, source=SOURCE, license=LICENSE, revision=SOURCES[NAME].rev)
    by_url, texts, haystacks = {}, {}, {}
    for k, a in enumerate(articles, 1):
        doc_id = f"{NAME}/{k:04d}"
        if a["url"] in by_url:
            raise ValueError(f"Two articles share the URL {a['url']}")
        meta = dict(url=a["url"], outlet=a["source"], author=a.get("author") or "", category=a.get("category") or "",
                    published_at=a.get("published_at") or "")
        writer.add(Doc(doc_id, a["title"], SOURCE, LICENSE, a["body"], meta=meta))
        by_url[a["url"]], texts[doc_id] = doc_id, a["body"]
    writer.close()

    rows, evidence, dropped, linked = [], {}, {}, []
    count = lambda table, key: table.__setitem__(key, table.get(key, 0) + 1)
    for k, q in enumerate(questions, 1):
        qid = f"{NAME}/q{k:04d}"
        spans, docs, problem, seen = [], [], None, []  # seen: evidence counts, added only for kept questions
        for e in q["evidence_list"]:
            doc_id, fact = by_url.get(e["url"]), (e.get("fact") or "").strip()
            if doc_id is None or not fact:
                problem = "evidence article not in corpus" if doc_id is None else "empty evidence"
                break
            text = texts[doc_id]
            i = text.find(fact)
            if i >= 0:
                seen.append("substring")
                if text.find(fact, i + 1) >= 0:
                    seen.append("occurs more than once (first used)")
                spans.append((doc_id, i, i + len(fact)))
            else:
                if doc_id not in haystacks:
                    haystacks[doc_id] = Haystack(text)
                m = haystacks[doc_id].locate(fact, RULES)
                if m is None:
                    problem = "evidence not located"
                    break
                seen.append("skeleton exact" if m.method == "exact" else "fuzzy")
                spans.append((doc_id, m.start, m.end))
            docs.append(doc_id)
        if problem:
            count(dropped, problem)
            continue
        for key in seen:
            count(evidence, key)
        docs = sorted(set(docs))
        linked.append(docs)
        rows.append(dict(id=qid, question=q["query"], answer_type=q["question_type"].removesuffix("_query"),
                         group="+".join(docs) if docs else qid, snippets=snippets(spans), answer=q["answer"],
                         answerable=bool(docs)))

    sides = {}
    for row, docs in zip(rows, linked):
        for d in docs:
            sides.setdefault(d, set()).add(split.side(NAME, row["group"], seed, dev_fraction))
    n_groups, big_docs, big_questions = components([d for d in linked if d])
    report = dict(dataset=NAME, source=SOURCE, license=LICENSE, revision=SOURCES[NAME].rev, checked=CHECKED,
                  documents=len(articles), questions_in=len(questions), questions_out=len(rows),
                  drop_rate=round(1 - len(rows) / len(questions), 4) if questions else 0.0,
                  dropped=dict(sorted(dropped.items())), evidence=dict(sorted(evidence.items())),
                  alignment=dict(first="plain substring of the article body, first occurrence",
                                 fallback="align.locate", rules=asdict(RULES)),
                  linkage=dict(article_groups=n_groups, largest_group_articles=big_docs,
                               largest_group_questions=big_questions,
                               articles_in_both_splits=sum(1 for s in sides.values() if len(s) == 2)))
    return split.write_dataset(out, NAME, rows, report, seed, dev_fraction, extra_files=(f"corpus/{NAME}.json",))
