def chunks(doc, sentences, summary, target=500):
    """Keep long sentences intact and exclude the summary from citation coordinates."""
    group = []
    for sentence in sentences:
        if group and sentence["end"] - group[0]["start"] > target:
            yield chunk(doc, group, summary)
            group = []
        group.append(sentence)
    if group:
        yield chunk(doc, group, summary)


def chunk(doc, group, summary):
    start, end = group[0]["start"], group[-1]["end"]
    return dict(chunk_id=group[0]["sid"], doc_id=doc.doc_id, start=start, end=end,
                content=summary + "\n" + doc.text[start:end])
