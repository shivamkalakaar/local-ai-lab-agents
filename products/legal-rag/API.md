# Legal RAG HTTP API

All offsets count Unicode code points from zero in the indexed document. The end is exclusive. Sentence IDs are opaque strings beginning with S. Responses use JSON unless indicated below. All API routes require the session cookie or the `X-Legal-RAG-Token` header. Visiting `/?token=...` on an allowed host sets the HttpOnly cookie and redirects to the application.

| Method and path | Input | Output |
|---|---|---|
| GET /api/health | | `{search_ready,model_ready,corpus,documents,sentences}` |
| POST /api/search | `{query,k?,doc?}` | `{route,results,seconds}` |
| POST /api/answer | `{query,mode}`, pipeline or agent | Server-sent events |
| GET /api/doc | `doc_id,start?,end?` | `{doc_id,title,source,license,length,offset,text,sentences}` |
| GET /api/docs | `q?,limit?` | `{documents:[{doc_id,title,source,license,length}]}` |

Search defaults to ten results. Route is null or `{doc_id,title,score}`. Each result has `doc_id,title,source,chunk_id,start,end,score,text,sentences`. Each sentence has `sid,start,end,hit`. A document window includes at most 20,000 characters and lists intersecting sentences at their full absolute offsets, without the hit flag.

Each SSE record is a data line containing a flat JSON object. A `step` has `tool,arguments,summary`. An `answer` has `claims` (each with text, sids, supported and score) and `citations` keyed by sid (doc_id, title, start, end, text). Claims cite stable sentence IDs; the short IDs that the generator uses within one session do not appear in the API. A claim's score is the verifier probability that its cited sentences, joined in document order, support it; supported means the score reaches the threshold. An `error` has a message. A terminal `done` includes seconds, model_calls, prompt_tokens and output_tokens. A response may contain zero claims when evidence is insufficient. The client should present unsupported claims as such.
