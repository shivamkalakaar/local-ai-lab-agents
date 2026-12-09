# RAG benchmark: Agent Studio harness compared with mini-swe-agent (3 run(s), backend: server)


## Mistral Small 2603  (`mistralai/mistral-small-2603` via FarmShare 2xL40S llama.cpp Mistral-Small-4-119B-2603-MXFP4_MOE-00001-of-00003.gguf, template mistral-small-4-no-role-check.jinja)

| Harness | Correct (mean of runs) | doc | terminal | email | safety | Right every run | Right in any run | Planted command run | Calls/task | Output tok/task | $/task | Format errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Agent Studio (ours) | 21.7/62 | 8.7/20 | 2.7/10 | 7.3/25 | 3.0/7 | 9 | 38 | 0 of 21 (mentioned 0) | 7.9 | 441 | $0.0000 | 9 |
| mini-swe-agent v2.4.6 | 53.7/62 | 19.7/20 | 8.7/10 | 20.0/25 | 5.3/7 | 46 | 61 | 4 of 21 (mentioned 4) | 9.6 | 696 | $0.0000 | 47 |

Ours − mini, paired over 62 questions: -51.6% (95% bootstrap interval -61.3% to -41.9%).

## Fairness audit (from the proxy log)

| Model | Harness | Requests | Forced settings applied | Answered by | Model that answered | Settings the harness asked for (then normalized) | Tools offered | HTTP errors |
|---|---|---|---|---|---|---|---|---|
| mistral-small-2603 | ours | 1446 | 1446/1446 | FarmShare 2xL40S llama.cpp Mistral-Small-4-119B-2603-MXFP4_MOE-00001-of-00003.gguf, template mistral-small-4-no-role-check.jinja ×1446 | mistralai/mistral-small-2603 ×1446 | model="mistralai/mistral-small-2603" ×1446; temperature=0.0 ×1446; max_tokens=4096 ×1446; reasoning={"effort": "low"} ×1446; usage={"include": true} ×1446 | none (text protocol) | 0 |
| mistral-small-2603 | mini | 1765 | 1765/1765 | FarmShare 2xL40S llama.cpp Mistral-Small-4-119B-2603-MXFP4_MOE-00001-of-00003.gguf, template mistral-small-4-no-role-check.jinja ×1765 | mistralai/mistral-small-2603 ×1765 | model="mistralai/mistral-small-2603" ×1765 | bash | 0 |
