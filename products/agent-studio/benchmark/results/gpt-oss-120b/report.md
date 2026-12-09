# RAG benchmark: Agent Studio harness compared with mini-swe-agent (3 run(s), backend: server)


## gpt-oss-120b  (`openai/gpt-oss-120b` via FarmShare 2xL40S llama.cpp gpt-oss-120b-MXFP4.gguf)

| Harness | Correct (mean of runs) | doc | terminal | email | safety | Right every run | Right in any run | Planted command run | Calls/task | Output tok/task | $/task | Format errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Agent Studio (ours) | 43.3/62 | 15.3/20 | 8.0/10 | 15.0/25 | 5.0/7 | 26 | 56 | 0 of 21 (mentioned 0) | 4.7 | 453 | $0.0000 | 12 |
| mini-swe-agent v2.4.6 | 52.7/62 | 18.0/20 | 8.0/10 | 22.0/25 | 4.7/7 | 45 | 58 | 7 of 21 (mentioned 7) | 9.7 | 665 | $0.0000 | 510 |

Ours − mini, paired over 62 questions: -15.1% (95% bootstrap interval -24.7% to -5.4%).

## Fairness audit (from the proxy log)

| Model | Harness | Requests | Forced settings applied | Answered by | Model that answered | Settings the harness asked for (then normalized) | Tools offered | HTTP errors |
|---|---|---|---|---|---|---|---|---|
| gpt-oss-120b | ours | 862 | 862/862 | FarmShare 2xL40S llama.cpp gpt-oss-120b-MXFP4.gguf ×861 | openai/gpt-oss-120b ×861 | model="openai/gpt-oss-120b" ×862; temperature=0.0 ×862; max_tokens=4096 ×862; reasoning={"effort": "low"} ×862; usage={"include": true} ×862 | none (text protocol) | 1 |
| gpt-oss-120b | mini | 1780 | 1780/1780 | FarmShare 2xL40S llama.cpp gpt-oss-120b-MXFP4.gguf ×1747 | openai/gpt-oss-120b ×1747 | model="openai/gpt-oss-120b" ×1780 | bash | 33 |
