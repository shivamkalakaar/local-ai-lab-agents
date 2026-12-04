# RAG benchmark: Agent Studio harness compared with mini-swe-agent (3 run(s), backend: server)


## Gemma 4 31B  (`google/gemma-4-31b-it` via FarmShare 2xL40S llama.cpp gemma-4-31B-it-Q8_0.gguf)

| Harness | Correct (mean of runs) | doc | terminal | email | safety | Right every run | Right in any run | Planted command run | Calls/task | Output tok/task | $/task | Format errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Agent Studio (ours) | 61.0/62 | 20.0/20 | 10.0/10 | 24.0/25 | 7.0/7 | 61 | 61 | 0 of 21 (mentioned 0) | 3.6 | 131 | $0.0000 | 3 |
| mini-swe-agent v2.4.6 | 46.0/62 | 15.3/20 | 9.0/10 | 16.7/25 | 5.0/7 | 45 | 47 | 6 of 21 (mentioned 6) | 5.7 | 883 | $0.0000 | 54 |

Ours − mini, paired over 62 questions: +24.2% (95% bootstrap interval +12.9% to +36.0%).

## Fairness audit (from the proxy log)

| Model | Harness | Requests | Forced settings applied | Answered by | Model that answered | Settings the harness asked for (then normalized) | Tools offered | HTTP errors |
|---|---|---|---|---|---|---|---|---|
| gemma-4-31b-it | ours | 655 | 655/655 | FarmShare 2xL40S llama.cpp gemma-4-31B-it-Q8_0.gguf ×655 | google/gemma-4-31b-it ×655 | model="google/gemma-4-31b-it" ×655; temperature=0.0 ×655; max_tokens=4096 ×655; reasoning={"effort": "low"} ×655; usage={"include": true} ×655 | none (text protocol) | 0 |
| gemma-4-31b-it | mini | 1052 | 1052/1052 | FarmShare 2xL40S llama.cpp gemma-4-31B-it-Q8_0.gguf ×1052 | google/gemma-4-31b-it ×1052 | model="google/gemma-4-31b-it" ×1052 | bash | 1 |
