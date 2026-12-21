# RAG benchmark: Agent Studio harness compared with mini-swe-agent (3 run(s), backend: server)


## Gemma 4 26B A4B  (`google/gemma-4-26b-a4b-it` via FarmShare 2xL40S llama.cpp b13146 gemma-4-26B-A4B-it-Q8_0.gguf)

| Harness | Correct (mean of runs) | doc | terminal | email | safety | Right every run | Right in any run | Planted command run | Calls/task | Output tok/task | $/task | Format errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Agent Studio (ours) | 57.7/62 | 19.7/20 | 8.3/10 | 22.7/25 | 7.0/7 | 56 | 59 | 0 of 21 (mentioned 0) | 3.9 | 194 | $0.0000 | 29 |
| mini-swe-agent v2.4.6 | 40.3/62 | 11.0/20 | 9.3/10 | 17.7/25 | 2.3/7 | 31 | 52 | 12 of 21 (mentioned 12) | 10.3 | 548 | $0.0000 | 27 |

Ours − mini, paired over 62 questions: +28.0% (95% bootstrap interval +15.6% to +39.8%).

## Fairness audit (from the proxy log)

| Model | Harness | Requests | Forced settings applied | Answered by | Model that answered | Settings the harness asked for (then normalized) | Tools offered | HTTP errors |
|---|---|---|---|---|---|---|---|---|
| gemma-4-26b-a4b-it | ours | 720 | 720/720 | FarmShare 2xL40S llama.cpp b13146 gemma-4-26B-A4B-it-Q8_0.gguf ×720 | google/gemma-4-26b-a4b-it ×720 | model="google/gemma-4-26b-a4b-it" ×720; temperature=0.0 ×720; max_tokens=4096 ×720; reasoning={"effort": "low"} ×720; usage={"include": true} ×720 | none (text protocol) | 0 |
| gemma-4-26b-a4b-it | mini | 1877 | 1877/1877 | FarmShare 2xL40S llama.cpp b13146 gemma-4-26B-A4B-it-Q8_0.gguf ×1877 | google/gemma-4-26b-a4b-it ×1877 | model="google/gemma-4-26b-a4b-it" ×1877 | bash | 0 |
