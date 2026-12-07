agent model: openrouter/z-ai/glm-5.3-flash
user model: openrouter/deepseek/deepseek-v4.1-flash-1017
judge model: openrouter/minimax/minimax-m3
communicate scoring: substring

| agent | tasks x trials | pass^1 | pass^2 | pass^3 | pass^4 | pass^1 (DB only) | agent tokens/sim | LLM calls/sim | review rejects |
|---|---|---|---|---|---|---|---|---|---|
| graph_single | 20 x 4 | 0.838 | 0.750 | 0.688 | 0.650 | 0.838 | 116,412 | 15.8 | - |
| graph_router | 20 x 4 | 0.850 | 0.783 | 0.738 | 0.700 | 0.850 | 91,747 | 20.2 | - |
| graph_review | 20 x 4 | 0.850 | 0.775 | 0.713 | 0.650 | 0.850 | 101,821 | 15.6 | 3/79 |
| graph_router_review | 20 x 4 | 0.863 | 0.792 | 0.762 | 0.750 | 0.863 | 106,217 | 21.5 | 1/81 |
