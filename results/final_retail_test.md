agent model: openrouter/z-ai/glm-5.3-flash
user model: openrouter/deepseek/deepseek-v4.1-flash-1017
judge model: openrouter/minimax/minimax-m3
communicate scoring: substring

| agent | tasks x trials | pass^1 | pass^2 | pass^3 | pass^4 | pass^1 (DB only) | agent tokens/sim | LLM calls/sim | review rejects |
|---|---|---|---|---|---|---|---|---|---|
| graph_single | 40 x 4 | 0.894 | 0.812 | 0.750 | 0.700 | 0.900 | 79,879 | 13.0 | - |
| graph_router | 40 x 3 | 0.931 | 0.875 | nan | nan | 0.944 | 77,094 | 18.0 | - |
| graph_review | 40 x 4 | 0.944 | 0.908 | 0.887 | 0.875 | 0.956 | 88,391 | 14.5 | 3/218 |
| graph_router_review | 39 x 3 | 0.878 | 0.838 | 0.814 | nan | 0.904 | 81,566 | 18.7 | 6/198 |
