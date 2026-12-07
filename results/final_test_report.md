# Results (test split)

Agent: GLM-5.3-Flash. Customer simulator: DeepSeek V4.1 Flash. Retail grader: MiniMax M3 (93% agreement with tau2's official verdicts, kappa 0.79). pass^k = chance that all k tries of a task succeed. 95% CIs: bootstrap over tasks.


## retail

| version | tasks x tries | pass^1 [95% CI] | pass^4 [95% CI] | pass^1 DB-only | vs single: pass^1 change [95% CI] | vs single: pass^4 change [95% CI] | agent LLM calls/conv | agent tokens/conv | reviewer blocks |
|---|---|---|---|---|---|---|---|---|---|
| graph_single | 40 x 4 | 0.894 [0.83, 0.94] | 0.700 [0.55, 0.85] | 0.900 | - | - | 13.0 | 79,879 | - |
| graph_router | 40 x 4 | 0.919 [0.87, 0.96] | 0.775 [0.65, 0.90] | 0.931 | +0.025 [-0.013, +0.062] | +0.075 [-0.025, +0.175] | 17.8 | 76,130 | - |
| graph_review | 40 x 4 | 0.944 [0.89, 0.99] | 0.875 [0.78, 0.97] | 0.956 | +0.050 [+0.000, +0.113] | +0.175 [+0.075, +0.300] | 14.5 | 88,391 | 3/218 |
| graph_router_review | 40 x 4 | 0.844 [0.74, 0.93] | 0.725 [0.57, 0.85] | 0.869 | -0.050 [-0.138, +0.025] | +0.025 [-0.125, +0.200] | 18.0 | 78,507 | 6/198 |

Reference (tau2-bench's own runs, all tasks, gpt-4.1 as customer): gpt-4.1 0.74 / 0.53; claude-3.7-sonnet 0.79 / 0.60; o4-mini 0.71 / 0.46; gpt-4.1-mini 0.66 / 0.39 (pass^1 / pass^4). Not directly comparable: different customer model and the test split only.

- graph_single: failures with the correct final database that only missed a required statement to the customer: 1.
- graph_router: conversations counted as failures because the agent's output looped until the token cap and could not be parsed, even after tau2's 3 retries: 2.
- graph_router: failures with the correct final database that only missed a required statement to the customer: 2.
- graph_review: conversations where the reviewer blocked an action: 3 (3 of them passed after the agent revised).
- graph_review: failures with the correct final database that only missed a required statement to the customer: 2.
- graph_router_review: conversations counted as failures because the agent's output looped until the token cap and could not be parsed, even after tau2's 3 retries: 6.
- graph_router_review: conversations where the reviewer blocked an action: 6 (6 of them passed after the agent revised).
- graph_router_review: failures with the correct final database that only missed a required statement to the customer: 4.

## airline

| version | tasks x tries | pass^1 [95% CI] | pass^4 [95% CI] | pass^1 DB-only | vs single: pass^1 change [95% CI] | vs single: pass^4 change [95% CI] | agent LLM calls/conv | agent tokens/conv | reviewer blocks |
|---|---|---|---|---|---|---|---|---|---|
| graph_single | 20 x 4 | 0.838 [0.71, 0.94] | 0.650 [0.45, 0.85] | 0.838 | - | - | 15.8 | 116,412 | - |
| graph_router | 20 x 4 | 0.850 [0.71, 0.96] | 0.700 [0.50, 0.90] | 0.850 | +0.013 [-0.037, +0.062] | +0.050 [-0.100, +0.200] | 20.2 | 91,747 | - |
| graph_review | 20 x 4 | 0.850 [0.72, 0.95] | 0.650 [0.45, 0.85] | 0.850 | +0.013 [-0.037, +0.062] | +0.000 [-0.150, +0.150] | 15.6 | 101,821 | 3/79 |
| graph_router_review | 20 x 4 | 0.863 [0.74, 0.96] | 0.750 [0.55, 0.90] | 0.863 | +0.025 [-0.050, +0.100] | +0.100 [-0.100, +0.300] | 21.5 | 106,217 | 1/81 |

Reference (tau2-bench's own runs, all tasks, gpt-4.1 as customer): gpt-4.1 0.56 / 0.40; claude-3.7-sonnet 0.50 / 0.36; o4-mini 0.59 / 0.38; gpt-4.1-mini 0.51 / 0.26 (pass^1 / pass^4). Not directly comparable: different customer model and the test split only.

- graph_review: conversations where the reviewer blocked an action: 3 (3 of them passed after the agent revised).
- graph_router_review: conversations where the reviewer blocked an action: 1 (1 of them passed after the agent revised).
