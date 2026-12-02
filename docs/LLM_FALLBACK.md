# The LLM fallback

The scoring model makes the decision ([SCORING_MODEL.md](SCORING_MODEL.md)). The LLM agent runs
only when scoring cannot produce an answer, or first if you set `DECISION_ENGINE=llm`. Demo mode
never calls it.

## Fallback chain

1. **Scored route**: deterministic cost model over computed candidates.
2. **LLM agent**: gathers data with tools, then recommends.
3. **Heuristic**: fixed rules on weather and delays.
4. **Default metro route**.

A level that raises hands over to the next (`src/utils/fallback_chain.py`).

## The agent (`src/services/llm_agent.py`)

It needs [Ollama](https://ollama.com); other providers are not supported by the agent.

1. **Plan** which information it needs.
2. **Loop** (up to 5 iterations): call tools for weather, this trip's metro status and incidents,
   and bike, driving or walking routes.
3. **Recommend** a route type with reasoning, concerns and confidence, as JSON. Malformed JSON is
   retried.
4. **Reflect** once and revise if it finds a problem.

Each run's steps are traced to `data/trajectories/`. A run takes about two minutes on a local Gemma
model.

## Guardrails (`src/services/guardrails.py`)

Model output is checked before it reaches you:

- Route types are normalised, and unsafe mode and weather combinations are rejected.
- Metro lines and transfers are checked against the line network. The computed plan replaces the
  model's, and the original is kept under `llm_original_metro`.
- Claims about outages and rain are compared with the data the tools actually returned.
- Time estimates far from the computed route are flagged.

Why this much checking: see the evaluation results in [`eval/`](../eval/).

## Settings

```bash
LLM_PROVIDER=ollama
LLM_MODEL=gemma4-e4b-32k
LLM_BASE_URL=http://localhost:11434
LLM_TEMPERATURE=0.3
LLM_MAX_TOKENS=3000   # too low truncates the JSON reply
```

`LLM_MODEL_SIMPLE`, `LLM_MODEL_STANDARD` and `LLM_MODEL_COMPLEX` pick a model per task type
(`src/services/model_router.py`).

## Prompts

Versioned prompt files live in `prompts/`. To compare changes, run promptfoo; the command is at the
top of `promptfooconfig.yaml`.

## Experiments

Tree of Thoughts and self-consistency sampling are implemented and tested but are not used when
serving requests. See `examples/tree_of_thoughts_example.py` and
`examples/self_consistency_example.py`.
