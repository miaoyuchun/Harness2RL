# DeepResearch environment

For both Chat API and vLLM evaluation, see the [standalone evaluation guide](evaluation.md).

The portable environment uses HTTP search/open-page services and an optional
OpenAI-compatible Judge. No internal sandbox SDK is included. The server
implementation and benchmark data are not bundled.

## Service contract

| Call | Request | Expected response |
|---|---|---|
| POST /search | query: string, k: integer | list of pages, or {"results": [...]} |
| POST /open | url and/or docid | list of pages, or {"results": [...]} |
| POST /chat/completions (Judge) | model, messages, temperature | OpenAI-compatible completion |

Pages contain docid, url and text. Judge mode first attempts normalized exact
match, then judges nonempty unmatched answers. Errors/retry exhaustion may score
zero; monitor service errors separately from accuracy. With `must_search=True`, any
answer submission is rejected until at least one valid search request completes;
this check never compares the candidate with gold. Invalid queries or failed
requests do not satisfy it, while a successful search with zero results does. Tools are branch/finish
for main and search/open_page/return for sub. Branch/return are handled internally.

## Standalone evaluation

Copy and edit configs/deepresearch.example.yaml. It contains localhost examples,
not hosted services. The synthetic task JSONL is only a format/example fixture.

```bash
python -m pip install -e '.[api,deepresearch]'
python scripts/eval_deepresearch.py --config configs/deepresearch.example.yaml \
  --max-tasks 1 --concurrency 1 --output outputs/deepresearch.json
```

Policy and Judge keys may be supplied via OPENAI_API_KEY and FLEETOR_JUDGE_API_KEY.
The YAML loader does not interpolate shell variables; edit endpoint/model fields
in your local copy. Do not store real credentials in versioned YAML.

## Task schema

Environment execution and Slime prompt preparation share one parser. JSONL and
Parquet accept the same forms, including Parquet list-valued prompt columns:

```json
{"question": "Capital of France?", "answer": "Paris"}
{"extra_info": {"query": "Capital of France?", "answer": "Paris"}}
{"extra_info.query": "Capital of France?", "extra_info.answer": "Paris"}
```

Message-list `prompt` fields are also accepted. Question precedence is nested
extra_info query/problem_statement/prompt, then dotted extra_info fields, then
flat prompt/question/problem_statement. Empty questions, empty files and missing
files fail explicitly. Judge/exact-match environments additionally require a
nonempty gold answer; finish-only tasks can omit it. Prompt records exclude gold
answers and retain a numeric row index to select the same original task.

## Slime rollout example

Follow [the Slime example setup](../examples/rl_frameworks/slime/README.md), including adding
`$HARNESS_ROOT/examples/rl_frameworks/slime` to worker PYTHONPATH. There is no separate adapter installation.

Use `FLEETOR_TASK_MODULE=slime_example.tasks.browsecomp` and
`FLEETOR_HARNESS_TYPE=branch`. Set FLEETOR_BROWSECOMP_TASK_FILE,
FLEETOR_SEARCH_SERVICE_URL and (for judge reward) FLEETOR_JUDGE_API_BASE explicitly.
FLEETOR_JUDGE_MODEL names the deployed judge model. Generate Slime prompt records:

```bash
python -m slime_example.make_browsecomp_prompt_data \
  --in /path/to/tasks.jsonl --out /path/to/prompts.jsonl
```

The converter uses numeric row IDs and excludes gold answers from prompt records.
Provide prompts.jsonl as Slime's prompt-data and retain the original task file for
the environment. Existing sample metadata / eval YAML overrides are described in
the BrowseComp task factory; training services must not be inferred from defaults.

DeepResearch currently selects the strict serial branch profile. Its shared
execution and environment code is retained, while generic local branch examples
use the non-strict profile. Both need their own settings verified when adapting.
