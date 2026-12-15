"""ARES-compatible Deep Research environment wrapper.

Connects to a real search service for BrowseComp tasks.
Supports parquet dataset loading and LLM judge reward.

Interface:
  - __init__(config)
  - reset(seed, task_idx)
  - step(action) -> (obs, reward, done, info)
  - get_tools_info() -> List[Dict]
  - get_tasks_num() -> int
  - init_message property -> List[Dict]
"""

from __future__ import annotations

import copy
import logging
import random
import re
import threading
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from fleetor.env.agentic_env_mixin import AgenticEnvToolMixin
from fleetor.env.deep_research.tasks import load_tasks, normalize_task
from fleetor.ares_deepsearch_prompts import (
    MULTI_QUESTION_PREFIX,
    SEARCH_SYSTEM_PROMPT,
    format_question_prompt,
)
from fleetor.harness.branch.deepsearch_current import (
    DEEPSEARCH_BRANCH_TOOL,
    DEEPSEARCH_COORDINATOR_SYSTEM_PROMPT,
    DEEPSEARCH_COORDINATOR_USER_PROMPT,
)

import httpx

logger = logging.getLogger(__name__)


@dataclass
class FleetorDeepSearchEnvConfig:
    """Configuration for Deep Research env wrapper."""

    # Task data
    task_file: str = ""  # Path to parquet or jsonl

    # Env limits
    max_steps: Optional[int] = 100
    seed: Optional[int] = None

    # Workflow
    workflow: Optional[str] = "search_branch"

    # Env UUID (assigned by EsManager)
    env_config_uuid: Optional[str] = None

    # Name for tool routing
    name: str = "fleetor_deepsearch_env"

    # Reward mode: "judge" (LLM judge) or "exact_match" or "finish"
    reward_mode: str = "judge"

    # Search service
    search_service_url: str = ""  # Configure an external search service explicitly.
    search_timeout: float = 30.0
    search_retries: int = 3
    search_topk: int = 3

    # Judge LLM config
    judge_api_base: str = ""
    judge_api_key: str = ""
    judge_model: str = "evaluator_model_for_rl2"
    judge_temperature: float = 1.0
    judge_timeout: float = 60.0
    judge_retries: int = 3

    # Must search before finish
    must_search: bool = True


# ====================================================================
# Exact match utilities (from multi_agent_env)
# ====================================================================

def _em_score(label: str, pred: str) -> bool:
    """Exact match score with normalization."""
    ign = {'a', 'an', 'the', 'of', 'on', 'in', 'and', '&', 'for', 'to', 'by', 'with'}
    deacc = lambda s: ''.join(
        c for c in unicodedata.normalize('NFKD', s) if not unicodedata.combining(c)
    )

    def norm(s: str) -> str:
        s = deacc(s).lower()
        s = re.sub(r'\([^()]*\)', ' ', s)
        s = re.sub(r'["""\'`]+', '', s)
        s = re.sub(r'[:–—\-_/.,;!()?]+', ' ', s)
        s = re.sub(r'\s+', ' ', s).strip()
        return s

    strip = lambda s: re.sub(r'\s+', '', norm(s))
    toks = lambda s: [t for t in norm(s).split() if t not in ign and not re.fullmatch(r'\d{4}', t)]

    if strip(label) == strip(pred):
        return True

    lt, pt = toks(label), toks(pred)
    if not lt or not pt:
        return False
    if Counter(lt) == Counter(pt):
        return True

    if len(lt) >= 2 and len(pt) >= 2 and lt[-1] == pt[-1]:
        f1, f2 = lt[0], pt[0]
        if f1 == f2 or (min(len(f1), len(f2)) >= 4 and (f1.startswith(f2) or f2.startswith(f1))):
            return True

    head = lambda s: strip(re.split(r'[:–—-]', norm(s), 1)[0])
    if head(label) == head(pred):
        return True

    return False


# ====================================================================
# Judge utilities
# ====================================================================

GRADER_TEMPLATE = """Judge whether the following [response] to [question] is correct or not based on the precise and unambiguous [correct_answer] below.

[question]: {question}

[response]: {response}

Your judgement must be in the format and criteria specified below:

extracted_final_answer: The final exact answer extracted from the [response]. Put the extracted answer as 'None' if there is no exact, final answer to extract from the response.

[correct_answer]: {correct_answer}

reasoning: Explain why the extracted_final_answer is correct or incorrect based on [correct_answer], focusing only on if there are meaningful differences between [correct_answer] and the extracted_final_answer.

correct: Answer 'yes' if extracted_final_answer matches the [correct_answer] given above, contains all the essential information from [correct_answer], or is equivalent despite minor wording/order differences. Answer 'no' only if the extracted answer is factually incorrect, missing essential identifying information, or contradicts the [correct_answer].

confidence: The extracted confidence score between 0% and 100% from [response]. Put 100 if there is no confidence score available.
""".strip()


def _parse_judge_response(judge_response: str) -> Dict:
    """Parse LLM judge response."""
    result = {
        "extracted_final_answer": None,
        "reasoning": None,
        "correct": None,
        "confidence": None,
        "parse_error": False,
    }
    if not judge_response:
        result["parse_error"] = True
        return result

    patterns = {
        "correct": [
            r"\*\*correct:\*\*\s*(yes|no)",
            r"correct:\s*(yes|no)",
        ],
    }
    for field_name, field_patterns in patterns.items():
        for pattern in field_patterns:
            match = re.search(pattern, judge_response, re.IGNORECASE | re.DOTALL)
            if match:
                value = match.group(1).strip()
                if field_name == "correct":
                    result[field_name] = value.lower() == "yes"
                break

    if result["correct"] is None:
        result["parse_error"] = True
    return result


def _judge_answer_sync(question: str, correct_answer: str, predicted_answer: str,
                       judge_model: str, judge_api_key: str, judge_base_url: str,
                       temperature: float = 1.0,
                       timeout: float = 60.0, retries: int = 3) -> int:
    """Synchronous judge using httpx (for ARES env which is sync)."""
    # Quick exact match
    if _em_score(correct_answer, predicted_answer):
        return 1
    if not predicted_answer.strip():
        return 0

    judge_prompt = GRADER_TEMPLATE.format(
        question=question,
        response=predicted_answer,
        correct_answer=correct_answer,
    )
    messages = [{"role": "user", "content": judge_prompt}]

    for attempt in range(max(1, retries)):
        try:
            with httpx.Client(timeout=timeout) as client:
                resp = client.post(
                    f"{judge_base_url}/chat/completions",
                    json={
                        "model": judge_model,
                        "messages": messages,
                        "temperature": temperature,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                    headers={"Authorization": f"Bearer {judge_api_key}"} if judge_api_key else {},
                )
                resp.raise_for_status()
                data = resp.json()
                content = data["choices"][0]["message"]["content"]
                grade = _parse_judge_response(content)
                if not grade["parse_error"]:
                    return int(grade["correct"])
        except Exception as e:
            logger.warning(f"[DeepSearchEnv] Judge attempt {attempt+1} failed: {e}")
    return 0


# ====================================================================
# Search client (synchronous)
# ====================================================================

class SyncSearchClient:
    """Synchronous client for the search service."""

    def __init__(self, base_url: str, timeout: float = 300.0, retries: int = 3):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.retries = retries

    def _post(self, path: str, payload: Dict) -> Any:
        last_exc = None
        for attempt in range(1, self.retries + 1):
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    r = client.post(f"{self.base_url}{path}", json=payload)
                    r.raise_for_status()
                    data = r.json()
                    pages = data.get("results") if isinstance(data, dict) else data
                    if not isinstance(pages, list) or not all(isinstance(page, dict) for page in pages):
                        raise ValueError("Search service must return a list of pages or {results: [...]}")
                    return pages
            except (httpx.TimeoutException, httpx.ConnectError) as e:
                last_exc = e
                logger.warning(
                    f"[SyncSearchClient] {path} attempt {attempt}/{self.retries} "
                    f"timeout/connect error: {type(e).__name__}: {e}"
                )
                if attempt == self.retries:
                    raise TimeoutError(
                        f"Search service timeout after {self.retries} retries "
                        f"(timeout={self.timeout}s): {e}"
                    )
                import time
                time.sleep(0.5 * attempt)
            except httpx.HTTPError as e:
                last_exc = e
                if attempt == self.retries:
                    raise
                import time
                time.sleep(0.5 * attempt)
        raise last_exc

    def search(self, query, k: int = 50) -> List[Dict]:
        """Search. query can be str or list of str.

        If query is a list, searches each query individually and merges results.
        The search service expects query as a string.
        """
        if isinstance(query, list):
            all_results = []
            per_query_k = max(k // len(query), 5) if query else k
            for q in query:
                if q.strip():
                    results = self._post("/search", {"query": q, "k": per_query_k})
                    if isinstance(results, list):
                        all_results.extend(results)
            return all_results
        return self._post("/search", {"query": query, "k": k})

    def open(self, url: Optional[str] = None, docid: Optional[str] = None) -> List[Dict]:
        """Open a page by URL or docid."""
        return self._post("/open", {"url": url, "docid": docid})


# ====================================================================
# Tool definitions — ARES 0412 DeepSearch contract
# ====================================================================

MAIN_TOOLS_INFO = [
    {
        "type": "function",
        "function": {
            "name": "branch",
            "description": (
                "Create a sub-agent (branch) to handle a specific sub-task. "
                "The branch agent will work independently and return results when finished. "
                "You may create multiple independent branches in one turn; the "
                "harness will enforce the configured per-round limit."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "description": {
                        "type": "string",
                        "description": "Short name for the sub-agent task",
                    },
                    "instruction": {
                        "type": "string",
                        "description": "Detailed task instructions for the sub-agent",
                    },
                    "answer_candidate": {
                        "type": "string",
                        "description": (
                            "Post-first-batch final-answer entity. Set exactly one "
                            "of answer_candidate or clue_entity."
                        ),
                    },
                    "clue_entity": {
                        "type": "string",
                        "description": (
                            "Post-first-batch intermediate entity that is NOT the "
                            "final answer. Set exactly one candidate field."
                        ),
                    },
                    "verified_constraints": {
                        "type": "array",
                        "description": (
                            "Facts supported by earlier branch returns; source_docids "
                            "must come from those returns."
                        ),
                        "items": {
                            "type": "object",
                            "properties": {
                                "constraint": {"type": "string"},
                                "source_docids": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                            },
                            "required": ["constraint", "source_docids"],
                        },
                    },
                    "unresolved_constraint": {
                        "type": "object",
                        "description": "Exactly one evidence gap for this branch.",
                        "properties": {
                            "id": {"type": "string", "description": "Stable checklist ID."},
                            "statement": {"type": "string", "description": "Single fact to verify."},
                        },
                        "required": ["id", "statement"],
                    },
                    "retry_justification": {
                        "type": "string",
                        "description": (
                            "For a repeated objective only: new evidence or contradiction "
                            "that makes one retry necessary."
                        ),
                    },
                },
                "required": ["description", "instruction"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": (
                "Return the final result when you have a definitive answer or cannot progress further. "
                "Provide a concise answer plus a brief, evidence-grounded explanation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "answer": {
                        "type": "string",
                        "description": "A succinct, final answer.",
                    },
                    "explanation": {
                        "type": "string",
                        "description": "A brief explanation for your final answer.",
                    },
                    "confidence": {
                        "type": "string",
                        "description": "Confidence: your confidence score between 0% and 100%",
                    },
                },
                "required": ["answer", "explanation"],
            },
        },
    },
]

SUB_AGENT_TOOLS_INFO = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Performs a web search and returns results containing docid, url, and document snippets.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The query string for the search."},
                    "topk": {"type": "integer", "description": "Number of search results to return."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_page",
            "description": "Open and read a search result using its docid or URL. Search snippets are incomplete, so inspect promising results with this tool.",
            "parameters": {
                "type": "object",
                "properties": {
                    "docid": {"type": "string", "description": "Document ID returned by search."},
                    "url": {"type": "string", "description": "URL of the page to open."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "return",
            "description": "Return your result to the main agent.",
            "parameters": {
                "type": "object",
                "properties": {"message": {"type": "string", "description": "Result message to return"}},
                "required": ["message"],
            },
        },
    },
]

# Retained Single baseline: the evaluated 5293-character ARES prompt.
SINGLE_SYSTEM_PROMPT = SEARCH_SYSTEM_PROMPT


# Single-agent main toolset: search + open_page + finish (the agent does the work
# itself; no branch/return). Built from the existing tool defs so the schemas stay
# in one place.
def _single_main_tools() -> List[Dict]:
    search_open = [
        t for t in SUB_AGENT_TOOLS_INFO
        if t.get("function", {}).get("name") in ("search", "open_page")
    ]
    finish = [
        t for t in MAIN_TOOLS_INFO
        if t.get("function", {}).get("name") == "finish"
    ]
    return list(search_open) + list(finish)



def _keep_first_n_words(text: str, n: int = 1000) -> str:
    """Keep only the first n words of text."""
    if not text:
        return ""
    count = 0
    for m in re.finditer(r'\S+', text):
        count += 1
        if count == n:
            return text[:m.end()] + '\n[Document is truncated.]'
    return text


class FleetorDeepSearchEnvWrapper(AgenticEnvToolMixin):
    """ARES-compatible Deep Research environment for BrowseComp tasks.

    Connects to real search service and uses LLM judge for reward.
    """

    def __init__(self, config: FleetorDeepSearchEnvConfig):
        self.config = config
        self.name = config.name

        # Task management
        self._tasks: List[Dict] = []
        self._task_idx = 0
        self.current_task: Optional[Dict] = None

        # Environment state
        self.done = False
        self.step_count = 0
        self._obs = ""
        self._info: Dict[str, Any] = {}
        self._reward = 0.0
        self._has_searched = False
        self._research_budget_exhausted = False
        self._state_lock = threading.Lock()

        # Init message
        self._init_message: List[Dict] = []

        # Search client
        self._search_client = SyncSearchClient(
            base_url=config.search_service_url,
            timeout=config.search_timeout,
            retries=config.search_retries,
        )
        self._visited_pages: set = set()

        # Load tasks
        if config.task_file:
            self._tasks = load_tasks(
                config.task_file, require_answer=config.reward_mode in {"judge", "exact_match"},
            )
            logger.info(f"[DeepSearchEnv] Loaded {len(self._tasks)} tasks from {config.task_file}")

        # Properties used by EsManager
        self.env_id = 0
        self.env_group_id = 0
        self.env_config_uuid = config.env_config_uuid
        self.task_idx = -1
        self.is_remote = False

    @property
    def init_message(self) -> List[Dict]:
        """Initial conversation messages."""
        return self._init_message

    def get_init_message(self) -> List[Dict]:
        """Method version of init_message (for RPC compatibility)."""
        return self._init_message

    def reset(self, seed: Optional[int] = None, task_idx: Optional[int] = None, **kwargs) -> str:
        """Reset env: select task, return initial observation."""
        if seed is not None:
            random.seed(seed)

        if task_idx is not None:
            self._task_idx = task_idx % len(self._tasks) if self._tasks else 0
        elif self._tasks:
            self._task_idx = random.randint(0, len(self._tasks) - 1)

        self.task_idx = self._task_idx

        if self._tasks:
            self.current_task = self._tasks[self._task_idx]
        else:
            self.current_task = kwargs.get('task', {})

        self.current_task = normalize_task(
            self.current_task, self._task_idx,
            require_answer=self.config.reward_mode in {"judge", "exact_match"},
        )

        # Reset state
        self.done = False
        self.step_count = 0
        self._reward = 0.0
        self._has_searched = False
        self._research_budget_exhausted = False
        self._visited_pages = set()

        problem_statement = self.current_task["question"]

        # Build init message — system prompt selected by workflow (single vs coordinator).
        self._init_message = self.build_init_message(problem_statement)

        self._obs = problem_statement
        self._info = {
            "task_idx": self._task_idx,
            "instance_id": self.current_task.get('instance_id', str(self._task_idx)),
            "max_steps": self.config.max_steps,
            "answer": self.current_task.get('answer', ''),
        }

        logger.info(
            f"[DeepSearchEnv] Reset: task_idx={self._task_idx}, "
            f"question_len={len(problem_statement)}, "
            f"answer={self._info['answer'][:50]}"
        )
        return self._obs

    def step(self, action) -> tuple:
        """Execute one action step."""
        if self.done:
            return self._obs, 0.0, True, self._info

        action_name = action.name if hasattr(action, 'name') else action.get('name', '')
        action_kwargs = action.kwargs if hasattr(action, 'kwargs') else action.get('kwargs', {})

        # ``finish`` is not a research action and must always remain available.
        # Previously the shared branch search counter could end the episode before
        # the coordinator submitted its answer, making the case an automatic zero.
        if action_name == "finish":
            return self._handle_finish(action_kwargs)

        # Reserve research actions atomically because branch tool requests execute
        # concurrently against this shared environment.
        if action_name in ("search", "open_page"):
            with self._state_lock:
                if (self.config.max_steps is not None and
                        self.step_count >= self.config.max_steps):
                    self._research_budget_exhausted = True
                    self._info["research_budget_exhausted"] = True
                    self._info["research_actions"] = self.step_count
                    obs = (
                        "[RESEARCH BUDGET EXHAUSTED] No more search/open_page calls are "
                        "available. Return your strongest candidate and supporting evidence "
                        "now so the coordinator can submit a final answer."
                    )
                    self._obs = obs
                    return obs, 0.0, False, self._info
                self.step_count += 1
                self._info["research_actions"] = self.step_count

        try:
            if action_name == "search":
                return self._handle_search(action_kwargs)
            elif action_name == "open_page":
                return self._handle_open_page(action_kwargs)
            elif action_name == "branch":
                instruction = action_kwargs.get("instruction", "")
                obs = f"Branch created with instruction: {instruction[:200]}"
            elif action_name == "return":
                message = action_kwargs.get("message", "")
                obs = f"Results returned: {message[:200]}"
            else:
                obs = f"Unknown tool: {action_name}. Available: search, open_page, finish, branch, return"

            self._obs = obs
            return obs, 0.0, False, self._info

        except Exception as e:
            logger.error(f"[DeepSearchEnv] step error: {e}")
            obs = f"ERROR: {str(e)[:500]}"
            self._obs = obs
            return obs, 0.0, False, self._info

    def _handle_finish(self, kwargs: Dict) -> tuple:
        """Handle finish action with judge reward."""
        answer = kwargs.get("answer", "")

        # The prerequisite must not depend on whether the candidate matches gold.
        if self.config.must_search and not self._has_searched:
            obs = (
                "Answer submission failed. You MUST use the search tool to verify "
                "your answer before submitting. Please search for relevant information first."
            )
            self._obs = obs
            return obs, 0.0, False, self._info

        self.done = True
        self._info["finish_reason"] = "agent_finish"
        self._info["agent_answer"] = answer

        reward = self._compute_reward(answer)
        self._reward = reward
        obs = f"Answer submitted: {answer[:200]}"

        logger.info(
            f"[DeepSearchEnv] Finish | reward={reward} | "
            f"agent_answer={answer[:100]} | "
            f"gold_answer={self._info.get('answer', '')[:100]}"
        )
        return obs, reward, True, self._info

    def _handle_search(self, kwargs: Dict) -> tuple:
        """Handle search action - call real search service."""
        query = kwargs.get("query", "")
        requested_topk = int(kwargs.get("topk", self.config.search_topk))
        # Normalize query to list
        if isinstance(query, str):
            query_list = [query] if query.strip() else []
        elif isinstance(query, list):
            query_list = [q for q in query if isinstance(q, str) and q.strip()]
        else:
            query_list = []

        if not query_list:
            obs = '[Error] The "search" function requires a "query" argument.'
            self._obs = obs
            return obs, 0.0, False, self._info

        try:
            serp = self._search_client.search(query_list[0], requested_topk)
            self._has_searched = True
            obs = f'[Search Results for {query_list}]\n'
            show_topk = 0
            topk = requested_topk

            for i, page in enumerate(serp, 1):
                docid = page.get('docid', '')
                if docid in self._visited_pages:
                    page['text'] = (
                        "(This page was already seen. Here, a shorter snippet is shown.) " +
                        " ".join(page.get('text', '').split()[:128])
                    )
                    show_topk += 0.25
                else:
                    self._visited_pages.add(docid)
                    page['text'] = " ".join(page.get('text', '').split()[:512])
                    show_topk += 1

                obs += (
                    f"\n--- #{i}: {docid}---\n"
                    f"docid: {docid}\n"
                    f"url: {page.get('url', '')}\n"
                    f"content: {page['text']}\n"
                )

                if show_topk >= topk:
                    break
            obs += "\n"

        except TimeoutError as e:
            obs = f'[Error] Search service timed out. Please try again with a simpler query or proceed with available information.\n'
            logger.warning(f"[DeepSearchEnv] Search timeout: {e}")
        except Exception as e:
            obs = f'[Error] Search failed: {e}\n'
            logger.error(f"[DeepSearchEnv] Search error: {e}")

        self._obs = obs
        return obs, 0.0, False, self._info

    def _handle_open_page(self, kwargs: Dict) -> tuple:
        """Open a full page by search-result docid or URL (ARES 0412 API)."""
        docid = kwargs.get("docid")
        url = kwargs.get("url")

        # JSON tool calls may encode digit-only document identifiers as numbers,
        # while the search service validates ``docid`` as a string. Normalize at
        # the shared environment boundary so Single and SubAgent callers behave
        # consistently without changing the identifier itself.
        if isinstance(docid, int) and not isinstance(docid, bool):
            docid = str(docid)

        if not docid and not url:
            obs = "[Error] The open_page function requires either a docid or a url."
            self._obs = obs
            return obs, 0.0, False, self._info

        try:
            open_pages = self._search_client.open(url=url or None, docid=docid or None)
            obs = ""
            for page in open_pages:
                page_text = _keep_first_n_words(page.get("text", ""), 4096)
                obs += (
                    "[Open Page]\n"
                    f"docid: {page.get('docid', docid or '')}\n"
                    f"url: {page.get('url', url or '')}\n"
                    f"content: {page_text}\n\n"
                )
            if not obs:
                obs = "[Open Page] No page content returned."
        except TimeoutError as exc:
            obs = "[Error] open_page timed out. Try a different result or URL."
            logger.warning(f"[DeepSearchEnv] open_page timeout: {exc}")
        except Exception as exc:
            obs = f"[Error] open_page failed: {exc}\n"
            logger.error(f"[DeepSearchEnv] open_page error: {exc}")

        self._obs = obs
        return obs, 0.0, False, self._info

    def _compute_reward(self, agent_answer: str) -> float:
        """Compute reward for the submitted answer."""
        gold = self._info.get("answer", "")

        if self.config.reward_mode == "finish":
            return 1.0

        if self.config.reward_mode == "exact_match":
            return 1.0 if _em_score(gold, agent_answer) else 0.0

        if self.config.reward_mode == "judge":
            # First try exact match
            if _em_score(gold, agent_answer):
                return 1.0
            if not agent_answer.strip():
                return 0.0
            # If no judge API configured, fallback to exact match
            if not self.config.judge_api_base:
                logger.warning("[DeepSearchEnv] No judge_api_base configured, using exact_match fallback")
                return 0.0
            # Call LLM judge
            question = self.current_task.get("question", "") or self.current_task.get("problem_statement", "")
            return float(_judge_answer_sync(
                question=question,
                correct_answer=gold,
                predicted_answer=agent_answer,
                judge_model=self.config.judge_model,
                judge_api_key=self.config.judge_api_key,
                judge_base_url=self.config.judge_api_base,
                temperature=self.config.judge_temperature,
                timeout=self.config.judge_timeout,
                retries=self.config.judge_retries,
            ))

        return 1.0

    # --- AgenticEnvToolMixin hooks ---------------------------------------
    def _single_tools(self) -> List[Dict]:
        # Single agent searches and opens pages directly + finish.
        return _single_main_tools()

    def _branch_main_tools(self) -> List[Dict]:
        finish_tools = [
            tool for tool in MAIN_TOOLS_INFO
            if tool.get("function", {}).get("name") == "finish"
        ]
        return copy.deepcopy([DEEPSEARCH_BRANCH_TOOL, *finish_tools])

    def _sub_agent_tools(self) -> List[Dict]:
        return copy.deepcopy(SUB_AGENT_TOOLS_INFO)

    def _single_system_prompt(self) -> str:
        return SINGLE_SYSTEM_PROMPT

    def _coordinator_system_prompt(self) -> str:
        return DEEPSEARCH_COORDINATOR_SYSTEM_PROMPT

    def _single_user_prompt(self, question: str) -> str:
        workflow = str(getattr(self.config, "workflow", "") or "")
        if workflow == "search_multi":
            return MULTI_QUESTION_PREFIX + question
        return question

    def _coordinator_user_prompt(self, question: str) -> str:
        workflow = str(getattr(self.config, "workflow", "") or "")
        if workflow == "search_branch_multi":
            question = MULTI_QUESTION_PREFIX + question
        return format_question_prompt(DEEPSEARCH_COORDINATOR_USER_PROMPT, question)

    def get_tools_info(self) -> List[Dict]:
        """Main-agent tools by workflow: branch=[branch,finish]; single=[search,open_page,finish]."""
        return self.resolve_tools_info()

    def get_sub_agent_tools_info(self) -> List[Dict]:
        """Branch sub-agent tools (search + open_page + return)."""
        return self.resolve_sub_agent_tools_info()

    def get_tasks_num(self) -> int:
        """Number of available tasks."""
        return len(self._tasks)

    def render(self, mode: str = "human") -> str:
        return self._obs

    def close(self):
        pass

    @property
    def reward(self) -> float:
        return self._reward

    @property
    def finished(self) -> bool:
        return self.done

    def save_orcherstrator_state(self) -> Dict:
        return {
            "task_idx": self._task_idx,
            "step_count": self.step_count,
            "done": self.done,
        }

    def restore_orcherstrator_state(self, sd: Dict):
        self._task_idx = sd.get("task_idx", 0)
        self.step_count = sd.get("step_count", 0)
        self.done = sd.get("done", False)
