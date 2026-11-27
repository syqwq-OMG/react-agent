// CS336-Agent Assignment 1: ReAct from Scratch
// Compiled with Typst 0.15+

#let cardinal = rgb("#8C1515")
#let ink = rgb("#1F2328")
#let muted = rgb("#57606A")
#let border_gray = rgb("#D0D7DE")
#let bg_soft = rgb("#F8F9FA")
#let bg_warm = rgb("#FDF8F6")
#let bg_code = rgb("#F3F4F6")
#let accent_blue = rgb("#1D4ED8")
#let bg_blue = rgb("#F0F6FF")

#set document(
  title: "CS336-Agent Assignment 1: ReAct from Scratch",
  author: "CS336-Agent Self-Study Track",
)

#set page(
  paper: "us-letter",
  margin: (x: 0.78in, top: 0.85in, bottom: 0.8in),
  header: context {
    if counter(page).get().first() > 1 {
      set text(size: 8.3pt, fill: muted)
      grid(
        columns: (1fr, 1fr),
        align(left)[CS336-Agent: Agents from Scratch],
        align(right)[Assignment 1: ReAct (Yao et al., 2023)],
      )
      v(2pt)
      line(length: 100%, stroke: 0.45pt + border_gray)
    }
  },
  footer: context {
    set text(size: 8.3pt, fill: muted)
    line(length: 100%, stroke: 0.45pt + border_gray)
    v(3pt)
    grid(
      columns: (1fr, 1fr),
      align(left)[Version 1.0 — Pure Python (No Agent Frameworks)],
      align(right)[Page #counter(page).display("1 of 1", both: true)],
    )
  },
)

#set text(
  font: ("Libertinus Serif", "New Computer Modern"),
  size: 9.8pt,
  fill: ink,
  lang: "en",
)

#set par(
  justify: false,
  leading: 0.58em,
  spacing: 0.75em,
)

#set heading(numbering: "1.1")

#show heading.where(level: 1): it => {
  v(0.8em)
  block(breakable: false)[
    #set text(size: 13.5pt, weight: "bold", fill: cardinal)
    #it
    #v(-4pt)
    #line(length: 100%, stroke: 0.8pt + cardinal.lighten(60%))
  ]
  v(0.3em)
}

#show heading.where(level: 2): it => {
  v(0.55em)
  block(breakable: false)[
    #set text(size: 11.2pt, weight: "bold", fill: ink)
    #it
  ]
  v(0.2em)
}

// #show raw.where(block: false): it => {
//   box(
//     fill: bg_code,
//     inset: (x: 3.5pt, y: 1.5pt),
//     outset: (y: 1pt),
//     radius: 2.5pt,
//     text(font: "DejaVu Sans Mono", size: 8.6pt, fill: rgb("#111827"), it),
//   )
// }

#show raw.where(block: true): it => {
  block(
    width: 100%,
    fill: bg_code,
    stroke: 0.6pt + border_gray,
    inset: 9pt,
    radius: 4pt,
    text(size: 8.3pt, fill: rgb("#111827"), it),
  )
}

// CS336-style Problem Box
#let problem(id, title, points, body) = {
  v(0.45em)
  block(
    width: 100%,
    breakable: true,
    fill: bg_warm,
    stroke: (left: 3pt + cardinal, rest: 0.6pt + border_gray),
    radius: (right: 4pt),
    inset: (x: 11pt, y: 9.5pt),
  )[
    #text(weight: "bold", size: 10.6pt, fill: cardinal)[
      Problem (#raw(id)): #title
    ]
    #h(1fr)
    #box(
      fill: cardinal.lighten(88%),
      inset: (x: 6pt, y: 2pt),
      radius: 3pt,
      text(size: 8.5pt, weight: "bold", fill: cardinal)[#points pts],
    )
    #v(0.35em)
    #body
  ]
  v(0.45em)
}

// Implementation Note / Pitfall Callout
#let note_box(title, body) = {
  v(0.25em)
  block(
    width: 100%,
    breakable: true,
    fill: bg_blue,
    stroke: (left: 2.5pt + accent_blue, rest: 0.5pt + accent_blue.lighten(70%)),
    radius: (right: 3pt),
    inset: (x: 10pt, y: 8pt),
  )[
    #text(weight: "bold", size: 9.5pt, fill: accent_blue)[#title]
    #v(0.2em)
    #set text(size: 9.5pt)
    #body
  ]
  v(0.25em)
}

// Deliverable line inside Problem boxes
#let deliverable(body) = {
  block(breakable: false, width: 100%)[
    #v(0.25em)
    #line(length: 100%, stroke: 0.4pt + cardinal.lighten(72%))
    #v(0.15em)
    *Deliverable:* #body
  ]
}

// ============================================================================
// TITLE BANNER
// ============================================================================
#block(
  width: 100%,
  fill: bg_soft,
  stroke: (top: 3.5pt + cardinal, bottom: 0.8pt + border_gray),
  inset: (x: 14pt, y: 14pt),
)[
  #text(size: 9.5pt, weight: "bold", fill: cardinal, tracking: 0.8pt)[
    CS336-AGENT: AGENTS FROM SCRATCH
  ]
  #v(3pt)
  #text(size: 19pt, weight: "bold", fill: ink)[
    Assignment 1: Implementing ReAct from Scratch
  ]
  #v(3pt)
  #text(size: 10.5pt, fill: muted, style: "italic")[
    Synergizing Reasoning and Acting in Language Models (Yao et al., ICLR 2023) — Without Agent Frameworks
  ]
]

#v(0.6em)

// ============================================================================
// SECTION 1: OVERVIEW
// ============================================================================
= Assignment Overview

Modern LLM agent frameworks (LangChain, LangGraph, LlamaIndex, CrewAI, etc.) obscure the surprisingly simple—and surprisingly delicate—mechanics that make language agents work: prompt formatting, stop-sequence control, deterministic parsing, stateful tool execution, loop detection, error recovery, token accounting, and empirical evaluation.

In the spirit of Stanford's CS336 (*Language Modeling from Scratch*), this assignment asks you to build a complete, faithful, and well-tested implementation of the *ReAct* agent architecture from Yao et al. (2023), *"ReAct: Synergizing Reasoning and Acting in Language Models"*, using *pure Python and raw HTTP calls only*.

== What You Will Implement

By the end of this assignment, you will have built from scratch:
+ A *deterministic local Wikipedia environment* (`WikiEnv`) supporting the exact `Search[entity]`, `Lookup[keyword]`, and `Finish[answer]` interface from Yao et al. (2023).
+ A *strict yet resilient ReAct output parser* capable of handling multiline thoughts, nested brackets, Act-only outputs, and hallucinated `Observation:` truncation.
+ A *raw OpenAI-compatible HTTP client* built directly on `httpx` with stop-sequence handling, exponential-backoff retries, and exact token/latency tracking.
+ A *few-shot prompt builder* for all four prompting paradigms (`standard`, `cot`, `act_only`, `react`) with principled context-budget truncation.
+ The *core ReAct execution loop* (`ReActAgent`) with parse-error recovery, repeated-action loop guards, and apples-to-apples baseline execution.
+ The *hybrid ReAct $arrow.r$ CoT-SC and CoT-SC $arrow.r$ ReAct* switching agents from Section 3.3 of the ReAct paper, complete with normalized self-consistency voting.
+ An *extensible tool registry* and a *safe AST-based calculator tool* (no `eval()`) so your agent generalizes beyond Wikipedia to multi-hop retrieval + arithmetic reasoning.
+ *Standard HotpotQA/FEVER evaluation metrics* (normalization, Exact Match, token F1) and an *empirical ablation & error-taxonomy study* run on a real LLM.

== Rules and Permitted Libraries

- *No agent frameworks:* You may *not* import LangChain, LangGraph, LlamaIndex, PydanticAI, AutoGen, CrewAI, smolagents, DSPy, or similar libraries.
- *No high-level LLM SDKs:* Do *not* use the `openai` or `anthropic` Python SDKs. Implement HTTP requests directly with `httpx` so you directly control headers, JSON payloads, `stop` sequences, timeouts, and retries.
- *Permitted libraries:* The Python standard library (`ast`, `collections`, `difflib`, `json`, `math`, `re`, `string`, `time`, etc.), `httpx`, and `pytest` for testing.
- *No `eval()` / `exec()`:* Your calculator tool in Problem 7 must parse and evaluate expressions safely using Python's `ast` module.

== Repository Setup & Adapter Pattern

All starter files live in this repository. Set up your environment with `uv`:

```bash
uv sync
uv run pytest
```

All unit and integration tests run *100% offline* using deterministic fixtures (`data/wiki_corpus.json`), a scripted mock LLM (`ScriptedLLM`), and `httpx.MockTransport`. Initially, every test fails with `NotImplementedError`.

Just like CS336, `tests/adapters.py` bridges the test suite to your code. By default, each `run_*` adapter forwards directly to the corresponding skeleton in `react_agent/`. You are free to decompose your implementation into additional helper functions or classes—simply keep `tests/adapters.py` wired up so `uv run pytest` passes.

#figure(
  table(
    columns: (auto, 2.05fr, 0.9fr, 1.1fr, auto),
    inset: 5pt,
    align: (left, left, left, left, right),
    stroke: 0.5pt + border_gray,
    fill: (_, row) => if row == 0 { cardinal.lighten(90%) } else if calc.odd(row) { white } else { bg_soft },
    [*\#*], [*Problem ID & Title*], [*Module*], [*Test Target*], [*Pts*],
    [1], [`wiki_env` — Local Wikipedia Env], [`wiki_env.py`], [`-k test_wiki_env`], [12],
    [2], [`action_parser` — ReAct Parser], [`parser.py`], [`-k test_parser`], [10],
    [3], [`llm_client` — Raw HTTP Client], [`llm_client.py`], [`-k test_llm_client`], [10],
    [4], [`prompt_builder` — Prompts & Stops], [`prompts.py`], [`-k test_prompts`], [10],
    [5], [`react_agent` — Core ReAct Loop], [`agent.py`], [`-k test_agent`], [16],
    [6], [`hybrid_react_cot_sc` — Hybrid Agents], [`hybrid.py`], [`-k test_hybrid`], [10],
    [7], [`tool_system` — Registry & AST Calc], [`tools.py`], [`-k test_tools`], [10],
    [8], [`metrics_and_eval` — EM, F1 & Eval], [`metrics.py`], [`-k test_metrics`], [8],
    [9], [`experiments_and_analysis` — Study], [`run_eval.py`], [Written Report], [14],
    table.hline(stroke: 1pt + cardinal),
    [*Total*], [], [], [], [*100*],
  ),
  caption: [Assignment problem roadmap, file mapping, pytest verification commands, and point allocation.],
)

// ============================================================================
// SECTION 2: REACT FORMALISM & WIKIPEDIA ENVIRONMENT
// ============================================================================
= The ReAct Formalism & Wikipedia Environment

== Background: Augmented Action Space

Consider a general agent interacting with an environment over discrete time steps $t = 1, 2, dots, T$. At step $t$, the agent receives an observation $o_t in cal(O)$ and selects an action $a_t in cal(A)$ according to a policy $pi(a_t | c_t)$ conditioned on the interaction context:
$ c_t = (o_1, a_1, o_2, a_2, dots, o_(t-1), a_(t-1), o_t). $

When mapping $c_t arrow.r a_t$ requires multi-step factual retrieval, disambiguation, or arithmetic, learning $pi(a_t | c_t)$ directly from external actions alone (*Act-only*) is brittle. Conversely, *Chain-of-Thought (CoT)* reasoning generates internal thoughts without consulting an external environment, leading to factual hallucination and error propagation.

The core idea of *ReAct* (Yao et al., 2023) is to augment the agent's action space to:
$ hat(cal(A)) = cal(A) union cal(L), $
where $cal(L)$ is the space of natural-language *thoughts* (reasoning traces). An internal action $hat(a)_t in cal(L)$ does *not* mutate the external environment—its observation is empty—instead it updates the context $c_(t+1) = (c_t, hat(a)_t)$ to organize subgoals, synthesize retrieved observations, handle exceptions, and decide the next external action $a_t in cal(A)$.

#figure(
  kind: image,
  supplement: [Figure],
  block(
    width: 100%,
    fill: bg_soft,
    stroke: 0.6pt + border_gray,
    radius: 4pt,
    inset: 10pt,
  )[
    #set align(center)
    #set text(size: 8.8pt)
    #grid(
      columns: (1fr, auto, 1fr, auto, 1fr),
      align: horizon + center,
      gutter: 6pt,
      box(
        width: 100%,
        fill: white,
        stroke: 0.8pt + cardinal,
        radius: 4pt,
        inset: 7pt,
      )[
        *1. Thought $hat(a)_t in cal(L)$*\
        #text(size: 8pt, fill: muted)[Plan subgoal, refine query, or synthesize evidence]
      ],
      text(size: 13pt, weight: "bold", fill: cardinal)[$arrow.r$],
      box(
        width: 100%,
        fill: white,
        stroke: 0.8pt + accent_blue,
        radius: 4pt,
        inset: 7pt,
      )[
        *2. Action $a_t in cal(A)$*\
        #text(size: 8pt, fill: muted)[`Search[entity]`, `Lookup[kw]`, `Calculate[expr]`, `Finish[ans]`]
      ],
      text(size: 13pt, weight: "bold", fill: accent_blue)[$arrow.r$],
      box(
        width: 100%,
        fill: white,
        stroke: 0.8pt + rgb("#15803D"),
        radius: 4pt,
        inset: 7pt,
      )[
        *3. Observation $o_(t+1) in cal(O)$*\
        #text(size: 8pt, fill: muted)[Tool output appended to context $c_(t+1)$; stop on `Finish`]
      ],
    )
    #v(5pt)
    #text(size: 8.2pt, fill: muted)[
      Stop sequence (`\nObservation t:`) halts LLM generation immediately after Step 2 so the *environment*—not the LLM—produces Step 3.
    ]
  ],
  caption: [The ReAct interleaved reasoning–acting–observation loop.],
)

== The Bundled Offline Datasets

To keep grading and experimentation reproducible and free of flaky network scrapes, we bundle an interconnected mini-Wikipedia corpus and two evaluation splits in `data/`:

#figure(
  table(
    columns: (1.25fr, auto, 2.3fr),
    inset: 5.5pt,
    align: left,
    stroke: 0.5pt + border_gray,
    fill: (_, row) => if row == 0 { cardinal.lighten(90%) } else if calc.odd(row) { white } else { bg_soft },
    [*File*], [*Size*], [*Description*],
    [`data/wiki_corpus.json`], [40 articles], [Multi-sentence Wikipedia articles (7–9 sentences each), including ambiguous entity families (`Mercury`, `Python`, `Paris`, `Apple`) that test disambiguation and `Lookup`.],
    [`data/hotpot_dev.jsonl`], [15 items], [Multi-hop QA questions requiring 2–3 entity hops, `Lookup` past sentence 5, and numerical arithmetic (for Problem 7).],
    [`data/fever_dev.jsonl`], [10 items], [Fact verification claims labeled `SUPPORTS`, `REFUTES`, or `NOT ENOUGH INFO`.],
    [`data/fewshot_examples.json`], [4 demos], [2 HotpotQA and 2 FEVER exemplars pre-annotated for all 4 modes (disjoint from dev targets).],
  ),
  caption: [Bundled offline corpus and evaluation benchmarks in `data/`.],
)

== Problem 1: Deterministic Local Wikipedia Environment

In Yao et al. (2023), the agent interacts with Wikipedia through a deliberately minimal three-action API:
+ `Search[entity]`: Retrieves the page for `entity` and returns its first 5 sentences (or up to 5 similar entity titles if no exact page exists).
+ `Lookup[keyword]`: Simulates `Ctrl+F` inside the *currently loaded* page, returning the next sentence containing `keyword`.
+ `Finish[answer]`: Ends the episode and submits `answer`.

Why return only the first 5 sentences on `Search`? Because real Wikipedia articles are long and would flood the context window. Returning a concise lead paragraph forces the agent to use `Lookup[keyword]` strategically when deeper facts lie further down the article.

#problem("wiki_env", "Deterministic Local Wikipedia Environment", 12)[
  Implement `split_sentences` and `WikiEnv` in `react_agent/wiki_env.py`:

  + *Sentence Splitting (`split_sentences(text)`):* Split an article string into clean, stripped, non-empty sentences on sentence-ending punctuation (`.`, `!`, `?`) followed by whitespace (or end of string). Crucially, do *not* split inside decimal numbers (e.g., `8,848.86`, `-38.83`) or version numbers (e.g., `0.9.0`).
  + *Episode Reset (`reset(question, ground_truth=None)`):* Clear all episode state (`current_title`, `current_sentences`, `last_lookup_keyword`, `lookup_matches`, `lookup_idx`, `done`, `answer`, `steps`), store `question` and `ground_truth`, and return `question`.
  + *Search (`search(entity)`):*
    - Perform a *case-insensitive exact title lookup* in `self.corpus`.
    - *If found:* Set `current_title` (canonical title from corpus) and `current_sentences = split_sentences(article)`. Reset lookup state (`last_lookup_keyword = None`, `lookup_matches = []`, `lookup_idx = 0`). Return the first `self.max_summary_sentences` sentences joined by `" "`.
    - *If not found:* Find up to 5 similar titles from `self.corpus`. Prioritize case-insensitive substring matches (e.g., `"Mercury"` matches `"Mercury (element)"`, `"Mercury (mythology)"`, `"Mercury (planet)"`), sorted alphabetically, then fill remaining slots using `difflib.get_close_matches` if needed. Return:
      `f"Could not find {entity}. Similar: {similar_titles}"`
  + *Lookup (`lookup(keyword)`):*
    - If `self.current_title is None`, return `"Lookup requires an active page. Run Search[entity] first."`.
    - If `keyword.lower()` differs from `(self.last_lookup_keyword or "").lower()`, compute `self.lookup_matches` as all sentences in `self.current_sentences` containing `keyword` (case-insensitive), set `self.last_lookup_keyword = keyword`, and reset `self.lookup_idx = 0`.
    - If `self.lookup_idx >= len(self.lookup_matches)`, return `"No more results."`.
    - Otherwise, advance `self.lookup_idx` by 1 and return `f"(Result {self.lookup_idx} / {len(self.lookup_matches)}) {sentence}"`.
  + *Step (`step(action)`):* Increment `self.steps`. Parse `Search[...]`, `Lookup[...]`, or `Finish[...]`.
    - On `Finish[answer]`: set `self.done = True`, `self.answer = answer`, and return `("Episode finished.", True, {"answer": answer, "steps": self.steps})`.
    - On any malformed or unknown action: do *not* raise an exception; return `("Invalid action. Expected Search[entity], Lookup[keyword], or Finish[answer].", False, {"invalid_action": True, "steps": self.steps})`.

  #deliverable[
    Complete `react_agent/wiki_env.py` and pass `uv run pytest -k test_wiki_env`.
  ]
]

== Problem 2: Strict & Resilient ReAct Output Parsing

A major failure mode of naive text-based agents is brittle regex parsing. Real LLMs emit multiline thoughts, numbered or unnumbered prefixes (`Thought 2:` vs `Thought:`), trailing whitespace, nested brackets inside tool arguments (`Finish[Yes [confirmed in 1938]]`), or—when an API provider ignores stop sequences—an entire hallucinated `Observation 1: ... Thought 2: ... Action 2: ...` continuation!

#problem("action_parser", "Strict & Resilient ReAct Output Parsing", 10)[
  Implement `parse_react_output(text, *, require_thought=False)` in `react_agent/parser.py`:

  + *Hallucinated Observation Guard:* Before extracting actions, truncate `text` at the first occurrence of a line starting with `Observation` followed by optional digits and a colon (e.g., `\nObservation:`, `\nObservation 1:`, or at start of string). This guarantees the parser only executes the *first* action produced by the model and ignores hallucinated future turns.
  + *Action Extraction:* Locate the first `Action` directive of the form `Action:` or `Action <N>:` followed by `ActionName[argument]`, where `ActionName` matches `[A-Za-z_][A-Za-z0-9_]*`. Parse `[argument]` with a *bracket-depth counter* rather than a naive non-greedy `\[.*?\]` regex so nested brackets like `Finish[Yes [confirmed in 1938]]` are preserved intact.
  + *Thought Extraction:* If a `Thought:` or `Thought <N>:` prefix precedes the action, capture all text (including multiple lines) between that prefix and the `Action` line, stripped of leading/trailing whitespace. If absent, set `thought = None`.
  + *Validation:* Raise `ParseError` if:
    - No valid `Action` with balanced brackets `[...]` is found (e.g., `Search(Turing)` or `Search[unclosed`).
    - `require_thought=True` and `thought` is `None` or empty after stripping.
  + Return a `ParsedAction(thought=..., action_name=..., action_arg=..., raw_text=text)`.

  #deliverable[
    Complete `react_agent/parser.py` and pass `uv run pytest -k test_parser`.
  ]
]

// ============================================================================
// SECTION 3: RAW LLM CLIENT & PROMPT ENGINEERING
// ============================================================================
= Raw LLM Client & Prompt Engineering

== Problem 3: Minimal OpenAI-Compatible HTTP Client

Rather than hiding API communication behind a framework or SDK, you will implement a lean HTTP client directly on `httpx`. Most hosted and local inference servers—OpenAI, Gemini's OpenAI-compatibility endpoint, DeepSeek, Groq, vLLM, and Ollama—expose the same `POST /chat/completions` JSON protocol:

```json
{
  "model": "gpt-4o-mini",
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."}
  ],
  "temperature": 0.0,
  "max_tokens": 256,
  "stop": ["\nObservation 1:", "\nObservation:"]
}
```

#problem("llm_client", "Raw OpenAI-Compatible HTTP Client", 10)[
  Implement `OpenAICompatibleClient.generate` in `react_agent/llm_client.py`:

  + *Request Construction:* Send `POST {self.base_url}/chat/completions` using `httpx.Client(timeout=self.timeout, transport=self._transport)` with headers `Authorization: Bearer {self.api_key}` and `Content-Type: application/json`.
    - Construct `messages`: prepend `{"role": "system", "content": system_prompt}` if `system_prompt` is non-empty, followed by `{"role": "user", "content": prompt}`.
    - Include `"model"`, `"messages"`, `"temperature"`, and `"max_tokens"`. Include `"stop"` only when `stop` is provided and non-empty.
  + *Retry Policy:* Retry on HTTP status codes in `RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}` and transient `httpx.TransportError` up to `self.max_retries` times. Sleep for `self.base_backoff * (2 ** attempt)` seconds between retries (so tests with `base_backoff=0.0` execute instantaneously).
  + *Permanent Errors:* Do *not* retry non-retryable 4xx errors (e.g., `400`, `401`, `403`, `404`). Raise `LLMClientError` immediately on permanent errors or once all retries are exhausted.
  + *Response Parsing & Accounting:* Measure elapsed wall-clock time (`time.perf_counter()`). Extract `text = choices[0]["message"]["content"]`, `finish_reason`, and `usage` (`prompt_tokens`, `completion_tokens`, defaulting to 0 if omitted). Update `self.total_prompt_tokens`, `self.total_completion_tokens`, and `self.total_requests`. Return `GenerationResult`.

  #deliverable[
    Complete `react_agent/llm_client.py` and pass `uv run pytest -k test_llm_client`.
  ]
]

== Problem 4: Few-Shot Prompt Construction & Context Budgeting

Yao et al. (2023) systematically compare four prompting paradigms using the exact same underlying model and few-shot demonstrations:

#figure(
  table(
    columns: (auto, 1.4fr, 1.2fr, 1.4fr),
    inset: 5.5pt,
    align: left,
    stroke: 0.5pt + border_gray,
    fill: (_, row) => if row == 0 { cardinal.lighten(90%) } else if calc.odd(row) { white } else { bg_soft },
    [*Mode*], [*Format per Example*], [*Prompt Cue*], [*Stop Sequences*],
    [`standard`], [`Question:` $arrow.r$ `Answer:`], [`Answer:`], [`\nQuestion:`, `\nClaim:`],
    [`cot`], [`Question:` $arrow.r$ `Thought:` $arrow.r$ `Answer:`], [`Thought:`], [`\nQuestion:`, `\nClaim:`],
    [`act_only`], [`Question:` $arrow.r$ `Action t:` / `Observation t:`], [`Action t:`], [`\nObservation t:`, `\nObservation:`],
    [`react`], [`Question:` $arrow.r$ `Thought t:` / `Action t:` / `Observation t:`], [`Thought t:`], [`\nObservation t:`, `\nObservation:`],
  ),
  caption: [Prompt structures and stop sequences for the four paradigms in Yao et al. (2023). For FEVER (`task="fever"`), `Claim:` replaces `Question:`.],
)

#problem("prompt_builder", "Few-Shot Prompt Construction & Context Budgeting", 10)[
  Implement `get_stop_sequences` and `build_prompt` in `react_agent/prompts.py`:

  + *Stop Sequences (`get_stop_sequences(mode, step_idx)`):*
    - For `"react"` and `"act_only"`: return `[f"\nObservation {step_idx}:", "\nObservation:", f"\nObservation {step_idx + 1}:"]`.
    - For `"standard"` and `"cot"`: return `["\nQuestion:", "\nClaim:"]`.
  + *Prompt Layout (`build_prompt(...)`):*
    - Start with a concise task instruction header explaining the task (`hotpot` QA vs. `fever` fact verification into `SUPPORTS`, `REFUTES`, or `NOT ENOUGH INFO`) and available actions. If `tool_descriptions` is provided, include it in the header; otherwise describe the default Wikipedia actions (`Search[entity]`, `Lookup[keyword]`, `Finish[answer]`).
    - Render each exemplar in `examples` according to `mode`:
      - `standard`: `{label}: {q}\nAnswer: {ans}`
      - `cot`: `{label}: {q}\nThought: {cot}\nAnswer: {ans}`
      - `act_only`: `{label}: {q}` followed by numbered `Action i: ...` and `Observation i: ...` lines (omitting `Thought`!).
      - `react`: `{label}: {q}` followed by numbered `Thought i: ...`, `Action i: ...`, and `Observation i: ...` lines.
    - Append the target query (`Question: {question}` or `Claim: {question}`), all prior `StepRecord` entries in `history`, and the next generation cue (`Answer:`, `Thought:`, `Action {next_step}:`, or `Thought {next_step}:`).
  + *Context Budget Truncation (`max_chars`):* If `max_chars` is set and `len(prompt) > max_chars`:
    - First drop the *oldest* few-shot examples one by one until the prompt fits.
    - If still too long (with zero few-shot examples remaining), truncate the *oldest* `history` observations (replacing excess characters with `"..."`) while *always preserving* the instruction header, target question, and the most recent step's observation and cue.

  #deliverable[
    Complete `react_agent/prompts.py` and pass `uv run pytest -k test_prompts`.
  ]
]

// ============================================================================
// SECTION 4: THE REACT AGENT LOOP & HYBRID SWITCHING
// ============================================================================
= The ReAct Agent Loop & Hybrid Switching

== Problem 5: Core ReAct Execution Loop

With the environment, parser, HTTP client, and prompt builder in place, you are ready to assemble the core ReAct execution engine. Pay close attention to three engineering subtleties that separate robust agents from toy scripts:

#note_box("Subtlety: Generation Cue Prepending")[
  Because a ReAct prompt ends with `Thought 2:` (or `Action 2:` in `act_only` mode), a completion-style or chat LLM typically *continues immediately after* that cue—for example returning `"He earned his PhD at Princeton.\nAction 2: Search[Princeton University]"` *without* repeating `"Thought 2:"`. Before passing raw output to `parse_react_output`, check whether the output already starts with `Thought` (for `react`) or `Action` (for `act_only`); if not, prepend `f"Thought {step_idx}: "` or `f"Action {step_idx}: "`!
]

#problem("react_agent", "Core ReAct Execution Loop & Baselines", 16)[
  Implement `ReActAgent.run(self, question)` in `react_agent/agent.py`:

  + *Single-Turn Modes (`standard` and `cot`):*
    - Build the prompt with `build_prompt(question, self.mode, self.examples, task=self.task, max_chars=self.max_prompt_chars)` and call `self.llm.generate(...)` once with `stop=get_stop_sequences(self.mode, 1)`.
    - Extract the final answer: for `standard`, take the first non-empty stripped line; for `cot`, extract the text after the last `Answer:` marker (falling back to the final non-empty line if absent).
    - Return a `Trajectory` with `status="finished"`, `final_answer`, one `StepRecord`, and exact token/latency totals.
  + *Interactive Modes (`react` and `act_only`):*
    - If `self.env is not None`, call `self.env.reset(question)`.
    - Maintain `history: list[StepRecord]`, `consecutive_parse_errors = 0`, and `action_counts: dict[str, int]`.
    - Loop `step_idx` from `1` to `self.max_steps`:
      1. Build prompt (passing `tool_descriptions=self.tools.render_descriptions()` when `self.tools` is set) and stop sequences `get_stop_sequences(self.mode, step_idx)`.
      2. Call `self.llm.generate(prompt, stop=stop, temperature=self.temperature, max_tokens=self.max_tokens)`. Accumulate `total_prompt_tokens`, `total_completion_tokens`, and `total_latency_s`.
      3. Prepend the step cue (`Thought {step_idx}: ` or `Action {step_idx}: `) if absent, then parse with `parse_react_output(..., require_thought=(self.mode == "react"))`.
      4. *Parse-Error Recovery:* On `ParseError`, increment `consecutive_parse_errors`. Record a `StepRecord` whose observation instructs the model on the invalid format. If `consecutive_parse_errors >= self.max_parse_errors`, terminate immediately with `status="parse_error_limit"` and `final_answer=None`. Otherwise continue to the next step.
      5. On a successful parse, reset `consecutive_parse_errors = 0`.
      6. *Termination Action:* If `parsed.action_name.lower() == "finish"`, record the step with observation `"Episode finished."` and return a `Trajectory` with `status="finished"` and `final_answer=parsed.action_arg`.
      7. *Loop Detection:* Track counts of `parsed.canonical_action`. If this exact action has already been executed at least `self.max_repeat_actions` times, do *not* re-execute it silently—instead return an observation warning the agent that it already repeated that action and should try a different query or call `Finish[...]`.
      8. *Action Dispatch:* If `self.tools is not None`, call `self.tools.execute(parsed.action_name, parsed.action_arg)`. Otherwise require `self.env` and call `obs, done, _ = self.env.step(parsed.canonical_action)`.
    - If `max_steps` is reached without `Finish[...]`, return `Trajectory` with `status="max_steps_exceeded"` and `final_answer=None`.

  #deliverable[
    Complete `react_agent/agent.py` and pass `uv run pytest -k test_agent`.
  ]
]

== Problem 6: Hybrid ReAct $arrow.r$ CoT-SC & CoT-SC $arrow.r$ ReAct

One of the key empirical findings in Yao et al. (2023, Section 3.3) is that ReAct and Chain-of-Thought with Self-Consistency (*CoT-SC*) have complementary failure modes:
- *CoT-SC* excels when internal parametric knowledge suffices, but hallucinates on obscure multi-hop facts.
- *ReAct* grounds answers in external observations, but occasionally exhausts `max_steps` when search queries miss the right entity title.

Combining them yields two simple, powerful switching heuristics:
- *ReAct $arrow.r$ CoT-SC:* Run ReAct first. If ReAct finishes cleanly, accept its grounded answer. If it fails to finish (`max_steps_exceeded` or `parse_error_limit`, or empty answer), fall back to sampling $N$ CoT trajectories at `temperature > 0` and taking a majority vote.
- *CoT-SC $arrow.r$ ReAct:* Run $N$ CoT samples first and measure majority agreement $r = c_"max" / N$. If $r >= tau$ (high internal consensus), accept the voted answer immediately (saving environment calls). If $r < tau$ (uncertainty), escalate to ReAct!

#problem("hybrid_react_cot_sc", "Self-Consistency & Hybrid Switching Agents", 10)[
  Implement `self_consistency_vote` and `HybridReActAgent.run` in `react_agent/hybrid.py`:

  + *Self-Consistency Voting (`self_consistency_vote(answers)`):*
    - Filter out empty/whitespace-only answers. If none remain, raise `ValueError`.
    - Group answers by `normalize_answer(ans)` (from Problem 8—implement `normalize_answer` before running Problem 6 tests!).
    - Find the normalized key with the highest vote count. Break ties deterministically in favor of the normalized key whose first occurrence appeared *earliest* in `answers`.
    - Return `(canonical_surface_form, max_count / num_valid)`, where `canonical_surface_form` is the first raw string in `answers` matching the winning normalized key.
  + *Hybrid Execution (`HybridReActAgent.run(question)`):*
    - Support `strategy="react_to_cot_sc"` and `strategy="cot_sc_to_react"`.
    - Accurately sum `total_prompt_tokens`, `total_completion_tokens`, and `total_latency_s` across *every* invoked sub-run (both the initial phase and any fallback phase!).
    - Populate `metadata["strategy_used"]` with one of `"react"`, `"cot_sc_fallback"`, `"cot_sc"`, or `"react_fallback"`, and record `metadata["agreement"]` when CoT-SC runs.

  #deliverable[
    Complete `react_agent/hybrid.py` and pass `uv run pytest -k test_hybrid`.
  ]
]

// ============================================================================
// SECTION 5: TOOL REGISTRY & SAFE CALCULATOR
// ============================================================================
= Generalizing Beyond Wikipedia: Tools & Safe Execution

Real-world agents rarely operate on a single hardcoded environment. Look at questions `hp-09`, `hp-10`, and `hp-14` in `data/hotpot_dev.jsonl` (e.g., *"What is the elevation difference in meters between Mount Everest and K2?"*). LLMs frequently make subtle floating-point arithmetic errors when subtracting multi-digit decimals in their head—a classic motivation for augmenting retrieval tools with a deterministic calculator tool.

== Problem 7: Extensible Tool Registry & Safe AST Calculator

#note_box("Security Rule: Never Use eval() on LLM-Generated Strings")[
  Passing LLM output into Python's built-in `eval()` is an instant Remote Code Execution (RCE) vulnerability—even with `{"__builtins__": {}}`, attackers (or prompt injections inside retrieved documents!) can escape via `(1).__class__.__mro__[1].__subclasses__()`. Instead, parse expressions into an Abstract Syntax Tree (`ast.parse(expr, mode="eval")`) and recursively evaluate *only* explicitly whitelisted AST node types!
]

#problem("tool_system", "Extensible Tool Registry & Safe AST Calculator", 10)[
  Implement `ToolRegistry`, `CalculatorTool`, `WikiSearchTool`, and `WikiLookupTool` in `react_agent/tools.py`:

  + *`ToolRegistry`:*
    - `register(tool)`: Store `tool` keyed by `tool.name`; raise `ValueError` if already registered.
    - `get(name)`: Return the tool or raise `KeyError`.
    - `execute(name, arg)`: If `name` is unknown, return an informative error string (e.g., `"Error: Unknown tool '{name}'."`). Otherwise invoke `tool.execute(arg)`, catching any exception and returning `f"Error: {exc}"` so a buggy tool never crashes the agent loop.
    - `render_descriptions()`: Format all registered tools into a clean prompt block, one per line: `- {tool.name}[{tool.arg_spec}]: {tool.description}`.
  + *`CalculatorTool` (`name = "Calculate"`):*
    - Parse `arg` via `ast.parse(arg.strip(), mode="eval")` and recursively evaluate only:
      - `ast.Constant` (int or float; reject `bool` and `str`!)
      - `ast.UnaryOp` (`+`, `-`)
      - `ast.BinOp` (`+`, `-`, `*`, `/`, `//`, `%`, `**`) — enforce `abs(exponent) <= 1000` on `**` to prevent memory/CPU DoS like `9**9**9`, and catch `ZeroDivisionError`.
      - `ast.Call` where `node.func` is an `ast.Name` in `{"abs", "round", "sqrt", "min", "max"}` with no keyword arguments.
    - Reject *all* other AST nodes (names, attributes, subscripts, comprehensions, lambdas, etc.) and return a string beginning with `"Error:"`.
    - Format numeric output cleanly: if the result is mathematically an integer (e.g., `45.0`), return `"45"`; otherwise eliminate binary float artifacts (e.g., `f"{round(val, 10):.10f}".rstrip("0").rstrip(".")` so `8848.86 - 8611` renders as `"237.86"`, not `"237.86000000000058"`).
  + *`WikiSearchTool` & `WikiLookupTool`:* Thin wrappers delegating `.execute(arg)` to `self.env.search(arg)` and `self.env.lookup(arg)`.

  #deliverable[
    Complete `react_agent/tools.py` and pass `uv run pytest -k test_tools`.
  ]
]

// ============================================================================
// SECTION 6: EVALUATION, EXPERIMENTS, AND ANALYSIS
// ============================================================================
= Evaluation Metrics, Experiments & Error Analysis

== Problem 8: HotpotQA / FEVER Metrics & Trajectory Summarization

To compare agents rigorously, we adopt the exact evaluation metrics used in SQuAD and HotpotQA (Yang et al., 2018; Yao et al., 2023).

#problem("metrics_and_eval", "Normalization, Exact Match, Token F1, & Summary", 8)[
  Implement `normalize_answer`, `exact_match_score`, `token_f1_score`, and `summarize_trajectories` in `react_agent/metrics.py`:

  + *`normalize_answer(text)`* (exact SQuAD/HotpotQA pipeline):
    1. Lowercase `text`.
    2. Delete every character in `string.punctuation` (do *not* replace with spaces—this matches the official HotpotQA evaluator!).
    3. Remove standalone English articles (`a`, `an`, `the`) via regex `\b(a|an|the)\b`.
    4. Collapse consecutive whitespace to a single space and strip leading/trailing spaces.
  + *`exact_match_score(prediction, ground_truth)`*: Return `1.0` if `normalize_answer(prediction) == normalize_answer(ground_truth)`, else `0.0`.
  + *`token_f1_score(prediction, ground_truth)`*:
    - Normalize both strings into `norm_pred` and `norm_gold`.
    - If either is in `{"yes", "no", "noanswer"}` and `norm_pred != norm_gold`, return `0.0`.
    - Split into whitespace tokens `pred_tokens` and `gold_tokens`. If both are empty, return `1.0`; if either is empty, return `0.0`.
    - Compute multiset overlap $n_"same" = sum_w min(c_"pred"(w), c_"gold"(w))$ using `collections.Counter`. If $n_"same" == 0$, return `0.0`. Otherwise:
      $ P = n_"same" / (|"pred"|), quad R = n_"same" / (|"gold"|), quad F_1 = (2 P R) / (P + R). $
  + *`summarize_trajectories(trajectories, ground_truths)`*:
    - Treat `traj.final_answer or ""` as the prediction for scoring.
    - Compute mean EM, mean F1, finish rate (fraction with `status == "finished"`), average steps, average prompt/completion tokens, total tokens across all trajectories, average latency, and `status_counts` dictionary. Return `EvalSummary`.

  #deliverable[
    Complete `react_agent/metrics.py` and pass `uv run pytest -k test_metrics` (and the full offline suite `uv run pytest`).
  ]
]

== Problem 9: Empirical Study, Ablations & Error Taxonomy

Once all offline unit tests pass (`uv run pytest`), run your agent against a real OpenAI-compatible LLM (e.g., `gpt-4o-mini`, Gemini via OpenAI-compatible endpoint, DeepSeek, or a local Ollama/vLLM model) using `scripts/run_eval.py`:

```bash
export OPENAI_API_KEY="your-key"
export OPENAI_BASE_URL="https://api.openai.com/v1"
export REACT_MODEL="gpt-4o-mini"

for mode in standard cot act_only react react_to_cot_sc; do
  uv run python scripts/run_eval.py \
    --dataset hotpot --mode "$mode" \
    --output "outputs/hotpot_${mode}.jsonl"
done
```

Also run `react` with `--with-calculator` on `hotpot`, and compare `cot` vs. `react` on `fever`.

#figure(
  table(
    columns: (1.2fr, 2.6fr),
    inset: 5.5pt,
    align: left,
    stroke: 0.5pt + border_gray,
    fill: (_, row) => if row == 0 { cardinal.lighten(90%) } else if calc.odd(row) { white } else { bg_soft },
    [*Failure Category*], [*Description (adapted from Yao et al., 2023, Table 3)*],
    [Hallucination], [Model fabricates facts not supported by observations (common in CoT) or invents observations when stop sequences fail.],
    [Reasoning Error], [Correct evidence was retrieved, but the model misinterprets it, performs bad arithmetic, or draws an invalid inference.],
    [Search Result Error], [Agent issues an unhelpful search query, fails to recover from `"Could not find ... Similar: [...]"`, or never invokes `Lookup` for facts beyond sentence 5.],
    [Loop / Max-Steps], [Agent repeats unproductive queries or exhausts `max_steps` before emitting `Finish[...]`.],
    [Label / Format Ambiguity], [Substantively right answer penalized by strict EM formatting (e.g., `"237.86 meters"` vs `"237.86"`).],
  ),
  caption: [Error taxonomy for manual trajectory auditing in Problem 9.],
)

#problem("experiments_and_analysis", "Empirical Evaluation & Technical Analysis", 14)[
  Run live experiments on `hotpot_dev.jsonl` and `fever_dev.jsonl` and write a concise 2–3 page technical report (`writeup.md` or `writeup.pdf`) answering all four parts below:

  + *Main Benchmark Table (4 pts):* Report model name, decoding temperature, and a side-by-side table of `standard`, `cot`, `act_only`, `react`, `react + calculator`, and `react_to_cot_sc` on HotpotQA (and `cot` vs. `react` on FEVER), including *EM*, *F1*, *Finish Rate*, *Avg Steps*, and *Total Tokens*. Discuss the accuracy-vs-token-cost tradeoff.
  + *Trajectory Error Taxonomy (4 pts):* Manually inspect *all* failed trajectories from `cot` and `react` on HotpotQA. Classify each failure using Table 4 and include at least *two annotated trajectory excerpts* from your own `.jsonl` logs illustrating (a) a hallucination caught by ReAct, and (b) a failure mode where ReAct struggled (e.g., search disambiguation or step budget).
  + *Ablation Study (3 pts):* Run two targeted ablations on `hotpot_dev.jsonl`:
    - *Stop-sequence ablation:* Temporarily disable stop sequences (`stop=None`) and disable the parser's hallucinated-observation truncation. What fails, and how often does the model hallucinate its own `Observation:`?
    - *Step-budget ablation:* Compare `max_steps` $in {3, 5, 7}$ for `react`. How do EM and finish rate change?
  + *Conceptual Reflection (3 pts):* In 1–2 crisp paragraphs, compare Yao et al.'s text-interleaved `Thought/Action/Observation` ReAct prompting against modern *native JSON tool-calling* APIs (e.g., OpenAI/Anthropic `tools` schemas). What failure modes does native tool calling eliminate, and what aspects of ReAct remain fundamental to every modern agent?

  #deliverable[
    A saved set of trajectory logs in `outputs/*.jsonl` and your technical report answering Parts 1–4 with quantitative tables and concrete log excerpts.
  ]
]

// ============================================================================
// SECTION 7: OPTIONAL EXTENSIONS
// ============================================================================
= Optional Extensions (Unassessed)

If you finish early and want to push your from-scratch agent closer to production systems, try one or more of the following extensions:
- *Live Wikipedia Backend:* Add a `LiveWikiEnv` backed by Wikipedia's REST API (`https://en.wikipedia.org/api/rest_v1/page/summary/{title}` and MediaWiki search) with local disk caching, and compare against the offline corpus.
- *Reflexion (Shinn et al., 2023):* When a ReAct trajectory ends in `max_steps_exceeded` or fails a verifier check, prompt the LLM to write a short verbal self-reflection stored in episodic memory and retry the episode.
- *Streaming & Live Terminal Visualizer:* Stream tokens via Server-Sent Events (`stream: true` in `httpx`) and color-code `Thought`, `Action`, and `Observation` live in the terminal.
- *Parallel Tool Execution & Native Tool Calling:* Extend `OpenAICompatibleClient` to support the OpenAI `tools` JSON schema and benchmark native tool calling head-to-head against your text-based ReAct agent on the same 15 HotpotQA questions.

#v(1em)
#line(length: 100%, stroke: 0.5pt + border_gray)
#text(size: 8.8pt, fill: muted)[
  *Primary Reference:* Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak Shafran, Karthik Narasimhan, and Yuan Cao. *ReAct: Synergizing Reasoning and Acting in Language Models.* ICLR 2023. `arXiv:2210.03629`.\
  *Secondary Reference:* Zhilin Yang et al. *HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering.* EMNLP 2018.
]
