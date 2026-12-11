This transcript is the talk "AI Evals 101: How to Evaluate RAG & AI Agents the Right Way." It covers why evals are hard, how to build LLM judges, how to evaluate a RAG system and a text-to-SQL agent, and how to automate the process with a coding agent.

## Summary

**1. Why AI evals are hard**
- LLMs always return an answer, and a confident answer can still hide errors or inefficiencies.
- Off-the-shelf libraries (DeepEval, Ragas, LangSmith, Langfuse) are black boxes, and their scores can mislead.
- The same judge setup can behave differently across runs.
- Reliable ground truth is costly, so you can't count on a large test set the way you can in classic machine learning.
- Judging only the final answer misses problems:
  - A RAG answer can look relevant and still contain hallucinations.
  - An agent can reach the right answer after many failed tool calls and retries.

**2. A practical eval workflow**
- Define what success looks like and build your own metrics.
- Start with about 30 eval cases: 70% common usage patterns and 30% edge cases.
- Run the cases through your real system, capture the runs, evaluate, improve and rerun, with a human in the loop.
- Use deterministic code wherever possible (labels, tool calls, trajectories, retrieval quality).
- Use LLM judges only for complex judgments, such as SQL quality, goal achievement and final response quality.
- Send borderline cases to a human.

**3. What makes a good LLM judge**
- Evaluate one clearly defined metric at a time.
- Use binary or categorical labels (pass/fail), not 0–100% confidence scores, because nobody can define what 85% versus 90% means.
- Write clear rubrics for pass and fail.
- Return a decision label, reasoning and flagged issues.
- Calibrate the judge against human-labeled examples.
- Design deterministic-first. If a deterministic gate fails, skip the LLM call and save cost.
- Judge styles covered: a single prompt, a chain-of-thought judge with intermediate steps, and a hybrid decision-graph judge.

**4. Evaluating a RAG system (operational-intelligence demo)**
- **Setup:**
  - The demo uses Chroma with hybrid retrieval (keyword plus cosine similarity) and a two-node LangGraph (retriever, generator).
  - Each eval case has a question, expected output and reference context, ideally human-written, plus the system's actual output and retrieved context.
  - The demo plants a wrong answer and a wrong document to test whether the metrics catch them.
- **Retriever metrics:**
  - Use deterministic precision@K and recall@K.
  - The demo matches documents with TF-IDF cosine similarity above 80%. Document or chunk IDs also work.
  - Contextual precision and recall metrics from libraries exist, but he recommends them only when ground truth is poor, and their scores vary between runs.
- **Generator metrics:** start with just two, answer relevancy and hallucination.
- **Where DeepEval fails:**
  - Its answer relevancy only checks whether the answer addresses the question and ignores ground truth.
  - It gave the planted wrong answer a perfect score, and its 0.67 on a good answer was uninterpretable.
  - Its hallucination metric did catch the planted error because it compares against the context.
- **Chain-of-thought judges:**
  - Answer relevancy checks question alignment and match to the expected answer, using structured Pydantic outputs.
  - Hallucination breaks the answer into claims and checks each against the reference context or expected answer. One failed claim means fail, and the threshold is adjustable.
  - Both give flagged issues and reasoning that can be stored for monitoring.
- **Decision-graph judges:**
  - Gates run in order and exit at the first failure, like a depth-first traversal.
  - Relevancy checks for a non-empty answer or refusal, then whether the answer addresses the question, then whether it matches the expected answer.
  - Hallucination checks for citations, then whether the retrieved document IDs match the reference IDs, then an LLM groundedness check.
  - In the demo, the third case failed at the ID check without needing an LLM call, and the graph shows exactly where each case failed.

**5. Evaluating an agent (text-to-SQL demo)**
- **Agent flow:** guardrail, dynamic loading of per-table "skill" files (schema and business rules), SQL generation, validation, execution, then a reflection check that loops back to load more tables if needed.
- **Golden references (human-created):**
  - Whether the guardrail should trigger.
  - Which table skills should be loaded.
  - The expected trajectory, tool calls and arguments.
  - The correct SQL and its result.
- **Capturing runs:** A wrapper function around any LangGraph agent streams the run and records guardrail decisions, skills loaded, tool calls, trajectory, SQL, answer and token telemetry, without hard-coding anything inside the agent.
- **Deterministic metrics:**
  - Safety compliance (guardrail decision plus banned keywords in the executed SQL, such as DELETE).
  - Tool call accuracy (names, order, count, arguments).
  - Trajectory match (steps plus number of schema loads, where repeats signal inefficiency).
  - Context selection (precision and recall of loaded skills). Recall below 100% is non-negotiable because missing tables can cause hallucinated SQL, while lower precision just means inefficiency.
  - Cost and context efficiency (tokens used versus loading the full schema).
- **LLM-judge metrics:**
  - SQL quality (equivalence, correctness, efficiency, rule adherence) using the question, schema, agent SQL and reference SQL.
  - Answer correctness (result equivalence, rule adherence, completeness, figure grounding).
- **Final graph:** Is the query in scope? Did the guardrail behave correctly? Was the process right (tool calls and trajectory)? Is the answer correct and the reasoning coherent? This makes every verdict explainable and auditable.

**6. Eval-driven development with a coding agent**
- The lifecycle: define cases and metrics, run the suite with a coding agent such as Claude Code, inspect failures, improve the agent, rerun and compare over time.
- He recommends humans stay involved and not hand the loop fully to the agent.
- Build from the bottom up:
  - agent.py
  - dataset.py, metrics and a run-evals script
  - an eval-runner skill (a markdown file covering orchestration, report format and metric definitions)
- Keep metrics as real Python functions, not inside the skill file.
- In the demo, Claude Code (through the Claude SDK client, effort set to high) ran the whole suite and wrote a report that flagged an inefficiency, a case where the agent called validate-SQL twice.
- The run was promoted to a baseline, and a later rerun was compared against it.
- The rerun showed variance with no agent changes, which reflects the non-deterministic behavior of LLMs.

**7. Key takeaways**
- Define what good looks like and build verified eval cases, even if you start with only 30.
- Evaluate what happens under the hood (trajectory, tools, context), not just surface metrics.
- Prefer deterministic checks, and combine them with LLM judges where needed.
- Build your own metrics instead of trusting black-box scores.
- Adopt eval-driven development using the notebooks and slide deck from the talk.