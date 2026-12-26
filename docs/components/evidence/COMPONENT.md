# Evidence Checker

Add this folder to a Python agent that already has trusted source text. The attached checker verifies the draft and returns the checked answer in the original output format.

## Try it

Copy the entire `evidence_checker` folder next to your agent. From the parent directory, use Python 3.11 or newer to install its dependency and run the included example. Its model replies are scripted.

```sh
python -m pip install -r evidence_checker/requirements.txt
python -m evidence_checker.example
```

```text
The rehearsal is Monday.

I couldn’t verify every detail against the available sources.
```

The core accepts a sync or async callable that receives a `ModelRequest`. It can also use an existing LangChain chat model when `langchain-core` and the provider package are installed.

## Attach to your agent

For a Python function, use `attach(reply, model=model)`. The checker recognizes a text return value or one of `answer`, `draft`, `reply`, `final_answer` and `messages` in a dictionary. Sources can come from the returned dictionary or the agent input. Pass `answer="final_answer", sources="hits"` to select custom fields.

For an existing LangGraph node, wrap the answer-producing function before compiling the graph.

```python
graph.add_node("chat", attach(chat_node, model=model))
```

The node can return text in a state field or a terminal `AIMessage` in `messages`. The attachment preserves tool requests and removes any draft prose that accompanies them. Configure `source_tools={"rag_search": parse_results}` to supply sources from a trusted tool. The parser receives a `ToolMessage` and returns source records containing `id` and `text`. Return an empty list for failed or empty results. The checker uses uniquely paired results from the current turn.

An attached compiled graph without a checkpointer supports final-value `invoke` and `ainvoke`. For a graph that saves history, attach to the answer node before compilation. Render the checked node result or final output in the interface. Early model callbacks and raw token streams can expose draft text, so use a neutral progress indicator while waiting for verification.

## Behavior and limits

- A fully supported answer keeps its original text. The checker keeps supported units from a mixed answer and says that details remain unverified. It uses a fallback when it cannot support any unit. Correction does not require a rewrite call.
- Verification looks at complete text units and checks that supplied quotes exist in the cited sources. If two claims share one unit, the evidence must support both for the unit to survive. Formatted content is checked as a whole to preserve its structure.
- The model judges whether the sources support the text. Pass only sources you trust and may share with that model. Missing or ambiguous answer fields raise an error. Missing evidence produces an uncertainty response.
- Pass `limits=Limits(...)` to control time and model calls. Use `check_evidence` or `acheck_evidence` for an explicit report instead of modifying the reply.

## Update or remove

The archive filename and `evidence_checker.__version__` show the version. To update, move the current folder out of the project and copy in the replacement under the same package name. Install its listed requirements, then rerun the example and your integration tests.

To remove the component, remove its import and attachment, then delete the folder. Update any consumers of its output before removing it.
