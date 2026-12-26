# Rubric Checker

Copy the `rubric_checker` folder into a Python 3.11+ project with Pydantic 2.12 or newer in the 2.x series. Supply your criteria and a model callable or an existing LangChain chat model with its provider dependencies.

## Try it

From the folder that contains `rubric_checker`, install the listed dependency and run the example. The evaluator uses scripted replies.

```sh
python -m pip install -r rubric_checker/requirements.txt
python -m rubric_checker.example
```

```text
Your request is pending.
```

The rubric removes a request to share a card number. It checks the remaining text against the same rule before returning it.

## Connect to your agent

- Wrap a Python answer function or a LangGraph answer node before compiling a graph that stores replies. Use `answer="final_answer"` to select a custom field.
- The checker keeps a passing answer, removes uniquely identified whole units with blocking findings and rechecks the remaining text. If a safe correction requires new facts or the evaluation cannot finish, it gives an uncertainty response.
- Use `check_rubric` or `acheck_rubric` to inspect criterion coverage, findings and `passed`. A completed evaluation can contain blocking findings.
- Use `rubric_check(...)` with `attach_checks`. A rubric finding cannot rewrite an authoritative action status. Design any host-specific privacy policy around the action checker’s generic status messages.

## Update or remove

The archive filename and `rubric_checker.__version__` show the version. To update, move the current folder out of the project and copy in the replacement under the same package name. Install its listed requirements, then rerun the example and your integration tests.

To remove the component, remove its import and attachment, then delete the folder. Update any consumers of its output before removing it.
