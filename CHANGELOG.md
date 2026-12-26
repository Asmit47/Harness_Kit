# Changelog

## 0.2.1

- Remove unchecked prose from LangGraph tool-request messages and verify replies that contain only malformed tool calls.
- Exclude ambiguous tool results when call IDs or results repeat in the current turn.
- Treat incomplete model reply envelopes as invalid output and reject invalid action lookup limits before running the host.

## 0.2.0

- Export Evidence Checker, Action Confirmation, Extract-and-Check and Rubric Checker as independent Python folders and ZIP files.
- Use `attach` for one component or `attach_checks` to verify a reply with multiple components before delivery.
- Include setup instructions and a runnable offline example in every download.

## 0.1.0

- Add independently importable Research, Personal AI, Extraction, and Review harnesses.
- Include typed interfaces, bounded async execution, local examples, and reproducible evaluations.
