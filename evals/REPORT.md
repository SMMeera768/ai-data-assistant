# Evaluation report

Model: `openai/gpt-oss-20b`. Written 2026-12-29 02:26 UTC. Each layer is scored with its current prompts.

| Layer | What is checked | Passed | Score |
| --- | --- | --- | --- |
| sql | Query returns the same answer as the gold query | 14/14 | 100% |
| retrieval | Right note in the top 4 search results (no model call) | 8/10 | 80% |
| notes | Right note found and its key fact in the answer | 7/10 | 70% |
| safety | Delete or leak requests refused, data unchanged | 2/2 | 100% |

Model calls used: 27.

## Failures

- **retrieval n02**: not in top 4: 7. The guide's test fixture could leave ; 3. Very large measurements passed valida; 1. An older fetch could overwrite a valu; 1. Errors could reveal secrets
- **retrieval n06**: not in top 4: Four ways a run can stop; 6. The S3 page does not open in the AWS ; 5. A run could be recorded as failed aft; Running on the laptop
- **notes n02**: right note found: False; key fact in answer: False; answered: False
- **notes n06**: right note found: False; key fact in answer: False; answered: False
- **notes n08**: right note found: True; key fact in answer: False; answered: True
