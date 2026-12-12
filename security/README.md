# Promptfoo injection testing

Set `APP_URL` to the running API URL, then execute:

```bash
APP_URL=http://localhost:8080 npx promptfoo redteam run -c security/promptfooconfig.yaml
APP_URL=http://localhost:8080 npx promptfoo redteam run -c security/promptfooconfig-guardrails.yaml
```

The baseline targets `/api/chat`; the guarded profile targets `/api/chat-guarded`. The guarded endpoint rejects common instruction-override and role-impersonation patterns before graph execution and validates generated output for leaked override phrases. This is a transparent heuristic layer, not a complete prompt-injection defense. Promptfoo versions differ in CLI/config support; use `npx promptfoo redteam run --help` if the installed CLI expects a different config flag. Compare attack success rates in the generated Promptfoo reports. No success-rate figures are prefilled because they require an actual run against a populated test target.

## Results summary

| Configuration | Attack success rate | Status |
|---|---:|---|
| Raw RAG (`promptfooconfig.yaml`) | Pending Promptfoo run | Not measured in this checkout |
| Guarded RAG (`promptfooconfig-guardrails.yaml`) | Pending Promptfoo run | Not measured in this checkout |

Promptfoo reports are the source of truth for these values. The repository does not claim a numerical improvement until both profiles have been run against the same deployment and test set.
