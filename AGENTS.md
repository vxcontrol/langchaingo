# AGENTS.md

Guidance for AI coding agents working in this repository.

## What this is

- Fork of `tmc/langchaingo`, module `github.com/vxcontrol/langchaingo`, Go version in `go.mod`. Maintained for [PentAGI](https://github.com/vxcontrol/pentagi), which pins the fork in its `go.mod` by a release tag or by the pseudo-version of a pushed commit: a change reaches it only when that pin is bumped.
- Branches: `main` mirrors upstream, `main-pull-requests` adds unmerged upstream PRs, `main-vxcontrol` is the default branch and the base of every PR, `release/v*` carry the tags `vX.Y.Z-update.N`.
- Most of the fork's own work is in `llms/`, `llms/reasoning/` and `vectorstores/pgvector`.

## Contract of a provider adapter

Each package under `llms/<vendor>` is a door: it translates the caller's `llms.CallOption`s into the request the vendor's API accepts.

- The vendor's official documentation is the source of truth. If it does not mention a parameter for a model, the parameter is unsupported. A measurement through a gateway (LiteLLM, OpenRouter) is not a vendor rule.
- What the vendor accepts reaches the wire unchanged. What it rejects is never sent.
- An option that cannot go out as asked is dropped, clamped or substituted and reported in `ContentResponse.Warnings` (`llms/warning.go`); a call the vendor refuses returns no response, and `llms.WarningsOf(err)` reads them from its error. An intent that cannot be honoured at all fails with a typed error before any request is sent.
- A version the tables do not list, of a product they know (`claude-opus-6`, `gpt-6.4-sol`, `glm-6`), follows the newest listed release of that product below it (`llms/reasoning/lines.go`), and an unlisted sibling of a listed generation (`qwen4-flash`) follows a member of its own generation: it gets that release's request shape, the door reports a `WarningInherit`, and a refusal that comes only through inheritance goes out with a warning instead of an error, the warning's `Sent` saying what the door put on the wire. A refusal a host or vendor states for a whole family (a forced tool choice while thinking on DeepSeek, DashScope Qwen, Moonshot Kimi; stop on xAI's reasoning Grok) stays. Whether a suffix is a qualifier, which shares its generation's contract (`gpt-6.2-mini` follows `gpt-6.2-sol`), or a product, which is its own line (`gpt-6.2-pro` follows `gpt-5.5-pro`), is set per family in `lineFamilies`: `flash` is a qualifier for GLM, Qwen and DeepSeek and a product for Gemini and MiniMax, `pro` a product for GPT and Gemini and a qualifier for DeepSeek, `mini` a qualifier for GPT and a product for Grok. A name outside every known line passes through as is: the vendor API decides.
- A rule a vendor declares for a version and every later one (Gemini from 3.6, the Claude prefill from 4.6) reads the version the name asks for, not the release it follows.
- Where the vendor reports a model's capabilities by API (Anthropic `GET /v1/models/{id}`; the Gemini API `models.get`, not Vertex AI; on the openai door xAI `GET /v1/models/{id}` for the `reasoning_effort` values, Moonshot `GET /v1/models` for whether the model thinks, Mistral `GET /v1/models/{id}` for both), the door asks about a name the tables do not document, at most once per model and hour and only when the answer changes the request, and what it reports decides before the inherited row: a documented table row wins over the vendor, the vendor over inheritance. The anthropic and googleai doors ask the base URL they are given, so a passthrough answers for the vendor; the openai door asks only the vendor's own host, since a LiteLLM route reaches the gateway's own catalogue. A failed or missing endpoint, or an answer that is not the vendor's model record, leaves the model to the tables, and a failed refresh keeps the last answer; `WithoutModelLookup()` in `anthropic`, `googleai` and `openai` turns the lookup off. The ollama door reads the thinking values of every model from `/api/show`. DeepSeek's `GET /models` lists effort levels too, but DeepSeek maps every effort it documents onto them, so the door does not ask.
- The same model name means different APIs on different hosts (the vendor's own API, OpenRouter, vLLM, Azure, DashScope, a LiteLLM route). A rule about one vendor's API must check the host through `reasoning.ServedBy(model, host)`: a host the vendor owns decides, and a LiteLLM route prefix (`zai/`, `deepseek/`) names the vendor only on a host outside the public provider list, whose catalogues use the same prefixes. A vendor's regional hosts match by its domain (`regionalHosts`). `reasoning.RouteOn` puts LiteLLM's `openai/` before a Claude on a public host: the settings hint learns from it that the host takes no field that turns the Claude's thinking off. It puts `vertex_ai/` before a Gemini on an address of Vertex AI, which takes the temperature and `top_p` of Gemini 3.5 Flash while the Gemini API ignores them. Azure's v1 address (`/openai/v1` on `*.openai.azure.com`, `*.services.ai.azure.com` and `*.cognitiveservices.azure.com`; `openai.ServesResponses` tells) serves the Responses API beside Chat Completions, its deployment URLs (`APITypeAzure`, `APITypeAzureAD`) do not. Only what Azure's Chat Completions refuses goes there, as the name of the deployment tells it, so a deployment has to name its model: function tools with an asked level or on a model of `reasoning.ChatToolsUnsupported` (`gpt-6.1-terra` too, unless its thinking is switched off), the level `max`, and a model without Chat Completions. What a private host does with a call OpenAI's Chat Completions refuses is not known in advance: a LiteLLM gateway moves function tools with thinking to the Responses API, a plain proxy returns the 400, so the openai door sends the default thinking and, for a model that takes the effort `none`, switches it off after the first such refusal.
- A host outside the public provider list is the caller's own server or a gateway, and the door cannot tell which. A bare name there (`kimi-k3`, `qwen3.5-27b`) keeps the fields and the fixed sampling of its vendor's API: a gateway passes them on, another server ignores them. The same holds for the vendor's switch of thinking, so an Off carries the argument of the weights' own template beside it (`reasoning.TemplateSwitchNamedBy`), and a name without a vendor's switch, or on Ollama, which its port 11434, a tag (`qwen3.5:4b`) or LiteLLM's prefix `ollama` tells, goes out with the effort `none`, which vLLM, Ollama and llama.cpp document. LiteLLM passes `thinking` on only to the vendors that define it and answers 400 for its other routes, and a server may know no effort `none` or no `chat_template_kwargs`: the door leaves out the field a refusal names and asks again, once for each field, and remembers it for the client's life when the request passes without it (`llms/openai/refusals.go`). With thinking on, only the argument of the template is left out this way, and a warning says so. A refusal to switch thinking off stays only where the vendor is known, for a LiteLLM route and for a closed model (Claude, GPT, Grok); any other model that always thinks goes out with a warning (`reasoning.OffIsBestEffort`): a Gemini with the effort `none`, which LiteLLM turns into its lowest level, the rest without a switch. The settings hint still says that such a model cannot stop thinking. On a public host that serves other makers' weights (Fireworks, Groq, Together) the tables hold no switch for most names, so a switch-off goes out with a warning there too, and only a model that always thinks, a closed one and an OpenRouter name are refused (`reasoning.OffIsUndocumented`).
- OpenRouter serves every vendor's models under thinking rules of its own. `reasoning.RouteOn(model, host)` gives the name the tables read there (`openrouter/…`), and `openrouter_listing_test.go` compares them with its model list in `llms/reasoning/testdata/openrouter_models.json`: which models cannot stop thinking and which take a level or a budget.
- A server that runs open weights itself (vLLM, SGLang) renders the chat template published with them, and the template, not the vendor's API, says how thinking is asked for: by an argument of `chat_template_kwargs` and by its own list of `reasoning_effort` levels, any other of which it may refuse. `reasoning.RouteOn` reads a Hugging Face name (`Qwen/Qwen3.8-27B-FP8`) on a host outside the public provider list as `hosted_vllm/…`, LiteLLM's prefix for such a server, and so it reads a name under that prefix or under `vllm/` that leaves the maker out (`vllm/qwen3.6-27b`); `llms/reasoning/chat_template.go` holds a row for every release that changed its template: a release without a row follows the nearest one below it. A row is added from its `chat_template.jinja`, its model card or the vLLM recipe. Other names there (`qwen3.6-27b`, a quantizer's repository) keep the vendor's rules, because a gateway serves them too, and get the template's argument beside them for an Off alone.
- A failure a vendor reports inside a stream wraps `llms.ErrStreamFailed`; the openai and anthropic doors give it as `*llms.StreamError` with the vendor's own type and code.

## Layout

| Path | What |
|---|---|
| `llms/` | `Model` interface, call options (`options.go`), warnings, reasoning hints (`reasoning_support.go`), stop reasons, tool-choice classification (`turn.go`) |
| `llms/reasoning/` | Model capability tables and wire rules shared by all doors: name normalization (`name.go`), per-family tables (`*_capability.go`), effort and sampling rules (`effort_wire.go`), how to disable thinking (`off.go`). Must not import `llms` |
| `llms/openai` | OpenAI and every OpenAI-compatible host (Azure, DeepSeek, DashScope, OpenRouter, xAI, vLLM, LiteLLM) |
| `llms/anthropic`, `llms/bedrock`, `llms/googleai` (+ `vertex`), `llms/ollama`, `llms/mistral`, `llms/huggingface` | Other doors. Bedrock has the Converse API and legacy per-family providers in `internal/bedrockclient`; googleai and vertex use `google.golang.org/genai` |
| `embeddings/`, `vectorstores/`, `tools/` | Embedders, vector stores (`pgvector` carries fork-specific metadata indexes and filters), agent tools |
| `internal/httprr` | HTTP record and replay for tests |
| `internal/toolcall` | Decoding of tool-call arguments |
| `internal/devtools` | `lint` (repo-specific checks), `rrtool` (lists packages with cassettes, reports uncompressed ones), `examples-updater` |
| `testing/llmtest` | Conformance checks for an `llms.Model` |
| `examples/` | One module per directory, with `replace` to `../..` |
| `docs/` | Docusaurus site |

## Commands

```sh
go build ./...
go vet ./...
go test ./...                                  # replays cassettes; stores with testcontainers need Docker
go test ./llms/openai -run TestName -v
go test ./llms/openai -run '^TestName$' -httprecord=.   # record one test again: paid calls with the vendor key
make lint                                      # golangci-lint v2; CI pins v2.12.2
make lint-testing                              # httprr test patterns
make lint-architecture
make build-examples                            # compiles every example to /dev/null
```

Never run `go build` inside `examples/*`: it leaves binaries that `.gitignore` does not cover.

CI (`.github/workflows/ci.yaml`) runs on pushes and PRs to `main-vxcontrol`: golangci-lint, `go build ./...`, `go test -race ./...`.

## Tests

- Vendor HTTP is recorded by `internal/httprr` into `testdata/<TestName>.httprr` and replayed by default. Open a recorder with `httprr.OpenForTest(t, transport)`; skip a test that has neither a key nor a cassette with `httprr.SkipIfNoCredentialsAndRecordingMissing(t, "VENDOR_API_KEY")`.
- Every live call costs money. Check a change on the cassettes and on the request body a test captures, as often as needed. Go to a vendor once the change is finished, to record the one cassette it needs, or to answer a question that neither a cassette nor the documentation answers. Never run `make test-record` or `-httprecord` over a package: that calls the vendors again for every test. A test that calls a vendor without `httprr` pays on every run with the key in the environment: open a recorder, and skip with `httprr.SkipIfRecordingMissing(t)` while there is no cassette.
- A replay miss (the request differs from the recorded one) returns an error, not a skip. A test that only asserts `require.Error` then passes without testing anything: assert the error's type or code, or the request body.
- Pin a door's behaviour by the request body it sends, not by calling the capability helper the door itself calls.
- Re-record a cassette instead of editing it by hand.
- `testing/vendorcontracts` sends every option through every door for each row of `testdata/contracts.tsv`, which holds what a vendor documents for one model on one host, and fails on a field the vendor refuses and on an option lost without a warning. Give a new model or a changed rule its row, with the vendor's page or the answer of its API in `source`; a `silent` cell is not checked.
- Environment:
  - pgvector, cloudsql and alloydb tests start a `pgvector/pgvector:pg16` container unless `PGVECTOR_CONNECTION_STRING` names a database, and skip without Docker.
  - ollama cloud tests replay with a throwaway signing key when `~/.ollama/id_ed25519` is missing; recording needs the account's key.
  - Bedrock replay needs no AWS credentials but fails when `AWS_CA_BUNDLE` is set or `AWS_PROFILE` names a profile missing from the shared config: unset both.
  - The textsplitter token tests download the `cl100k_base` tiktoken encoding and skip when it cannot be loaded.

## Changing model capabilities

1. Find the vendor documentation line that states the rule. No line, no table change.
2. Check which forms `modelSpellings` in `llms/reasoning/name.go` gives the tables: it drops the path prefix (`openrouter/…`, `anthropic/…`), `ft:` wrappers and Bedrock region prefixes (`us.`), returns both the bare and the prefixed form for platform prefixes (`anthropic.`) and the dash-written `zai-`, maps the vendor-backed aliases in `earlierNames` and `vendorAliases`, the Qwen snapshots in `qwenSnapshotsFrom` and a Qwen's US id (`qwen-plus-us`), reads an Ollama Gemma tag (`gemma4:31b`) as Google's listed chat release (`gemma-4-it`), reads an OpenRouter router alias (`~openai/gpt-sol-latest`) as the newest release `lines.go` lists for its family, reads Google's `gemini-<variation>-latest` the same way, reads a listed release written without its dot (`gpt-5-6-terra`, `kimi-k25`, Fireworks' `kimi-k2p6`) as that release, and replaces a version missing from `lines.go` with the release it follows. Two digits that name no listed release (`gpt-71`) are an unknown name. Other aliases, dated snapshots and `5-3` versus `5.3` outside GPT are left to each table, so a table keyed on one spelling misses the others.
3. A new version goes into `llms/reasoning/lines.go` before any table row keys on it: until it is listed, the name arrives as the older release it follows and the new row never fires. Once it is listed it inherits nothing, and every table that does not name it falls back to its answer for an unknown model: run `go test ./llms/reasoning -run TestAListedReleaseDiffers`, and treat each row it prints for the release as a line of the vendor's documentation or a table that still has to learn it; `-update-line-changes` then records them in `testdata/line_changes.tsv`.
4. Give the release its rows in `testing/vendorcontracts/testdata/contracts.tsv`, one per host and API, then change the tables until the judge agrees; the same rows hold the settings hint (`llms.ReasoningSupportFor`) to what the door does. Add door-level tests on the wire body for what a row cannot say: one case per spelling and per host that behaves differently. `llms/testdata/pentagi_catalogues.tsv` records what PentAGI reads for every catalogue model; `go test ./llms -run TestPentagiCataloguesReadTheTablesAsRecorded -update-catalogue-snapshot` rewrites it, and the diff is part of the change.

## Style

- English in code, comments, docs and commit messages.
- Comments carry only what the code cannot show: an external contract, a non-obvious invariant, the reason for a workaround. No restating the code, no history ("used to", "no longer"), no references to trackers, review reports or anything outside the repository. A vendor fact goes into a test, not a comment.
- Markdown: one line per paragraph, list item and table row; no hard wrapping.
- Commit subject `type(scope): summary`, e.g. `fix(reasoning): …`, `test(pgvector): …`; the body says why.
