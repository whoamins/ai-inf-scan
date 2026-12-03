# ai-inf-scan

An inventory of _your own_ AI infrastructure. The tool finds services, identifies them by what they answer, and lists models, embedding models, vector collections, experiments, notebooks and artifacts. It can compare the result with an earlier one, so it also works as a monitor.

It needs Go 1.24 or newer (tested with 1.27) and has no third-party dependencies.

> **Scan only what you own or are explicitly allowed to scan.** Even reading reveals the names of models, collections and notebooks, and a scan is visible in logs. Whoever runs the tool is responsible for staying in scope.

## Install

Download an archive for your system from [Releases](https://github.com/whoamins/ai-inf-scan/releases) and check it against `checksums.txt`, or build it:

```bash
go install github.com/whoamins/ai-inf-scan@latest
```

## Quick start

```bash
ai-inf-scan -targets 10.20.0.0/24 -o inventory.json
```

The JSON goes to the file and a readable summary to the terminal. Without `-o` the JSON goes to stdout.

| Flag | What it does |
|---|---|
| `-targets` | Addresses, CIDR blocks and host names, comma-separated. Scans ports, then takes the inventory. With `-nmap` or `-inventory` it is a filter. |
| `-nmap scan.xml` | Takes open ports from an Nmap report (XML, text, or `-` for stdin). Nothing is rescanned. |
| `-inventory inventory.json` | Checks the services of an earlier inventory again without a port scan. |
| `-url https://mlflow.corp` | Base URL of a service behind a host name or a path prefix. |
| `-scanner` | `auto` (Nmap if it is in PATH, otherwise built in), `builtin` or `nmap`. |
| `-ports 8005,8100-8110` | Ports to scan in addition to the default ones. |
| `-service-timeout` | Time limit for everything asked of one service, 2 minutes by default. |
| `-auth auth.json` | Credentials for protected services. |
| `-baseline old.json` | Compare with an earlier inventory. |
| `-aibom aibom.cdx.json` | Also write the inventory as a CycloneDX AI-BOM. |
| `-convert inventory.json` | With `-aibom`: convert a saved inventory instead of scanning. |
| `-passive` | Send nothing to the services; use only the report and saved responses. |
| `-allow-public` | Allow addresses outside internal ranges. |
| `-version` | Print the version. |

`-help` lists the rest.

A host name is resolved to addresses, and requests carry the name, so services behind a shared proxy are found too. The record stays on `IP:port` with the name next to it. If several names are given for one address, each gets a record of its own, `name:port`. A name that does not resolve stops the run.

By default only the 30 default ports of AI services are scanned. With a wide range in `-ports` the tool talks HTTP, TLS and gRPC to every open port in it, including unrelated services. That is usually harmless but shows up in their logs. The summary collapses ports that speak neither HTTP nor gRPC into one line; the JSON keeps them.

Positional arguments are saved API responses in JSONL, see `example.jsonl`.

## What it collects

A port is only a hint: a service is identified by its answers on any open port.

| Service | Resources |
|---|---|
| Ollama, LM Studio, vLLM, SGLang, llama.cpp, LiteLLM, TGI, Xinference, LocalAI, any OpenAI-compatible API | models, type, context length, dimension |
| Open WebUI | version, whether login and sign-up are on; models with a key |
| ComfyUI, Stable Diffusion WebUI | models; GPUs for ComfyUI. Stable Diffusion WebUI only with `--api` |
| Gradio, Flowise, Streamlit | API methods, flows; for Streamlit only that it is there |
| Text Embeddings Inference, Infinity | embedding models and rerankers |
| Qdrant, Weaviate, Chroma, Milvus | collections, dimension, distance, embedding model if it is stated, number of records |
| MLflow | experiments, registered models, versions, artifacts, storage |
| Triton, TorchServe, TensorFlow Serving | models, versions, inputs and outputs |
| Jupyter, JupyterHub | notebooks, kernels, sessions, terminals, model files |
| Ray, Ray Serve, Kubeflow | jobs, nodes, deployments, Serve routes, pipelines |
| MinIO | buckets, only if the list is open to anyone |
| Your own FastAPI service | paths such as `/predict` and `/embeddings` from its OpenAPI schema |
| gRPC | service names, through reflection |

## Reading the report

`access` of a service:

- `open`: data is readable without credentials;
- `credentials`: it was read with your credentials;
- `auth_required`: it is protected;
- `no_response`: the port does not answer;
- empty: it could not be determined.

`coverage` says whether each listing was read:

- `ok`: in full;
- `limited`: the API or a limit of this tool gives only a part;
- `incomplete`, `error`: something failed;
- `auth_required`, `unsupported`: it is protected, or there is no such listing.

An empty list with `ok` means that there are no resources. A list that is missing was not read.

`type_source: "name"` means that the model type is a guess from its name.

`confidence` is how reliable the identification is:

- `high`: an answer specific to the product;
- `medium`: a general sign, such as a page title or the shape of a response;
- `low`: an indirect sign, such as a protected `/v1/models`.

`exposures` are things to look at: Jupyter, Ray or a vector database open to anyone, login turned off, open sign-up, pickle files, credentials over plain HTTP, an expiring certificate. They are observed facts, not vulnerabilities. The tool exploits nothing and derives no CVE from a version. Only reading was observed; writing and inference were not tried.

## Monitoring

```bash
ai-inf-scan -targets 10.20.0.0/24 -baseline inventory.json -o inventory-new.json
```

Events: `access_opened`, `exposure_added`, `exposure_removed`, `service_added`, `service_removed`, `service_unresponsive`, `access_changed`, `product_changed`, `version_changed`, `resource_added`, `resource_removed`, `resource_changed`. A listing that could not be read is not reported as removed. Values that change all the time (`stats`), kernels, sessions, terminals and jobs are not compared.

Exposures are compared if the baseline has `"schema": 3` and the access of the service is unchanged; otherwise `access_changed` already says it.

Compare reports that were made the same way. A baseline made with `-auth` and a scan without it give `access_changed`.

Exit codes: `0` done, `1` error, `2` wrong flags, `3` something changed, `4` some listings could not be read because of failures.

## AI-BOM

The inventory can be written as an AI bill of materials in [CycloneDX](https://cyclonedx.org/) 1.6, which tools such as Dependency-Track read:

```bash
ai-inf-scan -targets 10.20.0.0/24 -o inventory.json -aibom aibom.cdx.json
ai-inf-scan -convert inventory.json -aibom aibom.cdx.json
```

| Inventory | CycloneDX |
|---|---|
| identified service | `service` with its endpoints, `authenticated` from `access`, and exposures as properties |
| model, MLflow model version, LiteLLM deployment | `machine-learning-model` component with a model card (task, architecture family) and a SHA-256 hash where the service gives one |
| vector collection | `data` component (`dataset`) with dimension, distance, embedding model and number of records |
| model file (pickle, PyTorch, ONNX, safetensors and others) | `file` component |
| what a service holds | `dependencies`: the service depends on its models, collections and files |

Everything else is in properties named `ai-inf-scan:*`. Exposures are properties, not `vulnerabilities`: they are observations. Open ports without an identified AI service are left out. The output is checked against the official CycloneDX 1.6 JSON schema.

## Credentials

Secrets come only from environment variables. An entry belongs to exactly one `address:port` (or `name:port` for a service given by name) and is sent nowhere else. An `-inventory` file cannot change that: its URLs and names count only if they belong to the same address, and a name only if it resolves to that address right now. The tool always asks without credentials first.

```json
[
  {"target": "10.20.0.6:6333", "type": "header", "header": "api-key", "value_env": "QDRANT_API_KEY"},
  {"target": "10.20.0.5:5000", "type": "basic", "username_env": "MLFLOW_USER", "password_env": "MLFLOW_PASS"},
  {"target": "10.20.0.7:8000", "type": "bearer", "value_env": "VLLM_KEY"}
]
```

For Jupyter use `"type": "header", "header": "Authorization"` and the value `token <token>`. Over HTTPS the certificate is verified when credentials are sent, unless the entry has `"insecure_tls": true`.

## Boundaries

The tool only reads: GET, ten read-only POST endpoints listed in `readOnlyPOST` in `probe.go` (for Weaviate's GraphQL only object counts), and for gRPC reflection and empty calls that identify the server. It does not run inference, guess passwords, bypass authentication, send malformed data on purpose or follow redirects. It does not read notebook cells, vectors, documents, model files, system prompts, job entrypoints and environments, flow contents or the command line of ComfyUI. Passwords and signatures are removed from URIs. In logs it is visible by the User-Agent `ai-inf-scan`.

One service gets at most 5000 requests and 2 minutes. MLflow artifacts are read from at most 40 folders per run and about 1000 in total, and at most 20,000 resources of one kind are kept. Whatever did not fit is marked in `coverage`. Public addresses are not contacted without `-allow-public`, except those typed in `-url`.

Identification does not verify TLS certificates, because services are addressed by IP. No credentials are sent on such a connection unless the entry has `insecure_tls`.

A report describes internal infrastructure. Do not put it in a public repository.

It cannot:

- sign S3 requests, so a protected MinIO shows no buckets;
- list the models of TensorFlow Serving without Prometheus metrics;
- read Milvus without the REST API v2;
- find pgvector, Elasticsearch or cloud services (SageMaker, Azure ML, Vertex);
- look for leaks in GitHub, Shodan or dependencies.

## Releases

Set `var version` in `main.go`, then push a tag with the same version, for example `v0.3.0`. The Release workflow tests, builds archives for Linux, macOS and Windows on amd64 and arm64, and publishes them with checksums. `bash scripts/release.sh v0.3.0` builds the same archives locally into `dist/`.

## Security

See [SECURITY.md](SECURITY.md) for how to report a vulnerability.

## License

Apache-2.0, see [LICENSE](LICENSE).
