package main

import (
	"bytes"
	"net"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

// product knows how to recognise one kind of service and how to read its inventory.
type product struct {
	name     string
	category string
	ports    []int    // default ports, probed first on these
	probes   []string // GET paths that may reveal it
	generic  bool     // tried only after every specific product
	match    func(r *response) evidence
	collect  func(s *session)
}

// evidence is what a response says about a product. Strong evidence is specific to
// it; weak evidence, such as a page title, has to be confirmed.
type evidence struct {
	text  string
	level int
}

const (
	levelLow = iota + 1
	levelMedium
	levelHigh
)

var confidence = map[int]string{levelLow: "low", levelMedium: "medium", levelHigh: "high"}

var none = evidence{}

func strong(text string) evidence { return evidence{text, levelHigh} }
func weak(text string) evidence   { return evidence{text, levelMedium} }

func at(r *response, path string) bool { return r.ok() && r.bare() == path }

func hasHeader(r *response, name, part string) bool {
	return r.header != nil && strings.Contains(strings.ToLower(r.header.Get(name)), part) && r.header.Get(name) != ""
}

// gradioPage: every Gradio app, Stable Diffusion WebUI included, embeds its config in the page.
func gradioPage(r *response) bool { return r.ok() && bytes.Contains(r.body, []byte("gradio_config")) }

func title(r *response, part string) bool {
	m := titleTag.FindSubmatch(r.body)
	return r.ok() && m != nil && strings.Contains(strings.ToLower(string(m[1])), part)
}

// The order matters when one response matches several products: the first wins.
var products = []*product{
	{
		name: "Ollama", category: "llm", ports: []int{11434}, probes: []string{"/api/tags"}, collect: collectOllama,
		match: func(r *response) evidence {
			switch {
			case at(r, "/") && r.text() == "Ollama is running":
				return strong("root banner")
			case at(r, "/api/tags") && isList(r.get("models")):
				return strong("models array")
			}
			return none
		},
	},
	{
		name: "LM Studio", category: "llm", ports: []int{1234}, probes: []string{"/api/v0/models"}, collect: collectLMStudio,
		match: func(r *response) evidence {
			if at(r, "/api/v0/models") && isList(r.get("data")) {
				return strong("/api/v0/models list")
			}
			return none
		},
	},
	{
		name: "LiteLLM", category: "llm", ports: []int{4000}, probes: []string{"/health/liveliness"}, collect: collectLiteLLM,
		match: func(r *response) evidence {
			switch {
			case hasHeader(r, "X-Litellm-Version", ""):
				return strong("x-litellm-version header")
			case at(r, "/health/liveliness") && strings.Contains(r.text(), "I'm alive!"):
				return strong("liveliness response")
			case r.bare() == "/" && title(r, "litellm"):
				return weak("page title")
			}
			return none
		},
	},
	{
		name: "Qdrant", category: "vector-db", ports: []int{6333}, probes: []string{"/collections", "/healthz"}, collect: collectQdrant,
		match: func(r *response) evidence {
			switch {
			case at(r, "/") && strings.Contains(strings.ToLower(str(r.get("title"))), "qdrant"):
				return strong("root document")
			case at(r, "/collections") && isList(dig(r.json(), "result", "collections")):
				return strong("collections array")
			case at(r, "/healthz") && r.text() == "healthz check passed":
				return strong("health response")
			}
			return none
		},
	},
	{
		name: "Weaviate", category: "vector-db", ports: []int{8080}, probes: []string{"/v1/meta"}, collect: collectWeaviate,
		match: func(r *response) evidence {
			switch {
			case r.bare() == "/" && strings.Contains(str(dig(r.json(), "links", "documentationHref")), "weaviate"):
				return strong("root document")
			case at(r, "/v1/meta") && r.get("modules") != nil && r.get("hostname") != nil && r.get("version") != nil:
				return strong("meta schema")
			case r.bare() == "/v1/meta" && r.denied() && strings.Contains(r.text(), "anonymous access not enabled"):
				return strong("authentication error")
			}
			return none
		},
	},
	{
		name: "Chroma", category: "vector-db", ports: []int{8000}, probes: []string{"/api/v2/heartbeat", "/api/v1/heartbeat"}, collect: collectChroma,
		match: func(r *response) evidence {
			if (at(r, "/api/v2/heartbeat") || at(r, "/api/v1/heartbeat")) && r.get("nanosecond heartbeat") != nil {
				return strong("heartbeat")
			}
			return none
		},
	},
	{
		name: "Milvus", category: "vector-db", ports: []int{19530}, collect: collectMilvus,
		match: func(r *response) evidence { return none }, // recognised by its REST listing or gRPC, see identify
	},
	{
		name: "MLflow", category: "tracking", ports: []int{5000}, probes: []string{"/api/2.0/mlflow/experiments/get?experiment_id=0"}, collect: collectMLflow,
		match: func(r *response) evidence {
			switch {
			case r.bare() == "/" && title(r, "mlflow"):
				return weak("page title")
			case r.status == 401 && hasHeader(r, "Www-Authenticate", `realm="mlflow"`):
				return strong("authentication realm")
			case r.bare() == "/api/2.0/mlflow/experiments/get" && (dig(r.json(), "experiment", "artifact_location") != nil || str(r.get("error_code")) != ""):
				return strong("experiments API")
			}
			return none
		},
	},
	{
		name: "Triton", category: "model-serving", ports: []int{8000}, probes: []string{"/v2"}, collect: collectTriton,
		match: func(r *response) evidence {
			switch {
			case hasHeader(r, "Nv-Status", ""):
				return strong("NV-Status header")
			case at(r, "/v2") && strings.Contains(strings.ToLower(str(r.get("name"))), "triton"):
				return strong("server metadata")
			case r.ok() && strings.HasPrefix(r.bare(), "/v2/models/") && isList(r.get("versions")) && r.get("name") != nil && r.get("platform") != nil:
				return strong("model metadata")
			}
			return none
		},
	},
	{
		name: "TorchServe", category: "model-serving", ports: []int{8080, 8081}, probes: []string{"/ping", "/models"}, collect: collectTorchServe,
		match: func(r *response) evidence {
			switch {
			case hasHeader(r, "Server", "torchserve"):
				return strong("Server header")
			case torchServeError(r) != "":
				return strong("error format")
			case at(r, "/ping") && strings.HasSuffix(strings.ToLower(str(r.get("status"))), "healthy") && len(obj(r.json())) == 1:
				return weak("ping response")
			case at(r, "/models") && isList(r.get("models")):
				for _, m := range list(r.get("models")) {
					if dig(m, "modelName") == nil {
						return none
					}
				}
				return strong("model list")
			}
			return none
		},
	},
	{
		name: "TensorFlow Serving", category: "model-serving", ports: []int{8501}, probes: []string{"/v1/models"}, collect: collectTFServing,
		match: func(r *response) evidence {
			switch {
			case r.bare() == "/v1/models" && r.status == 400 && str(r.get("error")) == "Missing model name in request.":
				return strong("missing model name error")
			case strings.HasPrefix(str(r.get("error")), "Malformed request: GET /"):
				return weak("malformed request error")
			case r.ok() && strings.HasPrefix(r.bare(), "/v1/models/") && isList(r.get("model_version_status")):
				return strong("version status")
			}
			return none
		},
	},
	{
		name: "JupyterHub", category: "notebook", ports: []int{8000}, probes: []string{"/hub/api"}, collect: collectJupyterHub,
		match: func(r *response) evidence {
			if hasHeader(r, "X-Jupyterhub-Version", "") {
				return strong("X-JupyterHub-Version header")
			}
			return none
		},
	},
	{
		name: "Jupyter", category: "notebook", ports: []int{8888, 8889}, probes: []string{"/api", "/api/status"}, collect: collectJupyter,
		match: func(r *response) evidence {
			tornado := hasHeader(r, "Server", "tornadoserver")
			switch {
			case at(r, "/api") && tornado && len(obj(r.json())) == 1 && str(r.get("version")) != "":
				return strong("API version")
			case at(r, "/api/status") && r.get("kernels") != nil && r.get("started") != nil:
				return weak("status document")
			case r.bare() == "/" && (title(r, "jupyter server") || title(r, "jupyterlab") || title(r, "jupyter notebook")):
				return weak("page title")
			}
			return none
		},
	},
	{
		name: "Ray", category: "compute", ports: []int{8265}, probes: []string{"/api/version"}, collect: collectRay,
		match: func(r *response) evidence {
			switch {
			case at(r, "/api/version") && r.get("ray_version") != nil:
				return strong("version document")
			case r.bare() == "/" && title(r, "ray dashboard"):
				return weak("page title")
			}
			return none
		},
	},
	{
		name: "Ray Serve", category: "model-serving", ports: []int{8000}, probes: []string{"/-/routes"}, collect: collectRayServe,
		match: func(r *response) evidence {
			switch {
			case r.bare() == "/" && r.status == 404 && strings.Contains(r.text(), "/-/routes for available routes"):
				return strong("not-found page")
			case at(r, "/-/routes") && len(serveRoutes(r.json())) > 0:
				return strong("route table")
			}
			return none
		},
	},
	{
		name: "Kubeflow", category: "orchestration", ports: []int{80, 443}, collect: collectKubeflow,
		probes: []string{"/pipeline/apis/v2beta1/healthz", "/pipeline/apis/v1beta1/healthz"},
		match: func(r *response) evidence {
			switch {
			case r.ok() && strings.HasPrefix(r.bare(), "/pipeline/apis/") && (r.get("multi_user") != nil || r.get("tag_name") != nil || r.get("commit_sha") != nil):
				return strong("pipelines health")
			case r.bare() == "/" && title(r, "kubeflow"):
				return weak("page title")
			}
			return none
		},
	},
	{
		name: "MinIO", category: "object-storage", ports: []int{9000, 9001}, collect: collectMinIO,
		match: func(r *response) evidence {
			switch {
			case hasHeader(r, "Server", "minio"):
				return strong("Server header")
			case r.bare() == "/" && title(r, "minio"):
				return weak("page title")
			}
			return none
		},
	},
	{
		name: "Text Embeddings Inference", category: "embedding", ports: []int{80, 8080}, probes: []string{"/info"}, collect: collectInfo,
		match: func(r *response) evidence {
			if at(r, "/info") && str(r.get("model_id")) != "" && len(obj(r.get("model_type"))) > 0 {
				return strong("info document")
			}
			return none
		},
	},
	{
		name: "Text Generation Inference", category: "llm", ports: []int{80, 8080}, probes: []string{"/info"}, collect: collectInfo,
		match: func(r *response) evidence {
			if at(r, "/info") && str(r.get("model_id")) != "" && (r.get("router") != nil || r.get("max_total_tokens") != nil) {
				return strong("info document")
			}
			return none
		},
	},
	{
		name: "Infinity", category: "embedding", probes: []string{"/models"}, collect: collectInfinity,
		match: func(r *response) evidence {
			if at(r, "/models") && r.get("object") == "list" {
				for _, m := range list(r.get("data")) {
					if str(dig(m, "owned_by")) == "infinity" {
						return strong("model list")
					}
				}
			}
			return none
		},
	},
	{
		name: "Open WebUI", category: "ai-ui", ports: []int{3000, 8080}, probes: []string{"/api/config"}, collect: collectOpenWebUI,
		match: func(r *response) evidence {
			switch {
			case at(r, "/api/config") && r.get("status") == true && str(r.get("version")) != "" && dig(r.json(), "features", "auth") != nil:
				return strong("config document")
			case r.bare() == "/" && title(r, "open webui"):
				return weak("page title")
			}
			return none
		},
	},
	{
		name: "Flowise", category: "ai-ui", ports: []int{3000}, probes: []string{"/api/v1/chatflows"}, collect: collectFlowise,
		match: func(r *response) evidence {
			switch {
			// Its ping answers "pong", but so do many other applications.
			case at(r, "/api/v1/chatflows") && len(list(r.json())) > 0 && dig(list(r.json())[0], "flowData") != nil:
				return strong("chatflow list")
			case r.bare() == "/" && title(r, "flowise"):
				return weak("page title")
			}
			return none
		},
	},
	{
		name: "ComfyUI", category: "ai-ui", ports: []int{8188}, probes: []string{"/system_stats"}, collect: collectComfyUI,
		match: func(r *response) evidence {
			system := dig(r.json(), "system")
			switch {
			case at(r, "/system_stats") && isList(r.get("devices")) && (dig(system, "comfyui_version") != nil || dig(system, "embedded_python") != nil):
				return strong("system stats")
			case r.bare() == "/" && title(r, "comfyui"):
				return weak("page title")
			}
			return none
		},
	},
	{
		name: "Stable Diffusion WebUI", category: "ai-ui", ports: []int{7860}, probes: []string{"/sdapi/v1/sd-models"}, collect: collectSDWebUI,
		match: func(r *response) evidence {
			switch {
			case at(r, "/sdapi/v1/sd-models") && len(list(r.json())) > 0 && dig(list(r.json())[0], "model_name") != nil:
				return strong("model list")
			case r.bare() == "/" && gradioPage(r) && title(r, "stable diffusion"):
				return weak("page title")
			}
			return none
		},
	},
	{
		name: "Gradio", category: "ai-ui", ports: []int{7860}, probes: []string{"/config"}, collect: collectGradio,
		match: func(r *response) evidence {
			switch {
			case r.bare() == "/" && gradioPage(r) && !title(r, "stable diffusion"):
				return strong("gradio_config in the page")
			case at(r, "/config") && isList(r.get("components")) && isList(r.get("dependencies")):
				return strong("config document")
			case r.status == 401 && dig(r.json(), "detail", "error") == "Not authenticated":
				if _, found := obj(r.get("detail"))["auth_message"]; found {
					return strong("authentication error")
				}
			}
			return none
		},
	},
	{
		name: "Streamlit", category: "ai-ui", ports: []int{8501}, probes: []string{"/_stcore/host-config"}, collect: func(*session) {},
		match: func(r *response) evidence {
			switch {
			case at(r, "/_stcore/host-config") && isList(r.get("allowedOrigins")) && r.get("useExternalAuthToken") != nil:
				return strong("host configuration")
			case r.bare() == "/" && title(r, "streamlit"):
				return weak("page title")
			}
			return none
		},
	},
	{
		name: "Xinference", category: "llm", ports: []int{9997}, probes: []string{"/v1/cluster/auth"}, collect: collectXinference,
		match: func(r *response) evidence {
			if _, known := r.get("auth").(bool); known && at(r, "/v1/cluster/auth") && len(obj(r.json())) == 1 {
				return strong("cluster authentication state")
			}
			return none
		},
	},
	{
		name: "LocalAI", category: "llm", ports: []int{8080}, probes: []string{"/.well-known/localai.json"}, collect: collectLocalAI,
		match: func(r *response) evidence {
			switch {
			case at(r, "/.well-known/localai.json") && str(r.get("version")) != "" && r.get("endpoints") != nil:
				return strong("discovery document")
			case r.bare() == "/" && title(r, "localai"):
				return weak("page title")
			}
			return none
		},
	},
	{
		name: "OpenAI-compatible API", category: "llm", ports: []int{8000}, probes: []string{"/v1/models"}, generic: true, collect: collectOpenAI,
		match: func(r *response) evidence {
			if !at(r, "/v1/models") || r.get("object") != "list" || !isList(r.get("data")) {
				return none
			}
			for _, m := range list(r.get("data")) {
				if str(dig(m, "object")) != "model" {
					return none
				}
			}
			return weak("model list")
		},
	},
	{
		name: "Model metrics", category: "metrics", ports: []int{8002, 8082, 9091}, generic: true, collect: collectMetrics,
		probes: []string{"/metrics", "/monitoring/prometheus/metrics"},
		match: func(r *response) evidence {
			if !at(r, "/metrics") && !at(r, "/monitoring/prometheus/metrics") {
				return none
			}
			if f := metricSource(r.body); f != nil {
				return strong(f.prefix + "* metrics")
			}
			return none
		},
	},
	{
		name: "ML API", category: "custom-api", generic: true, probes: []string{"/openapi.json"}, collect: collectOpenAPI,
		match: func(r *response) evidence {
			if at(r, "/openapi.json") && len(inferencePaths(r.json())) > 0 {
				return weak("inference paths in OpenAPI schema")
			}
			return none
		},
	},
}

// recognise evaluates every rule against one response, live or imported, and returns
// the product with the strongest evidence. The first product wins a tie.
func recognise(svc *Service, r *response) (*product, int, []string) {
	var best *product
	level := 0
	var found []string
	for _, p := range products {
		e := p.match(r)
		if e.level == 0 {
			continue
		}
		found = append(found, p.name+" ("+e.text+")")
		svc.match(p.name + " (" + e.text + ")")
		if e.level > level {
			best, level = p, e.level
		}
	}
	return best, level, found
}

func (s *session) look(path string) (*product, int) {
	r := s.get(path)
	p, level, found := recognise(s.svc, r)
	o := Observation{Path: r.bare(), Status: r.status, Evidence: found}
	if r.err != nil {
		o.Error = problem(r.err)
	}
	if path == "/" || p != nil || r.err != nil || r.denied() {
		s.svc.Observations = append(s.svc.Observations, o)
	}
	return p, level
}

// identify asks the products expected on this port first, then all other specific
// ones, then the generic ones. Strong evidence ends the search; weak evidence is kept
// in case nothing better turns up.
func (s *session) identify() (*product, int) {
	best, level := s.look("/")
	if level == levelHigh {
		return best, level
	}
	port := portOf(s.svc.Target)
	first := best
	rank := func(p *product) int {
		n := 3
		for _, d := range p.ports {
			if strconv.Itoa(d) == port {
				n = 2
			}
		}
		if p == first {
			n = 1 // confirm what the first page suggests
		}
		if p.generic {
			n += 3
		}
		return n
	}
	ordered := append([]*product(nil), products...)
	sort.SliceStable(ordered, func(a, b int) bool { return rank(ordered[a]) < rank(ordered[b]) })
	asked := map[string]bool{}
	for _, p := range ordered {
		if p.generic && best != nil {
			return best, level
		}
		if p.name == "Milvus" && port == "19530" && s.milvusREST() {
			return p, levelHigh
		}
		for _, path := range p.probes {
			if asked[path] || s.failures >= maxFailures {
				continue
			}
			asked[path] = true
			found, l := s.look(path)
			if l == levelHigh {
				return found, l
			}
			if l > level {
				best, level = found, l
			}
		}
		// Before open metrics of the same server can make it look unprotected.
		if p.name == "OpenAI-compatible API" && best == nil && s.protectedModelList() {
			return p, levelLow
		}
	}
	return best, level
}

// protectedModelList: /v1/models is refused while an unknown path is simply not found.
func (s *session) protectedModelList() bool {
	if !s.get("/v1/models").denied() || s.get("/ai-inf-scan-unknown-path").status != 404 {
		return false
	}
	s.svc.match("OpenAI-compatible API (model list requires authentication)")
	return true
}

// milvusREST recognises the Milvus REST API, which only has POST endpoints.
func (s *session) milvusREST() bool {
	r := s.query("/v2/vectordb/databases/list", map[string]any{})
	if r.err != nil || r.get("code") == nil || (r.get("data") == nil && r.get("message") == nil) {
		return false
	}
	s.svc.match("Milvus (REST API)")
	return true
}

func portOf(target string) string {
	_, port, err := net.SplitHostPort(strings.SplitN(target, "/", 2)[0])
	if err != nil {
		return ""
	}
	return port
}

// metricFamily: models says whether its metrics carry model names.
type metricFamily struct {
	prefix, product string
	models          bool
}

var metricFamilies = []metricFamily{
	{"nv_inference_", "Triton metrics", true}, {"nv_gpu_", "Triton metrics", true}, {"ts_inference", "TorchServe metrics", true},
	{"vllm:", "vLLM", true}, {"sglang:", "SGLang", true}, {"tgi_", "Text Generation Inference", false}, {"te_", "Text Embeddings Inference", false},
	{"milvus_", "Milvus metrics", false}, {":tensorflow:serving:", "TensorFlow Serving", true}, {"litellm_", "LiteLLM", true},
}

// serveRoutes reads the route table of Ray Serve: {"/summarize": "summarizer"}.
func serveRoutes(v any) []Resource {
	var out []Resource
	for route, app := range obj(v) {
		name, isText := app.(string)
		if !strings.HasPrefix(route, "/") || !isText {
			return nil
		}
		out = append(out, Resource{Name: route, Attributes: attrs("application", name)})
	}
	return out
}

// torchServeErrors are exception types that TorchServe's Java front end reports in
// {"code": 405, "type": "MethodNotAllowedException", "message": "..."}.
var torchServeErrors = map[string]bool{
	"InvalidKeyException": true, "MethodNotAllowedException": true, "ResourceNotFoundException": true,
	"ModelNotFoundException": true, "BadRequestException": true, "ServiceUnavailableException": true,
}

// torchServeError returns the exception type of a TorchServe error, or "".
func torchServeError(r *response) string {
	kind := str(r.get("type"))
	if _, numeric := r.get("code").(float64); !numeric || r.get("message") == nil || !torchServeErrors[kind] || len(obj(r.json())) != 3 {
		return ""
	}
	return kind
}

var modelLabel = regexp.MustCompile(`[{,]\s*(?:model|model_name|model_id)="([^"]+)"`)

func metricSource(body []byte) *metricFamily {
	for n, f := range metricFamilies {
		p := []byte(f.prefix)
		if bytes.HasPrefix(body, p) || bytes.Contains(body, append([]byte("\n"), p...)) ||
			bytes.Contains(body, append([]byte("# TYPE "), p...)) {
			return &metricFamilies[n]
		}
	}
	return nil
}

// metricModels lists the model labels of one exporter's own metrics.
func metricModels(body []byte, prefix string) []Resource {
	seen := map[string]bool{}
	var out []Resource
	for _, line := range bytes.Split(body, []byte("\n")) {
		if !bytes.HasPrefix(line, []byte(prefix)) {
			continue
		}
		for _, m := range modelLabel.FindAllSubmatch(line, -1) {
			if name := string(m[1]); !seen[name] {
				seen[name] = true
				out = append(out, Resource{Name: name, Attributes: classify(name, attrs("source", "metrics"))})
			}
		}
	}
	return out
}

var inferenceVerb = regexp.MustCompile(`/(predict|predictions|invocations|infer|inference|generate|embed|embeddings|score|rerank|completions|transcriptions)/?$`)

// inferencePaths lists the POST operations whose last path segment is a computation.
func inferencePaths(schema any) []string {
	var out []string
	for path, item := range obj(dig(schema, "paths")) {
		if _, post := obj(item)["post"]; post && inferenceVerb.MatchString(path) {
			out = append(out, path)
		}
	}
	sort.Strings(out)
	return out
}
