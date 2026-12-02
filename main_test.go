package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"net"
	"net/http"
	"net/http/httptest"
	"net/netip"
	"net/url"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"
)

type reply struct {
	status int
	header map[string]string
	body   string
}

// fake maps "METHOD /path" or "METHOD /path?query" to a reply. Everything else is 404.
type fake map[string]reply

type lab struct {
	*httptest.Server
	mu       sync.Mutex
	requests []string
}

func start(t *testing.T, f fake) *lab {
	t.Helper()
	l := &lab{}
	l.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		l.mu.Lock()
		l.requests = append(l.requests, r.Method+" "+r.URL.Path)
		l.mu.Unlock()
		a, found := f[r.Method+" "+r.URL.RequestURI()]
		if !found {
			a, found = f[r.Method+" "+r.URL.Path]
		}
		if !found {
			a = reply{status: 404, body: "not found"}
		}
		for k, v := range a.header {
			w.Header().Set(k, v)
		}
		if a.status == 0 {
			a.status = 200
		}
		w.WriteHeader(a.status)
		w.Write([]byte(a.body))
	}))
	t.Cleanup(l.Close)
	return l
}

// scan inspects a fake and fails the test if anything but a read-only call was made.
func scan(t *testing.T, f fake, credentials map[string]*credential) (*Service, *lab) {
	t.Helper()
	l := start(t, f)
	svc := inspectURL(t, l.URL, credentials)
	for _, r := range l.requests {
		method, path, _ := strings.Cut(r, " ")
		if method != "GET" && !(method == "POST" && readOnlyPOST[path]) {
			t.Errorf("request is not read-only: %s", r)
		}
	}
	return svc, l
}

func inspectURL(t *testing.T, raw string, credentials map[string]*credential) *Service {
	t.Helper()
	u, _ := url.Parse(raw)
	svc := &Service{Target: endpoint(u)}
	newProber(2*time.Second, credentials).inspect(context.Background(), svc)
	return svc
}

func names(items []Resource) []string {
	out := []string{}
	for _, r := range items {
		out = append(out, r.Name)
	}
	return out
}

func attribute(t *testing.T, svc *Service, kind, name, key string) any {
	t.Helper()
	for _, r := range svc.Resources[kind] {
		if r.Name == name {
			return r.Attributes[key]
		}
	}
	t.Fatalf("%s %q not found in %v", kind, name, names(svc.Resources[kind]))
	return nil
}

func TestProducts(t *testing.T) {
	ok := func(body string) reply { return reply{body: body} }
	for _, tc := range []struct {
		name    string
		fake    fake
		product string
		version string
		access  string
		kind    string
		want    []string
	}{
		{"ollama", fake{
			"GET /": ok("Ollama is running"), "GET /api/version": ok(`{"version":"0.1.30"}`), "GET /api/ps": ok(`{"models":[]}`),
			"GET /api/tags":  ok(`{"models":[{"name":"nomic-embed-text:latest","details":{"family":"nomic-bert"}},{"name":"llama3:8b","details":{}}]}`),
			"POST /api/show": ok(`{"system":"secret prompt","capabilities":["embedding"],"model_info":{"general.architecture":"nomic-bert","nomic-bert.embedding_length":768,"nomic-bert.context_length":2048}}`),
		}, "Ollama", "0.1.30", accessOpen, "models", []string{"llama3:8b", "nomic-embed-text:latest"}},
		{"vllm", fake{
			"GET /v1/models": ok(`{"object":"list","data":[{"id":"Qwen/Qwen3-8B","object":"model","owned_by":"vllm","max_model_len":32768},{"id":"BAAI/bge-m3","object":"model","owned_by":"vllm"}]}`),
			"GET /version":   ok(`{"version":"0.9.1"}`),
		}, "vLLM", "0.9.1", accessOpen, "models", []string{"BAAI/bge-m3", "Qwen/Qwen3-8B"}},
		{"vllm with api key", fake{
			"GET /v1/models": {status: 401, body: `{"error":"Unauthorized"}`}, "GET /version": ok(`{"version":"0.9.1"}`),
			"GET /metrics": ok("# TYPE vllm:num_requests_running gauge\nvllm:num_requests_running{engine=\"0\",model_name=\"llama\"} 1.0\n"),
		}, "vLLM", "0.9.1", accessAuth, "models", []string{"llama"}},
		{"openai api with key", fake{
			"GET /v1/models": {status: 401, body: `{"error":{}}`},
		}, "OpenAI-compatible API", "", accessAuth, "models", []string{}},
		{"llama.cpp", fake{
			"GET /v1/models": ok(`{"object":"list","data":[{"id":"m.gguf","object":"model","owned_by":"llamacpp","meta":{"n_embd":4096}}]}`),
		}, "llama.cpp", "", accessOpen, "models", []string{"m.gguf"}},
		{"lm studio", fake{
			"GET /api/v0/models": ok(`{"object":"list","data":[{"id":"text-embedding-nomic","object":"model","type":"embeddings","state":"not-loaded"},{"id":"qwen","object":"model","type":"vlm","state":"loaded"}]}`),
			"GET /v1/models":     ok(`{"object":"list","data":[]}`),
		}, "LM Studio", "", accessOpen, "models", []string{"qwen", "text-embedding-nomic"}},
		{"litellm", fake{
			"GET /health/liveliness": ok(`"I'm alive!"`), "GET /openapi.json": ok(`{"info":{"version":"1.83.0"}}`),
			"GET /v1/models":     ok(`{"object":"list","data":[{"id":"emb","object":"model"},{"id":"team-gpt","object":"model","mode":"chat"},{"id":"vectors","object":"model","mode":"embedding"}]}`),
			"GET /v1/model/info": ok(`{"data":[{"model_name":"emb","litellm_params":{"model":"openai/text-embedding-3-small","api_key":"sk-SECRET"},"model_info":{"id":"1","mode":"embedding"}}]}`),
		}, "LiteLLM", "1.83.0", accessOpen, "deployments", []string{"emb"}},
		{"litellm model list types", fake{
			"GET /health/liveliness": ok(`"I'm alive!"`),
			"GET /v1/models":         ok(`{"object":"list","data":[{"id":"team-gpt","object":"model","mode":"chat"},{"id":"vectors","object":"model","mode":"embedding"}]}`),
		}, "LiteLLM", "", accessOpen, "models", []string{"team-gpt", "vectors"}},
		{"tei", fake{
			"GET /info": ok(`{"model_id":"BAAI/bge-large-en","model_type":{"embedding":{"pooling":"cls"}},"version":"1.7.0","max_input_length":512}`),
		}, "Text Embeddings Inference", "1.7.0", accessOpen, "models", []string{"BAAI/bge-large-en"}},
		{"tgi", fake{
			"GET /info": ok(`{"model_id":"mistral","model_pipeline_tag":"text-generation","router":"text-generation-router","version":"3.0"}`),
		}, "Text Generation Inference", "3.0", accessOpen, "models", []string{"mistral"}},
		{"infinity", fake{
			"GET /models": ok(`{"object":"list","data":[{"id":"jina-reranker","object":"model","owned_by":"infinity","capabilities":["rerank"]}]}`),
		}, "Infinity", "", accessOpen, "models", []string{"jina-reranker"}},
		{"qdrant with key", fake{
			"GET /": ok(`{"title":"qdrant - vector search engine","version":"1.20.2"}`), "GET /collections": {status: 401, body: "Must provide an API key"},
		}, "Qdrant", "1.20.2", accessAuth, "collections", []string{}},
		{"weaviate with auth", fake{
			"GET /v1/meta": {status: 401, body: `{"code":401,"message":"anonymous access not enabled. Please authenticate"}`}, "GET /v1/schema": {status: 401},
		}, "Weaviate", "", accessAuth, "collections", []string{}},
		{"chroma v1", fake{
			"GET /api/v1/heartbeat": ok(`{"nanosecond heartbeat":1}`), "GET /api/v1/version": ok(`"0.4.24"`),
			"GET /api/v1/collections": ok(`[{"id":"u1","name":"docs","metadata":null}]`), "GET /api/v1/collections/u1/count": ok("7"),
		}, "Chroma", "0.4.24", accessOpen, "collections", []string{"docs"}},
		{"mlflow with auth", fake{
			"GET /": {status: 401, header: map[string]string{"WWW-Authenticate": `Basic realm="mlflow"`}, body: "no"},
			"POST /api/2.0/mlflow/experiments/search": {status: 401}, "GET /api/2.0/mlflow/registered-models/search": {status: 401},
			"GET /api/2.0/mlflow/model-versions/search": {status: 401}, "GET /version": {status: 401},
		}, "MLflow", "", accessAuth, "experiments", []string{}},
		{"triton", fake{
			"GET /v2":                                ok(`{"name":"triton-inference-server","version":"2.50.0","extensions":["model_repository"]}`),
			"GET /v2/repository/index":               {status: 405},
			"POST /v2/repository/index":              ok(`[{"name":"fraud","version":"1","state":"READY"}]`),
			"GET /v2/models/fraud/versions/1":        ok(`{"name":"fraud","versions":["1"],"platform":"onnx","inputs":[{"name":"x","datatype":"FP32","shape":[-1,4]}]}`),
			"GET /v2/models/fraud/versions/1/config": ok(`{"backend":"onnxruntime","max_batch_size":8}`),
		}, "Triton", "2.50.0", accessOpen, "models", []string{"fraud"}},
		{"triton metrics", fake{
			"GET /metrics": ok("nv_inference_request_success_total{model=\"fraud\",version=\"1\"} 3\n"),
		}, "Triton metrics", "", accessOpen, "models", []string{"fraud"}},
		{"torchserve inference port", fake{
			"GET /ping": ok(`{"status": "Healthy"}`),
		}, "TorchServe", "", "", "models", []string{}},
		{"torchserve error page", fake{
			"GET /": {status: 405, body: `{"code": 405, "type": "MethodNotAllowedException", "message": "Requested method is not allowed, please refer to API document."}`},
		}, "TorchServe", "", "", "models", []string{}},
		{"torchserve with token authorization", fake{
			"GET /":       {status: 400, body: `{"code": 400, "type": "InvalidKeyException", "message": "Token Authorization failed. Token either incorrect, expired, or not provided correctly"}`},
			"GET /models": {status: 400, body: `{"code": 400, "type": "InvalidKeyException", "message": "Token Authorization failed. Token either incorrect, expired, or not provided correctly"}`},
		}, "TorchServe", "", accessAuth, "models", []string{}},
		{"java service that is not torchserve", fake{
			"GET /": {status: 405, body: `{"code": 405, "type": "MethodNotAllowedException", "message": "no", "path": "/"}`},
		}, "", "", "", "models", []string{}},
		{"milvus metrics", fake{
			"GET /metrics": {body: "# TYPE milvus_num_node gauge\nmilvus_num_node{node_id=\"1\",role_name=\"proxy\"} 1\n"},
		}, "Milvus metrics", "", accessOpen, "models", []string{}},
		{"torchserve management port", fake{
			"GET /models":     ok(`{"models":[{"modelName":"cat","modelUrl":"https://u:p@host/cat.mar?sig=abc"}]}`),
			"GET /models/cat": ok(`[{"modelName":"cat","modelVersion":"1.0","workers":[{}]}]`),
		}, "TorchServe", "", accessOpen, "models", []string{"cat"}},
		{"tf serving", fake{
			"GET /v1/models":                     {status: 400, body: `{"error":"Missing model name in request."}`},
			"GET /monitoring/prometheus/metrics": ok(":tensorflow:serving:request_count{model_name=\"half\",status=\"OK\"} 5\n:tensorflow:serving:request_count{model_name=\"typo\",status=\"NOT_FOUND\"} 1\n"),
			"GET /v1/models/half":                ok(`{"model_version_status":[{"version":"2","state":"AVAILABLE"}]}`),
		}, "TensorFlow Serving", "", accessOpen, "models", []string{"half"}},
		{"jupyter", fake{
			"GET /api":         {header: map[string]string{"Server": "TornadoServer/6.4"}, body: `{"version":"2.14.0"}`},
			"GET /api/kernels": ok(`[{"id":"k1","name":"python3","execution_state":"idle"}]`), "GET /api/sessions": ok(`[]`),
			"GET /api/contents?type=directory":       ok(`{"content":[{"type":"notebook","name":"a.ipynb","path":"a.ipynb"},{"type":"directory","name":"w x","path":"w x"},{"type":"directory","name":".git","path":".git"}]}`),
			"GET /api/contents/w%20x?type=directory": ok(`{"content":[{"type":"notebook","name":"b.ipynb","path":"w x/b.ipynb"},{"type":"file","name":"m.pkl","path":"w x/m.pkl"}]}`),
		}, "Jupyter", "2.14.0", accessOpen, "notebooks", []string{"a.ipynb", "w x/b.ipynb"}},
		{"jupyterhub", fake{
			"GET /hub/api": {header: map[string]string{"X-JupyterHub-Version": "5.2.0"}, body: `{"version":"5.2.0"}`}, "GET /hub/api/users": {status: 403},
		}, "JupyterHub", "5.2.0", accessAuth, "servers", []string{}},
		{"ray", fake{
			"GET /api/version":             ok(`{"version":"4","ray_version":"2.40.0"}`),
			"GET /api/jobs/":               ok(`[{"submission_id":"raysubmit_1","type":"SUBMISSION","status":"RUNNING","entrypoint":"run --token=SECRET","runtime_env":{"env_vars":{"K":"SECRET"}}}]`),
			"GET /nodes?view=summary":      ok(`{"data":{"summary":[{"hostname":"gpu1","ip":"10.0.0.1","gpus":[{},{}],"raylet":{"nodeId":"n1","state":"ALIVE"}}]}}`),
			"GET /api/serve/applications/": ok(`{"applications":{"app":{"route_prefix":"/","deployments":{"LLM":{"status":"HEALTHY"}}}}}`),
		}, "Ray", "2.40.0", accessOpen, "jobs", []string{"raysubmit_1"}},
		{"ray serve", fake{
			"GET /":         {status: 404, body: "Path '/' not found. Ping http://.../-/routes for available routes."},
			"GET /-/routes": {body: `{"/summarize":"summarizer","/embed":"embedder"}`},
		}, "Ray Serve", "", accessOpen, "routes", []string{"/embed", "/summarize"}},
		{"route-like json that is not ray serve", fake{"GET /-/routes": {body: `{"/a":1}`}}, "", "", "", "routes", []string{}},
		{"kubeflow v1", fake{
			"GET /pipeline/apis/v1beta1/healthz":   ok(`{"commit_sha":"c","tag_name":"1.8.5","multi_user":true}`),
			"GET /pipeline/apis/v1beta1/pipelines": ok(`{"pipelines":[{"id":"p1","name":"train"}],"total_size":1}`),
		}, "Kubeflow", "1.8.5", accessOpen, "pipelines", []string{"train"}},
		{"minio", fake{
			"GET /": {status: 403, header: map[string]string{"Server": "MinIO"}, body: "<Error><Code>AccessDenied</Code></Error>"},
		}, "MinIO", "", accessAuth, "buckets", []string{}},
		{"minio open", fake{
			"GET /": {header: map[string]string{"Server": "MinIO"}, body: `<ListAllMyBucketsResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/"><Buckets><Bucket><Name>models</Name></Bucket></Buckets></ListAllMyBucketsResult>`},
		}, "MinIO", "", accessOpen, "buckets", []string{"models"}},
		{"fastapi", fake{
			"GET /openapi.json": ok(`{"info":{"title":"Scoring","version":"1.2"},"paths":{"/predict":{"post":{}},"/users":{"post":{}},"/score":{"get":{}}}}`),
		}, "ML API", "1.2", accessOpen, "endpoints", []string{"POST /predict"}},
		{"plain web server", fake{"GET /": ok("<title>Welcome to nginx!</title>")}, "", "", "", "models", []string{}},
		{"everything behind a login", fake{"GET /": {status: 401}, "GET /v1/models": {status: 401}, "GET /ai-inf-scan-unknown-path": {status: 401}}, "", "", accessAuth, "models", []string{}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			svc, _ := scan(t, tc.fake, nil)
			if svc.Product != tc.product || svc.Version != tc.version || svc.Access != tc.access {
				t.Errorf("got %q %q %q, want %q %q %q", svc.Product, svc.Version, svc.Access, tc.product, tc.version, tc.access)
			}
			if got := names(svc.Resources[tc.kind]); !reflect.DeepEqual(got, tc.want) {
				t.Errorf("%s = %v, want %v", tc.kind, got, tc.want)
			}
			out, _ := json.Marshal(svc)
			for _, secret := range []string{"SECRET", "secret prompt", "u:p@", "sig=abc"} {
				if bytes.Contains(out, []byte(secret)) {
					t.Errorf("secret %q in the report", secret)
				}
			}
		})
	}
}

// A page that answers 200 with the same document to everything must not be identified.
func TestCatchAllServer(t *testing.T) {
	for _, body := range []string{"<html>app</html>", `{"status":"ok"}`, `{"version":"1"}`, `[]`, `{}`, `null`, `"text"`} {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.Write([]byte(body)) }))
		if svc := inspectURL(t, srv.URL, nil); svc.Product != "" {
			t.Errorf("%s identified as %s: %v", body, svc.Product, svc.Matches)
		}
		srv.Close()
	}
}

func TestModelTypes(t *testing.T) {
	for _, tc := range []struct {
		name     string
		declared any
		want     any
		guessed  bool
	}{
		{"nomic", []any{"embedding"}, "embedding", false},
		{"x", []any{"completion", "tools"}, "llm", false},
		{"x", "embeddings", "embedding", false},
		{"x", "rerank", "reranker", false},
		{"BAAI/bge-m3", nil, "embedding", true},
		{"intfloat/e5-large", nil, "embedding", true},
		{"bge-reranker-v2", nil, "reranker", true},
		{"llama-3", nil, nil, false},
		{"stage5-model", nil, nil, false},
	} {
		a := classify(tc.name, map[string]any{}, tc.declared)
		if a["type"] != tc.want || (a["type_source"] == "name") != tc.guessed {
			t.Errorf("%s %v: %v", tc.name, tc.declared, a)
		}
	}
}

func TestWeaviateCounts(t *testing.T) {
	f := fake{
		"GET /v1/meta":     {body: `{"hostname":"h","version":"1.41.0","modules":{}}`},
		"GET /v1/schema":   {body: `{"classes":[{"class":"A"},{"class":"T","multiTenancyConfig":{"enabled":true}}]}`},
		"POST /v1/graphql": {body: `{"data":{"Aggregate":{"A":[{"meta":{"count":30}}]}}}`},
	}
	svc, _ := scan(t, f, nil)
	if c := svc.Resources["collections"]; len(c) != 2 || c[0].Stats["objects"] != 30.0 || c[1].Stats["objects"] != nil {
		t.Errorf("%+v", c)
	}
	delete(f, "POST /v1/graphql") // turned off: an unknown count is not zero
	svc, _ = scan(t, f, nil)
	if c := svc.Resources["collections"]; len(c) != 2 || c[0].Stats["objects"] != nil || svc.coverage("collections") != statusOK {
		t.Errorf("%+v", c)
	}
}

func TestSGLangEmbedding(t *testing.T) {
	svc, _ := scan(t, fake{
		"GET /v1/models":      {body: `{"object":"list","data":[{"id":"m","object":"model","owned_by":"sglang"}]}`},
		"GET /get_model_info": {body: `{"model_path":"m","is_generation":false}`},
	}, nil)
	if svc.Product != "SGLang" || attribute(t, svc, "models", "m", "type") != "embedding" {
		t.Errorf("%s %v", svc.Product, svc.Resources)
	}
}

// The embedding model behind a collection, as Weaviate and Chroma describe it.
func TestCollectionEmbeddings(t *testing.T) {
	for _, tc := range []struct {
		path, body, name string
		want             map[string]any
	}{
		{"/v1/schema", `{"classes":[{"class":"A","vectorConfig":{"title":{"vectorizer":{"text2vec-openai":{"model":"text-embedding-3-small","dimensions":512}},"vectorIndexConfig":{"distance":"dot"}}}}]}`, "A",
			map[string]any{"name": "title", "vectorizer": "text2vec-openai", "model": "text-embedding-3-small", "dimension": 512.0, "distance": "dot"}},
		{"/v1/schema", `{"classes":[{"class":"B","vectorizer":"text2vec-ollama","moduleConfig":{"text2vec-ollama":{"model":"nomic-embed-text"}},"vectorIndexConfig":{"distance":"cosine"}}]}`, "B",
			map[string]any{"vectorizer": "text2vec-ollama", "model": "nomic-embed-text", "distance": "cosine"}},
		{"/api/v2/tenants/t/databases/d/collections", `[{"id":"1","name":"C","dimension":384,"configuration_json":{"hnsw":{"space":"cosine"},"embedding_function":{"type":"known","name":"openai","config":{"model_name":"ada","api_key_env_var":"KEY"}}}}]`, "C",
			map[string]any{"vectorizer": "openai", "model": "ada", "dimension": 384.0, "distance": "cosine"}},
	} {
		var body any
		json.Unmarshal([]byte(tc.body), &body)
		_, items, ok := parseListing(tc.path, body)
		if !ok || len(items) != 1 || items[0].Name != tc.name {
			t.Fatalf("%s: %v", tc.name, items)
		}
		if vectors := list(items[0].Attributes["vectors"]); len(vectors) != 1 || !reflect.DeepEqual(vectors[0], tc.want) {
			t.Errorf("%s: %v", tc.name, vectors)
		}
	}
}

func TestMilvus(t *testing.T) {
	f := fake{
		"POST /v2/vectordb/databases/list":        {body: `{"code":0,"data":["default"]}`},
		"POST /v2/vectordb/collections/list":      {body: `{"code":0,"data":["docs"]}`},
		"POST /v2/vectordb/collections/describe":  {body: `{"code":0,"data":{"load":"LoadStateLoaded","indexes":[{"fieldName":"emb","metricType":"COSINE"}],"fields":[{"name":"id","type":"Int64"},{"name":"emb","type":"FloatVector","params":[{"key":"dim","value":"768"}]}]}}`},
		"POST /v2/vectordb/collections/get_stats": {body: `{"code":0,"data":{"rowCount":5}}`},
	}
	collect := func(f fake) *Service {
		l := start(t, f)
		u, _ := url.Parse(l.URL)
		svc := &Service{Target: endpoint(u)}
		s := newProber(time.Second, nil).session(context.Background(), svc, l.URL)
		if !s.milvusREST() {
			t.Fatal("not recognised")
		}
		s.frozen = true
		collectMilvus(s)
		svc.Access = s.access()
		return svc
	}
	svc := collect(f)
	vec := list(anyList(attribute(t, svc, "collections", "docs", "vectors")))
	if len(vec) != 1 || dig(vec[0], "dimension") != "768" || dig(vec[0], "distance") != "COSINE" || svc.Access != accessOpen {
		t.Errorf("%v %s", vec, svc.Access)
	}
	denied := reply{body: `{"code":1800,"message":"user hasn't authenticated"}`}
	svc = collect(fake{"POST /v2/vectordb/databases/list": denied, "POST /v2/vectordb/collections/list": denied})
	if svc.Access != accessAuth || svc.coverage("collections") != statusAuth {
		t.Errorf("%s %v", svc.Access, svc.Coverage)
	}
}

func TestMLflowPagesAndLocations(t *testing.T) {
	svc, _ := scan(t, fake{
		"GET /":        {body: "<title>MLflow</title>"},
		"GET /version": {body: "3.1.0"},
		"POST /api/2.0/mlflow/experiments/search":                                        {body: `{"experiments":[{"experiment_id":"1","name":"fraud","artifact_location":"s3://models-corp/1"}]}`},
		"POST /api/2.0/mlflow/runs/search":                                               {body: `{"runs":[{"info":{"start_time":1700000000000,"status":"FINISHED"}}]}`},
		"GET /api/2.0/mlflow/registered-models/search?max_results=1000":                  {body: `{"registered_models":[{"name":"a","aliases":[{"alias":"champion","version":"1"}]}],"next_page_token":"t/2"}`},
		"GET /api/2.0/mlflow/registered-models/search?max_results=1000&page_token=t%2F2": {body: `{"registered_models":[{"name":"b"}]}`},
		"GET /api/2.0/mlflow/model-versions/search?max_results=1000":                     {body: `{"model_versions":[{"name":"a","version":"1","current_stage":"Production","run_id":"r1","source":"s3://u:SECRET@bucket/a?X-Amz-Signature=SECRET"}]}`},
		"GET /api/2.0/mlflow/artifacts/list?run_id=r1":                                   {body: `{"files":[{"path":"model","is_dir":true}]}`},
		"GET /api/2.0/mlflow/artifacts/list?run_id=r1&path=model":                        {body: `{"files":[{"path":"model/model.pkl","is_dir":false,"file_size":3}]}`},
		"POST /api/2.0/mlflow/logged-models/search":                                      {body: `{}`},
	}, nil)
	if got := names(svc.Resources["registered_models"]); !reflect.DeepEqual(got, []string{"a", "b"}) {
		t.Error(got)
	}
	if got := attribute(t, svc, "model_versions", "a v1", "aliases"); !reflect.DeepEqual(got, []string{"champion"}) {
		t.Error(got)
	}
	if got := names(svc.Resources["storage"]); !reflect.DeepEqual(got, []string{"s3://bucket", "s3://models-corp"}) {
		t.Error(got)
	}
	if got := attribute(t, svc, "artifacts", "model/model.pkl", "format"); got != "pickle" {
		t.Error(got)
	}
	if got := attribute(t, svc, "model_versions", "a v1", "source"); got != "s3://redacted@bucket/a" {
		t.Error(got)
	}
	if items, found := svc.Resources["logged_models"]; !found || len(items) != 0 {
		t.Error("an empty listing must be present and empty")
	}
}

func TestFailureIsNotAnEmptyListing(t *testing.T) {
	svc, _ := scan(t, fake{"GET /": {body: `{"title":"qdrant","version":"1"}`}, "GET /collections": {status: 500}}, nil)
	if svc.coverage("collections") != statusError || svc.Resources["collections"] != nil {
		t.Errorf("%v %v", svc.Coverage, svc.Resources)
	}
	svc, _ = scan(t, fake{
		"GET /": {body: `{"title":"qdrant","version":"1"}`}, "GET /collections": {body: `{"result":{"collections":[{"name":"a"},{"name":"b"}]}}`},
		"GET /collections/a": {body: `{"result":{"config":{"params":{"vectors":{"size":3,"distance":"Dot"}}}}}`}, "GET /collections/b": {status: 500},
	}, nil)
	if svc.coverage("collections") != statusIncomplete || len(svc.Resources["collections"]) != 2 {
		t.Errorf("%v %v", svc.Coverage, svc.Resources)
	}
}

func TestPostAllowList(t *testing.T) {
	l := start(t, fake{})
	s := newProber(time.Second, nil).session(context.Background(), &Service{Target: "x:1"}, l.URL)
	for _, path := range []string{"/api/generate", "/api/jobs/", "/collections/a", "/models?url=http://x"} {
		if r := s.query(path, map[string]any{}); r.err == nil {
			t.Errorf("POST %s was allowed", path)
		}
	}
	for _, q := range []string{"{Get{A{secret}}}", "{Aggregate{A{meta{count}}}} {Get{A{secret}}}", "mutation{x}", "", "{Aggregate{A(where:{}){meta{count}}}}"} {
		if r := s.query("/v1/graphql", map[string]any{"query": q}); r.err == nil {
			t.Errorf("GraphQL %s was allowed", q)
		}
	}
	if r := s.do("DELETE", "/collections/a", nil); r.err == nil {
		t.Error("DELETE was allowed")
	}
	if len(l.requests) != 0 {
		t.Errorf("requests were sent: %v", l.requests)
	}
}

func TestUserAgentNamesTheTool(t *testing.T) {
	var agent string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/" {
			agent = r.UserAgent()
		}
		w.WriteHeader(404)
	}))
	inspectURL(t, srv.URL, nil)
	srv.Close()
	if !strings.HasPrefix(agent, "ai-inf-scan/"+version+" ") {
		t.Error(agent)
	}
}

func TestRedirectIsNotFollowed(t *testing.T) {
	other := start(t, fake{"GET /": {body: "Ollama is running"}})
	svc, _ := scan(t, fake{"GET /": {status: 302, header: map[string]string{"Location": other.URL}}}, nil)
	if len(other.requests) != 0 || svc.Product != "" {
		t.Errorf("followed a redirect: %v %s", other.requests, svc.Product)
	}
}

func TestCredentials(t *testing.T) {
	const key = "k-123"
	handler := func(seen *[]string) http.HandlerFunc {
		var mu sync.Mutex
		return func(w http.ResponseWriter, r *http.Request) {
			mu.Lock()
			*seen = append(*seen, r.URL.Path+" "+r.Header.Get("Api-Key"))
			mu.Unlock()
			switch {
			case r.URL.Path == "/":
				w.Write([]byte(`{"title":"qdrant","version":"1"}`))
			case r.URL.Path == "/collections" && r.Header.Get("Api-Key") == key:
				w.Write([]byte(`{"result":{"collections":[]}}`))
			default:
				w.WriteHeader(401)
			}
		}
	}
	var mine, theirs []string
	a, b := httptest.NewServer(handler(&mine)), httptest.NewServer(handler(&theirs))
	defer a.Close()
	defer b.Close()
	u, _ := url.Parse(a.URL)
	t.Setenv("TEST_QDRANT_KEY", key)
	file := filepath.Join(t.TempDir(), "auth.json")
	os.WriteFile(file, []byte(`[{"target":"`+u.Host+`","type":"header","header":"api-key","value_env":"TEST_QDRANT_KEY"}]`), 0o600)
	credentials, err := loadCredentials(file)
	if err != nil {
		t.Fatal(err)
	}
	if svc := inspectURL(t, a.URL, credentials); svc.Access != accessCredentials || svc.coverage("collections") != statusOK {
		t.Errorf("%s %v", svc.Access, svc.Coverage)
	}
	if svc := inspectURL(t, b.URL, credentials); svc.Access != accessAuth {
		t.Errorf("other target: %s", svc.Access)
	}
	if strings.Contains(strings.Join(theirs, " "), key) {
		t.Errorf("credential sent to another target: %v", theirs)
	}
	if mine[0] != "/ " {
		t.Errorf("the first request must be anonymous: %v", mine)
	}
	os.WriteFile(file, []byte(`[{"target":"h:1","type":"bearer","value_env":"TEST_UNSET_VARIABLE"}]`), 0o600)
	if _, err := loadCredentials(file); err == nil {
		t.Error("an unset variable must be an error")
	}
	os.WriteFile(file, []byte(`[{"target":"h:1","type":"bearer","value":"secret"}]`), 0o600)
	if _, err := loadCredentials(file); err == nil {
		t.Error("secrets in the file must be rejected")
	}
}

func TestTLSAndUnreachable(t *testing.T) {
	srv := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/" {
			w.Write([]byte("Ollama is running"))
			return
		}
		w.Write([]byte(`{"models":[]}`))
	}))
	u, _ := url.Parse(srv.URL)
	if svc := inspectURL(t, "http://"+u.Host, nil); svc.Product != "Ollama" || svc.URL != "https://"+u.Host {
		t.Errorf("%s %s", svc.Product, svc.URL)
	}
	srv.Close()
	if svc := inspectURL(t, "http://"+u.Host, nil); svc.Access != accessNoResponse {
		t.Errorf("%s %s", svc.Access, svc.Error)
	}
	// A port that accepts connections and never answers.
	l, _ := net.Listen("tcp", "127.0.0.1:0")
	defer l.Close()
	svc := &Service{Target: l.Addr().String()}
	newProber(200*time.Millisecond, nil).inspect(context.Background(), svc)
	if svc.Access != accessNoResponse || !strings.Contains(svc.Error, "timeout") {
		t.Errorf("%q %q", svc.Access, svc.Error)
	}
}

func TestPathPrefix(t *testing.T) {
	l := start(t, fake{"GET /ml/": {body: "<title>MLflow</title>"}, "GET /ml/version": {body: "3.0.0"}, "POST /ml/api/2.0/mlflow/experiments/search": {body: "{}"},
		"GET /ml/api/2.0/mlflow/registered-models/search": {body: "{}"}, "GET /ml/api/2.0/mlflow/model-versions/search": {body: "{}"}})
	u, _ := url.Parse(l.URL + "/ml")
	svc := &Service{Target: endpoint(u), URL: l.URL + "/ml"}
	newProber(time.Second, nil).inspect(context.Background(), svc)
	if svc.Product != "MLflow" || svc.Version != "3.0.0" || svc.coverage("experiments") != statusOK {
		t.Errorf("%s %s %v", svc.Product, svc.Version, svc.Coverage)
	}
}

// grpcServer answers reflection with the given services and implements some methods.
func grpcServer(t *testing.T, services []string, methods map[string][]byte, unknown string) string {
	field := func(n int, value []byte) []byte {
		out := []byte{byte(n<<3 | 2)}
		out = binary.AppendUvarint(out, uint64(len(value)))
		return append(out, value...)
	}
	send := func(w http.ResponseWriter, message []byte) {
		frame := make([]byte, 5)
		binary.BigEndian.PutUint32(frame[1:], uint32(len(message)))
		w.Write(append(frame, message...))
		w.Header().Set(http.TrailerPrefix+"Grpc-Status", "0")
	}
	protocols := new(http.Protocols)
	protocols.SetUnencryptedHTTP2(true)
	srv := &http.Server{Protocols: protocols, Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/grpc")
		if len(services) > 0 && r.URL.Path == "/grpc.reflection.v1alpha.ServerReflection/ServerReflectionInfo" {
			var entries []byte
			for _, s := range services {
				entries = append(entries, field(1, field(1, []byte(s)))...)
			}
			send(w, field(6, entries))
			return
		}
		if message, found := methods[r.URL.Path]; found {
			send(w, message)
			return
		}
		w.Header().Set("Grpc-Status", unknown)
	})}
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	go srv.Serve(l)
	t.Cleanup(func() { srv.Close() })
	return l.Addr().String()
}

func TestGRPC(t *testing.T) {
	inspect := func(target string) *Service {
		svc := &Service{Target: target}
		newProber(2*time.Second, nil).inspect(context.Background(), svc)
		return svc
	}
	svc := inspect(grpcServer(t, []string{"grpc.health.v1.Health", "inference.GRPCInferenceService"}, nil, "12"))
	if svc.Product != "Triton gRPC" || len(svc.Resources["grpc_services"]) != 2 {
		t.Errorf("reflection: %+v", svc)
	}
	svc = inspect(grpcServer(t, nil, map[string][]byte{"/qdrant.Qdrant/HealthCheck": append([]byte("\x0a\x06qdrant\x12\x06"), "1.20.2"...)}, "12"))
	if svc.Product != "Qdrant gRPC" || svc.Version != "1.20.2" {
		t.Errorf("method: %+v", svc)
	}
	svc = inspect(grpcServer(t, nil, nil, "16"))
	if svc.Product != "" || svc.Access != accessAuth || len(svc.Matches) != 1 {
		t.Errorf("authentication on every method: %+v", svc)
	}
	protoFields([]byte{0x0a, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 1}, func(int, []byte) { t.Error("read past the end") })
}

func TestNmapImport(t *testing.T) {
	xml := `<?xml version="1.0"?><nmaprun><host><address addr="10.0.0.5" addrtype="ipv4"/><address addr="00:11" addrtype="mac"/><ports>
<port protocol="tcp" portid="11434"><state state="open"/><service name="unknown"/></port>
<port protocol="tcp" portid="8005"><state state="open"/><service name="http" product="Uvicorn" tunnel="ssl"/></port>
<port protocol="tcp" portid="22"><state state="open"/><service name="ssh"/></port>
<port protocol="udp" portid="5000"><state state="open"/></port>
<port protocol="tcp" portid="5000"><state state="closed"/></port></ports></host></nmaprun>`
	text := "Nmap scan report for gpu.local (10.0.0.5)\n11434/tcp open  unknown\n8005/tcp open  ssl/http Uvicorn\n22/tcp open ssh OpenSSH\n5000/tcp closed upnp\nNmap done: 1 IP address\n"
	for _, input := range []string{xml, "\ufeff\n" + xml, text} {
		i := Inventory{}
		if err := readNmap(strings.NewReader(input), i); err != nil {
			t.Fatal(err)
		}
		if len(i) != 2 || i["10.0.0.5:11434"] == nil || i["10.0.0.5:8005"] == nil || !strings.HasPrefix(i["10.0.0.5:8005"].Banner, "ssl/http") {
			t.Errorf("%v", i)
		}
	}
	if err := readNmap(strings.NewReader("hello"), Inventory{}); err == nil {
		t.Error("accepted something that is not Nmap output")
	}
}

func TestSavedResponses(t *testing.T) {
	i := Inventory{}
	if err := importSamples("example.jsonl", i, false); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(names(i["llm.example"].Resources["models"]), []string{"example-model"}) ||
		i["local.example"].Product != "Ollama" || i["registry.example"].Resources != nil {
		t.Errorf("%+v", i)
	}
	file := filepath.Join(t.TempDir(), "r.jsonl")
	os.WriteFile(file, []byte(`{"target":"http://10.0.0.9:6333","path":"/collections","status":200,"body":{"result":{"collections":[{"name":"b"},{"name":"a"},{"name":"a"}]}}}
{"target":"10.0.0.9:5000","path":"/api/2.0/mlflow/artifacts/list?run_id=1","status":200,"body":{"files":[{"path":"m","is_dir":true},{"path":"m/x.onnx"}]}}`), 0o600)
	i = Inventory{}
	if err := importSamples(file, i, false); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(names(i["10.0.0.9:6333"].Resources["collections"]), []string{"a", "b"}) ||
		!reflect.DeepEqual(names(i["10.0.0.9:5000"].Resources["artifacts"]), []string{"m/x.onnx"}) {
		t.Errorf("%+v", i)
	}
	i = Inventory{}
	if importSamples(file, i, true); len(i) != 0 {
		t.Error("imported a target outside the inventory")
	}
}

func TestScope(t *testing.T) {
	for prefix, want := range map[string]bool{
		"10.0.0.0/8": true, "10.1.2.3/32": true, "192.168.0.0/16": true, "100.64.1.0/24": true, "127.0.0.1/32": true, "fd00::/64": true,
		"8.8.8.8/32": false, "0.0.0.0/0": false, "10.0.0.0/7": false, "172.0.0.0/8": false, "2001:db8::/64": false,
	} {
		if got := internalPrefix(netip.MustParsePrefix(prefix)); got != want {
			t.Errorf("%s: %v", prefix, got)
		}
	}
	if !internal(netip.MustParseAddr("::ffff:10.0.0.1")) || internal(netip.MustParseAddr("::ffff:8.8.8.8")) {
		t.Error("IPv4-mapped addresses")
	}
	if _, err := expand([]netip.Prefix{netip.MustParsePrefix("10.0.0.0/8")}); err == nil {
		t.Error("a /8 must be refused")
	}
	if a, err := expand([]netip.Prefix{netip.MustParsePrefix("10.0.0.0/30"), netip.MustParsePrefix("10.0.0.2/32")}); err != nil || len(a) != 4 {
		t.Errorf("%v %v", a, err)
	}
	if a, err := expand([]netip.Prefix{netip.MustParsePrefix("255.255.255.255/32")}); err != nil || len(a) != 1 {
		t.Errorf("last address: %v %v", a, err)
	}
	if p, err := scanPorts("8005,8100-8102"); err != nil || len(p) != len(ports)+4 {
		t.Errorf("%d %v", len(p), err)
	}
	for _, bad := range []string{"0", "70000", "9-3", "x"} {
		if _, err := scanPorts(bad); err == nil {
			t.Errorf("accepted %q", bad)
		}
	}
	// Public addresses in a report are listed but not contacted.
	svc := &Service{Target: "203.0.113.7:8000"}
	inspectAll(context.Background(), newProber(time.Second, nil), []*Service{svc}, 1)
	if !strings.Contains(svc.Error, "-allow-public") {
		t.Errorf("%+v", svc)
	}
}

func TestBuiltinScanner(t *testing.T) {
	l, _ := net.Listen("tcp", "127.0.0.1:0")
	defer l.Close()
	open := l.Addr().(*net.TCPAddr).Port
	c, _ := net.Listen("tcp", "127.0.0.1:0")
	closed := c.Addr().(*net.TCPAddr).Port
	c.Close()
	i := Inventory{}
	err := discoverConnect(context.Background(), []netip.Prefix{netip.MustParsePrefix("127.0.0.1/32")}, []int{open, closed}, time.Second, 4, i)
	if err != nil || len(i) != 1 || i[l.Addr().String()] == nil {
		t.Errorf("%v %v", i, err)
	}
}

func TestCompare(t *testing.T) {
	service := func(target, product, access, status string, models ...string) *Service {
		s := &Service{Target: target, Product: product, Access: access, Coverage: []Coverage{{Kind: "models", Status: status}}}
		for _, m := range models {
			s.add("models", Resource{Name: m, Attributes: map[string]any{"digest": m}, Stats: map[string]any{"loaded": true}})
		}
		return s
	}
	report := func(services ...*Service) *Report {
		// A baseline comes from a file: numbers are float64, lists are []any.
		r := &Report{Schema: 2, Scan: Scan{Discovery: "builtin", Targets: []string{"10.0.0.0/24"}, Ports: []int{11434, 8000}}, Services: services}
		data, _ := json.Marshal(r)
		var out Report
		json.Unmarshal(data, &out)
		return &out
	}
	types := func(changes []Change) []string {
		out := []string{}
		for _, c := range changes {
			out = append(out, strings.TrimSpace(c.Type+" "+c.Name))
		}
		return out
	}
	base := service("10.0.0.1:11434", "Ollama", accessOpen, statusOK, "a", "b")
	for _, tc := range []struct {
		name          string
		before, after *Report
		want          []string
	}{
		{"same", report(base), report(base), []string{}},
		{"models", report(base), report(service("10.0.0.1:11434", "Ollama", accessOpen, statusOK, "b", "c")), []string{"resource_added c", "resource_removed a"}},
		{"unreadable is not removed", report(base), report(service("10.0.0.1:11434", "Ollama", accessOpen, statusError)), []string{}},
		{"limited is not removed", report(base), report(service("10.0.0.1:11434", "Ollama", accessOpen, statusLimited, "a")), []string{}},
		{"became protected", report(base), report(service("10.0.0.1:11434", "Ollama", accessAuth, statusAuth)), []string{"access_changed"}},
		{"became open", report(service("10.0.0.1:11434", "Ollama", accessAuth, statusAuth)), report(base), []string{"access_opened"}},
		{"new", report(), report(base), []string{"access_opened", "service_added"}},
		{"gone", report(base), report(), []string{"service_removed"}},
		{"outside this scan", report(service("10.9.0.1:11434", "Ollama", accessOpen, statusOK), service("10.0.0.1:9999", "X", "", "")), report(), []string{}},
		{"named url not asked for", report(service("mlflow.corp:443", "MLflow", accessOpen, statusOK)), report(), []string{}},
		{"hung", report(base), report(service("10.0.0.1:11434", "", accessNoResponse, "")), []string{"service_unresponsive"}},
		{"replaced", report(base), report(service("10.0.0.1:11434", "vLLM", accessOpen, statusOK, "z")), []string{"product_changed"}},
	} {
		if got := types(compare(tc.before, tc.after)); !reflect.DeepEqual(got, tc.want) {
			t.Errorf("%s: %v, want %v", tc.name, got, tc.want)
		}
	}
	changed := service("10.0.0.1:11434", "Ollama", accessOpen, statusOK, "a", "b")
	changed.Resources["models"][0].Attributes["digest"] = "other"
	changed.Resources["models"][1].Stats["loaded"] = false
	got := compare(report(base), report(changed))
	if len(got) != 1 || got[0].Type != "resource_changed" || got[0].After != `{"digest":"other"}` {
		t.Errorf("%+v", got)
	}
}

func TestOldInventoryFormat(t *testing.T) {
	file := filepath.Join(t.TempDir(), "old.json")
	os.WriteFile(file, []byte(`[{"target":"10.0.0.1:8000","port_hint":"x","nmap_service":"http","resources":{"models":["a"]}}]`), 0o600)
	r, err := readReport(file)
	if err != nil || len(r.Services) != 1 || r.Services[0].Banner != "http" || r.Schema != 0 {
		t.Errorf("%+v %v", r, err)
	}
}

// Names come from remote services and must not control the terminal.
func TestReportIsSafeToPrint(t *testing.T) {
	svc := &Service{Target: "10.0.0.1:11434", Product: "Ollama", Access: accessOpen}
	svc.add("models", Resource{Name: "evil\x1b[2J\x07\u202e\nname", Attributes: map[string]any{"type": "llm"}})
	var out bytes.Buffer
	printReport(&out, &Report{Summary: summarize([]*Service{svc}), Services: []*Service{svc}})
	if strings.ContainsAny(out.String(), "\x1b\x07\u202e") || !strings.Contains(out.String(), "evil[2Jname") {
		t.Errorf("%q", out.String())
	}
}

// LiteLLM states the kind of each model in its list.
func TestModelModeIsDeclared(t *testing.T) {
	for mode, want := range map[string]string{"embedding": "embedding", "chat": "llm", "rerank": "reranker"} {
		a := openAIModel(map[string]any{"id": "m", "object": "model", "mode": mode}).Attributes
		if a["type"] != want || a["type_source"] != nil {
			t.Errorf("%s: %v", mode, a)
		}
	}
}
