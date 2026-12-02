package main

import (
	"net/url"
	"path"
	"regexp"
	"sort"
	"strings"
	"time"
	"unicode"
)

// Helpers for JSON of unknown shape: a wrong type gives a zero value, never a panic.

func obj(v any) map[string]any { m, _ := v.(map[string]any); return m }
func list(v any) []any         { l, _ := v.([]any); return l }
func str(v any) string         { s, _ := v.(string); return s }
func isList(v any) bool        { _, ok := v.([]any); return ok }

func dig(v any, keys ...string) any {
	for _, k := range keys {
		v = obj(v)[k]
	}
	return v
}

func strs(v any) []string {
	var out []string
	for _, item := range list(v) {
		if s := str(item); s != "" {
			out = append(out, s)
		}
	}
	sort.Strings(out)
	return out
}

// attrs builds a map from key, value pairs and leaves out empty values.
func attrs(pairs ...any) map[string]any {
	out := map[string]any{}
	for n := 0; n+1 < len(pairs); n += 2 {
		switch v := pairs[n+1].(type) {
		case nil:
			continue
		case string:
			if v == "" {
				continue
			}
		case []string:
			if len(v) == 0 {
				continue
			}
		case []any:
			if len(v) == 0 {
				continue
			}
		}
		out[pairs[n].(string)] = pairs[n+1]
	}
	return out
}

// millis formats the epoch milliseconds used by MLflow.
func millis(v any) string {
	ms, _ := v.(float64)
	if ms <= 0 {
		return ""
	}
	return time.UnixMilli(int64(ms)).UTC().Format(time.RFC3339)
}

// location strips credentials, query and fragment, which may carry secrets, from a URI.
func location(raw string) string {
	if raw == "" {
		return ""
	}
	u, err := url.Parse(raw)
	if err != nil {
		if strings.ContainsAny(raw, "@?") {
			return "[redacted]"
		}
		return raw
	}
	if u.User != nil {
		u.User = url.User("redacted")
	}
	u.RawQuery, u.ForceQuery, u.Fragment, u.RawFragment = "", false, "", ""
	return u.String()
}

// storageRoot reduces s3://bucket/a/b to s3://bucket.
func storageRoot(raw string) string {
	u, err := url.Parse(raw)
	if err != nil || u.Scheme == "" || u.Host == "" || u.Scheme == "models" || u.Scheme == "runs" {
		return ""
	}
	return u.Scheme + "://" + u.Host
}

// clean makes text from a remote service safe to print and limits its length.
func clean(s string, limit int) string {
	s = strings.Map(func(r rune) rune {
		if unicode.IsControl(r) || !unicode.IsPrint(r) && !unicode.IsSpace(r) {
			return -1
		}
		return r
	}, s)
	if r := []rune(s); len(r) > limit {
		s = string(r[:limit]) + "…"
	}
	return s
}

var (
	embeddingName = regexp.MustCompile(`(?i)(embed|(^|[/_-])(bge|gte|e5)[-_]|minilm|sentence-transformers|mxbai)`)
	rerankerName  = regexp.MustCompile(`(?i)rerank`)
)

// classify adds the model type. What the API declares wins; otherwise the name is a
// guess and type_source says so.
func classify(name string, a map[string]any, declared ...any) map[string]any {
	var words []string
	for _, d := range declared {
		if s := str(d); s != "" {
			words = append(words, s)
		}
		words = append(words, strs(d)...)
	}
	joined := strings.ToLower(strings.Join(words, " "))
	switch {
	case strings.Contains(joined, "rerank"):
		a["type"] = "reranker"
	case strings.Contains(joined, "completion"), strings.Contains(joined, "chat"), strings.Contains(joined, "llm"),
		strings.Contains(joined, "vlm"), strings.Contains(joined, "text-generation"), strings.Contains(joined, "generate"):
		a["type"] = "llm"
	case strings.Contains(joined, "embed"):
		a["type"] = "embedding"
	case joined != "":
		a["type"] = joined
	case rerankerName.MatchString(name):
		a["type"], a["type_source"] = "reranker", "name"
	case embeddingName.MatchString(name):
		a["type"], a["type_source"] = "embedding", "name"
	}
	return a
}

var artifactFormats = map[string]string{
	".pkl": "pickle", ".pickle": "pickle", ".joblib": "pickle", ".pt": "pytorch", ".pth": "pytorch", ".bin": "binary",
	".onnx": "onnx", ".mar": "torchserve", ".safetensors": "safetensors", ".gguf": "gguf", ".h5": "keras",
	".keras": "keras", ".pb": "tensorflow", ".tflite": "tensorflow",
}

func artifactFormat(name string) string { return artifactFormats[strings.ToLower(path.Ext(name))] }

func each(v any, convert func(any) Resource) ([]Resource, bool) {
	rows, ok := v.([]any)
	if !ok {
		return nil, false
	}
	out := make([]Resource, 0, len(rows))
	for _, row := range rows {
		if r := convert(row); r.Name != "" {
			out = append(out, r)
		}
	}
	return out, true
}

// protoList reads a list that MLflow and Kubeflow leave out entirely when it is empty.
func protoList(body any, key string, convert func(any) Resource) ([]Resource, bool) {
	m, ok := body.(map[string]any)
	if !ok || m["error_code"] != nil {
		return nil, false
	}
	if m[key] == nil {
		return []Resource{}, true
	}
	return each(m[key], convert)
}

// parseListing turns one listing response into resources. Live collection and
// imported responses share it.
func parseListing(path string, body any) (kind string, items []Resource, ok bool) {
	switch {
	case path == "/api/tags":
		kind = "models"
		items, ok = each(dig(body, "models"), ollamaModel)
	case path == "/api/v0/models":
		kind = "models"
		items, ok = each(dig(body, "data"), lmStudioModel)
	case path == "/v1/models", path == "/models" && dig(body, "object") != nil:
		kind = "models"
		if dig(body, "object") == "list" {
			items, ok = each(dig(body, "data"), openAIModel)
		}
	case path == "/models":
		kind = "models"
		items, ok = each(dig(body, "models"), func(v any) Resource {
			return Resource{Name: str(dig(v, "modelName")), Attributes: attrs("source", location(str(dig(v, "modelUrl"))))}
		})
	case path == "/api/models": // Open WebUI
		kind = "models"
		items, ok = each(dig(body, "data"), openAIModel)
	case path == "/sdapi/v1/sd-models":
		kind = "models"
		items, ok = each(body, func(v any) Resource {
			// The file name is a path on the server; only its last part is kept.
			file := strings.ReplaceAll(str(dig(v, "filename")), "\\", "/")
			return Resource{Name: str(dig(v, "model_name")), Attributes: attrs("sha256", dig(v, "sha256"), "file", file[strings.LastIndex(file, "/")+1:], "format", artifactFormat(file))}
		})
	case path == "/api/v1/chatflows":
		kind = "flows"
		items, ok = each(body, func(v any) Resource {
			return Resource{Name: str(dig(v, "name")), ID: str(dig(v, "id")), Attributes: attrs("type", dig(v, "type"), "deployed", dig(v, "deployed"), "public", dig(v, "isPublic"))}
		})
	case path == "/-/routes":
		kind = "routes"
		items, ok = serveRoutes(body), obj(body) != nil
	case path == "/collections":
		kind = "collections"
		items, ok = each(dig(body, "result", "collections"), func(v any) Resource { return Resource{Name: str(dig(v, "name"))} })
	case path == "/v1/schema":
		kind = "collections"
		items, ok = each(dig(body, "classes"), weaviateClass)
	case strings.HasPrefix(path, "/api/v2/tenants/") && strings.HasSuffix(path, "/collections"), path == "/api/v1/collections":
		kind = "collections"
		items, ok = each(body, chromaCollection)
	case path == "/v2/repository/index":
		kind = "models"
		items, ok = each(body, func(v any) Resource {
			r := Resource{Name: str(dig(v, "name")), Attributes: attrs("version", dig(v, "version")), Stats: attrs("state", dig(v, "state"))}
			if version := str(dig(v, "version")); version != "" {
				r.ID = r.Name + "@" + version
			}
			return r
		})
	case path == "/api/2.0/mlflow/experiments/search", path == "/api/2.0/mlflow/experiments/list":
		kind = "experiments"
		items, ok = protoList(body, "experiments", func(v any) Resource {
			return Resource{Name: str(dig(v, "name")), ID: str(dig(v, "experiment_id")),
				Attributes: attrs("artifact_location", location(str(dig(v, "artifact_location"))), "stage", dig(v, "lifecycle_stage"), "created", millis(dig(v, "creation_time")))}
		})
	case path == "/api/2.0/mlflow/registered-models/search", path == "/api/2.0/mlflow/registered-models/list":
		kind = "registered_models"
		items, ok = protoList(body, "registered_models", func(v any) Resource {
			var aliases []string
			for _, a := range list(dig(v, "aliases")) {
				aliases = append(aliases, str(dig(a, "alias"))+" = v"+str(dig(a, "version")))
			}
			sort.Strings(aliases)
			return Resource{Name: str(dig(v, "name")), Attributes: attrs("created", millis(dig(v, "creation_timestamp")), "owner", dig(v, "user_id"), "aliases", aliases),
				Stats: attrs("updated", millis(dig(v, "last_updated_timestamp")))}
		})
	case path == "/api/2.0/mlflow/model-versions/search":
		kind = "model_versions"
		items, ok = protoList(body, "model_versions", mlflowVersion)
	case path == "/api/2.0/mlflow/logged-models/search":
		kind = "logged_models"
		items, ok = protoList(body, "models", func(v any) Resource {
			info := dig(v, "info")
			return Resource{Name: str(dig(info, "name")), ID: str(dig(info, "model_id")),
				Attributes: attrs("source", location(str(dig(info, "artifact_uri"))), "run_id", dig(info, "source_run_id"), "experiment_id", dig(info, "experiment_id"))}
		})
	case path == "/api/2.0/mlflow/artifacts/list":
		kind = "artifacts"
		items, ok = protoList(body, "files", func(v any) Resource {
			if dig(v, "is_dir") == true {
				return Resource{}
			}
			name := str(dig(v, "path"))
			return Resource{Name: name, Attributes: attrs("format", artifactFormat(name), "bytes", dig(v, "file_size"))}
		})
	case path == "/api/kernels":
		kind = "kernels"
		items, ok = each(body, func(v any) Resource {
			return Resource{Name: str(dig(v, "name")), ID: str(dig(v, "id")),
				Stats: attrs("state", dig(v, "execution_state"), "last_activity", dig(v, "last_activity"), "connections", dig(v, "connections"))}
		})
	case path == "/api/sessions":
		kind = "sessions"
		items, ok = each(body, func(v any) Resource {
			return Resource{Name: str(dig(v, "path")), ID: str(dig(v, "id")),
				Attributes: attrs("type", dig(v, "type"), "kernel", dig(v, "kernel", "name"))}
		})
	case path == "/api/terminals":
		kind = "terminals"
		items, ok = each(body, func(v any) Resource {
			return Resource{Name: str(dig(v, "name")), Stats: attrs("last_activity", dig(v, "last_activity"))}
		})
	case path == "/api/kernelspecs":
		kind = "kernelspecs"
		if specs, found := dig(body, "kernelspecs").(map[string]any); found {
			ok = true
			for name, spec := range specs {
				items = append(items, Resource{Name: name, Attributes: attrs("language", dig(spec, "spec", "language"), "display_name", dig(spec, "spec", "display_name"))})
			}
		}
	case path == "/api/jobs/":
		// Entrypoints and runtime environments may hold secrets and are left out.
		kind = "jobs"
		items, ok = each(body, func(v any) Resource {
			name := str(dig(v, "submission_id"))
			if name == "" {
				name = str(dig(v, "job_id"))
			}
			return Resource{Name: name, Attributes: attrs("type", dig(v, "type")), Stats: attrs("status", dig(v, "status"), "started", millis(dig(v, "start_time")), "ended", millis(dig(v, "end_time")))}
		})
	case path == "/pipeline/apis/v2beta1/pipelines", path == "/pipeline/apis/v1beta1/pipelines":
		kind = "pipelines"
		items, ok = protoList(body, "pipelines", kubeflowItem("pipeline_id"))
	case path == "/pipeline/apis/v2beta1/experiments":
		kind = "experiments"
		items, ok = protoList(body, "experiments", kubeflowItem("experiment_id"))
	}
	return kind, items, ok
}

func ollamaModel(v any) Resource {
	d := dig(v, "details")
	r := Resource{Name: str(dig(v, "name")), Attributes: attrs(
		"family", dig(d, "family"), "parameters", dig(d, "parameter_size"), "quantization", dig(d, "quantization_level"),
		"context_length", dig(d, "context_length"), "embedding_length", dig(d, "embedding_length"),
		"digest", dig(v, "digest"), "capabilities", strs(dig(v, "capabilities"))),
		Stats: attrs("bytes", dig(v, "size"), "modified", dig(v, "modified_at"))}
	classify(r.Name, r.Attributes, dig(v, "capabilities"))
	return r
}

func lmStudioModel(v any) Resource {
	r := Resource{Name: str(dig(v, "id")), Attributes: attrs(
		"architecture", dig(v, "arch"), "publisher", dig(v, "publisher"), "quantization", dig(v, "quantization"),
		"context_length", dig(v, "max_context_length")), Stats: attrs("state", dig(v, "state"))}
	classify(r.Name, r.Attributes, dig(v, "type"))
	return r
}

func openAIModel(v any) Resource {
	r := Resource{Name: str(dig(v, "id")), Attributes: attrs(
		"owned_by", dig(v, "owned_by"), "context_length", dig(v, "max_model_len"), "adapter_of", dig(v, "parent"),
		"backend", dig(v, "backend"))}
	if root := str(dig(v, "root")); root != "" && root != r.Name {
		r.Attributes["root"] = root
	}
	if n := dig(v, "meta", "n_embd"); n != nil {
		r.Attributes["embedding_length"] = n
	}
	if n := dig(v, "meta", "n_ctx_train"); n != nil {
		r.Attributes["context_length"] = n
	}
	if n := dig(v, "context_length"); n != nil {
		r.Attributes["context_length"] = n
	}
	if n := dig(v, "dimensions"); n != nil {
		r.Attributes["embedding_length"] = n
	}
	classify(r.Name, r.Attributes, dig(v, "model_type"), dig(v, "type"), dig(v, "mode"), dig(v, "capabilities"))
	return r
}

// vector describes one vector field of a collection in the same way for every database.
func vector(name string, pairs ...any) map[string]any {
	out := attrs(pairs...)
	if name != "" {
		out["name"] = name
	}
	return out
}

func weaviateClass(v any) Resource {
	r := Resource{Name: str(dig(v, "class")), Attributes: map[string]any{}}
	var vectors []any
	for name, config := range obj(dig(v, "vectorConfig")) {
		for module, options := range obj(dig(config, "vectorizer")) {
			vectors = append(vectors, vector(name, "vectorizer", module, "model", moduleModel(options),
				"dimension", dig(options, "dimensions"), "distance", dig(config, "vectorIndexConfig", "distance")))
		}
	}
	if len(vectors) == 0 {
		module := str(dig(v, "vectorizer"))
		options := dig(v, "moduleConfig", module)
		vectors = append(vectors, vector("", "vectorizer", module, "model", moduleModel(options),
			"dimension", dig(options, "dimensions"), "distance", dig(v, "vectorIndexConfig", "distance")))
	}
	sort.Slice(vectors, func(a, b int) bool { return str(dig(vectors[a], "name")) < str(dig(vectors[b], "name")) })
	r.Attributes["vectors"] = vectors
	var properties []string
	for _, p := range list(dig(v, "properties")) {
		properties = append(properties, str(dig(p, "name")))
	}
	sort.Strings(properties)
	for k, val := range attrs("properties", properties) {
		r.Attributes[k] = val
	}
	if dig(v, "multiTenancyConfig", "enabled") == true {
		r.Attributes["multi_tenant"] = true
	}
	return r
}

func moduleModel(options any) string {
	for _, key := range []string{"model", "modelName", "modelId", "model_name"} {
		if s := str(dig(options, key)); s != "" {
			return s
		}
	}
	return ""
}

func chromaCollection(v any) Resource {
	r := Resource{Name: str(dig(v, "name")), ID: str(dig(v, "id"))}
	config := dig(v, "configuration_json")
	function := dig(config, "embedding_function")
	index := dig(v, "schema", "keys", "#embedding", "float_list", "vector_index", "config")
	if function == nil {
		function = dig(index, "embedding_function")
	}
	distance := dig(config, "hnsw", "space")
	if distance == nil {
		distance = dig(index, "space")
	}
	vec := vector("", "dimension", dig(v, "dimension"), "distance", distance, "vectorizer", dig(function, "name"),
		"model", moduleModel(dig(function, "config")))
	r.Attributes = attrs("vectors", []any{vec})
	if db := str(dig(v, "database")); db != "" && db != "default_database" {
		r.Attributes["database"] = db
	}
	if t := str(dig(v, "tenant")); t != "" && t != "default_tenant" {
		r.Attributes["tenant"] = t
	}
	return r
}

func mlflowVersion(v any) Resource {
	name, version := str(dig(v, "name")), str(dig(v, "version"))
	if name == "" {
		return Resource{}
	}
	stage := str(dig(v, "current_stage"))
	if stage == "None" {
		stage = ""
	}
	return Resource{Name: name + " v" + version, Attributes: attrs("model", name, "version", version, "stage", stage,
		"source", location(str(dig(v, "source"))), "run_id", dig(v, "run_id"), "model_id", dig(v, "model_id"),
		"status", dig(v, "status"), "owner", dig(v, "user_id"), "aliases", strs(dig(v, "aliases")),
		"created", millis(dig(v, "creation_timestamp")))}
}

func kubeflowItem(id string) func(any) Resource {
	return func(v any) Resource {
		r := Resource{Name: str(dig(v, "display_name")), ID: str(dig(v, id))}
		if r.Name == "" {
			r.Name, r.ID = str(dig(v, "name")), str(dig(v, "id"))
		}
		r.Attributes = attrs("created", dig(v, "created_at"), "namespace", dig(v, "namespace"))
		return r
	}
}
