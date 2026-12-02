package main

import (
	"encoding/xml"
	"fmt"
	"net/url"
	"sort"
	"strings"
)

const (
	maxDetails = 1000 // per-item requests for one listing
	maxPages   = 200
	maxRuns    = 200 // runs whose artifacts are listed
	// folders of MLflow runs that are listed
	maxFoldersPerRun   = 40
	maxArtifactFolders = 1000
	maxFolders         = 300 // Jupyter folders visited
	maxDepth           = 4
)

// details reads one document per item and reports how many could not be read.
func (s *session) details(kind string, items []Resource, read func(*Resource) bool) {
	failed := 0
	for n := range items {
		if n >= maxDetails {
			s.limited(kind, fmt.Sprintf("details read for the first %d items", maxDetails))
			break
		}
		if !read(&items[n]) {
			failed++
		}
	}
	if failed > 0 {
		s.partial(kind, fmt.Sprintf("details unavailable for %d of %d items", failed, len(items)))
	}
	s.svc.add(kind, items...)
}

// pages reads a listing that continues with next_page_token.
func (s *session) pages(kind string, fetch func(token string) *response) ([]Resource, bool) {
	var all []Resource
	token := ""
	for page := 0; ; page++ {
		r := fetch(token)
		if page > 0 && !r.ok() {
			s.partial(kind, "stopped after a failed page")
			return all, true
		}
		items, ok := s.listing(kind, r)
		if !ok {
			return all, page > 0
		}
		all = append(all, items...)
		token = str(r.get("next_page_token"))
		if token == "" {
			return all, true
		}
		if page+1 >= maxPages {
			s.limited(kind, fmt.Sprintf("stopped after %d pages", maxPages))
			return all, true
		}
	}
}

func pageQuery(path, size string, token string) string {
	if token != "" {
		size += "&page_token=" + url.QueryEscape(token)
	}
	return path + "?" + size
}

func (s *session) unsupported(kind, path, detail string) {
	s.cover(kind, path, statusUnsupported, detail)
}

// LLM and embedding servers

func collectOllama(s *session) {
	s.svc.Version = str(s.get("/api/version").get("version"))
	items, ok := s.listing("models", s.get("/api/tags"))
	if !ok {
		return
	}
	loaded := map[string]any{}
	for _, m := range list(s.get("/api/ps").get("models")) {
		loaded[str(dig(m, "name"))] = dig(m, "size_vram")
	}
	s.details("models", items, func(m *Resource) bool {
		if vram, found := loaded[m.Name]; found {
			m.Stats = overlay(m.Stats, attrs("loaded", true, "vram_bytes", vram))
		}
		a := m.Attributes
		if a["capabilities"] != nil && a["context_length"] != nil && a["embedding_length"] != nil {
			return true
		}
		// Older servers leave these out of /api/tags. The template, system prompt
		// and Modelfile in the same answer are not kept.
		r := s.query("/api/show", map[string]any{"model": m.Name})
		if !r.ok() {
			return false
		}
		arch := str(dig(r.json(), "model_info", "general.architecture"))
		for k, v := range attrs("capabilities", strs(r.get("capabilities")),
			"context_length", dig(r.json(), "model_info", arch+".context_length"),
			"embedding_length", dig(r.json(), "model_info", arch+".embedding_length")) {
			a[k] = v
		}
		classify(m.Name, a, r.get("capabilities"))
		return true
	})
}

func collectLMStudio(s *session) { s.listing("models", s.get("/api/v0/models")) }

func collectLiteLLM(s *session) {
	if r := s.get("/openapi.json"); r.ok() {
		s.svc.Version = str(dig(r.json(), "info", "version"))
	}
	items, ok := s.listing("models", s.get("/v1/models"))
	r := s.get("/v1/model/info")
	if !s.readable("deployments", r) {
		return
	}
	modes := map[string]any{}
	var deployments []Resource
	for _, d := range list(r.get("data")) {
		name := str(dig(d, "model_name"))
		mode := dig(d, "model_info", "mode")
		modes[name] = mode
		deployments = append(deployments, Resource{Name: name, ID: str(dig(d, "model_info", "id")),
			Attributes: classify(name, attrs("upstream", dig(d, "litellm_params", "model")), mode)})
	}
	s.svc.add("deployments", deployments...)
	if ok {
		for n := range items {
			classify(items[n].Name, items[n].Attributes, modes[items[n].Name])
		}
		s.svc.add("models", items...)
	}
}

// collectOpenAI also finds out which server is behind the OpenAI-compatible API.
func collectOpenAI(s *session) {
	r := s.get("/v1/models")
	items, _ := s.listing("models", r)
	for _, m := range items {
		switch m.Attributes["owned_by"] {
		case "vllm":
			s.svc.Product = "vLLM"
		case "sglang":
			s.svc.Product = "SGLang"
		case "llamacpp":
			s.svc.Product = "llama.cpp"
		case "xinference":
			s.svc.Product = "Xinference"
		}
	}
	if s.svc.Product == "OpenAI-compatible API" {
		if hasHeader(r, "Server", "llama.cpp") {
			s.svc.Product = "llama.cpp"
		} else if f := metricSource(s.get("/metrics").body); f != nil && (f.product == "vLLM" || f.product == "SGLang") {
			s.svc.Product = f.product
			s.svc.match(f.product + " (" + f.prefix + "* metrics)")
		}
	}
	if s.svc.Product != "OpenAI-compatible API" {
		s.svc.Confidence = confidence[levelHigh]
	}
	switch s.svc.Product {
	case "vLLM":
		s.svc.Version = str(s.get("/version").get("version"))
		if len(items) == 0 {
			s.svc.add("models", metricModels(s.get("/metrics").body, "vllm:")...)
		}
	case "SGLang":
		if info := s.get("/get_model_info"); info.ok() && info.get("is_generation") == false {
			for n := range items {
				items[n].Attributes["type"] = "embedding"
				delete(items[n].Attributes, "type_source")
			}
			s.svc.add("models", items...)
		}
	}
}

func collectInfinity(s *session) { s.listing("models", s.get("/models")) }

// collectInfo reads /info of Text Embeddings Inference and Text Generation Inference.
func collectInfo(s *session) {
	r := s.get("/info")
	if !s.readable("models", r) {
		return
	}
	s.svc.Version = str(r.get("version"))
	name := str(r.get("model_id"))
	a := attrs("revision", r.get("model_sha"), "dtype", r.get("model_dtype"), "context_length", r.get("max_input_length"))
	var declared any = r.get("model_pipeline_tag")
	if kinds := obj(r.get("model_type")); len(kinds) > 0 {
		for kind := range kinds {
			declared = kind
		}
	} else if declared == nil {
		declared = "text-generation"
	}
	s.svc.add("models", Resource{Name: name, Attributes: classify(name, a, declared)})
}

func collectXinference(s *session) {
	s.svc.Version = clean(str(s.get("/v1/cluster/version").get("version")), 40)
	s.svc.Settings = attrs("login", s.get("/v1/cluster/auth").get("auth"))
	s.listing("models", s.get("/v1/models"))
}

func collectLocalAI(s *session) {
	// "v5.1.1 (cd08707...)": the commit is left out.
	version, _, _ := strings.Cut(str(s.get("/version").get("version")), " (")
	s.svc.Version = clean(version, 40)
	s.listing("models", s.get("/v1/models"))
}

// User interfaces

func collectOpenWebUI(s *session) {
	c := s.get("/api/config")
	s.svc.Version = clean(str(c.get("version")), 40)
	s.svc.Settings = attrs("login", dig(c.json(), "features", "auth"), "signup", dig(c.json(), "features", "enable_signup"),
		"onboarding", c.get("onboarding"))
	s.listing("models", s.get("/api/models"))
	// With login turned off the page signs everyone in, although the API still answers 401.
	if s.svc.Settings["login"] == false {
		s.anonymousRead = true
	}
}

// collectFlowise keeps names only: the flow data holds prompts and node settings.
func collectFlowise(s *session) {
	s.svc.Version = clean(str(s.get("/api/v1/version").get("version")), 40)
	s.listing("flows", s.get("/api/v1/chatflows"))
}

// Folders of ComfyUI that hold no models.
var notModels = map[string]bool{"configs": true, "custom_nodes": true}

// collectComfyUI leaves out argv of /system_stats: a command line may hold secrets.
func collectComfyUI(s *session) {
	stats := s.get("/system_stats")
	s.svc.Version = clean(str(dig(stats.json(), "system", "comfyui_version")), 40)
	if s.readable("devices", stats) {
		var devices []Resource
		for n, d := range list(stats.get("devices")) {
			devices = append(devices, Resource{Name: str(dig(d, "name")), ID: fmt.Sprintf("%d %s", n, str(dig(d, "name"))),
				Attributes: attrs("type", dig(d, "type"), "vram_bytes", dig(d, "vram_total")), Stats: attrs("vram_free", dig(d, "vram_free"))})
		}
		s.svc.add("devices", devices...)
	}
	folders := s.get("/models")
	if !s.readable("models", folders) {
		return
	}
	failed := 0
	for _, folder := range strs(folders.json()) {
		if notModels[folder] {
			continue
		}
		r := s.get("/models/" + url.PathEscape(folder))
		if !r.ok() {
			failed++
			continue
		}
		var models []Resource
		for _, file := range strs(r.json()) {
			models = append(models, Resource{Name: folder + "/" + file, Attributes: attrs("folder", folder, "format", artifactFormat(file))})
		}
		s.svc.add("models", models...)
	}
	if failed > 0 {
		s.partial("models", fmt.Sprintf("%d folders could not be read", failed))
	}
}

func collectSDWebUI(s *session) {
	if _, ok := s.listing("models", s.get("/sdapi/v1/sd-models")); !ok && s.svc.coverage("models") == statusUnsupported {
		s.unsupported("models", "/sdapi/v1/sd-models", "the API is off; it needs the --api option")
	}
}

func collectGradio(s *session) {
	c := s.get("/config")
	if c.denied() {
		s.refused = true
	} else if c.ok() {
		s.anonymousRead = s.anonymousRead || !c.withCreds
		s.svc.Version = clean(str(c.get("version")), 40)
		if t := str(c.get("title")); t != "" {
			s.svc.Title = clean(t, 80)
		}
	}
	info := s.get("/gradio_api/info") // Gradio 5 and later
	if info.status == 404 {
		info = s.get("/info")
	}
	if !s.readable("endpoints", info) {
		return
	}
	var items []Resource
	for _, name := range keys(obj(info.get("named_endpoints"))) {
		items = append(items, Resource{Name: name})
	}
	s.svc.add("endpoints", items...)
}

// Vector databases

func collectQdrant(s *session) {
	s.svc.Version = str(s.get("/").get("version"))
	items, ok := s.listing("collections", s.get("/collections"))
	if !ok {
		return
	}
	s.details("collections", items, func(c *Resource) bool {
		r := s.get("/collections/" + url.PathEscape(c.Name))
		if !r.ok() || r.get("result") == nil {
			return false
		}
		params := dig(r.json(), "result", "config", "params")
		var vectors []any
		config := obj(dig(params, "vectors"))
		if config["size"] != nil {
			vectors = append(vectors, vector("", "dimension", config["size"], "distance", config["distance"]))
		} else {
			for _, name := range keys(config) {
				vectors = append(vectors, vector(name, "dimension", dig(config, name, "size"), "distance", dig(config, name, "distance")))
			}
		}
		c.Attributes = attrs("vectors", vectors, "sparse_vectors", keys(obj(dig(params, "sparse_vectors"))),
			"payload_indexes", keys(obj(dig(r.json(), "result", "payload_schema"))),
			"shards", dig(params, "shard_number"), "replicas", dig(params, "replication_factor"))
		c.Stats = attrs("points", dig(r.json(), "result", "points_count"), "status", dig(r.json(), "result", "status"))
		return true
	})
}

func collectWeaviate(s *session) {
	meta := s.get("/v1/meta")
	s.svc.Version = str(meta.get("version"))
	items, ok := s.listing("collections", s.get("/v1/schema"))
	if !ok {
		return
	}
	var modules []Resource
	for name := range obj(meta.get("modules")) {
		modules = append(modules, Resource{Name: name})
	}
	if len(modules) > 0 {
		s.svc.add("modules", modules...)
	}
	// /v1/nodes counts only what has been flushed to disk, so it is not the count of a
	// collection. A multi-tenant class has a count per tenant and is left out.
	var query strings.Builder
	for _, c := range items {
		if c.Attributes["multi_tenant"] == nil {
			query.WriteString(c.Name + "{meta{count}}")
		}
	}
	if query.Len() == 0 {
		return
	}
	counts := s.query("/v1/graphql", map[string]any{"query": "{Aggregate{" + query.String() + "}}"})
	for n, c := range items {
		if rows := list(dig(counts.json(), "data", "Aggregate", c.Name)); len(rows) > 0 {
			items[n].Stats = attrs("objects", dig(rows[0], "meta", "count"))
		}
	}
	s.svc.add("collections", items...)
}

func collectChroma(s *session) {
	const root = "/api/v2/tenants/"
	if version := s.get("/api/v2/version"); version.ok() {
		s.svc.Version = str(version.json())
	} else {
		s.svc.Version = str(s.get("/api/v1/version").json())
		items, ok := s.listing("collections", s.get("/api/v1/collections"))
		if ok {
			s.details("collections", items, func(c *Resource) bool {
				return s.chromaCount(c, "/api/v1/collections/"+url.PathEscape(c.ID)+"/count")
			})
		}
		return
	}
	// The identity endpoint names the tenant and databases the caller can see.
	tenant, names := "default_tenant", []string{"default_database"}
	if id := s.get("/api/v2/auth/identity"); id.ok() {
		if t := str(id.get("tenant")); t != "" && t != "*" {
			tenant = t
		}
		if dbs := strs(id.get("databases")); len(dbs) > 0 && dbs[0] != "*" {
			names = dbs
		}
	}
	base := root + url.PathEscape(tenant) + "/databases"
	if r := s.get(base); r.ok() {
		var listed []string
		for _, d := range list(r.json()) {
			if name := str(dig(d, "name")); name != "" {
				listed = append(listed, name)
			}
		}
		if len(listed) > 0 {
			names = listed
		}
	}
	const size = 500
	for _, db := range names {
		path := base + "/" + url.PathEscape(db) + "/collections"
		for page := 0; page < maxPages; page++ {
			items, ok := s.listing("collections", s.get(fmt.Sprintf("%s?limit=%d&offset=%d", path, size, page*size)))
			if !ok {
				return
			}
			s.details("collections", items, func(c *Resource) bool {
				return s.chromaCount(c, path+"/"+url.PathEscape(c.ID)+"/count")
			})
			if len(items) < size {
				break
			}
		}
	}
}

func (s *session) chromaCount(c *Resource, path string) bool {
	r := s.get(path)
	if !r.ok() {
		return false
	}
	c.Stats = attrs("records", r.json())
	return true
}

func collectMilvus(s *session) {
	const root = "/v2/vectordb/"
	call := func(path string, body map[string]any) *response {
		r := s.query(root+path, body)
		// Milvus reports failures, including authentication, in the body of a 200.
		if code, isCode := r.get("code").(float64); r.ok() && isCode && code != 0 && code != 200 {
			r.status = 500
			if text := strings.ToLower(str(r.get("message"))); code == 1800 || strings.Contains(text, "auth") || strings.Contains(text, "permission") {
				r.status = 401
			}
		}
		return r
	}
	databases := []string{"default"}
	if names := strs(call("databases/list", map[string]any{}).get("data")); len(names) > 0 {
		databases = names
	}
	for _, db := range databases {
		r := call("collections/list", map[string]any{"dbName": db})
		if !s.readable("collections", r) {
			return
		}
		var items []Resource
		for _, name := range strs(r.get("data")) {
			item := Resource{Name: name}
			if db != "default" {
				item.ID = db + "/" + name
			}
			items = append(items, item)
		}
		s.details("collections", items, func(c *Resource) bool {
			body := map[string]any{"dbName": db, "collectionName": c.Name}
			d := call("collections/describe", body)
			if !d.ok() {
				return false
			}
			metrics := map[string]any{}
			for _, index := range list(dig(d.json(), "data", "indexes")) {
				metrics[str(dig(index, "fieldName"))] = dig(index, "metricType")
			}
			var vectors []any
			var fields []string
			for _, f := range list(dig(d.json(), "data", "fields")) {
				name := str(dig(f, "name"))
				if !strings.Contains(str(dig(f, "type")), "Vector") {
					fields = append(fields, name)
					continue
				}
				var dimension any
				for _, p := range list(dig(f, "params")) {
					if dig(p, "key") == "dim" {
						dimension = dig(p, "value")
					}
				}
				vectors = append(vectors, vector(name, "dimension", dimension, "distance", metrics[name], "type", dig(f, "type")))
			}
			sort.Strings(fields)
			c.Attributes = attrs("vectors", vectors, "fields", fields)
			if db != "default" {
				c.Attributes["database"] = db
			}
			c.Stats = attrs("load", dig(d.json(), "data", "load"))
			if st := call("collections/get_stats", body); st.ok() {
				c.Stats = overlay(c.Stats, attrs("rows", dig(st.json(), "data", "rowCount")))
			}
			return true
		})
	}
}

// Experiment tracking

func collectMLflow(s *session) {
	const root = "/api/2.0/mlflow/"
	if v := s.get("/version"); v.ok() && len(v.text()) < 40 {
		s.svc.Version = clean(v.text(), 40)
	}
	experiments, ok := s.pages("experiments", func(token string) *response {
		body := map[string]any{"max_results": 1000}
		if token != "" {
			body["page_token"] = token
		}
		return s.query(root+"experiments/search", body)
	})
	if !ok && s.svc.coverage("experiments") == statusUnsupported { // MLflow 1.x
		experiments, ok = s.listing("experiments", s.get(root+"experiments/list"))
	}
	stores := map[string]bool{}
	if ok {
		s.details("experiments", experiments, func(e *Resource) bool {
			if b := storageRoot(str(e.Attributes["artifact_location"])); b != "" {
				stores[b] = true
			}
			r := s.query(root+"runs/search", map[string]any{"experiment_ids": []string{e.ID}, "max_results": 1000, "order_by": []string{"attributes.start_time DESC"}})
			if !r.ok() {
				return false
			}
			runs := list(r.get("runs"))
			e.Stats = attrs("runs", len(runs))
			if str(r.get("next_page_token")) != "" {
				e.Stats["more_runs"] = true
			}
			if len(runs) > 0 {
				info := dig(runs[0], "info")
				e.Stats = overlay(e.Stats, attrs("last_run", millis(dig(info, "start_time")), "last_status", dig(info, "status"), "last_user", dig(info, "user_id")))
			}
			return true
		})
	}
	registered, ok := s.pages("registered_models", func(token string) *response {
		return s.get(pageQuery(root+"registered-models/search", "max_results=1000", token))
	})
	if !ok && s.svc.coverage("registered_models") == statusUnsupported {
		registered, _ = s.listing("registered_models", s.get(root+"registered-models/list"))
	}
	versions, _ := s.pages("model_versions", func(token string) *response {
		return s.get(pageQuery(root+"model-versions/search", "max_results=1000", token))
	})
	// The version search leaves aliases out; the registered model has them.
	aliases := map[string][]string{}
	for _, m := range registered {
		for _, alias := range asStrings(m.Attributes["aliases"]) {
			name, version, _ := strings.Cut(alias, " = v")
			aliases[m.Name+" v"+version] = append(aliases[m.Name+" v"+version], name)
		}
	}
	for n, v := range versions {
		if names := aliases[v.Name]; len(names) > 0 {
			versions[n].Attributes["aliases"] = names
		}
	}
	if len(versions) > 0 {
		s.svc.add("model_versions", versions...)
	}
	if len(experiments) > 0 { // logged models exist since MLflow 3
		var ids []string
		for n, e := range experiments {
			if n == 100 {
				break
			}
			ids = append(ids, e.ID)
		}
		logged, _ := s.pages("logged_models", func(token string) *response {
			body := map[string]any{"experiment_ids": ids}
			if token != "" {
				body["page_token"] = token
			}
			return s.query(root+"logged-models/search", body)
		})
		if len(experiments) > len(ids) {
			s.limited("logged_models", "first 100 experiments only")
		}
		for _, m := range logged {
			if b := storageRoot(str(m.Attributes["source"])); b != "" {
				stores[b] = true
			}
		}
	}
	runs := map[string]bool{}
	for _, v := range versions {
		if b := storageRoot(str(v.Attributes["source"])); b != "" {
			stores[b] = true
		}
		if id := str(v.Attributes["run_id"]); id != "" {
			runs[id] = true
		}
	}
	s.mlflowArtifacts(root+"artifacts/list", keysOf(runs))
	var storage []Resource
	for _, name := range keysOf(stores) {
		storage = append(storage, Resource{Name: name})
	}
	if len(storage) > 0 {
		s.svc.add("storage", storage...)
	}
}

// mlflowArtifacts lists the files of runs that produced registered models. Only names
// and sizes are read, never the files. A run with many checkpoints has many folders,
// so the number of requests is limited for each run and in total.
func (s *session) mlflowArtifacts(path string, runs []string) {
	var files []Resource
	total, failed, gone := 0, 0, 0
	covered := false
	for n, run := range runs {
		if n >= maxRuns || total >= maxArtifactFolders {
			s.limited("artifacts", fmt.Sprintf("first %d runs only", n))
			break
		}
		folders := []string{""}
		visited := 0
		for depth := 0; depth < maxDepth && len(folders) > 0; depth++ {
			var next []string
			for _, folder := range folders {
				if visited >= maxFoldersPerRun {
					s.limited("artifacts", fmt.Sprintf("first %d folders of a run only", maxFoldersPerRun))
					next = nil
					break
				}
				visited++
				total++
				query := path + "?run_id=" + url.QueryEscape(run)
				if folder != "" {
					query += "&path=" + url.QueryEscape(folder)
				}
				r := s.get(query)
				// One run without storage must not hide the others.
				switch {
				case r.denied() && !covered:
					s.readable("artifacts", r)
					return
				case r.status == 404 && r.err == nil:
					gone++
					continue
				case !r.ok():
					failed++
					continue
				case !covered:
					covered = s.readable("artifacts", r)
				}
				_, found, _ := parseListing(r.bare(), r.json())
				for i := range found {
					found[i].ID = run + "/" + found[i].Name
					found[i].Attributes["run_id"] = run
				}
				files = append(files, found...)
				for _, f := range list(r.get("files")) {
					if dig(f, "is_dir") == true {
						next = append(next, str(dig(f, "path")))
					}
				}
			}
			folders = next
		}
		if len(folders) > 0 {
			s.limited("artifacts", fmt.Sprintf("folders deeper than %d levels skipped", maxDepth))
		}
	}
	switch {
	case covered:
		s.svc.add("artifacts", files...)
		if gone > 0 {
			s.limited("artifacts", fmt.Sprintf("%d folders no longer exist", gone))
		}
		if failed > 0 {
			s.partial("artifacts", fmt.Sprintf("%d folders could not be read", failed))
		}
	case failed > 0:
		s.cover("artifacts", path, statusError, fmt.Sprintf("%d folders could not be read", failed))
	case gone > 0:
		s.unsupported("artifacts", path, "nothing found")
	}
}

// Model servers

func collectTriton(s *session) {
	if v := s.get("/v2"); v.ok() {
		s.svc.Version = str(v.get("version"))
	}
	// The documentation gives POST for the index; GET is tried first.
	index := s.get("/v2/repository/index")
	if index.status == 405 || index.status == 404 || index.status == 400 {
		index = s.query("/v2/repository/index", map[string]any{})
	}
	items, ok := s.listing("models", index)
	if !ok {
		return
	}
	s.details("models", items, func(m *Resource) bool {
		path := "/v2/models/" + url.PathEscape(m.Name)
		if version := str(m.Attributes["version"]); version != "" {
			path += "/versions/" + url.PathEscape(version)
		}
		r := s.get(path)
		if !r.ok() {
			return m.Stats["state"] != "READY" // an unloaded model has no metadata
		}
		m.Attributes = overlay(m.Attributes, attrs("platform", r.get("platform"), "inputs", tensors(r.get("inputs")), "outputs", tensors(r.get("outputs"))))
		if c := s.get(path + "/config"); c.ok() {
			m.Attributes = overlay(m.Attributes, attrs("backend", c.get("backend"), "max_batch_size", c.get("max_batch_size")))
		}
		return true
	})
}

func tensors(v any) []string {
	var out []string
	for _, t := range list(v) {
		out = append(out, fmt.Sprintf("%s %s %v", str(dig(t, "name")), str(dig(t, "datatype")), list(dig(t, "shape"))))
	}
	return out
}

func collectTorchServe(s *session) {
	if h := s.get("/ping").header; h != nil {
		if _, version, found := strings.Cut(h.Get("Server"), "/"); found && hasHeader(s.get("/ping"), "Server", "torchserve") {
			s.svc.Version = clean(version, 40)
		}
	}
	var all []Resource
	token := ""
	for page := 0; page < maxPages; page++ {
		path := "/models?limit=100"
		if token != "" {
			path += "&next_page_token=" + url.QueryEscape(token)
		}
		r := s.get(path)
		items, ok := s.listing("models", r)
		if !ok {
			if page == 0 && s.svc.coverage("models") == statusUnsupported {
				s.unsupported("models", "/models", "listed by the management port (8081)")
			}
			return
		}
		all = append(all, items...)
		if token = str(r.get("nextPageToken")); token == "" {
			break
		}
	}
	s.details("models", all, func(m *Resource) bool {
		r := s.get("/models/" + url.PathEscape(m.Name))
		rows := list(r.json())
		if !r.ok() || len(rows) == 0 {
			return false
		}
		d := rows[0]
		m.Attributes = overlay(m.Attributes, attrs("version", dig(d, "modelVersion"), "runtime", dig(d, "runtime"),
			"batch_size", dig(d, "batchSize"), "max_workers", dig(d, "maxWorkers")))
		m.Stats = attrs("workers", len(list(dig(d, "workers"))))
		return true
	})
}

// collectTFServing: the REST API has no model listing, so names come from metrics.
func collectTFServing(s *session) {
	s.anonymousRead = true // it answered an unauthenticated API request
	metrics := s.get("/monitoring/prometheus/metrics")
	if !metrics.ok() || metricSource(metrics.body) == nil && !strings.Contains(string(metrics.body), ":tensorflow:") {
		s.unsupported("models", "/v1/models", "no listing API; enable Prometheus monitoring to see model names")
		return
	}
	if !s.readable("models", metrics) {
		return
	}
	s.limited("models", "names come from metrics: only models that have served requests")
	var items []Resource
	for _, m := range metricModels(metrics.body, ":tensorflow:") {
		// Metrics also count requests for models that do not exist.
		r := s.get("/v1/models/" + url.PathEscape(m.Name))
		if !r.ok() {
			continue
		}
		var versions []string
		for _, v := range list(r.get("model_version_status")) {
			versions = append(versions, str(dig(v, "version"))+" "+str(dig(v, "state")))
		}
		m.Attributes = overlay(m.Attributes, attrs("versions", versions))
		signatures := obj(dig(s.get("/v1/models/"+url.PathEscape(m.Name)+"/metadata").json(), "metadata", "signature_def", "signature_def"))
		m.Attributes = overlay(m.Attributes, attrs("signatures", keys(signatures)))
		items = append(items, m)
	}
	s.svc.add("models", items...)
}

// collectMetrics handles ports that only serve Prometheus metrics.
func collectMetrics(s *session) {
	for _, path := range []string{"/metrics", "/monitoring/prometheus/metrics"} {
		r := s.get(path)
		f := metricSource(r.body)
		if !r.ok() || f == nil {
			continue
		}
		s.svc.Product = f.product
		if !f.models {
			// Readable, but there is no list in it to report.
			s.anonymousRead = s.anonymousRead || !r.withCreds
			s.credentialRead = s.credentialRead || r.withCreds
			return
		}
		if s.readable("models", r) {
			s.svc.add("models", metricModels(r.body, f.prefix)...)
			s.limited("models", "names come from metrics: only models that have served requests")
		}
		return
	}
}

func collectOpenAPI(s *session) {
	r := s.get("/openapi.json")
	if !s.readable("endpoints", r) {
		return
	}
	s.svc.Version = clean(str(dig(r.json(), "info", "version")), 40)
	s.svc.Title = clean(str(dig(r.json(), "info", "title")), 80)
	var items []Resource
	for _, path := range inferencePaths(r.json()) {
		items = append(items, Resource{Name: "POST " + path})
	}
	s.svc.add("endpoints", items...)
}

// Notebooks, compute, pipelines and storage

func collectJupyter(s *session) {
	s.svc.Version = str(s.get("/api").get("version"))
	s.listing("kernels", s.get("/api/kernels"))
	s.listing("sessions", s.get("/api/sessions"))
	s.listing("terminals", s.get("/api/terminals"))
	s.listing("kernelspecs", s.get("/api/kernelspecs"))
	s.notebooks()
}

var skipFolders = map[string]bool{"node_modules": true, "site-packages": true, "__pycache__": true, "venv": true, "env": true}

// notebooks walks the folder listing. Notebooks are never opened: their cells often
// hold credentials, and an inventory does not need them.
func (s *session) notebooks() {
	folders := []string{""}
	visited := 0
	var notebooks, artifacts []Resource
	for depth := 0; depth < maxDepth && len(folders) > 0; depth++ {
		var next []string
		for _, folder := range folders {
			if visited++; visited > maxFolders {
				s.limited("notebooks", fmt.Sprintf("stopped after %d folders", maxFolders))
				s.svc.add("notebooks", notebooks...)
				s.svc.add("artifacts", artifacts...)
				return
			}
			r := s.get("/api/contents" + escapePath(folder) + "?type=directory")
			if folder == "" {
				if !s.readable("notebooks", r) {
					return
				}
			} else if !r.ok() {
				s.partial("notebooks", "some folders could not be read")
				continue
			}
			for _, item := range list(r.get("content")) {
				name, path := str(dig(item, "name")), str(dig(item, "path"))
				if strings.HasPrefix(name, ".") || skipFolders[name] {
					continue
				}
				stats := attrs("bytes", dig(item, "size"), "modified", dig(item, "last_modified"))
				switch dig(item, "type") {
				case "directory":
					next = append(next, path)
				case "notebook":
					notebooks = append(notebooks, Resource{Name: path, Stats: stats})
				case "file":
					if f := artifactFormat(name); f != "" {
						artifacts = append(artifacts, Resource{Name: path, Attributes: attrs("format", f), Stats: stats})
					}
				}
			}
		}
		folders = next
	}
	if len(folders) > 0 {
		s.limited("notebooks", fmt.Sprintf("folders deeper than %d levels skipped", maxDepth))
	}
	s.svc.add("notebooks", notebooks...)
	s.svc.add("artifacts", artifacts...)
}

func escapePath(folder string) string {
	if folder == "" {
		return ""
	}
	parts := strings.Split(folder, "/")
	for n := range parts {
		parts[n] = url.PathEscape(parts[n])
	}
	return "/" + strings.Join(parts, "/")
}

func collectJupyterHub(s *session) {
	r := s.get("/hub/api")
	s.svc.Version = str(r.get("version"))
	if s.svc.Version == "" && r.header != nil {
		s.svc.Version = clean(r.header.Get("X-Jupyterhub-Version"), 40)
	}
	users := s.get("/hub/api/users")
	if !s.readable("servers", users) {
		return
	}
	var items []Resource
	for _, u := range list(users.json()) {
		for name, server := range obj(dig(u, "servers")) {
			items = append(items, Resource{Name: strings.Trim(str(dig(u, "name"))+"/"+name, "/"),
				Stats: attrs("ready", dig(server, "ready"), "last_activity", dig(server, "last_activity"))})
		}
	}
	s.svc.add("servers", items...)
}

func collectRay(s *session) {
	s.svc.Version = str(s.get("/api/version").get("ray_version"))
	s.listing("jobs", s.get("/api/jobs/"))
	if r := s.get("/nodes?view=summary"); s.readable("nodes", r) {
		var items []Resource
		for _, n := range list(dig(r.json(), "data", "summary")) {
			id := str(dig(n, "raylet", "nodeId"))
			name := str(dig(n, "hostname"))
			if name == "" {
				name = id
			}
			items = append(items, Resource{Name: name, ID: id, Attributes: attrs("ip", dig(n, "ip"), "gpus", len(list(dig(n, "gpus")))),
				Stats: attrs("state", dig(n, "raylet", "state"))})
		}
		s.svc.add("nodes", items...)
	}
	if r := s.get("/api/serve/applications/"); s.readable("deployments", r) {
		var items []Resource
		for app, config := range obj(r.get("applications")) {
			for name, d := range obj(dig(config, "deployments")) {
				items = append(items, Resource{Name: app + "/" + name, Attributes: attrs("route", dig(config, "route_prefix")), Stats: attrs("status", dig(d, "status"))})
			}
		}
		s.svc.add("deployments", items...)
	}
}

func collectRayServe(s *session) { s.listing("routes", s.get("/-/routes")) }

func collectKubeflow(s *session) {
	for _, api := range []string{"v2beta1", "v1beta1"} {
		base := "/pipeline/apis/" + api
		if h := s.get(base + "/healthz"); h.ok() && s.svc.Version == "" {
			s.svc.Version = str(h.get("tag_name"))
		}
		if _, ok := s.pages("pipelines", func(token string) *response { return s.get(pageQuery(base+"/pipelines", "page_size=200", token)) }); ok {
			if api == "v2beta1" {
				s.pages("experiments", func(token string) *response { return s.get(pageQuery(base+"/experiments", "page_size=200", token)) })
			}
			return
		}
		if s.svc.coverage("pipelines") != statusUnsupported {
			return
		}
	}
}

func collectMinIO(s *session) {
	r := s.get("/")
	if hasHeader(r, "Server", "console") || title(r, "console") {
		s.svc.Product = "MinIO Console"
		return
	}
	if !s.readable("buckets", r) {
		return
	}
	var doc struct {
		XMLName xml.Name
		Buckets []struct {
			Name string `xml:"Name"`
		} `xml:"Buckets>Bucket"`
	}
	if xml.Unmarshal(r.body, &doc) != nil || doc.XMLName.Local != "ListAllMyBucketsResult" {
		s.cover("buckets", "/", statusUnsupported, "bucket listing needs an S3 signature")
		s.anonymousRead = false
		return
	}
	var items []Resource
	for _, b := range doc.Buckets {
		items = append(items, Resource{Name: b.Name})
	}
	s.svc.add("buckets", items...)
}

func asStrings(v any) []string { out, _ := v.([]string); return out }

func keys(m map[string]any) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

func keysOf(m map[string]bool) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}
