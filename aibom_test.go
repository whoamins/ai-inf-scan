package main

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
	"time"
)

func sampleReport() *Report {
	add := func(s *Service, kind string, items ...Resource) *Service {
		s.add(kind, items...)
		s.Coverage = append(s.Coverage, Coverage{Kind: kind, Status: statusOK})
		return s
	}
	ollama := add(&Service{Target: "10.0.0.5:11434", URL: "http://10.0.0.5:11434", Product: "Ollama", Version: "0.31.2", Category: "llm",
		Access: accessOpen, Confidence: "high", Hostname: "gpu01.corp"}, "models",
		Resource{Name: "nomic-embed-text:latest", Attributes: map[string]any{"type": "embedding", "family": "nomic-bert", "embedding_length": 768.0,
			"digest": "0A109F422B47E3A30BA2B10ECA18548E944E8A23073EE3F3E947EFCF3C45E59F"}},
		Resource{Name: "llama3:8b", Attributes: map[string]any{"type": "llm", "family": "llama", "parameters": "8B"}})
	ollama.Exposures = []Exposure{{"model_api_open", severityMedium, "models are listed without credentials"}}
	locked := &Service{Target: "10.0.0.6:6333", Product: "Qdrant", Access: accessAuth, Coverage: []Coverage{{Kind: "collections", Status: statusAuth}}}
	qdrant := add(&Service{Target: "10.0.0.7:6333", URL: "http://10.0.0.7:6333", Product: "Qdrant", Access: accessOpen}, "collections",
		Resource{Name: "hr-policies", Attributes: map[string]any{"vectors": []any{map[string]any{"dimension": 768.0, "distance": "Cosine"}}},
			Stats: map[string]any{"points": 120.0}})
	mlflow := add(&Service{Target: "10.0.0.8:5000", URL: "http://10.0.0.8:5000", Product: "MLflow", Access: accessOpen}, "model_versions",
		Resource{Name: "fraud v2", Attributes: map[string]any{"model": "fraud", "version": "2", "stage": "Production", "source": "s3://models/fraud/2"}})
	add(mlflow, "artifacts", Resource{Name: "model/model.pkl", ID: "r1/model/model.pkl", Attributes: map[string]any{"format": "pickle", "run_id": "r1"}},
		Resource{Name: "MLmodel", ID: "r1/MLmodel", Attributes: map[string]any{"run_id": "r1"}})
	add(mlflow, "experiments", Resource{Name: "fraud-detection", ID: "1"})
	litellm := add(&Service{Target: "10.0.0.9:4000", URL: "http://10.0.0.9:4000", Product: "LiteLLM", Access: accessCredentials}, "models",
		Resource{Name: "team-gpt", Attributes: map[string]any{"type": "llm"}})
	add(litellm, "deployments", Resource{Name: "team-gpt", ID: "1", Attributes: map[string]any{"upstream": "openai/gpt-4o-mini"}},
		Resource{Name: "batch-only", ID: "2", Attributes: map[string]any{"upstream": "anthropic/claude", "type": "llm"}})
	api := add(&Service{Target: "10.0.0.10:8080", URL: "http://10.0.0.10:8080/", Product: "ML API", Access: accessOpen}, "endpoints",
		Resource{Name: "POST /predict"})
	serve := add(&Service{Target: "10.0.0.11:8000", URL: "http://10.0.0.11:8000", Product: "Ray Serve"}, "routes",
		Resource{Name: "/summarize", Attributes: map[string]any{"application": "summarizer"}})
	unknown := &Service{Target: "10.0.0.12:80", Server: "nginx"}
	return &Report{Schema: 3, Scan: Scan{Discovery: "builtin", Targets: []string{"10.0.0.0/24"}, FinishedAt: time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)},
		Services: []*Service{ollama, locked, qdrant, mlflow, litellm, api, serve, unknown}}
}

func TestAIBOM(t *testing.T) {
	doc := buildAIBOM(sampleReport())
	data, _ := json.Marshal(doc)
	if doc.BOMFormat != "CycloneDX" || doc.SpecVersion != "1.6" || doc.Version != 1 || doc.Metadata.Timestamp != "2026-12-03T10:00:00Z" ||
		!regexp.MustCompile(`^urn:uuid:[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$`).MatchString(doc.SerialNumber) {
		t.Fatalf("header: %s", data[:300])
	}
	if tool := doc.Metadata.Tools.Components[0]; tool.Name != "ai-inf-scan" || tool.Version != version {
		t.Errorf("tool: %+v", tool)
	}
	if strings.Contains(string(data), "vulnerabilities") || strings.Contains(string(data), "nginx") {
		t.Error("exposures must not be vulnerabilities, and unidentified ports are not AI assets")
	}

	services := map[string]bomService{}
	for _, s := range doc.Services {
		services[s.BOMRef] = s
	}
	components := map[string]bomComponent{}
	for _, c := range doc.Components {
		if _, twice := components[c.BOMRef]; twice {
			t.Errorf("bom-ref twice: %s", c.BOMRef)
		}
		components[c.BOMRef] = c
	}
	if len(services) != 7 || len(components) != 7 {
		t.Errorf("%d services, %d components", len(services), len(components))
	}
	for ref, want := range map[string]any{"service:10.0.0.5:11434": false, "service:10.0.0.6:6333": true, "service:10.0.0.9:4000": true, "service:10.0.0.11:8000": nil} {
		got := services[ref].Authenticated
		if (got == nil) != (want == nil) || got != nil && *got != want.(bool) {
			t.Errorf("%s authenticated %v, want %v", ref, got, want)
		}
	}

	prop := func(props []bomProperty, name string) []string {
		var out []string
		for _, p := range props {
			if p.Name == bomNamespace+name {
				out = append(out, p.Value)
			}
		}
		return out
	}
	ollama := services["service:10.0.0.5:11434"]
	if ollama.Name != "Ollama" || ollama.Version != "0.31.2" || ollama.Endpoints[0] != "http://10.0.0.5:11434" ||
		len(prop(ollama.Properties, "exposure")) != 1 || prop(ollama.Properties, "hostname")[0] != "gpu01.corp" {
		t.Errorf("%+v", ollama)
	}
	if got := prop(services["service:10.0.0.6:6333"].Properties, "not-read"); len(got) != 1 || got[0] != "collections: auth_required" {
		t.Errorf("not read: %v", got)
	}
	if e := services["service:10.0.0.10:8080"].Endpoints; len(e) != 2 || e[1] != "http://10.0.0.10:8080/predict" {
		t.Errorf("%v", e)
	}
	if e := services["service:10.0.0.11:8000"].Endpoints; len(e) != 2 || e[1] != "http://10.0.0.11:8000/summarize" {
		t.Errorf("%v", e)
	}

	embed := components["models:10.0.0.5:11434:nomic-embed-text:latest"]
	if embed.Type != "machine-learning-model" || len(embed.Hashes) != 1 || embed.Hashes[0].Alg != "SHA-256" ||
		embed.Hashes[0].Content != "0a109f422b47e3a30ba2b10eca18548e944e8a23073ee3f3e947efcf3c45e59f" ||
		embed.ModelCard.ModelParameters.Task != "embedding" || embed.ModelCard.ModelParameters.ArchitectureFamily != "nomic-bert" ||
		prop(embed.Properties, "embedding-length")[0] != "768" || len(prop(embed.Properties, "digest")) != 0 {
		t.Errorf("%+v", embed)
	}
	if c := components["models:10.0.0.5:11434:llama3:8b"]; c.ModelCard.ModelParameters.Task != "text-generation" || c.Hashes != nil {
		t.Errorf("%+v", c)
	}
	collection := components["collections:10.0.0.7:6333:hr-policies"]
	if collection.Type != "data" || collection.Data[0].Type != "dataset" || prop(collection.Properties, "vector")[0] != "dimension=768 distance=Cosine" ||
		prop(collection.Properties, "records")[0] != "120" {
		t.Errorf("%+v", collection)
	}
	if c := components["model_versions:10.0.0.8:5000:fraud v2"]; c.Name != "fraud" || c.Version != "2" || prop(c.Properties, "stage")[0] != "Production" {
		t.Errorf("%+v", c)
	}
	if c, found := components["artifacts:10.0.0.8:5000:r1/model/model.pkl"]; !found || c.Type != "file" || prop(c.Properties, "format")[0] != "pickle" {
		t.Errorf("%+v", c)
	}
	if _, found := components["artifacts:10.0.0.8:5000:r1/MLmodel"]; found {
		t.Error("a file that holds no model is not a component")
	}
	if c := components["models:10.0.0.9:4000:team-gpt"]; len(prop(c.Properties, "upstream")) != 1 || prop(c.Properties, "upstream")[0] != "openai/gpt-4o-mini" {
		t.Errorf("%+v", c)
	}
	if c, found := components["deployments:10.0.0.9:4000:2"]; !found || c.Name != "batch-only" {
		t.Errorf("a deployment without a model entry is a model of its own: %v", components)
	}

	// Every reference resolves, and everything appears in the dependency graph once.
	listed := map[string]int{}
	for _, d := range doc.Dependencies {
		listed[d.Ref]++
		for _, ref := range d.DependsOn {
			if _, found := components[ref]; !found {
				t.Errorf("%s depends on unknown %s", d.Ref, ref)
			}
		}
	}
	for ref := range components {
		if listed[ref] != 1 {
			t.Errorf("%s listed %d times", ref, listed[ref])
		}
	}
	for ref := range services {
		if listed[ref] != 1 {
			t.Errorf("%s listed %d times", ref, listed[ref])
		}
	}
	for _, d := range doc.Dependencies {
		if d.Ref == "service:10.0.0.7:6333" && (len(d.DependsOn) != 1 || d.DependsOn[0] != "collections:10.0.0.7:6333:hr-policies") {
			t.Errorf("%+v", d)
		}
	}
}

// Two exports of one report differ only in their serial number.
func TestAIBOMIsStable(t *testing.T) {
	a, b := buildAIBOM(sampleReport()), buildAIBOM(sampleReport())
	if a.SerialNumber == b.SerialNumber {
		t.Error("serial numbers repeat")
	}
	a.SerialNumber, b.SerialNumber = "", ""
	x, _ := json.Marshal(a)
	y, _ := json.Marshal(b)
	if string(x) != string(y) {
		t.Error("the same report gave different documents")
	}
	empty := buildAIBOM(&Report{})
	data, _ := json.Marshal(empty)
	if !strings.Contains(string(data), `"components":[]`) || !strings.Contains(string(data), `"services":[]`) {
		t.Errorf("%s", data)
	}
}

func TestAIBOMCommandLine(t *testing.T) {
	run := cli(t)
	dir := t.TempDir()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/":
			w.Write([]byte("Ollama is running"))
		case "/api/tags":
			w.Write([]byte(`{"models":[{"name":"m","capabilities":["completion"],"details":{"context_length":1,"embedding_length":1}}]}`))
		default:
			w.Write([]byte(`{}`))
		}
	}))
	defer srv.Close()
	read := func(name string) bomDocument {
		var doc bomDocument
		data, err := os.ReadFile(name)
		if err != nil || json.Unmarshal(data, &doc) != nil {
			t.Fatalf("%s: %v", name, err)
		}
		return doc
	}
	report, bom := filepath.Join(dir, "inventory.json"), filepath.Join(dir, "aibom.cdx.json")
	if code, _, stderr := run(nil, "-url", srv.URL, "-o", report, "-aibom", bom); code != 0 || !strings.Contains(stderr, "AI-BOM: 1 services, 1 components") {
		t.Fatalf("%d %s", code, stderr)
	}
	if doc := read(bom); len(doc.Components) != 1 || doc.Components[0].Name != "m" {
		t.Errorf("%+v", doc)
	}
	converted := filepath.Join(dir, "converted.cdx.json")
	if code, _, stderr := run(nil, "-convert", report, "-aibom", converted); code != 0 {
		t.Fatalf("%d %s", code, stderr)
	}
	if doc := read(converted); len(doc.Services) != 1 || doc.Services[0].Name != "Ollama" {
		t.Errorf("%+v", doc)
	}
	if code, _, _ := run(nil, "-convert", report); code != 1 {
		t.Errorf("-convert without -aibom: %d", code)
	}
}
