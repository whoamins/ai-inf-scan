package main

// AI-BOM export: the inventory as a CycloneDX 1.6 bill of materials.
//
// Identified services become services, models become machine-learning-model
// components, vector collections become data components and model files become file
// components; dependencies tie each service to what it holds. Exposures stay
// properties: they are observations, not vulnerabilities.

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"
)

const (
	bomSpecVersion = "1.6"
	bomNamespace   = "ai-inf-scan:"
	repository     = "https://github.com/whoamins/ai-inf-scan"
)

type bomDocument struct {
	BOMFormat    string          `json:"bomFormat"`
	SpecVersion  string          `json:"specVersion"`
	SerialNumber string          `json:"serialNumber"`
	Version      int             `json:"version"`
	Metadata     bomMetadata     `json:"metadata"`
	Components   []bomComponent  `json:"components"`
	Services     []bomService    `json:"services"`
	Dependencies []bomDependency `json:"dependencies"`
}

type bomMetadata struct {
	Timestamp  string        `json:"timestamp"`
	Tools      bomTools      `json:"tools"`
	Properties []bomProperty `json:"properties,omitempty"`
}

type bomTools struct {
	Components []bomComponent `json:"components"`
}

type bomProperty struct {
	Name  string `json:"name"`
	Value string `json:"value"`
}

type bomHash struct {
	Alg     string `json:"alg"`
	Content string `json:"content"`
}

type bomReference struct {
	Type string `json:"type"`
	URL  string `json:"url"`
}

type bomComponent struct {
	Type               string         `json:"type"`
	BOMRef             string         `json:"bom-ref,omitempty"`
	Name               string         `json:"name"`
	Version            string         `json:"version,omitempty"`
	Hashes             []bomHash      `json:"hashes,omitempty"`
	ExternalReferences []bomReference `json:"externalReferences,omitempty"`
	ModelCard          *bomModelCard  `json:"modelCard,omitempty"`
	Data               []bomData      `json:"data,omitempty"`
	Properties         []bomProperty  `json:"properties,omitempty"`
}

type bomModelCard struct {
	ModelParameters bomModelParameters `json:"modelParameters"`
}

type bomModelParameters struct {
	Task               string `json:"task,omitempty"`
	ArchitectureFamily string `json:"architectureFamily,omitempty"`
	ModelArchitecture  string `json:"modelArchitecture,omitempty"`
}

type bomData struct {
	Type string `json:"type"`
	Name string `json:"name,omitempty"`
}

type bomService struct {
	BOMRef        string        `json:"bom-ref"`
	Name          string        `json:"name"`
	Version       string        `json:"version,omitempty"`
	Endpoints     []string      `json:"endpoints,omitempty"`
	Authenticated *bool         `json:"authenticated,omitempty"`
	Properties    []bomProperty `json:"properties,omitempty"`
}

type bomDependency struct {
	Ref       string   `json:"ref"`
	DependsOn []string `json:"dependsOn,omitempty"`
}

// Kinds of resources that describe models.
var modelKinds = []string{"models", "logged_models", "model_versions"}

// The task of a model, in the words of a model card.
var modelTasks = map[string]string{"llm": "text-generation", "embedding": "embedding", "reranker": "reranking"}

// Attributes that have a field of their own in a component and are not repeated as properties.
var mappedAttributes = map[string]bool{"digest": true, "sha256": true, "family": true, "architecture": true, "version": true, "model": true}

var sha256Hex = regexp.MustCompile(`^(?:sha256:)?([0-9a-fA-F]{64})$`)

// buildAIBOM converts a report. Unidentified services are left out: they are open
// ports, not AI assets.
func buildAIBOM(r *Report) bomDocument {
	timestamp := r.Scan.FinishedAt
	if timestamp.IsZero() {
		timestamp = time.Now().UTC()
	}
	doc := bomDocument{
		BOMFormat: "CycloneDX", SpecVersion: bomSpecVersion, SerialNumber: serialNumber(), Version: 1,
		Metadata: bomMetadata{
			Timestamp: timestamp.UTC().Format(time.RFC3339),
			Tools: bomTools{Components: []bomComponent{{Type: "application", Name: "ai-inf-scan", Version: version,
				ExternalReferences: []bomReference{{Type: "vcs", URL: repository}}}}},
			Properties: properties("discovery", r.Scan.Discovery, "targets", r.Scan.Targets, "hostnames", r.Scan.Hostnames),
		},
		Components: []bomComponent{}, Services: []bomService{}, Dependencies: []bomDependency{},
	}
	for _, s := range r.Services {
		if s.Product == "" {
			continue
		}
		service := bomService{BOMRef: "service:" + s.Target, Name: s.Product, Version: s.Version, Endpoints: endpoints(s),
			Authenticated: authenticated(s.Access)}
		service.Properties = properties("target", s.Target, "hostname", s.Hostname, "address", s.Address, "category", s.Category,
			"access", s.Access, "confidence", s.Confidence)
		for _, e := range s.Exposures {
			service.Properties = append(service.Properties, bomProperty{bomNamespace + "exposure", e.Severity + " " + e.ID + ": " + e.Summary})
		}
		for _, c := range s.Coverage {
			if c.Status != statusOK {
				service.Properties = append(service.Properties, bomProperty{bomNamespace + "not-read", c.Kind + ": " + c.Status})
			}
		}
		if s.Certificate != nil {
			service.Properties = append(service.Properties, bomProperty{bomNamespace + "certificate-expires", s.Certificate.NotAfter.UTC().Format(time.RFC3339)})
		}
		held := serviceComponents(s)
		doc.Services = append(doc.Services, service)
		var refs []string
		for _, c := range held {
			refs = append(refs, c.BOMRef)
			doc.Components = append(doc.Components, c)
			doc.Dependencies = append(doc.Dependencies, bomDependency{Ref: c.BOMRef})
		}
		doc.Dependencies = append(doc.Dependencies, bomDependency{Ref: service.BOMRef, DependsOn: refs})
	}
	sort.SliceStable(doc.Components, func(a, b int) bool { return doc.Components[a].BOMRef < doc.Components[b].BOMRef })
	sort.SliceStable(doc.Dependencies, func(a, b int) bool { return doc.Dependencies[a].Ref < doc.Dependencies[b].Ref })
	return doc
}

func serviceComponents(s *Service) []bomComponent {
	var out []bomComponent
	// LiteLLM lists the upstream model of each public name in its deployments.
	upstream := map[string]any{}
	if s.Product == "LiteLLM" {
		for _, d := range s.Resources["deployments"] {
			upstream[d.Name] = d.Attributes["upstream"]
		}
	}
	seen := map[string]bool{}
	for _, kind := range modelKinds {
		for _, r := range s.Resources[kind] {
			c := modelComponent(s, kind, r)
			if u := upstream[r.Name]; u != nil && r.Attributes["upstream"] == nil {
				c.Properties = append(c.Properties, bomProperty{bomNamespace + "upstream", format(u)})
			}
			seen[r.Name] = true
			out = append(out, c)
		}
	}
	if s.Product == "LiteLLM" {
		for _, d := range s.Resources["deployments"] {
			if !seen[d.Name] {
				out = append(out, modelComponent(s, "deployments", d))
				seen[d.Name] = true
			}
		}
	}
	for _, r := range s.Resources["collections"] {
		c := bomComponent{Type: "data", BOMRef: componentRef(s, "collections", r), Name: r.Name,
			Data: []bomData{{Type: "dataset", Name: r.Name}}}
		c.Properties = append(resourceProperties("vector collection", r.Attributes), statProperties(r.Stats)...)
		out = append(out, c)
	}
	for _, r := range s.Resources["artifacts"] {
		if r.Attributes["format"] == nil {
			continue // only files that hold models
		}
		out = append(out, bomComponent{Type: "file", BOMRef: componentRef(s, "artifacts", r), Name: r.Name,
			Properties: resourceProperties("model file", r.Attributes)})
	}
	return out
}

func modelComponent(s *Service, kind string, r Resource) bomComponent {
	a := r.Attributes
	c := bomComponent{Type: "machine-learning-model", BOMRef: componentRef(s, kind, r), Name: r.Name}
	if kind == "model_versions" && str(a["model"]) != "" {
		c.Name = str(a["model"])
	}
	c.Version = format(a["version"])
	for _, key := range []string{"digest", "sha256"} {
		if m := sha256Hex.FindStringSubmatch(str(a[key])); m != nil {
			c.Hashes = []bomHash{{Alg: "SHA-256", Content: strings.ToLower(m[1])}}
		}
	}
	family := str(a["family"])
	if family == "" {
		family = str(a["architecture"])
	}
	if task := modelTasks[str(a["type"])]; task != "" || family != "" {
		if task == "" {
			task = str(a["type"])
		}
		c.ModelCard = &bomModelCard{ModelParameters: bomModelParameters{Task: task, ArchitectureFamily: family}}
	}
	c.Properties = resourceProperties(strings.TrimSuffix(strings.ReplaceAll(kind, "_", " "), "s"), a)
	return c
}

func componentRef(s *Service, kind string, r Resource) string {
	return kind + ":" + s.Target + ":" + r.key()
}

// resourceProperties lists every attribute that has no field of its own.
func resourceProperties(kind string, a map[string]any) []bomProperty {
	out := []bomProperty{{bomNamespace + "kind", kind}}
	for _, key := range keys(a) {
		if mappedAttributes[key] {
			continue
		}
		if key == "vectors" {
			for _, v := range list(a[key]) {
				out = append(out, bomProperty{bomNamespace + "vector", vectorText(v)})
			}
			continue
		}
		if value := format(a[key]); value != "" {
			out = append(out, bomProperty{bomNamespace + strings.ReplaceAll(key, "_", "-"), value})
		}
	}
	return out
}

// statProperties keeps the sizes of a collection: how much data an asset holds.
func statProperties(stats map[string]any) []bomProperty {
	var out []bomProperty
	for _, key := range []string{"points", "records", "objects", "rows"} {
		if v := format(stats[key]); v != "" {
			out = append(out, bomProperty{bomNamespace + "records", v})
		}
	}
	return out
}

func vectorText(v any) string {
	var parts []string
	for _, key := range []string{"name", "dimension", "distance", "vectorizer", "model", "type"} {
		if value := format(dig(v, key)); value != "" && value != "none" {
			parts = append(parts, key+"="+value)
		}
	}
	return strings.Join(parts, " ")
}

func properties(pairs ...any) []bomProperty {
	var out []bomProperty
	for n := 0; n+1 < len(pairs); n += 2 {
		if value := format(pairs[n+1]); value != "" {
			out = append(out, bomProperty{bomNamespace + pairs[n].(string), value})
		}
	}
	return out
}

// format writes a value from a report as the text of a property.
func format(v any) string {
	switch x := v.(type) {
	case nil:
		return ""
	case string:
		return x
	case float64:
		return strconv.FormatFloat(x, 'f', -1, 64)
	case int:
		return strconv.Itoa(x)
	case bool:
		return strconv.FormatBool(x)
	case []string:
		return strings.Join(x, ", ")
	case []any:
		var parts []string
		for _, item := range x {
			if s := format(item); s != "" {
				parts = append(parts, s)
			}
		}
		return strings.Join(parts, ", ")
	}
	data, _ := json.Marshal(v)
	return string(data)
}

func authenticated(access string) *bool {
	var value bool
	switch access {
	case accessOpen:
		value = false
	case accessAuth, accessCredentials:
		value = true
	default:
		return nil
	}
	return &value
}

// endpoints are the service URL and the inference paths that were found on it.
func endpoints(s *Service) []string {
	if s.URL == "" {
		return nil
	}
	base := strings.TrimRight(s.URL, "/")
	out := []string{base}
	for _, r := range s.Resources["routes"] {
		out = append(out, base+r.Name)
	}
	for _, r := range s.Resources["endpoints"] {
		if _, path, found := strings.Cut(r.Name, " "); found && strings.HasPrefix(path, "/") {
			out = append(out, base+path)
		}
	}
	return out
}

func serialNumber() string {
	b := make([]byte, 16)
	rand.Read(b)
	b[6] = b[6]&0x0f | 0x40 // version 4
	b[8] = b[8]&0x3f | 0x80 // RFC 4122 variant
	h := hex.EncodeToString(b)
	return fmt.Sprintf("urn:uuid:%s-%s-%s-%s-%s", h[0:8], h[8:12], h[12:16], h[16:20], h[20:])
}
