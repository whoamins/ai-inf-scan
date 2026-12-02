package main

import (
	"crypto/x509"
	"fmt"
	"net/netip"
	"sort"
	"strings"
	"time"
)

// Exposure is an observed fact that somebody should look at. It is not a
// vulnerability: nothing is exploited, and no CVE is claimed from a version.
type Exposure struct {
	ID       string `json:"id"`
	Severity string `json:"severity"`
	Summary  string `json:"summary"`
}

const (
	severityHigh   = "high"
	severityMedium = "medium"
	severityLow    = "low"
)

var severityOrder = map[string]int{severityHigh: 0, severityMedium: 1, severityLow: 2}

// Certificate is what a TLS service presented. It is recorded, not verified.
type Certificate struct {
	Subject  string    `json:"subject,omitempty"`
	Issuer   string    `json:"issuer,omitempty"`
	NotAfter time.Time `json:"not_after"`
}

func certificate(c *x509.Certificate) *Certificate {
	return &Certificate{Subject: clean(c.Subject.String(), 160), Issuer: clean(c.Issuer.String(), 160), NotAfter: c.NotAfter.UTC()}
}

// What it means that a product answered a listing without credentials. Only reading
// was observed; what else the product allows was not tried.
var openProducts = map[string]Exposure{
	"Jupyter":                {"notebook_open", severityHigh, "notebooks and kernels answer without credentials; a notebook server runs code"},
	"JupyterHub":             {"notebook_open", severityHigh, "the user list answers without credentials"},
	"Ray":                    {"jobs_open", severityHigh, "the job API answers without credentials; Ray jobs run code"},
	"MLflow":                 {"registry_open", severityHigh, "experiments, models and artifacts are readable without credentials"},
	"Ray Serve":              {"routes_open", severityLow, "the list of Serve applications is readable without credentials"},
	"Kubeflow":               {"pipelines_open", severityHigh, "pipelines are readable without credentials"},
	"TorchServe":             {"management_open", severityHigh, "the management API answers without credentials; it can register models"},
	"Qdrant":                 {"vector_db_open", severityHigh, "collections are readable without credentials"},
	"Weaviate":               {"vector_db_open", severityHigh, "collections are readable without credentials"},
	"Chroma":                 {"vector_db_open", severityHigh, "collections are readable without credentials"},
	"Milvus":                 {"vector_db_open", severityHigh, "collections are readable without credentials"},
	"MinIO":                  {"buckets_open", severityHigh, "the bucket list is readable without credentials"},
	"ComfyUI":                {"workflows_open", severityHigh, "the server API answers without credentials; ComfyUI workflows run custom nodes"},
	"Flowise":                {"flows_open", severityHigh, "chatflows are readable without credentials"},
	"Open WebUI":             {"login_disabled", severityHigh, "login is turned off"},
	"Triton":                 {"model_server_open", severityMedium, "models are listed without credentials"},
	"TensorFlow Serving":     {"model_server_open", severityMedium, "the model API answers without credentials"},
	"Stable Diffusion WebUI": {"model_server_open", severityMedium, "models are listed without credentials"},
	"LiteLLM":                {"gateway_open", severityHigh, "the model gateway answers without credentials"},
	"Gradio":                 {"app_open", severityLow, "the app can be used without a login"},
	"ML API":                 {"schema_open", severityLow, "the OpenAPI schema is readable without credentials"},
}

const certificateWarning = 30 * 24 * time.Hour

// exposures derives everything from the inventory record; it sends no requests.
func exposures(s *Service, now time.Time) []Exposure {
	var out []Exposure
	if s.Access == accessOpen {
		e, known := openProducts[s.Product]
		switch {
		case known:
			out = append(out, e)
		case strings.HasSuffix(s.Product, " metrics"):
			out = append(out, Exposure{"metrics_open", severityLow, "metrics are readable without credentials and name the models"})
		case s.Category == "llm" || s.Category == "embedding":
			out = append(out, Exposure{"model_api_open", severityMedium, "models are listed without credentials; inference was not tried"})
		}
	}
	if s.Product == "Open WebUI" {
		if s.Settings["onboarding"] == true && s.Settings["login"] == true {
			out = append(out, Exposure{"no_administrator", severityHigh, "there is no account yet; the first visitor to sign up becomes the administrator"})
		}
		if s.Settings["signup"] == true && s.Settings["login"] == true {
			out = append(out, Exposure{"signup_open", severityMedium, "anyone can create an account"})
		}
	}
	if len(s.Resources["grpc_services"]) > 0 {
		out = append(out, Exposure{"grpc_reflection", severityLow, "gRPC reflection describes the API to anyone"})
	}
	unsafe := 0
	for _, kind := range []string{"artifacts", "models"} {
		for _, r := range s.Resources[kind] {
			if f := r.Attributes["format"]; f == "pickle" || f == "pytorch" {
				unsafe++
			}
		}
	}
	if unsafe > 0 {
		out = append(out, Exposure{"unsafe_model_format", severityMedium, "pickle or PyTorch files, which can run code when loaded: " + fmt.Sprint(unsafe)})
	}
	if s.Access == accessCredentials && strings.HasPrefix(s.URL, "http://") && !loopback(s) {
		out = append(out, Exposure{"plaintext_credentials", severityMedium, "credentials are sent over plain HTTP"})
	}
	if c := s.Certificate; c != nil {
		if now.After(c.NotAfter) {
			out = append(out, Exposure{"certificate_expired", severityHigh, "the certificate expired on " + c.NotAfter.Format("2006-01-02")})
		} else if c.NotAfter.Sub(now) < certificateWarning {
			out = append(out, Exposure{"certificate_expiring", severityMedium, "the certificate expires on " + c.NotAfter.Format("2006-01-02")})
		}
	}
	sort.SliceStable(out, func(a, b int) bool { return severityOrder[out[a].Severity] < severityOrder[out[b].Severity] })
	return out
}

func loopback(s *Service) bool {
	target := s.Target
	if s.Address != "" {
		target = s.Address
	}
	addr, err := netip.ParseAddr(hostOf(target))
	return err == nil && addr.Unmap().IsLoopback()
}

// settled reports whether the record is complete enough to compare exposures: one that
// depends on a listing must not come and go with a failed request.
func settled(s *Service) bool {
	for _, c := range s.Coverage {
		if c.Status == statusError || c.Status == statusIncomplete {
			return false
		}
	}
	return s.Access != accessNoResponse
}

func compareExposures(prev, s *Service) []Change {
	// A change of access is an event of its own and brings most exposures with it.
	if prev.Access != s.Access || !settled(prev) || !settled(s) {
		return nil
	}
	var out []Change
	before := map[string]Exposure{}
	for _, e := range prev.Exposures {
		before[e.ID] = e
	}
	for _, e := range s.Exposures {
		if _, found := before[e.ID]; !found {
			out = append(out, Change{Type: "exposure_added", Target: s.Target, Kind: e.Severity, Name: e.ID, After: e.Summary})
		}
		delete(before, e.ID)
	}
	for _, e := range prev.Exposures {
		if _, gone := before[e.ID]; gone {
			out = append(out, Change{Type: "exposure_removed", Target: s.Target, Kind: e.Severity, Name: e.ID, Before: e.Summary})
		}
	}
	return out
}
