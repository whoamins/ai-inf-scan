package main

import (
	"bytes"
	"crypto/tls"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"net/url"
	"reflect"
	"strings"
	"testing"
	"time"
)

func exposureIDs(s *Service) []string {
	out := []string{}
	for _, e := range exposures(s, time.Now()) {
		out = append(out, e.ID)
	}
	return out
}

func TestUserInterfaces(t *testing.T) {
	ok := func(body string) reply { return reply{body: body} }
	denied := reply{status: 401, body: `{"detail":"Not authenticated"}`}
	webUI := func(login, extra string) reply {
		return ok(`{` + extra + `"status":true,"name":"Company chat","version":"0.13.4","features":{"auth":` + login + `,"enable_signup":true}}`)
	}
	for _, tc := range []struct {
		name       string
		fake       fake
		product    string
		confidence string
		access     string
		kind       string
		want       []string
		exposures  []string
	}{
		{"open webui", fake{"GET /": ok("<title>Company chat</title>"), "GET /api/config": webUI("true", ""), "GET /api/models": denied},
			"Open WebUI", "high", accessAuth, "models", []string{}, []string{"signup_open"}},
		{"open webui, no account yet", fake{"GET /api/config": webUI("true", `"onboarding":true,`), "GET /api/models": denied},
			"Open WebUI", "high", accessAuth, "models", []string{}, []string{"no_administrator", "signup_open"}},
		// The API answers 401 even though the page lets everyone in.
		{"open webui without login", fake{"GET /api/config": webUI("false", `"onboarding":true,`), "GET /api/models": denied},
			"Open WebUI", "high", accessOpen, "models", []string{}, []string{"login_disabled"}},
		{"open webui, only the title", fake{"GET /": ok("<title>Open WebUI</title>")},
			"Open WebUI", "medium", "", "models", []string{}, []string{}},
		{"flowise protected", fake{"GET /": ok("<title>Flowise - Build AI Agents, Visually</title>"), "GET /api/v1/version": ok(`{"version":"3.0.1"}`), "GET /api/v1/chatflows": {status: 401}},
			"Flowise", "medium", accessAuth, "flows", []string{}, []string{}},
		{"some app with a ping", fake{"GET /api/v1/ping": ok("pong"), "GET /ping": ok("pong"), "GET /api/v1/version": ok(`{"version":"1"}`)},
			"", "", "", "flows", []string{}, []string{}},
		{"flowise open", fake{"GET /api/v1/chatflows": ok(`[{"id":"1","name":"support bot","type":"CHATFLOW","flowData":"{\"apiKey\":\"SECRET\"}"}]`)},
			"Flowise", "high", accessOpen, "flows", []string{"support bot"}, []string{"flows_open"}},
		{"comfyui", fake{
			"GET /system_stats":       ok(`{"system":{"comfyui_version":"0.3.60","argv":["main.py","--token","SECRET"]},"devices":[{"name":"cuda:0 RTX 4090","type":"cuda","vram_total":25757220864,"vram_free":1}]}`),
			"GET /models":             ok(`["checkpoints","custom_nodes","loras"]`),
			"GET /models/checkpoints": ok(`["sdxl.safetensors","old.ckpt","weights.pt"]`), "GET /models/loras": ok(`[]`),
			"GET /models/custom_nodes": ok(`["node.py"]`),
		}, "ComfyUI", "high", accessOpen, "models", []string{"checkpoints/old.ckpt", "checkpoints/sdxl.safetensors", "checkpoints/weights.pt"}, []string{"workflows_open", "unsafe_model_format"}},
		{"stable diffusion webui", fake{
			"GET /":                   ok(`<title>Stable Diffusion</title><script>window.gradio_config = {}</script>`),
			"GET /sdapi/v1/sd-models": ok(`[{"title":"a [h]","model_name":"a","sha256":"s","filename":"C:\\Users\\jdoe\\models\\a.safetensors"}]`),
		}, "Stable Diffusion WebUI", "high", accessOpen, "models", []string{"a"}, []string{"model_server_open"}},
		{"stable diffusion webui without api", fake{"GET /": ok(`<title>Stable Diffusion</title><script>window.gradio_config = {}</script>`)},
			"Stable Diffusion WebUI", "medium", "", "models", []string{}, []string{}},
		{"gradio", fake{
			"GET /": ok(`<title>Gradio</title><script>window.gradio_config = {}</script>`), "GET /config": ok(`{"version":"5.1.0","title":"Demo","components":[],"dependencies":[]}`),
			"GET /gradio_api/info": ok(`{"named_endpoints":{"/predict":{}},"unnamed_endpoints":{}}`),
		}, "Gradio", "high", accessOpen, "endpoints", []string{"/predict"}, []string{"app_open"}},
		{"gradio with login", fake{
			"GET /config": {status: 401, body: `{"detail":{"error":"Not authenticated","auth_message":null}}`}, "GET /gradio_api/info": {status: 401}, "GET /info": {status: 401},
		}, "Gradio", "high", accessAuth, "endpoints", []string{}, []string{}},
		{"streamlit", fake{"GET /_stcore/host-config": ok(`{"allowedOrigins":["https://*.streamlit.app"],"useExternalAuthToken":false}`)},
			"Streamlit", "high", "", "models", []string{}, []string{}},
		{"xinference", fake{
			"GET /v1/cluster/auth": ok(`{"auth":false}`), "GET /v1/cluster/version": ok(`{"version":"1.0.0"}`),
			"GET /v1/models": ok(`{"object":"list","data":[{"id":"bge","object":"model","owned_by":"xinference","model_type":"embedding","dimensions":1024},{"id":"qwen","object":"model","owned_by":"xinference","model_type":"LLM","context_length":32768}]}`),
		}, "Xinference", "high", accessOpen, "models", []string{"bge", "qwen"}, []string{"model_api_open"}},
		{"xinference with login", fake{"GET /v1/cluster/auth": ok(`{"auth":true}`), "GET /v1/models": {status: 401}},
			"Xinference", "high", accessAuth, "models", []string{}, []string{}},
		{"localai", fake{
			"GET /.well-known/localai.json": ok(`{"version":"v3.5","endpoints":{}}`), "GET /version": ok(`{"version":"v3.5 (abcdef0)"}`),
			"GET /v1/models": ok(`{"object":"list","data":[{"id":"gpt-4","object":"model"}]}`),
		}, "LocalAI", "high", accessOpen, "models", []string{"gpt-4"}, []string{"model_api_open"}},
		{"openai api", fake{"GET /v1/models": ok(`{"object":"list","data":[{"id":"m","object":"model"}]}`)},
			"OpenAI-compatible API", "medium", accessOpen, "models", []string{"m"}, []string{"model_api_open"}},
		{"openai api with key", fake{"GET /v1/models": {status: 401}},
			"OpenAI-compatible API", "low", accessAuth, "models", []string{}, []string{}},
		// A weak title must not hide the product that answers with strong evidence.
		{"misleading title", fake{"GET /": ok("<title>MLflow and Open WebUI docs</title>"), "GET /collections": ok(`{"result":{"collections":[]}}`)},
			"Qdrant", "high", accessOpen, "collections", []string{}, []string{"vector_db_open"}},
		{"weak and strong in one response", fake{"GET /": {header: map[string]string{"Server": "TorchServe/0.11.1"}, body: "<title>MLflow</title>"}},
			"TorchServe", "high", "", "models", []string{}, []string{}},
		{"title confirmed", fake{"GET /": ok("<title>MLflow</title>"), "GET /api/2.0/mlflow/experiments/get?experiment_id=0": ok(`{"experiment":{"artifact_location":"x"}}`)},
			"MLflow", "high", "", "experiments", []string{}, []string{}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			svc, _ := scan(t, tc.fake, nil)
			if svc.Product != tc.product || svc.Confidence != tc.confidence || svc.Access != tc.access {
				t.Errorf("got %q %q %q, want %q %q %q", svc.Product, svc.Confidence, svc.Access, tc.product, tc.confidence, tc.access)
			}
			if got := names(svc.Resources[tc.kind]); !reflect.DeepEqual(got, tc.want) {
				t.Errorf("%s = %v, want %v", tc.kind, got, tc.want)
			}
			if got := exposureIDs(svc); !reflect.DeepEqual(got, tc.exposures) {
				t.Errorf("exposures = %v, want %v", got, tc.exposures)
			}
			out, _ := json.Marshal(svc)
			for _, private := range []string{"SECRET", "jdoe"} {
				if bytes.Contains(out, []byte(private)) {
					t.Errorf("%q in the report", private)
				}
			}
		})
	}
}

func TestExposureRules(t *testing.T) {
	now := time.Date(2026, 11, 25, 0, 0, 0, 0, time.UTC)
	cert := func(days int) *Certificate { return &Certificate{NotAfter: now.AddDate(0, 0, days)} }
	for _, tc := range []struct {
		name string
		s    *Service
		want []string
	}{
		{"protected", &Service{Product: "Qdrant", Access: accessAuth}, []string{}},
		{"read with credentials", &Service{Target: "10.0.0.1:6333", URL: "https://10.0.0.1:6333", Product: "Qdrant", Access: accessCredentials}, []string{}},
		{"credentials in clear text", &Service{Target: "10.0.0.1:6333", URL: "http://10.0.0.1:6333", Product: "Qdrant", Access: accessCredentials}, []string{"plaintext_credentials"}},
		{"credentials on loopback", &Service{Target: "127.0.0.12:6333", URL: "http://127.0.0.12:6333", Product: "Qdrant", Access: accessCredentials}, []string{}},
		{"unknown access", &Service{Product: "Ray"}, []string{}},
		{"unidentified", &Service{Access: accessOpen}, []string{}},
		{"metrics", &Service{Product: "Triton metrics", Category: "metrics", Access: accessOpen}, []string{"metrics_open"}},
		{"certificate", &Service{Certificate: cert(200)}, []string{}},
		{"certificate soon", &Service{Certificate: cert(10)}, []string{"certificate_expiring"}},
		{"certificate late", &Service{Certificate: cert(-1)}, []string{"certificate_expired"}},
	} {
		got := []string{}
		for _, e := range exposures(tc.s, now) {
			got = append(got, e.ID)
		}
		if !reflect.DeepEqual(got, tc.want) {
			t.Errorf("%s: %v, want %v", tc.name, got, tc.want)
		}
	}
	for product, e := range openProducts {
		if productNames()[product] == false {
			t.Errorf("exposure for an unknown product %q", product)
		}
		if _, known := severityOrder[e.Severity]; !known || e.ID == "" || e.Summary == "" {
			t.Errorf("%s: %+v", product, e)
		}
	}
}

func productNames() map[string]bool {
	out := map[string]bool{}
	for _, p := range products {
		out[p.name] = true
	}
	return out
}

func TestCompareExposures(t *testing.T) {
	service := func(access, status string, ids ...string) *Service {
		s := &Service{Target: "10.0.0.1:3000", Product: "Open WebUI", Access: access, Coverage: []Coverage{{Kind: "models", Status: status}}}
		for _, id := range ids {
			s.Exposures = append(s.Exposures, Exposure{id, severityHigh, id})
		}
		return s
	}
	report := func(schema int, s *Service) *Report {
		return &Report{Schema: schema, Scan: Scan{Discovery: "builtin", Targets: []string{"10.0.0.0/24"}}, Services: []*Service{s}}
	}
	for _, tc := range []struct {
		name          string
		before, after *Report
		want          []string
	}{
		{"added and removed", report(3, service(accessAuth, statusAuth, "a")), report(3, service(accessAuth, statusAuth, "b")), []string{"exposure_added b", "exposure_removed a"}},
		{"same", report(3, service(accessAuth, statusAuth, "a")), report(3, service(accessAuth, statusAuth, "a")), []string{}},
		{"old report has none", report(2, service(accessAuth, statusAuth)), report(3, service(accessAuth, statusAuth, "a")), []string{}},
		{"failed listing now", report(3, service(accessAuth, statusOK, "a")), report(3, service(accessAuth, statusError)), []string{}},
		{"failed listing before", report(3, service(accessAuth, statusError)), report(3, service(accessAuth, statusOK, "a")), []string{}},
		{"access says it already", report(3, service(accessAuth, statusAuth)), report(3, service(accessOpen, statusOK, "a")), []string{"access_opened"}},
	} {
		got := []string{}
		for _, c := range compare(tc.before, tc.after) {
			got = append(got, strings.TrimSpace(c.Type+" "+c.Name))
		}
		if !reflect.DeepEqual(got, tc.want) {
			t.Errorf("%s: %v, want %v", tc.name, got, tc.want)
		}
	}
}

func TestCertificateIsRecorded(t *testing.T) {
	srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.Write([]byte("Ollama is running")) }))
	srv.TLS = &tls.Config{}
	srv.StartTLS()
	defer srv.Close()
	u, _ := url.Parse(srv.URL)
	svc := inspectURL(t, srv.URL, nil)
	if svc.Certificate == nil || !svc.Certificate.NotAfter.Equal(srv.Certificate().NotAfter) || svc.Target != u.Host {
		t.Errorf("%+v", svc.Certificate)
	}
}

func TestReportShowsExposures(t *testing.T) {
	svc := &Service{Target: "10.0.0.1:8888", Product: "Jupyter", Confidence: "high", Access: accessOpen}
	svc.Exposures = exposures(svc, time.Now())
	var out bytes.Buffer
	printReport(&out, &Report{Summary: summarize([]*Service{svc}), Services: []*Service{svc}})
	for _, want := range []string{"exposures: 1 high, 0 medium, 0 low", "Exposures\n", "CONFIDENCE"} {
		if !strings.Contains(out.String(), want) {
			t.Errorf("no %q in\n%s", want, out.String())
		}
	}
}
