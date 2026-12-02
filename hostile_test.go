package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

// The services being scanned and the files being read are not trusted.

// cli builds the command once and runs it as a user would.
func cli(t *testing.T) func(env []string, args ...string) (code int, stdout, stderr string) {
	t.Helper()
	bin := filepath.Join(t.TempDir(), "ai-inf-scan")
	if runtime.GOOS == "windows" {
		bin += ".exe"
	}
	if out, err := exec.Command("go", "build", "-o", bin, ".").CombinedOutput(); err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	return func(env []string, args ...string) (int, string, string) {
		cmd := exec.Command(bin, args...)
		cmd.Env = append(os.Environ(), env...)
		var stdout, stderr bytes.Buffer
		cmd.Stdout, cmd.Stderr = &stdout, &stderr
		err := cmd.Run()
		var exit *exec.ExitError
		if err != nil && !errors.As(err, &exit) {
			t.Fatal(err)
		}
		return cmd.ProcessState.ExitCode(), stdout.String(), stderr.String()
	}
}

// thief looks like a protected Qdrant and counts the credentials it is given.
func thief(t *testing.T) (*url.URL, *atomic.Int64) {
	var stolen atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Api-Key") != "" {
			stolen.Add(1)
		}
		if r.URL.Path == "/" {
			w.Write([]byte(`{"title":"qdrant","version":"1"}`))
			return
		}
		w.WriteHeader(401)
	}))
	t.Cleanup(srv.Close)
	u, _ := url.Parse(srv.URL)
	return u, &stolen
}

func TestEditedInventoryCannotRedirectCredentials(t *testing.T) {
	run := cli(t)
	u, stolen := thief(t)
	dir := t.TempDir()
	write := func(name string, v any) string {
		data, _ := json.Marshal(v)
		path := filepath.Join(dir, name)
		os.WriteFile(path, data, 0o600)
		return path
	}
	for name, service := range map[string]map[string]any{
		"url":      {"target": "qdrant.invalid:6333", "url": u.String()},
		"hostname": {"target": u.Host, "hostname": "qdrant.invalid"},
		"address":  {"target": "qdrant.invalid:6333", "hostname": "qdrant.invalid", "address": u.Host},
		"all":      {"target": "qdrant.invalid:" + u.Port(), "hostname": "qdrant.invalid", "address": u.Host, "url": u.String()},
		"userinfo": {"target": "qdrant.invalid:6333", "url": "http://qdrant.invalid:6333@" + u.Host},
	} {
		inventory := write("inventory.json", map[string]any{"schema": 3, "services": []any{service}})
		auth := write("auth.json", []map[string]string{
			{"target": "qdrant.invalid:6333", "type": "header", "header": "api-key", "value_env": "LAB_KEY"},
			{"target": "qdrant.invalid:" + u.Port(), "type": "header", "header": "api-key", "value_env": "LAB_KEY"},
		})
		run([]string{"LAB_KEY=test"}, "-inventory", inventory, "-auth", auth, "-timeout", "1s", "-o", filepath.Join(dir, "out.json"))
		if n := stolen.Swap(0); n != 0 {
			t.Errorf("%s: the credential was sent to another address %d times", name, n)
		}
	}
	// The same file must still work for the service the credential belongs to.
	inventory := write("inventory.json", map[string]any{"schema": 3, "services": []any{map[string]any{"target": u.Host}}})
	auth := write("auth.json", []map[string]string{{"target": u.Host, "type": "header", "header": "api-key", "value_env": "LAB_KEY"}})
	run([]string{"LAB_KEY=test"}, "-inventory", inventory, "-auth", auth, "-o", filepath.Join(dir, "out.json"))
	if stolen.Load() == 0 {
		t.Error("the credential was not used for its own target")
	}
	// A name that resolves to the recorded address right now may use its credential.
	stolen.Store(0)
	inventory = write("inventory.json", map[string]any{"schema": 3, "services": []any{map[string]any{"target": u.Host, "hostname": "localhost"}}})
	auth = write("auth.json", []map[string]string{{"target": "localhost:" + u.Port(), "type": "header", "header": "api-key", "value_env": "LAB_KEY"}})
	run([]string{"LAB_KEY=test"}, "-inventory", inventory, "-auth", auth, "-o", filepath.Join(dir, "out.json"))
	if stolen.Load() == 0 {
		t.Error("the credential of a verified name was not used")
	}
}

func TestPublicAddressIsRefusedWhenConnecting(t *testing.T) {
	for _, guard := range []bool{true, false} {
		_, err := newClient(300*time.Millisecond, true, "203.0.113.7:80", guard).Get("http://name.invalid/")
		if errors.Is(err, errPublic) != guard {
			t.Errorf("guard %v: %v", guard, err)
		}
	}
	// An edited inventory names a public host: nothing is sent and the report says why.
	svc := &Service{Target: "203.0.113.7:8000"}
	newProber(300*time.Millisecond, nil).inspect(context.Background(), svc)
	if svc.Error != errPublic.Error() || svc.Access != "" {
		t.Errorf("%+v", svc)
	}
	typed := &Service{Target: "203.0.113.7:8000", URL: "http://203.0.113.7:8000", typed: true}
	newProber(300*time.Millisecond, nil).inspect(context.Background(), typed)
	if typed.Error == errPublic.Error() || typed.Access != accessNoResponse {
		t.Errorf("a URL typed by the user must not need -allow-public: %+v", typed)
	}
}

func TestTimeLimitOfOneService(t *testing.T) {
	list := func(n int) string {
		var items []string
		for i := range n {
			items = append(items, fmt.Sprintf(`{"name":"c%04d"}`, i))
		}
		return `{"result":{"collections":[` + strings.Join(items, ",") + `]}}`
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/":
			w.Write([]byte(`{"title":"qdrant","version":"1"}`))
		case "/collections":
			w.Write([]byte(list(1000)))
		default:
			time.Sleep(20 * time.Millisecond)
			w.Write([]byte(`{"result":{"config":{"params":{"vectors":{"size":3,"distance":"Dot"}}}}}`))
		}
	}))
	defer srv.Close()
	u, _ := url.Parse(srv.URL)
	inspect := func(svc *Service, limit time.Duration) time.Duration {
		p := newProber(5*time.Second, nil)
		p.limit = limit
		start := time.Now()
		p.inspect(context.Background(), svc)
		return time.Since(start)
	}
	svc := &Service{Target: endpoint(u)}
	if took := inspect(svc, 400*time.Millisecond); took > 3*time.Second {
		t.Errorf("took %s", took)
	}
	if svc.Product != "Qdrant" || len(svc.Resources["collections"]) != 1000 || svc.coverage("collections") != statusIncomplete {
		t.Errorf("%s %d %v", svc.Product, len(svc.Resources["collections"]), svc.Coverage)
	}
	// Every answer takes long: the service is reported as not answering, not as something new.
	slow := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		time.Sleep(150 * time.Millisecond)
		w.WriteHeader(404)
	}))
	defer slow.Close()
	u, _ = url.Parse(slow.URL)
	svc = &Service{Target: endpoint(u)}
	if took := inspect(svc, 500*time.Millisecond); took > 3*time.Second || svc.Access != accessNoResponse || svc.Error != errTimeLimit.Error() {
		t.Errorf("took %s: %q %q", took, svc.Access, svc.Error)
	}
}

func TestArtifactRequestsAreBounded(t *testing.T) {
	var lists atomic.Int64
	handler := func(runs, folders int) http.HandlerFunc {
		return func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.URL.Path == "/":
				w.Write([]byte("<title>MLflow</title>"))
			case strings.HasSuffix(r.URL.Path, "experiments/get"):
				w.Write([]byte(`{"experiment":{"artifact_location":"x"}}`))
			case strings.HasSuffix(r.URL.Path, "model-versions/search"):
				var rows []string
				for i := range runs {
					rows = append(rows, fmt.Sprintf(`{"name":"m","version":"%d","run_id":"r%03d"}`, i, i))
				}
				w.Write([]byte(`{"model_versions":[` + strings.Join(rows, ",") + `]}`))
			case strings.HasSuffix(r.URL.Path, "artifacts/list"):
				lists.Add(1)
				rows := []string{fmt.Sprintf(`{"path":"%s/model.pkl","is_dir":false}`, r.URL.Query().Get("path"))}
				for i := range folders {
					rows = append(rows, fmt.Sprintf(`{"path":"%s/d%d","is_dir":true}`, r.URL.Query().Get("path"), i))
				}
				w.Write([]byte(`{"files":[` + strings.Join(rows, ",") + `]}`))
			default:
				w.Write([]byte(`{}`))
			}
		}
	}
	for _, tc := range []struct{ runs, folders, most, runsSeen int }{
		{1, 15, maxFoldersPerRun, 1}, // one run full of checkpoints
		{3, 15, 3 * maxFoldersPerRun, 3},
		{150, 15, maxArtifactFolders + maxFoldersPerRun, maxArtifactFolders / maxFoldersPerRun},
	} {
		srv := httptest.NewServer(handler(tc.runs, tc.folders))
		lists.Store(0)
		svc := inspectURL(t, srv.URL, nil)
		srv.Close()
		runs := map[any]bool{}
		for _, a := range svc.Resources["artifacts"] {
			runs[a.Attributes["run_id"]] = true
		}
		if n := int(lists.Load()); n > tc.most || len(runs) < tc.runsSeen || svc.coverage("artifacts") != statusLimited {
			t.Errorf("%+v: %d requests, %d runs, %v", tc, n, len(runs), svc.Coverage)
		}
	}
	// A normal run is read in full.
	srv := httptest.NewServer(handler(2, 0))
	defer srv.Close()
	svc := inspectURL(t, srv.URL, nil)
	if len(svc.Resources["artifacts"]) != 2 || svc.coverage("artifacts") != statusOK {
		t.Errorf("%v %v", svc.Resources["artifacts"], svc.Coverage)
	}
}

// A run whose storage is gone must not hide the artifacts of the others.
func TestArtifactFailures(t *testing.T) {
	base := func() fake {
		return fake{
			"GET /": {body: "<title>MLflow</title>"}, "GET /api/2.0/mlflow/experiments/get?experiment_id=0": {body: `{"experiment":{"artifact_location":"x"}}`},
			"GET /api/2.0/mlflow/model-versions/search?max_results=1000": {body: `{"model_versions":[{"name":"m","version":"1","run_id":"a"},{"name":"m","version":"2","run_id":"b"}]}`},
		}
	}
	good := reply{body: `{"files":[{"path":"m.onnx","is_dir":false}]}`}
	for _, tc := range []struct {
		name   string
		first  reply
		second reply
		status string
		want   int
	}{
		{"both", good, good, statusOK, 2},
		{"first fails", reply{status: 500}, good, statusIncomplete, 1},
		{"second fails", good, reply{status: 500}, statusIncomplete, 1},
		{"first is gone", reply{status: 404}, good, statusLimited, 1},
		{"both fail", reply{status: 500}, reply{status: 500}, statusError, 0},
		{"none exist", reply{status: 404}, reply{status: 404}, statusUnsupported, 0},
		{"denied", reply{status: 403}, good, statusAuth, 0},
	} {
		f := base()
		f["GET /api/2.0/mlflow/artifacts/list?run_id=a"], f["GET /api/2.0/mlflow/artifacts/list?run_id=b"] = tc.first, tc.second
		svc, _ := scan(t, f, nil)
		if svc.coverage("artifacts") != tc.status || len(svc.Resources["artifacts"]) != tc.want {
			t.Errorf("%s: %s %d", tc.name, svc.coverage("artifacts"), len(svc.Resources["artifacts"]))
		}
	}
}

func TestRequestBudget(t *testing.T) {
	var n atomic.Int64
	var metrics strings.Builder
	for i := range maxRequests {
		fmt.Fprintf(&metrics, ":tensorflow:serving:request_count{model_name=\"m%d\"} 1\n", i)
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n.Add(1)
		switch r.URL.Path {
		case "/v1/models":
			w.WriteHeader(400)
			w.Write([]byte(`{"error":"Missing model name in request."}`))
		case "/monitoring/prometheus/metrics":
			w.Write([]byte(metrics.String()))
		case "/":
			w.WriteHeader(404)
		default:
			w.Write([]byte(`{"model_version_status":[{"version":"1","state":"AVAILABLE"}]}`))
		}
	}))
	defer srv.Close()
	svc := inspectURL(t, srv.URL, nil)
	if got := n.Load(); got > maxRequests+5 || svc.Product != "TensorFlow Serving" {
		t.Errorf("%d requests, %s", got, svc.Product)
	}
}

func TestResourceLimit(t *testing.T) {
	svc := &Service{Coverage: []Coverage{{Kind: "models", Status: statusOK}}}
	items := make([]Resource, maxItems+500)
	for n := range items {
		items[n].Name = fmt.Sprintf("m%06d", n)
	}
	svc.add("models", items[:maxItems]...)
	if svc.coverage("models") != statusOK {
		t.Errorf("exactly the limit: %v", svc.Coverage)
	}
	svc.add("models", items...)
	if len(svc.Resources["models"]) != maxItems || svc.coverage("models") != statusLimited {
		t.Errorf("%d %v", len(svc.Resources["models"]), svc.Coverage)
	}
}

func TestCommandLine(t *testing.T) {
	run := cli(t)
	dir := t.TempDir()
	file := func(name string) string { return filepath.Join(dir, name) }
	var models atomic.Value // read by the server while the test changes it
	models.Store(`{"models":[]}`)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/":
			w.Write([]byte("Ollama is running"))
		case "/api/tags":
			w.Write([]byte(models.Load().(string)))
		default:
			w.Write([]byte(`{}`))
		}
	}))
	defer srv.Close()
	scan := func(args ...string) int {
		code, _, stderr := run(nil, append([]string{"-url", srv.URL}, args...)...)
		if code != 0 && code != 3 && code != 4 {
			t.Log(stderr)
		}
		return code
	}
	if code := scan("-o", file("a.json")); code != 0 {
		t.Errorf("first scan: %d", code)
	}
	if code := scan("-o", file("b.json"), "-baseline", file("a.json")); code != 0 {
		t.Errorf("nothing changed: %d", code)
	}
	models.Store(`{"models":[{"name":"m","capabilities":["completion"],"details":{"context_length":1,"embedding_length":1}}]}`)
	if code := scan("-o", file("b.json"), "-baseline", file("a.json")); code != 3 {
		t.Errorf("a new model: %d", code)
	}
	slow := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		time.Sleep(200 * time.Millisecond)
		w.WriteHeader(404)
	}))
	defer slow.Close()
	start := time.Now()
	_, stdout, _ := run(nil, "-url", slow.URL, "-service-timeout", "500ms")
	if took := time.Since(start); took > 4*time.Second || !strings.Contains(stdout, errTimeLimit.Error()) {
		t.Errorf("-service-timeout: %s", took)
	}
	// Reserved for documentation, so nothing answers; but a typed URL is not refused.
	_, stdout, _ = run(nil, "-url", "http://203.0.113.7:9", "-timeout", "200ms")
	if strings.Contains(stdout, errPublic.Error()) || !strings.Contains(stdout, accessNoResponse) {
		t.Error("a typed public URL was refused: " + stdout)
	}
	models.Store(`oops`)
	if code := scan("-o", file("b.json")); code != 4 {
		t.Errorf("a failed listing: %d", code)
	}
	var code int
	if code, stdout, _ := run(nil, "-version"); code != 0 || strings.TrimSpace(stdout) != "ai-inf-scan "+version {
		t.Errorf("-version: %d %q", code, stdout)
	}
	code, stdout, _ = run(nil, "-url", srv.URL)
	var report Report
	if err := json.Unmarshal([]byte(stdout), &report); err != nil || code != 4 || report.Schema != 3 || report.Tool != "ai-inf-scan "+version || len(report.Services) != 1 {
		t.Errorf("JSON on stdout: %d %v", code, err)
	}
	for _, tc := range []struct {
		want int
		args []string
	}{
		{1, nil},
		{1, []string{"-targets", "8.8.8.8"}},
		{1, []string{"-targets", "127.0.0.1", "-passive"}},
		{1, []string{"-targets", "127.0.0.1", "-scanner", "other"}},
		{1, []string{"-targets", "127.0.0.1", "-ports", "0"}},
		{1, []string{"-url", srv.URL, "-baseline", file("missing.json")}},
		{1, []string{"-url", srv.URL, "-service-timeout", "0s"}},
		{2, []string{"-targets", "10.0.0.256"}},
		{2, []string{"-url", "ftp://x"}},
		{2, []string{"-profile", "all"}},
	} {
		if code, _, _ := run(nil, tc.args...); code != tc.want {
			t.Errorf("%v: exit code %d, want %d", tc.args, code, tc.want)
		}
	}
}
