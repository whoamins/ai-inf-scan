package main

import (
	"bytes"
	"context"
	"crypto/tls"
	"encoding/json"
	"errors"
	"net"
	"net/http"
	"net/http/httptest"
	"net/netip"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"
)

func TestParseScope(t *testing.T) {
	var scope []netip.Prefix
	var hostnames []string
	if err := parseScope("10.0.0.5, GPU01.corp,10.20.0.7/24,localhost,fd00::1,node_1.k8s", &scope, &hostnames); err != nil {
		t.Fatal(err)
	}
	if len(scope) != 3 || scope[1].String() != "10.20.0.0/24" || !reflect.DeepEqual(hostnames, []string{"gpu01.corp", "localhost", "node_1.k8s"}) {
		t.Errorf("%v %v", scope, hostnames)
	}
	for _, bad := range []string{"", "10.0.0.256", "10.20.0.0.24", "10.0.0.0/33", "a b", "-x", "x-", "http://x", "x:80", "a..b", "x/y", "имя.corp", strings.Repeat("a", 64)} {
		if err := parseScope(bad, &scope, &hostnames); err == nil {
			t.Errorf("accepted %q", bad)
		}
	}
}

func TestResolve(t *testing.T) {
	dns := map[string][]string{"a.corp": {"10.0.0.1", "::ffff:10.0.0.2"}, "b.corp": {"10.0.0.1"}, "zone.corp": {"fe80::1%eth0"}}
	find := func(_ context.Context, _, name string) ([]netip.Addr, error) {
		var out []netip.Addr
		for _, a := range dns[name] {
			out = append(out, netip.MustParseAddr(a))
		}
		if out == nil {
			return nil, errors.New("no such host")
		}
		return out, nil
	}
	got, err := resolve(context.Background(), find, []string{"a.corp", "b.corp", "a.corp"})
	want := map[netip.Addr][]string{netip.MustParseAddr("10.0.0.1"): {"a.corp", "b.corp"}, netip.MustParseAddr("10.0.0.2"): {"a.corp"}}
	if err != nil || !reflect.DeepEqual(got, want) {
		t.Errorf("%v %v", got, err)
	}
	for _, name := range []string{"missing.corp", "zone.corp"} {
		if _, err := resolve(context.Background(), find, []string{"a.corp", name}); err == nil || !strings.Contains(err.Error(), name) {
			t.Errorf("%s: %v", name, err)
		}
	}
}

func TestAttachNames(t *testing.T) {
	i := Inventory{}
	i.port("10.0.0.1", 5000, "http")
	i.port("10.0.0.2", 443, "")
	i.port("10.0.0.3", 8000, "")
	attachNames(i, map[netip.Addr][]string{
		netip.MustParseAddr("10.0.0.1"): {"gpu01.corp"},
		netip.MustParseAddr("10.0.0.2"): {"mlflow.corp", "jupyter.corp"},
	})
	if s := i["10.0.0.1:5000"]; s.Hostname != "gpu01.corp" || s.authority() != "gpu01.corp:5000" || s.pin() != "10.0.0.1:5000" {
		t.Errorf("%+v", s)
	}
	if s := i["10.0.0.2:443"]; s.Hostname != "" || s.pin() != "" {
		t.Errorf("%+v", s)
	}
	for _, name := range []string{"mlflow.corp:443", "jupyter.corp:443"} {
		if s := i[name]; s == nil || s.pin() != "10.0.0.2:443" || s.authority() != name || s.Candidate != "Kubeflow" {
			t.Errorf("%s: %+v", name, s)
		}
	}
	if len(i) != 5 || i["10.0.0.3:8000"].Hostname != "" {
		t.Errorf("%v", i)
	}
}

// Two services behind one address are told apart by the host name in the request.
func TestVirtualHosts(t *testing.T) {
	var mu sync.Mutex
	seen := map[string]bool{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		seen[r.Host] = true
		mu.Unlock()
		switch {
		case strings.HasPrefix(r.Host, "ollama.invalid:") && r.URL.Path == "/":
			w.Write([]byte("Ollama is running"))
		case strings.HasPrefix(r.Host, "qdrant.invalid:") && r.URL.Path == "/":
			w.Write([]byte(`{"title":"qdrant","version":"1"}`))
		default:
			w.WriteHeader(404)
		}
	}))
	defer srv.Close()
	address := srv.Listener.Addr().String()
	_, port, _ := net.SplitHostPort(address)
	// The names do not resolve: the scanned address is used, not DNS.
	single := &Service{Target: address, Hostname: "ollama.invalid"}
	extra := &Service{Target: "qdrant.invalid:" + port, Hostname: "qdrant.invalid", Address: address}
	plain := &Service{Target: address}
	p := newProber(time.Second, nil)
	for _, s := range []*Service{single, extra, plain} {
		p.inspect(context.Background(), s)
	}
	if single.Product != "Ollama" || extra.Product != "Qdrant" || plain.Product != "" || single.URL != "http://ollama.invalid:"+port {
		t.Errorf("%q %q %q %q", single.Product, extra.Product, plain.Product, single.URL)
	}
	if !seen[address] || len(seen) != 3 {
		t.Errorf("host names seen: %v", seen)
	}
}

// One name with two addresses: a pooled connection must not mix them up.
func TestOneNameTwoAddresses(t *testing.T) {
	serve := func(address, body string) string {
		l, err := net.Listen("tcp", address)
		if err != nil {
			t.Skip("no second loopback address: ", err)
		}
		srv := &http.Server{Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/" {
				w.Write([]byte(body))
				return
			}
			w.WriteHeader(404)
		})}
		go srv.Serve(l)
		t.Cleanup(func() { srv.Close() })
		return l.Addr().String()
	}
	first := serve("127.0.0.1:0", "Ollama is running")
	_, port, _ := net.SplitHostPort(first)
	second := serve("127.0.0.2:"+port, `{"title":"qdrant","version":"1"}`)
	p := newProber(time.Second, nil)
	a, b := &Service{Target: first, Hostname: "node.invalid"}, &Service{Target: second, Hostname: "node.invalid"}
	p.inspect(context.Background(), a)
	p.inspect(context.Background(), b)
	if a.Product != "Ollama" || b.Product != "Qdrant" {
		t.Errorf("%q %q", a.Product, b.Product)
	}
}

func TestHostnameInTLS(t *testing.T) {
	var mu sync.Mutex
	var name string
	srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.Write([]byte("Ollama is running")) }))
	srv.TLS = &tls.Config{GetConfigForClient: func(h *tls.ClientHelloInfo) (*tls.Config, error) {
		mu.Lock()
		defer mu.Unlock()
		name = h.ServerName
		return nil, nil
	}}
	srv.StartTLS()
	defer srv.Close()
	svc := &Service{Target: srv.Listener.Addr().String(), Hostname: "models.invalid", Banner: "ssl/http"}
	newProber(time.Second, nil).inspect(context.Background(), svc)
	mu.Lock()
	defer mu.Unlock()
	if svc.Product != "Ollama" || name != "models.invalid" {
		t.Errorf("%q %q", svc.Product, name)
	}
}

func TestHostnameInGRPC(t *testing.T) {
	target := grpcServer(t, []string{"qdrant.Collections"}, nil, "12")
	_, port, _ := net.SplitHostPort(target)
	svc := &Service{Target: target, Hostname: "vectors.invalid"}
	newProber(2*time.Second, nil).inspect(context.Background(), svc)
	if svc.Product != "Qdrant gRPC" || svc.URL != "grpc://vectors.invalid:"+port {
		t.Errorf("%q %q", svc.Product, svc.URL)
	}
}

func TestCredentialForHostname(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.URL.Path == "/":
			w.Write([]byte(`{"title":"qdrant","version":"1"}`))
		case r.Header.Get("Api-Key") == "k":
			w.Write([]byte(`{"result":{"collections":[]}}`))
		default:
			w.WriteHeader(401)
		}
	}))
	defer srv.Close()
	address := srv.Listener.Addr().String()
	_, port, _ := net.SplitHostPort(address)
	credentials := map[string]*credential{"db.invalid:" + port: {Type: "header", Header: "api-key", secret: "k"}}
	named, other := &Service{Target: address, Hostname: "db.invalid"}, &Service{Target: address, Hostname: "else.invalid"}
	p := newProber(time.Second, credentials)
	p.inspect(context.Background(), named)
	p.inspect(context.Background(), other)
	if named.Access != accessCredentials || other.Access != accessAuth {
		t.Errorf("%q %q", named.Access, other.Access)
	}
}

func TestNamedPublicAddressIsNotContacted(t *testing.T) {
	svc := &Service{Target: "x.corp:8000", Hostname: "x.corp", Address: "203.0.113.7:8000"}
	inspectAll(context.Background(), newProber(200*time.Millisecond, nil), []*Service{svc}, 1)
	if !strings.Contains(svc.Error, "-allow-public") {
		t.Errorf("%+v", svc)
	}
}

func TestCoversNames(t *testing.T) {
	scan := Scan{Discovery: "builtin", Targets: []string{"10.0.0.2/32"}, Hostnames: []string{"a.corp", "b.corp"}, Ports: []int{443}}
	for _, tc := range []struct {
		s    Service
		want bool
	}{
		{Service{Target: "10.0.0.2:443"}, true},
		{Service{Target: "10.0.0.2:80"}, false},
		{Service{Target: "a.corp:443", Hostname: "a.corp", Address: "10.0.0.2:443"}, true},
		{Service{Target: "a.corp:80", Hostname: "a.corp", Address: "10.0.0.2:80"}, false},
		{Service{Target: "c.corp:443", Hostname: "c.corp", Address: "10.0.0.2:443"}, false},
		{Service{Target: "a.corp:443/mlflow"}, false}, // came from -url
	} {
		if got := scan.covers(&tc.s); got != tc.want {
			t.Errorf("%+v: %v", tc.s, got)
		}
	}
	deep := Scan{Targets: []string{"10.0.0.0/24"}, PortRanges: "80,8000-9000"}
	for port, want := range map[string]bool{"80": true, "8500": true, "81": false, "9001": false} {
		if got := deep.covers(&Service{Target: "10.0.0.2:" + port}); got != want {
			t.Errorf("port %s: %v", port, got)
		}
	}
}

func TestPorts(t *testing.T) {
	for extra, want := range map[string]int{"": len(ports), "11434,8005": len(ports) + 1, "1-65535": 65535} {
		if got, err := scanPorts(extra); err != nil || len(got) != want {
			t.Errorf("%q: %d %v", extra, len(got), err)
		}
	}
	for text, numbers := range map[string][]int{"": nil, "80": {80}, "80-81": {80, 81}, "80,443,8000-8002,9000": {80, 443, 8000, 8001, 8002, 9000}} {
		if got := portRanges(numbers); got != text {
			t.Errorf("%v: %q", numbers, got)
		}
	}
	all, _ := scanPorts("1-65535")
	if got := portRanges(all); got != "1-65535" {
		t.Error(got)
	}
}

// Windows limits a command line to 32767 characters.
func TestNmapArguments(t *testing.T) {
	ai, _ := scanPorts("")
	all, _ := scanPorts("1-65535")
	few := strings.Join(nmapArgs(ai, false, []string{"10.0.0.0/24"}), " ")
	many := strings.Join(nmapArgs(all, true, []string{"fd00::1"}), " ")
	if !strings.Contains(few, " -PS") || strings.Contains(few, "-Pn") || !strings.HasSuffix(few, "-oX - 10.0.0.0/24") {
		t.Error(few)
	}
	if strings.Contains(many, "-PS") || !strings.Contains(many, " -Pn -p 1-65535 ") || !strings.HasSuffix(many, "-6 fd00::1") {
		t.Error(many)
	}
	// The worst case: no two ports are adjacent.
	var odd []int
	for p := 1; p < 8000; p += 2 {
		odd = append(odd, p)
	}
	if got := len(strings.Join(nmapArgs(odd, false, nil), " ")); got > 32767 {
		t.Errorf("%d characters", got)
	}
}

func TestReportCollapsesSilentPorts(t *testing.T) {
	services := []*Service{
		{Target: "10.0.0.1:135", Error: "no HTTP or gRPC response: EOF"},
		{Target: "10.0.0.1:445", Error: "no HTTP or gRPC response: EOF"},
		{Target: "10.0.0.1:8000", Candidate: "Chroma", Error: "no HTTP or gRPC response: EOF"},
		{Target: "10.0.0.1:9999", Error: "no HTTP or gRPC response: timeout", Access: accessNoResponse},
		{Target: "10.0.0.1:8081", Server: "nginx", Hostname: "web.corp"},
	}
	var out bytes.Buffer
	printReport(&out, &Report{Summary: summarize(services), Services: services})
	text := out.String()
	for _, want := range []string{"10.0.0.1:8000", "10.0.0.1:9999", "10.0.0.1:8081 (web.corp)", "and 2 other open ports"} {
		if !strings.Contains(text, want) {
			t.Errorf("no %q in\n%s", want, text)
		}
	}
	if strings.Contains(text, ":135") || strings.Contains(text, ":445") {
		t.Error(text)
	}
	data, _ := json.Marshal(Report{Services: services})
	if !bytes.Contains(data, []byte("10.0.0.1:135")) {
		t.Error("collapsed ports must stay in the JSON")
	}
}
