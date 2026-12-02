package main

import (
	"bytes"
	"context"
	"crypto/tls"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/netip"
	"os"
	"regexp"
	"strings"
	"syscall"
	"time"
)

const (
	maxBody     = 8 << 20
	maxFailures = 3
	maxRequests = 5000 // to one service
)

var userAgent = "ai-inf-scan/" + version + " (read-only AI inventory)"

var errTimeLimit = errors.New("time limit of this service reached (-service-timeout)")

// readOnlyPOST is the complete list of endpoints the tool may call with POST. Each
// one is a search or describe call that its API only offers as POST. Everything
// else is GET: the tool never runs inference, writes, loads or deletes anything.
var readOnlyPOST = map[string]bool{
	"/api/show":                            true,
	"/api/2.0/mlflow/experiments/search":   true,
	"/api/2.0/mlflow/runs/search":          true,
	"/api/2.0/mlflow/logged-models/search": true,
	"/v2/repository/index":                 true,
	"/v2/vectordb/databases/list":          true,
	"/v2/vectordb/collections/list":        true,
	"/v2/vectordb/collections/describe":    true,
	"/v2/vectordb/collections/get_stats":   true,
	"/v1/graphql":                          true, // restricted to countQuery below
}

// countQuery is the only GraphQL document that may be sent: object counts of Weaviate
// classes. Class names come from the server, so they are checked as well.
var countQuery = regexp.MustCompile(`^\{Aggregate\{([A-Z][0-9A-Za-z_]*\{meta\{count\}\})+\}\}$`)

// credential belongs to exactly one target and is never sent anywhere else.
// Secrets come from environment variables, so auth.json itself holds none.
type credential struct {
	Target      string `json:"target"`
	Type        string `json:"type"`
	Header      string `json:"header"`
	UsernameEnv string `json:"username_env"`
	PasswordEnv string `json:"password_env"`
	ValueEnv    string `json:"value_env"`
	InsecureTLS bool   `json:"insecure_tls"`

	user, secret string
}

func loadCredentials(name string) (map[string]*credential, error) {
	out := map[string]*credential{}
	if name == "" {
		return out, nil
	}
	data, err := os.ReadFile(name)
	if err != nil {
		return nil, err
	}
	var list []*credential
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&list); err != nil {
		return nil, fmt.Errorf("%s: %w", name, err)
	}
	env := func(c *credential, variable string) (string, error) {
		value := os.Getenv(variable)
		if variable == "" || value == "" {
			return "", fmt.Errorf("%s: %s: environment variable %q is not set", name, c.Target, variable)
		}
		return value, nil
	}
	for _, c := range list {
		if c.Target == "" || out[c.Target] != nil {
			return nil, fmt.Errorf("%s: empty or repeated target %q", name, c.Target)
		}
		switch c.Type {
		case "basic":
			if c.user, err = env(c, c.UsernameEnv); err != nil {
				return nil, err
			}
			c.secret, err = env(c, c.PasswordEnv)
		case "bearer":
			c.secret, err = env(c, c.ValueEnv)
		case "header":
			if c.Header == "" {
				return nil, fmt.Errorf("%s: %s: header is empty", name, c.Target)
			}
			c.secret, err = env(c, c.ValueEnv)
		default:
			return nil, fmt.Errorf("%s: %s: type must be basic, bearer or header", name, c.Target)
		}
		if err != nil {
			return nil, err
		}
		out[c.Target] = c
	}
	return out, nil
}

func (c *credential) apply(r *http.Request) {
	switch c.Type {
	case "basic":
		r.SetBasicAuth(c.user, c.secret)
	case "bearer":
		r.Header.Set("Authorization", "Bearer "+c.secret)
	case "header":
		r.Header.Set(c.Header, c.secret)
	}
}

var errPublic = errors.New("public address, not contacted without -allow-public")

// dialer connects to pin instead of the address in the URL, unless pin is empty. With
// guard it refuses a public address at the moment of connecting, whatever name or
// file it came from.
func dialer(timeout time.Duration, pin string, guard bool) func(context.Context, string, string) (net.Conn, error) {
	d := &net.Dialer{Timeout: timeout}
	if guard {
		d.Control = func(_, address string, _ syscall.RawConn) error {
			if a, err := netip.ParseAddrPort(address); err != nil || !internal(a.Addr()) {
				return errPublic
			}
			return nil
		}
	}
	return func(ctx context.Context, network, address string) (net.Conn, error) {
		if pin != "" {
			address = pin
		}
		return d.DialContext(ctx, network, address)
	}
}

func newClient(timeout time.Duration, insecure bool, pin string, guard bool) *http.Client {
	return &http.Client{
		Timeout:       timeout,
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
		Transport: &http.Transport{
			// Internal addresses must not be sent through a proxy from the environment.
			Proxy:               nil,
			DialContext:         dialer(timeout, pin, guard),
			TLSClientConfig:     &tls.Config{InsecureSkipVerify: insecure},
			TLSHandshakeTimeout: timeout,
			MaxIdleConnsPerHost: 1,
			IdleConnTimeout:     10 * time.Second,
		},
	}
}

type prober struct {
	timeout     time.Duration
	limit       time.Duration // for one service
	public      bool          // public addresses are allowed
	anonymous   *http.Client  // identification by IP address, so certificates are not verified
	verified    *http.Client  // sends credentials
	credentials map[string]*credential
}

func newProber(timeout time.Duration, credentials map[string]*credential) *prober {
	return &prober{
		timeout: timeout, credentials: credentials, limit: 2 * time.Minute,
		anonymous: newClient(timeout, true, "", true), verified: newClient(timeout, false, "", true),
	}
}

func (p *prober) allowPublic() {
	p.public = true
	p.anonymous, p.verified = newClient(p.timeout, true, "", false), newClient(p.timeout, false, "", false)
}

func (p *prober) guards(svc *Service) bool { return !p.public && !svc.typed }

type response struct {
	path      string
	status    int
	header    http.Header
	body      []byte
	truncated bool
	withCreds bool
	err       error
	parsed    any
	decoded   bool
}

func (r *response) ok() bool { return r.err == nil && r.status >= 200 && r.status < 300 }
func (r *response) denied() bool {
	return r.err == nil && (r.status == 401 || r.status == 403 || r.status == 400 && torchServeError(r) == "InvalidKeyException")
}
func (r *response) bare() string { return strings.SplitN(r.path, "?", 2)[0] }
func (r *response) text() string { return strings.TrimSpace(string(r.body)) }

// json returns the decoded body, or nil when it is not complete JSON.
func (r *response) json() any {
	if !r.decoded {
		r.decoded = true
		if r.err != nil || r.truncated || json.Unmarshal(r.body, &r.parsed) != nil {
			r.parsed = nil
		}
	}
	return r.parsed
}

func (r *response) get(key string) any { return dig(r.json(), key) }

type session struct {
	ctx      context.Context
	p        *prober
	svc      *Service
	base     string
	cred     *credential
	anon     *http.Client
	authed   *http.Client
	cache    map[string]*response
	frozen   bool // collection started: reuse what identification read, cache nothing new
	failures int
	requests int

	anonymousRead, credentialRead, refused bool
}

func (p *prober) session(ctx context.Context, svc *Service, base string) *session {
	s := &session{ctx: ctx, p: p, svc: svc, base: base, cache: map[string]*response{}, cred: p.credentials[svc.Target], anon: p.anonymous}
	verified := p.verified
	if pin := svc.pin(); pin != "" || svc.typed {
		// Connections are pooled by name, and one name can have several addresses.
		s.anon, verified = newClient(p.timeout, true, pin, p.guards(svc)), newClient(p.timeout, false, pin, p.guards(svc))
	}
	// A host name is only set when this run has resolved it to the address.
	if s.cred == nil && svc.Hostname != "" {
		s.cred = p.credentials[svc.authority()]
	}
	if s.cred != nil {
		s.authed = verified
		if s.cred.InsecureTLS {
			s.authed = s.anon
		}
	}
	return s
}

func (s *session) get(path string) *response { return s.do(http.MethodGet, path, nil) }

// query sends one of the allow-listed read-only POST requests.
func (s *session) query(path string, payload any) *response {
	return s.do(http.MethodPost, path, payload)
}

func (s *session) do(method, path string, payload any) *response {
	if method != http.MethodGet && (method != http.MethodPost || !readOnlyPOST[path]) {
		return &response{path: path, err: fmt.Errorf("refused: %s %s is not read-only", method, path)}
	}
	if path == "/v1/graphql" && method == http.MethodPost && !countQuery.MatchString(str(dig(payload, "query"))) {
		return &response{path: path, err: errors.New("refused: not an object count query")}
	}
	var body []byte
	if payload != nil {
		body, _ = json.Marshal(payload)
	}
	key := method + " " + path + " " + string(body)
	if r := s.cache[key]; r != nil {
		return r
	}
	switch {
	case s.ctx.Err() != nil:
		return &response{path: path, err: errTimeLimit}
	case s.requests >= maxRequests:
		return &response{path: path, err: errors.New("request limit of this service reached")}
	case s.failures >= maxFailures:
		return &response{path: path, err: errors.New("service stopped responding")}
	}
	s.requests++
	r := s.send(s.anon, method, path, body, nil)
	if r.denied() && s.cred != nil {
		if a := s.send(s.authed, method, path, body, s.cred); a.err == nil {
			a.withCreds = true
			r = a
		}
	}
	if r.err != nil && s.ctx.Err() != nil {
		r.err = errTimeLimit
	}
	if r.err != nil {
		s.failures++
	} else {
		s.failures = 0
	}
	if !s.frozen {
		s.cache[key] = r
	}
	return r
}

func (s *session) send(client *http.Client, method, path string, body []byte, cred *credential) *response {
	r := &response{path: path}
	req, err := http.NewRequestWithContext(s.ctx, method, s.base+path, bytes.NewReader(body))
	if err != nil {
		r.err = err
		return r
	}
	req.Header.Set("User-Agent", userAgent)
	req.Header.Set("Accept", "application/json, text/plain;q=0.9, */*;q=0.5")
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	if cred != nil {
		cred.apply(req)
	}
	resp, err := client.Do(req)
	if err != nil {
		r.err = err
		return r
	}
	defer resp.Body.Close()
	r.status, r.header = resp.StatusCode, resp.Header
	if resp.TLS != nil && len(resp.TLS.PeerCertificates) > 0 {
		s.svc.Certificate = certificate(resp.TLS.PeerCertificates[0])
	}
	r.body, err = io.ReadAll(io.LimitReader(resp.Body, maxBody+1))
	if err != nil {
		r.err = fmt.Errorf("incomplete response: %w", err)
	}
	if len(r.body) > maxBody {
		r.body, r.truncated = r.body[:maxBody], true
	}
	return r
}

// problem is a short error text without the URL that net/http puts in front.
func problem(err error) string {
	var dial *net.OpError
	var timeout net.Error
	switch {
	case errors.Is(err, errPublic):
		return errPublic.Error()
	case errors.As(err, &timeout) && timeout.Timeout():
		return "timeout"
	case errors.As(err, &dial) && dial.Op == "dial":
		return "connection failed"
	}
	for {
		next := errors.Unwrap(err)
		if next == nil {
			return clean(err.Error(), 160)
		}
		err = next
	}
}

func unreachable(err error) bool {
	var dial *net.OpError
	return errors.As(err, &dial) && dial.Op == "dial"
}

var wantsTLS = regexp.MustCompile(`(?i)https|ssl|tls`)

// connect picks the scheme that answers. It returns nil when neither speaks HTTP.
func (p *prober) connect(ctx context.Context, svc *Service) (*session, error) {
	if svc.URL != "" {
		s := p.session(ctx, svc, strings.TrimRight(svc.URL, "/"))
		return s, s.get("/").err
	}
	schemes := []string{"http", "https"}
	banner := strings.ToLower(svc.Banner)
	if strings.HasPrefix(banner, "ssl/") || strings.HasPrefix(banner, "https") || strings.HasSuffix(svc.Target, ":443") {
		schemes = []string{"https", "http"}
	}
	var fallback *session
	var failure error
	for _, scheme := range schemes {
		s := p.session(ctx, svc, scheme+"://"+svc.authority())
		r := s.get("/")
		if r.err != nil {
			failure = r.err
			if unreachable(r.err) {
				return nil, r.err
			}
			continue
		}
		if scheme == "http" && r.status == 400 && wantsTLS.Match(r.body) {
			fallback = s
			continue
		}
		svc.URL = s.base
		return s, nil
	}
	if fallback != nil {
		svc.URL = fallback.base
		return fallback, nil
	}
	return nil, failure
}

var titleTag = regexp.MustCompile(`(?is)<title[^>]*>(.*?)</title>`)

// inspect identifies one service and reads its inventory.
func (p *prober) inspect(ctx context.Context, svc *Service) {
	ctx, cancel := context.WithTimeout(ctx, p.limit)
	defer cancel()
	s, err := p.connect(ctx, svc)
	if unreachable(err) {
		svc.Error = problem(err)
		if !errors.Is(err, errPublic) {
			svc.Access = accessNoResponse
		}
		return
	}
	found := false
	if s != nil && err == nil {
		root := s.get("/")
		svc.Server = clean(root.header.Get("Server"), 80)
		if m := titleTag.FindSubmatch(root.body); m != nil {
			svc.Title = clean(strings.TrimSpace(string(m[1])), 80)
		}
		if product, level := s.identify(); product != nil {
			found = true
			svc.Product, svc.Category, svc.Confidence = product.name, product.category, confidence[level]
			s.frozen = true
			product.collect(s)
		} else if root.denied() {
			s.refused = true
		}
	}
	if !found && (s == nil || err != nil || grpcHint(svc)) {
		found = p.inspectGRPC(ctx, svc)
		if svc.Product == "Milvus" {
			svc.Coverage = append(svc.Coverage, Coverage{"collections", "/v2/vectordb/collections/list", statusUnsupported, "REST API v2 did not answer"})
		}
	}
	if !found && ctx.Err() != nil {
		// Too little is known to tell what it is: not an unidentified service.
		svc.Access, svc.Error = accessNoResponse, errTimeLimit.Error()
		return
	}
	if s != nil && s.access() != "" {
		svc.Access = s.access()
	}
	if !found && (s == nil || err != nil) && len(svc.Matches) == 0 {
		svc.Error = "no HTTP or gRPC response"
		if err != nil {
			svc.Error += ": " + problem(err)
			if problem(err) == "timeout" {
				svc.Access = accessNoResponse
			}
		}
	}
}

func (s *session) access() string {
	switch {
	case s.anonymousRead:
		return accessOpen
	case s.credentialRead:
		return accessCredentials
	case s.refused:
		return accessAuth
	}
	return ""
}

// listing records how completely a listing was read and, on success, its items.
func (s *session) listing(kind string, r *response) ([]Resource, bool) {
	if !s.readable(kind, r) {
		return nil, false
	}
	_, items, ok := parseListing(r.bare(), r.json())
	if !ok {
		s.cover(kind, r.bare(), statusError, "unexpected response format")
		return nil, false
	}
	s.svc.add(kind, items...)
	return items, true
}

func (s *session) readable(kind string, r *response) bool {
	path := r.bare()
	switch {
	case r.err != nil:
		s.cover(kind, path, statusError, problem(r.err))
	case r.denied():
		s.refused = true
		s.cover(kind, path, statusAuth, "")
	case r.status >= 300 && r.status < 400:
		s.cover(kind, path, statusAuth, "redirected")
		s.refused = true
	case r.status == 404 || r.status == 405 || r.status == 501:
		s.cover(kind, path, statusUnsupported, "")
	case !r.ok():
		s.cover(kind, path, statusError, fmt.Sprintf("HTTP %d", r.status))
	case r.truncated:
		s.cover(kind, path, statusError, "response exceeds 8 MiB")
	default:
		if r.withCreds {
			s.credentialRead = true
		} else {
			s.anonymousRead = true
		}
		s.cover(kind, path, statusOK, "")
		s.svc.add(kind)
		return true
	}
	return false
}

func (s *session) cover(kind, path, status, detail string) {
	for n, c := range s.svc.Coverage {
		if c.Kind == kind {
			// A later page or folder must not hide an earlier failure.
			if status != statusOK || c.Status != statusIncomplete && c.Status != statusLimited {
				s.svc.Coverage[n] = Coverage{kind, path, status, detail}
			}
			return
		}
	}
	s.svc.Coverage = append(s.svc.Coverage, Coverage{kind, path, status, detail})
}

// partial downgrades a listing because part of it failed.
func (s *session) partial(kind, detail string) { s.downgrade(kind, statusIncomplete, detail) }

// limited downgrades a listing that is incomplete by design, not by failure.
func (s *session) limited(kind, detail string) { s.downgrade(kind, statusLimited, detail) }

func (s *session) downgrade(kind, status, detail string) { s.svc.downgrade(kind, status, detail) }
