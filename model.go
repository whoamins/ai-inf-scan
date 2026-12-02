package main

import (
	"fmt"
	"net"
	"net/netip"
	"net/url"
	"sort"
	"strconv"
	"strings"
	"time"
)

// Default ports of known products. A port is only a hint about the product:
// every open port is fingerprinted by what it answers.
var ports = map[int]string{
	80: "Kubeflow", 443: "Kubeflow", 1234: "LM Studio", 3000: "Open WebUI / Flowise", 4000: "LiteLLM", 5000: "MLflow",
	6333: "Qdrant", 6334: "Qdrant gRPC", 7997: "Infinity", 8000: "Triton / vLLM / Ray / Chroma", 8001: "Triton gRPC",
	8002: "Triton metrics", 7860: "Gradio / Stable Diffusion WebUI", 8080: "TorchServe / Weaviate / LocalAI", 8081: "TorchServe management",
	8082: "TorchServe metrics", 8265: "Ray", 8500: "TensorFlow Serving gRPC", 8188: "ComfyUI", 8501: "TensorFlow Serving / Streamlit",
	8888: "Jupyter", 8889: "Jupyter", 9000: "MinIO", 9001: "MinIO", 9091: "Milvus metrics", 9931: "llama.cpp", 9997: "Xinference",
	11434: "Ollama", 19530: "Milvus", 50051: "Weaviate gRPC",
}

type Observation struct {
	Path     string   `json:"path"`
	Status   int      `json:"status,omitempty"`
	Evidence []string `json:"evidence,omitempty"`
	Error    string   `json:"error,omitempty"`
}

// Resource is one model, collection, notebook and so on. Attributes describe its
// configuration and are compared between scans; Stats change all the time and are not.
type Resource struct {
	Name       string         `json:"name"`
	ID         string         `json:"id,omitempty"`
	Attributes map[string]any `json:"attributes,omitempty"`
	Stats      map[string]any `json:"stats,omitempty"`
}

func (r Resource) key() string {
	if r.ID != "" {
		return r.ID
	}
	return r.Name
}

const (
	statusOK          = "ok"
	statusLimited     = "limited"    // the API or a limit of this tool allows only part
	statusIncomplete  = "incomplete" // part of it failed
	statusAuth        = "auth_required"
	statusUnsupported = "unsupported"
	statusError       = "error"
)

// Coverage says whether a listing was read in full, so that "no models" can be
// told apart from "could not read the models".
type Coverage struct {
	Kind   string `json:"kind"`
	Path   string `json:"path"`
	Status string `json:"status"`
	Detail string `json:"detail,omitempty"`
}

const (
	accessOpen        = "open"
	accessCredentials = "credentials"
	accessAuth        = "auth_required"
	accessNoResponse  = "no_response" // connection failed or timed out
)

type Service struct {
	Target       string                `json:"target"`
	Hostname     string                `json:"hostname,omitempty"` // sent as the host name
	Address      string                `json:"address,omitempty"`  // connected to, when the target is a name
	URL          string                `json:"url,omitempty"`
	Candidate    string                `json:"port_hint,omitempty"`
	Banner       string                `json:"nmap_service,omitempty"`
	Product      string                `json:"product,omitempty"`
	Version      string                `json:"version,omitempty"`
	Category     string                `json:"category,omitempty"`
	Confidence   string                `json:"confidence,omitempty"`
	Access       string                `json:"access,omitempty"`
	Server       string                `json:"server_header,omitempty"`
	Title        string                `json:"title,omitempty"`
	Error        string                `json:"error,omitempty"`
	Exposures    []Exposure            `json:"exposures,omitempty"`
	Settings     map[string]any        `json:"settings,omitempty"`
	Certificate  *Certificate          `json:"certificate,omitempty"`
	Matches      []string              `json:"matches,omitempty"`
	Resources    map[string][]Resource `json:"resources,omitempty"`
	Coverage     []Coverage            `json:"coverage,omitempty"`
	Observations []Observation         `json:"observations,omitempty"`

	typed bool // its URL was typed by the user, so it may be a public one
}

// authority is host:port as requests name it.
func (s *Service) authority() string {
	if s.Hostname != "" {
		return net.JoinHostPort(s.Hostname, portOf(s.Target))
	}
	return strings.SplitN(s.Target, "/", 2)[0]
}

// pin is the address to connect to for a service that is addressed by name, so that
// it is the one that was scanned whatever the name resolves to next.
func (s *Service) pin() string {
	switch {
	case s.Hostname == "":
		return ""
	case s.Address != "":
		return s.Address
	}
	return s.Target
}

func (s *Service) match(evidence string) {
	for _, old := range s.Matches {
		if old == evidence {
			return
		}
	}
	s.Matches = append(s.Matches, evidence)
}

func (s *Service) downgrade(kind, status, detail string) {
	for n, c := range s.Coverage {
		if c.Kind == kind && (c.Status == statusOK || c.Status == statusLimited) {
			s.Coverage[n].Status = status
			s.Coverage[n].Detail = detail
		}
	}
}

const maxItems = 20000 // of one kind in one service

// add merges resources by key. A later record fills in or replaces fields of an earlier one.
func (s *Service) add(kind string, items ...Resource) {
	if s.Resources == nil {
		s.Resources = map[string][]Resource{}
	}
	merged := s.Resources[kind]
	if merged == nil {
		merged = []Resource{}
	}
	index := make(map[string]int, len(merged))
	for n, r := range merged {
		index[r.key()] = n
	}
	for _, r := range items {
		if r.Name == "" {
			continue
		}
		n, found := index[r.key()]
		if !found && len(merged) >= maxItems {
			s.downgrade(kind, statusLimited, fmt.Sprintf("first %d only", maxItems))
			continue
		}
		if !found {
			index[r.key()] = len(merged)
			merged = append(merged, r)
			continue
		}
		merged[n].Attributes = overlay(merged[n].Attributes, r.Attributes)
		merged[n].Stats = overlay(merged[n].Stats, r.Stats)
	}
	sort.SliceStable(merged, func(a, b int) bool {
		if merged[a].Name != merged[b].Name {
			return merged[a].Name < merged[b].Name
		}
		return merged[a].ID < merged[b].ID
	})
	s.Resources[kind] = merged
}

func overlay(base, top map[string]any) map[string]any {
	if base == nil {
		return top
	}
	for k, v := range top {
		base[k] = v
	}
	return base
}

func (s *Service) coverage(kind string) string {
	for _, c := range s.Coverage {
		if c.Kind == kind {
			return c.Status
		}
	}
	return ""
}

type Inventory map[string]*Service

func (i Inventory) record(key string) *Service {
	if i[key] == nil {
		i[key] = &Service{Target: key}
	}
	return i[key]
}

func (i Inventory) port(host string, p int, banner string) {
	s := i.record(net.JoinHostPort(host, strconv.Itoa(p)))
	s.Candidate = ports[p]
	if banner != "" {
		s.Banner = banner
	}
}

func (i Inventory) sorted() []*Service {
	out := make([]*Service, 0, len(i))
	for _, s := range i {
		sort.Strings(s.Matches)
		out = append(out, s)
	}
	sort.Slice(out, func(a, b int) bool { return lessTarget(out[a].Target, out[b].Target) })
	return out
}

func lessTarget(a, b string) bool {
	x, errX := netip.ParseAddrPort(a)
	y, errY := netip.ParseAddrPort(b)
	if errX == nil && errY == nil {
		return x.Compare(y) < 0
	}
	if (errX == nil) != (errY == nil) {
		return errX == nil
	}
	return a < b
}

type Scan struct {
	StartedAt  time.Time `json:"started_at"`
	FinishedAt time.Time `json:"finished_at"`
	Discovery  string    `json:"discovery"`
	Targets    []string  `json:"targets,omitempty"`
	Hostnames  []string  `json:"hostnames,omitempty"`
	Ports      []int     `json:"ports,omitempty"`
	PortRanges string    `json:"port_ranges,omitempty"` // instead of a long list of ports
	Probed     bool      `json:"probed"`
}

type Summary struct {
	Services     int            `json:"services"`
	Identified   int            `json:"identified"`
	Products     map[string]int `json:"products,omitempty"`
	Access       map[string]int `json:"access,omitempty"`
	Resources    map[string]int `json:"resources,omitempty"`
	Embeddings   int            `json:"embedding_models"`
	Exposures    map[string]int `json:"exposures,omitempty"`
	NotReadable  int            `json:"listings_auth_required"`
	Incomplete   int            `json:"listings_incomplete"`
	Unidentified []string       `json:"unidentified,omitempty"`
}

type Report struct {
	Tool     string     `json:"tool,omitempty"`
	Schema   int        `json:"schema"`
	Scan     Scan       `json:"scan"`
	Summary  Summary    `json:"summary"`
	Changes  *[]Change  `json:"changes,omitempty"`
	Services []*Service `json:"services"`
}

// summarize counts a resource once per host, because products such as Triton
// report the same model on several ports.
func summarize(services []*Service) Summary {
	sum := Summary{Products: map[string]int{}, Access: map[string]int{}, Resources: map[string]int{}, Exposures: map[string]int{}}
	seen := map[string]bool{}
	for _, s := range services {
		sum.Services++
		if s.Product == "" {
			sum.Unidentified = append(sum.Unidentified, s.Target)
		} else {
			sum.Identified++
			sum.Products[s.Product]++
		}
		if s.Access != "" {
			sum.Access[s.Access]++
		}
		for _, e := range s.Exposures {
			sum.Exposures[e.Severity]++
		}
		for _, c := range s.Coverage {
			switch c.Status {
			case statusAuth:
				sum.NotReadable++
			case statusIncomplete, statusError:
				sum.Incomplete++
			}
		}
		for kind, items := range s.Resources {
			for _, r := range items {
				key := hostOf(s.Target) + "\x00" + kind + "\x00" + r.key()
				if seen[key] {
					continue
				}
				seen[key] = true
				sum.Resources[kind]++
				if kind == "models" && r.Attributes["type"] == "embedding" {
					sum.Embeddings++
				}
			}
		}
	}
	return sum
}

func hostOf(target string) string {
	host, _, err := net.SplitHostPort(strings.SplitN(target, "/", 2)[0])
	if err != nil {
		return target
	}
	return host
}

// endpoint is the inventory key of a URL: host:port plus the path prefix, if any.
func endpoint(u *url.URL) string {
	p := u.Port()
	if p == "" {
		p = "80"
		if u.Scheme == "https" {
			p = "443"
		}
	}
	return net.JoinHostPort(strings.ToLower(u.Hostname()), p) + strings.TrimRight(u.EscapedPath(), "/")
}
