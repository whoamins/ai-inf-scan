package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/netip"
	"os"
	"slices"
	"sort"
	"strconv"
)

// Change is one difference from the baseline report.
type Change struct {
	Type   string `json:"type"`
	Target string `json:"target"`
	Kind   string `json:"kind,omitempty"`
	Name   string `json:"name,omitempty"`
	Before string `json:"before,omitempty"`
	After  string `json:"after,omitempty"`
}

// Most urgent first: the order of changes in a report.
var changeOrder = map[string]int{
	"access_opened": 0, "exposure_added": 1, "service_added": 2, "service_removed": 3, "service_unresponsive": 4, "access_changed": 5,
	"product_changed": 6, "version_changed": 7, "resource_added": 8, "resource_removed": 9, "resource_changed": 10, "exposure_removed": 11,
}

// Kernels, sessions, terminals and jobs come and go all day and are not compared.
var transient = map[string]bool{"kernels": true, "sessions": true, "terminals": true, "jobs": true}

func readReport(name string) (*Report, error) {
	data, err := os.ReadFile(name)
	if err != nil {
		return nil, err
	}
	var report Report
	if bytes.HasPrefix(bytes.TrimSpace(data), []byte("[")) {
		// Reports of the first version were a bare list whose resources had another shape.
		var old []struct {
			Target    string `json:"target"`
			Candidate string `json:"port_hint"`
			Banner    string `json:"nmap_service"`
		}
		if err := json.Unmarshal(data, &old); err != nil {
			return nil, fmt.Errorf("%s: %w", name, err)
		}
		for _, s := range old {
			report.Services = append(report.Services, &Service{Target: s.Target, Candidate: s.Candidate, Banner: s.Banner})
		}
		return &report, nil
	}
	if err := json.Unmarshal(data, &report); err != nil {
		return nil, fmt.Errorf("%s: %w", name, err)
	}
	return &report, nil
}

// covers reports whether the new scan would have seen this service if it were still there.
func (s Scan) covers(svc *Service) bool {
	addr, err := netip.ParseAddrPort(svc.Target)
	if err != nil {
		// One of several names of a scanned address. Any other name is a URL that is
		// checked only when it is asked for.
		p, _ := strconv.Atoi(portOf(svc.Target))
		return svc.Address != "" && slices.Contains(s.Hostnames, svc.Hostname) && s.scanned(p)
	}
	if len(s.Targets) == 0 {
		return s.Discovery == "nmap-import"
	}
	inScope := false
	for _, t := range s.Targets {
		if p, err := netip.ParsePrefix(t); err == nil && p.Contains(addr.Addr()) {
			inScope = true
		}
	}
	return inScope && s.scanned(int(addr.Port()))
}

func (s Scan) scanned(port int) bool {
	if len(s.Ports) == 0 && s.PortRanges == "" {
		return true
	}
	found := slices.Contains(s.Ports, port)
	eachRange(s.PortRanges, func(lo, hi int) { found = found || lo <= port && port <= hi })
	return found
}

// compare reports differences. A listing that could not be read in either scan says
// nothing about its resources, so it never shows up as a removal.
func compare(before, after *Report) []Change {
	out := []Change{}
	old := map[string]*Service{}
	for _, s := range before.Services {
		old[s.Target] = s
	}
	current := map[string]bool{}
	for _, s := range after.Services {
		current[s.Target] = true
		prev := old[s.Target]
		if prev == nil {
			out = append(out, Change{Type: "service_added", Target: s.Target, After: label(s)})
			if s.Access == accessOpen {
				out = append(out, Change{Type: "access_opened", Target: s.Target, After: label(s)})
			}
			continue
		}
		if s.Access == accessNoResponse {
			if prev.Access != accessNoResponse {
				out = append(out, Change{Type: "service_unresponsive", Target: s.Target, Before: label(prev), After: s.Error})
			}
			continue // nothing else about it is known
		}
		if prev.Access != s.Access {
			kind := "access_changed"
			if s.Access == accessOpen {
				kind = "access_opened"
			}
			out = append(out, Change{Type: kind, Target: s.Target, Before: prev.Access, After: s.Access})
		}
		if prev.Product != s.Product {
			out = append(out, Change{Type: "product_changed", Target: s.Target, Before: prev.Product, After: s.Product})
			continue
		}
		if prev.Version != s.Version {
			out = append(out, Change{Type: "version_changed", Target: s.Target, Before: prev.Version, After: s.Version})
		}
		out = append(out, compareResources(prev, s)...)
		if before.Schema >= 3 { // older reports have no exposures
			out = append(out, compareExposures(prev, s)...)
		}
	}
	for _, s := range before.Services {
		if !current[s.Target] && after.Scan.covers(s) {
			out = append(out, Change{Type: "service_removed", Target: s.Target, Before: label(s)})
		}
	}
	sort.SliceStable(out, func(a, b int) bool {
		x, y := out[a], out[b]
		switch {
		case x.Type != y.Type:
			return changeOrder[x.Type] < changeOrder[y.Type]
		case x.Target != y.Target:
			return lessTarget(x.Target, y.Target)
		case x.Kind != y.Kind:
			return x.Kind < y.Kind
		}
		return x.Name < y.Name
	})
	return out
}

func label(s *Service) string {
	switch {
	case s.Product == "":
		return "unidentified"
	case s.Version == "":
		return s.Product
	}
	return s.Product + " " + s.Version
}

// source is the coverage entry that a kind of resource depends on. Some kinds are
// derived from another listing.
func source(svc *Service, kind string) string {
	if status := svc.coverage(kind); status != "" {
		return status
	}
	parent := map[string]string{"modules": "collections", "storage": "model_versions"}
	if svc.Product == "Jupyter" && kind == "artifacts" {
		return svc.coverage("notebooks")
	}
	return svc.coverage(parent[kind])
}

func compareResources(prev, s *Service) []Change {
	kinds := map[string]bool{}
	for k := range prev.Resources {
		kinds[k] = true
	}
	for k := range s.Resources {
		kinds[k] = true
	}
	var out []Change
	for kind := range kinds {
		if transient[kind] {
			continue
		}
		was, now := source(prev, kind), source(s, kind)
		before := map[string]Resource{}
		for _, r := range prev.Resources[kind] {
			before[r.key()] = r
		}
		for _, r := range s.Resources[kind] {
			p, found := before[r.key()]
			delete(before, r.key())
			switch {
			case !found && (was == statusOK || was == statusLimited):
				out = append(out, Change{Type: "resource_added", Target: s.Target, Kind: kind, Name: r.Name})
			case found && was == statusOK && now == statusOK:
				if x, y := differing(p.Attributes, r.Attributes); x != y {
					out = append(out, Change{Type: "resource_changed", Target: s.Target, Kind: kind, Name: r.Name, Before: x, After: y})
				}
			}
		}
		if was != "" && now == statusOK {
			for _, r := range before {
				out = append(out, Change{Type: "resource_removed", Target: s.Target, Kind: kind, Name: r.Name})
			}
		}
	}
	return out
}

// differing renders only the attributes that are not equal.
func differing(a, b map[string]any) (string, string) {
	x, y := map[string]any{}, map[string]any{}
	names := map[string]bool{}
	for k := range a {
		names[k] = true
	}
	for k := range b {
		names[k] = true
	}
	for k := range names {
		p, _ := json.Marshal(a[k])
		q, _ := json.Marshal(b[k])
		if bytes.Equal(p, q) {
			continue
		}
		if v, ok := a[k]; ok {
			x[k] = v
		}
		if v, ok := b[k]; ok {
			y[k] = v
		}
	}
	p, _ := json.Marshal(x)
	q, _ := json.Marshal(y)
	return string(p), string(q)
}
