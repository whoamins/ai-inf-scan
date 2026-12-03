// Command ai-inf-scan inventories AI infrastructure: it finds services, identifies
// them by their responses and lists models, collections, notebooks and artifacts.
// It only reads: see readOnlyPOST in probe.go for the complete list of non-GET calls.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/netip"
	"net/url"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"sync"
	"time"
)

// version can be set by the linker: -ldflags "-X main.version=1.2.3".
var version = "0.5.0"

// Exit codes: 0 done, 1 the run failed, 2 wrong flags, 3 changes since the baseline,
// 4 some listings could not be read for technical reasons.
var (
	errChanged    = errors.New("inventory changed since the baseline")
	errIncomplete = errors.New("some listings could not be read in full")
)

// Sample is a previously saved API response, one JSON object per line.
type Sample struct {
	Target  string
	Path    string
	Status  int
	Headers map[string]string
	Body    json.RawMessage
}

func (s Sample) response() *response {
	r := &response{path: s.Path, status: s.Status, header: http.Header{}, body: s.Body}
	for k, v := range s.Headers {
		r.header.Set(k, v)
	}
	var text string
	if json.Unmarshal(s.Body, &text) == nil {
		r.body = []byte(text)
	}
	return r
}

// observe adds a saved response to the inventory.
func observe(i Inventory, s Sample) {
	entry := i.record(s.Target)
	r := s.response()
	p, level, found := recognise(entry, r)
	if p != nil && entry.Product == "" {
		entry.Product, entry.Category, entry.Confidence = p.name, p.category, confidence[level]
	}
	entry.Observations = append(entry.Observations, Observation{Path: r.bare(), Status: r.status, Evidence: found})
	if !r.ok() {
		return
	}
	if kind, items, ok := parseListing(r.bare(), r.json()); ok {
		entry.add(kind, items...)
	}
}

func importSamples(name string, i Inventory, knownOnly bool) error {
	f, err := os.Open(name)
	if err != nil {
		return err
	}
	defer f.Close()
	dec := json.NewDecoder(f)
	for {
		var s Sample
		if err := dec.Decode(&s); err == io.EOF {
			return nil
		} else if err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
		if s.Target == "" || s.Path == "" || s.Status < 100 || s.Status > 599 {
			return fmt.Errorf("%s: invalid observation", name)
		}
		if u, err := url.Parse(s.Target); err == nil && (u.Scheme == "http" || u.Scheme == "https") && u.Hostname() != "" {
			s.Target = endpoint(u)
		}
		if knownOnly && i[s.Target] == nil {
			continue
		}
		observe(i, s)
	}
}

func parseScope(value string, scope *[]netip.Prefix, hostnames *[]string) error {
	for _, item := range strings.Split(value, ",") {
		item = strings.TrimSpace(item)
		if ip, err := netip.ParseAddr(item); err == nil {
			*scope = append(*scope, netip.PrefixFrom(ip, ip.BitLen()))
			continue
		}
		if p, err := netip.ParsePrefix(item); err == nil {
			*scope = append(*scope, p.Masked())
			continue
		}
		if !validHostname(item) {
			return fmt.Errorf("%q is not an address, a CIDR block or a host name", item)
		}
		*hostnames = append(*hostnames, strings.ToLower(item))
	}
	return nil
}

func note(format string, args ...any) { fmt.Fprintf(os.Stderr, format+"\n", args...) }

func run() error {
	nmap := flag.String("nmap", "", "Nmap XML (-oX) or normal text (-oN) report, - for stdin; nothing is rescanned")
	previous := flag.String("inventory", "", "Re-check the services of a previous inventory JSON instead of scanning")
	scanner := flag.String("scanner", "auto", "Port scanner for -targets: auto (Nmap when in PATH), builtin or nmap")
	extra := flag.String("ports", "", "Extra TCP ports to scan, e.g. 8005,8100-8110")
	output := flag.String("o", "", "Write the JSON here and print a readable summary; by default the JSON goes to stdout")
	baseline := flag.String("baseline", "", "Compare with this earlier inventory JSON; exit code 3 when something changed")
	auth := flag.String("auth", "", "JSON file with credentials per target (secrets are read from environment variables)")
	showVersion := flag.Bool("version", false, "Print the version and exit")
	aibom := flag.String("aibom", "", "Also write the inventory as a CycloneDX AI-BOM to this file")
	convert := flag.String("convert", "", "Write the -aibom of a saved inventory JSON instead of scanning")
	passive := flag.Bool("passive", false, "Send nothing to the services; use only the report and saved responses")
	public := flag.Bool("allow-public", false, "Allow addresses outside private, loopback, link-local and shared ranges")
	workers := flag.Int("workers", 16, "Services inspected at the same time")
	timeout := flag.Duration("timeout", 5*time.Second, "Timeout of one request")
	limit := flag.Duration("service-timeout", 2*time.Minute, "Time limit for everything asked of one service")
	dial := flag.Duration("connect-timeout", time.Second, "Timeout of one connection of the built-in scanner")
	var scope []netip.Prefix
	var hostnames []string
	flag.Func("targets", "Addresses, CIDR blocks or host names to scan, or to keep from a supplied report (comma-separated or repeatable)",
		func(value string) error { return parseScope(value, &scope, &hostnames) })
	var urls []*url.URL
	flag.Func("url", "Base URL of a service behind a hostname or path prefix, e.g. https://mlflow.corp (repeatable)", func(value string) error {
		u, err := url.Parse(value)
		if err != nil || u.Hostname() == "" || u.User != nil || u.RawQuery != "" || u.Fragment != "" || (u.Scheme != "http" && u.Scheme != "https") {
			return errors.New("expected http(s)://host[:port][/prefix] without credentials or query")
		}
		urls = append(urls, u)
		return nil
	})
	flag.Parse()
	if *showVersion {
		fmt.Println("ai-inf-scan " + version)
		return nil
	}
	if *convert != "" {
		if *aibom == "" {
			return errors.New("-convert needs -aibom")
		}
		saved, err := readReport(*convert)
		if err != nil {
			return err
		}
		return writeAIBOM(saved, *aibom)
	}

	if len(scope) == 0 && len(hostnames) == 0 && *previous == "" && *nmap == "" && len(urls) == 0 && flag.NArg() == 0 {
		return errors.New("provide -targets, -nmap, -inventory, -url or a saved responses JSONL file")
	}
	if *scanner != "auto" && *scanner != "builtin" && *scanner != "nmap" {
		return errors.New("-scanner must be auto, builtin or nmap")
	}
	if *workers < 1 || *timeout <= 0 || *dial <= 0 || *limit <= 0 {
		return errors.New("-workers, -timeout, -service-timeout and -connect-timeout must be positive")
	}
	numbers, err := scanPorts(*extra)
	if err != nil {
		return err
	}
	credentials, err := loadCredentials(*auth)
	if err != nil {
		return err
	}
	// Read the baseline before scanning: -o may name the same file.
	var before *Report
	if *baseline != "" {
		if before, err = readReport(*baseline); err != nil {
			return err
		}
		if before.Schema == 0 {
			return fmt.Errorf("%s has no resource details to compare with; make a new baseline", *baseline)
		}
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()

	names, err := resolve(ctx, net.DefaultResolver.LookupNetIP, hostnames)
	if err != nil {
		return err
	}
	for a, known := range names {
		if !internal(a) && !*public {
			return fmt.Errorf("%s resolves to %s, which is not internal; add -allow-public if it is yours", known[0], a)
		}
		if !inScope(scope, a) {
			scope = append(scope, netip.PrefixFrom(a, a.BitLen()))
		}
	}
	sort.Slice(scope, func(a, b int) bool { return scope[a].Addr().Less(scope[b].Addr()) })

	report := &Report{Tool: "ai-inf-scan " + version, Schema: 3, Scan: Scan{StartedAt: time.Now().UTC(), Discovery: "none", Probed: !*passive}}
	report.Scan.Hostnames = hostnames
	for _, p := range slices.Compact(slices.Clone(scope)) {
		report.Scan.Targets = append(report.Scan.Targets, p.String())
	}
	i := Inventory{}
	if *previous != "" {
		old, err := readReport(*previous)
		if err != nil {
			return err
		}
		report.Scan.Discovery = "inventory"
		confirmed := map[netip.Addr][]string{}
		if !*passive {
			confirmed = confirmNames(ctx, net.DefaultResolver.LookupNetIP, old)
		}
		fromInventory(i, old, confirmed)
	}
	if *nmap != "" {
		report.Scan.Discovery = "nmap-import"
		f := os.Stdin
		if *nmap != "-" {
			if f, err = os.Open(*nmap); err != nil {
				return err
			}
			defer f.Close()
		}
		if err := readNmap(f, i); err != nil {
			return fmt.Errorf("%s: %w", *nmap, err)
		}
	}
	if len(scope) > 0 && *nmap == "" && *previous == "" {
		if *passive {
			return errors.New("-passive cannot scan -targets; supply -nmap or -inventory")
		}
		for _, p := range scope {
			if !internalPrefix(p) && !*public {
				return fmt.Errorf("%s is not an internal range; add -allow-public if it is yours", p)
			}
		}
		useNmap := *scanner == "nmap"
		if *scanner == "auto" {
			_, err := exec.LookPath("nmap")
			useNmap = err == nil
		}
		report.Scan.Ports = numbers
		if len(numbers) > 256 {
			report.Scan.Ports, report.Scan.PortRanges = nil, portRanges(numbers)
		}
		report.Scan.Discovery = "builtin"
		if useNmap {
			report.Scan.Discovery = "nmap"
		}
		note("scanning %d ports (%s)", len(numbers), report.Scan.Discovery)
		if useNmap {
			err = discoverNmap(ctx, scope, numbers, i)
		} else {
			err = discoverConnect(ctx, scope, numbers, *dial, 256, i)
		}
		if err != nil {
			return err
		}
	}
	for key := range i {
		if addr, err := netip.ParseAddrPort(key); len(scope) > 0 && (err != nil || !inScope(scope, addr.Addr())) {
			delete(i, key)
		}
	}
	attachNames(i, names)
	knownOnly := len(i) > 0 || *nmap != "" || *previous != "" || len(scope) > 0
	for _, name := range flag.Args() {
		if err := importSamples(name, i, knownOnly); err != nil {
			return err
		}
	}
	// Saved responses alone never cause requests: only discovered services and -url do.
	var queue []*Service
	if *nmap != "" || *previous != "" || len(scope) > 0 {
		for _, s := range i {
			queue = append(queue, s)
		}
	}
	for _, u := range urls {
		s := i.record(endpoint(u))
		s.URL, s.typed = strings.TrimRight(u.Scheme+"://"+u.Host+u.EscapedPath(), "/"), true
		if !slices.Contains(queue, s) {
			queue = append(queue, s)
		}
	}
	if !*passive {
		p := newProber(*timeout, credentials)
		p.limit = *limit
		if *public {
			p.allowPublic()
		}
		inspectAll(ctx, p, queue, *workers)
	}
	if err := ctx.Err(); err != nil {
		return errors.New("interrupted")
	}

	report.Scan.FinishedAt = time.Now().UTC()
	report.Services = i.sorted()
	for _, s := range report.Services {
		s.Exposures = exposures(s, report.Scan.FinishedAt)
	}
	report.Summary = summarize(report.Services)
	if before != nil {
		changes := compare(before, report)
		report.Changes = &changes
	}
	if err := write(report, *output); err != nil {
		return err
	}
	if *aibom != "" {
		if err := writeAIBOM(report, *aibom); err != nil {
			return err
		}
	}
	if report.Changes != nil && len(*report.Changes) > 0 {
		return errChanged
	}
	if report.Summary.Incomplete > 0 {
		return errIncomplete
	}
	return nil
}

// confirmNames resolves the names in an earlier report again.
func confirmNames(ctx context.Context, find lookup, old *Report) map[netip.Addr][]string {
	out := map[netip.Addr][]string{}
	done := map[string]bool{}
	for _, s := range old.Services {
		if s.Hostname == "" || done[s.Hostname] || !validHostname(s.Hostname) {
			continue
		}
		done[s.Hostname] = true
		found, err := resolve(ctx, find, []string{s.Hostname})
		if err != nil {
			note("%v; its services are checked by address", err)
			continue
		}
		for a, names := range found {
			out[a] = append(out[a], names...)
		}
	}
	return out
}

// fromInventory takes over the services of an earlier report. The file may have been
// edited: where a request goes, and with it a credential, is decided by the target
// alone. A name counts only if it resolves to the address now, and a URL only if it
// is one of the target.
func fromInventory(i Inventory, old *Report, confirmed map[netip.Addr][]string) {
	for _, s := range old.Services {
		entry := i.record(s.Target)
		entry.Banner, entry.Candidate = s.Banner, s.Candidate
		if addr, err := netip.ParseAddrPort(s.Target); err == nil {
			if slices.Contains(confirmed[addr.Addr().Unmap()], s.Hostname) {
				entry.Hostname = s.Hostname
			}
			continue
		}
		u, err := url.Parse(s.URL)
		if err == nil && u.User == nil && (u.Scheme == "http" || u.Scheme == "https") && endpoint(u) == s.Target {
			entry.URL = u.Scheme + "://" + s.Target
		}
	}
}

func inScope(scope []netip.Prefix, a netip.Addr) bool {
	for _, p := range scope {
		if p.Contains(a) {
			return true
		}
	}
	return false
}

func inspectAll(ctx context.Context, p *prober, queue []*Service, workers int) {
	if len(queue) > 0 {
		note("inspecting %d services", len(queue))
	}
	jobs := make(chan *Service)
	var wg sync.WaitGroup
	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for s := range jobs {
				p.inspect(ctx, s)
			}
		}()
	}
	for _, s := range queue {
		jobs <- s
	}
	close(jobs)
	wg.Wait()
}

// write puts the JSON on stdout, or into a file together with a summary on stdout.
func write(report *Report, name string) error {
	if name == "" {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(report)
	}
	data, err := json.MarshalIndent(report, "", "  ")
	if err != nil {
		return err
	}
	if err := writeFile(name, data); err != nil {
		return err
	}
	printReport(os.Stdout, report)
	return nil
}

func writeAIBOM(report *Report, name string) error {
	doc := buildAIBOM(report)
	data, err := json.MarshalIndent(doc, "", "  ")
	if err != nil {
		return err
	}
	if err := writeFile(name, data); err != nil {
		return err
	}
	note("AI-BOM: %d services, %d components written to %s", len(doc.Services), len(doc.Components), name)
	return nil
}

// writeFile replaces the file in one step, so that a monitor never reads half of it.
func writeFile(name string, data []byte) error {
	tmp, err := os.CreateTemp(filepath.Dir(name), ".ai-inf-scan-*")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	if _, err = tmp.Write(append(data, '\n')); err == nil {
		err = tmp.Close()
	} else {
		tmp.Close()
	}
	if err != nil {
		return err
	}
	return os.Rename(tmp.Name(), name)
}

func main() {
	err := run()
	if err == nil {
		return
	}
	fmt.Fprintln(os.Stderr, err)
	switch {
	case errors.Is(err, errChanged):
		os.Exit(3)
	case errors.Is(err, errIncomplete):
		os.Exit(4)
	}
	os.Exit(1)
}
