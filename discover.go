package main

import (
	"bufio"
	"context"
	"encoding/xml"
	"errors"
	"fmt"
	"io"
	"net"
	"net/netip"
	"os"
	"os/exec"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode"
)

type Host struct {
	Addresses []struct {
		Addr string `xml:"addr,attr"`
		Type string `xml:"addrtype,attr"`
	} `xml:"address"`
	Ports []struct {
		ID       int    `xml:"portid,attr"`
		Protocol string `xml:"protocol,attr"`
		State    struct {
			Value string `xml:"state,attr"`
		} `xml:"state"`
		Service struct {
			Name    string `xml:"name,attr"`
			Product string `xml:"product,attr"`
			Tunnel  string `xml:"tunnel,attr"`
		} `xml:"service"`
	} `xml:"ports>port"`
}

// relevant keeps known AI ports and, on any other port, services that could be an
// HTTP or gRPC API. SSH, SMB and the like are left out of the inventory.
func relevant(p int, name string) bool {
	name = strings.ToLower(name)
	return ports[p] != "" || name == "" || strings.Contains(name, "http") ||
		strings.Contains(name, "unknown") || strings.Contains(name, "grpc") || strings.HasPrefix(name, "ssl/")
}

func readNmap(r io.Reader, i Inventory) error {
	b := bufio.NewReader(r)
	for {
		c, _, e := b.ReadRune()
		if e != nil {
			return e
		}
		if !strings.ContainsRune(" \n\t\r\ufeff", c) {
			b.UnreadRune()
			break
		}
	}
	c, _ := b.Peek(1)
	if c[0] == '<' {
		var doc struct {
			XMLName xml.Name `xml:"nmaprun"`
			Hosts   []Host   `xml:"host"`
		}
		if err := xml.NewDecoder(b).Decode(&doc); err != nil {
			return err
		}
		for _, h := range doc.Hosts {
			for _, a := range h.Addresses {
				if a.Type != "ipv4" && a.Type != "ipv6" {
					continue
				}
				for _, p := range h.Ports {
					name := p.Service.Name
					if p.Service.Tunnel == "ssl" {
						name = "ssl/" + name
					}
					if p.State.Value == "open" && p.Protocol == "tcp" && relevant(p.ID, name) {
						i.port(a.Addr, p.ID, strings.TrimSpace(name+" "+p.Service.Product))
					}
				}
			}
		}
		return nil
	}
	pattern := regexp.MustCompile(`^([0-9]+)/tcp\s+open\s+(\S+)(.*)$`)
	host := ""
	recognized := false
	sc := bufio.NewScanner(b)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if strings.HasPrefix(line, "Nmap scan report for ") {
			fields := strings.Fields(line)
			host = strings.Trim(fields[len(fields)-1], "()")
			recognized = true
			continue
		}
		if strings.HasPrefix(line, "Nmap done:") {
			recognized = true
		}
		if m := pattern.FindStringSubmatch(line); m != nil && host != "" {
			p, _ := strconv.Atoi(m[1])
			if relevant(p, strings.TrimSuffix(m[2], "?")) {
				i.port(host, p, strings.TrimSpace(m[2]+m[3]))
			}
		}
	}
	if err := sc.Err(); err != nil {
		return err
	}
	if !recognized {
		return errors.New("expected Nmap XML or normal text output")
	}
	return nil
}

// nmapArgs passes ports as ranges: a list of thousands exceeds the command line limit.
// -PS probes the scanned ports themselves, because the default host discovery skips
// machines that only answer on, say, 11434. With many ports that would be a second
// scan, so discovery is left out instead.
func nmapArgs(numbers []int, ipv6 bool, targets []string) []string {
	list := portRanges(numbers)
	discovery := "-PS" + list
	if len(numbers) > 1024 {
		discovery = "-Pn"
	}
	args := []string{"-n", "-sT", "-sV", "--version-light", discovery, "-p", list, "-oX", "-"}
	if ipv6 {
		args = append(args, "-6")
	}
	return append(args, targets...)
}

// discoverNmap lets Nmap find open ports.
func discoverNmap(ctx context.Context, scope []netip.Prefix, numbers []int, inventory Inventory) error {
	for _, ipv6 := range []bool{false, true} {
		var targets []string
		for _, prefix := range scope {
			if prefix.Addr().Is6() != ipv6 {
				continue
			}
			if prefix.IsSingleIP() {
				targets = append(targets, prefix.Addr().String())
			} else {
				targets = append(targets, prefix.Masked().String())
			}
		}
		if len(targets) == 0 {
			continue
		}
		cmd := exec.CommandContext(ctx, "nmap", nmapArgs(numbers, ipv6, targets)...)
		cmd.Stderr = os.Stderr
		output, err := cmd.StdoutPipe()
		if err != nil {
			return err
		}
		if err := cmd.Start(); err != nil {
			return fmt.Errorf("start Nmap: %w", err)
		}
		parseErr := readNmap(output, inventory)
		if parseErr != nil {
			output.Close()
		}
		if err := cmd.Wait(); err != nil {
			return fmt.Errorf("Nmap: %w", err)
		}
		if parseErr != nil {
			return fmt.Errorf("Nmap XML: %w", parseErr)
		}
	}
	return nil
}

const maxAddresses = 1 << 16

func expand(scope []netip.Prefix) ([]netip.Addr, error) {
	seen := map[netip.Addr]bool{}
	var out []netip.Addr
	for _, p := range scope {
		if p.Addr().BitLen()-p.Bits() > 16 {
			return nil, fmt.Errorf("%s is larger than %d addresses; split it", p, maxAddresses)
		}
		for a := p.Masked().Addr(); a.IsValid() && p.Contains(a); a = a.Next() {
			if !seen[a] {
				seen[a] = true
				out = append(out, a)
			}
		}
		if len(out) > maxAddresses {
			return nil, fmt.Errorf("more than %d addresses; split the scan", maxAddresses)
		}
	}
	return out, nil
}

// discoverConnect is the built-in TCP connect scan. Ports go in the outer loop so
// that one host does not get all of its connections at once.
func discoverConnect(ctx context.Context, scope []netip.Prefix, numbers []int, timeout time.Duration, workers int, inventory Inventory) error {
	addresses, err := expand(scope)
	if err != nil {
		return err
	}
	jobs := make(chan netip.AddrPort)
	var mu sync.Mutex
	var wg sync.WaitGroup
	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			dialer := net.Dialer{Timeout: timeout}
			for job := range jobs {
				conn, err := dialer.DialContext(ctx, "tcp", job.String())
				if err != nil {
					continue
				}
				conn.Close()
				mu.Lock()
				inventory.port(job.Addr().String(), int(job.Port()), "")
				mu.Unlock()
			}
		}()
	}
	for _, port := range numbers {
		for _, a := range addresses {
			if ctx.Err() != nil {
				break
			}
			jobs <- netip.AddrPortFrom(a, uint16(port))
		}
	}
	close(jobs)
	wg.Wait()
	return ctx.Err()
}

// scanPorts merges the default ports with extra ones ("8005,8100-8110").
func scanPorts(extra string) ([]int, error) {
	set := map[int]bool{}
	for p := range ports {
		set[p] = true
	}
	if err := eachRange(extra, func(lo, hi int) {
		for p := lo; p <= hi; p++ {
			set[p] = true
		}
	}); err != nil {
		return nil, err
	}
	out := make([]int, 0, len(set))
	for p := range set {
		out = append(out, p)
	}
	sort.Ints(out)
	return out, nil
}

// eachRange parses "8005,8100-8110".
func eachRange(text string, visit func(lo, hi int)) error {
	for _, item := range strings.Split(text, ",") {
		item = strings.TrimSpace(item)
		if item == "" {
			continue
		}
		from, to, isRange := strings.Cut(item, "-")
		if !isRange {
			to = from
		}
		lo, err1 := strconv.Atoi(from)
		hi, err2 := strconv.Atoi(to)
		if err1 != nil || err2 != nil || lo < 1 || hi > 65535 || lo > hi {
			return fmt.Errorf("invalid port or range %q", item)
		}
		visit(lo, hi)
	}
	return nil
}

// portRanges is the inverse: sorted ports as "80,443,8000-8002".
func portRanges(numbers []int) string {
	var out []string
	for n := 0; n < len(numbers); {
		end := n
		for end+1 < len(numbers) && numbers[end+1] == numbers[end]+1 {
			end++
		}
		item := strconv.Itoa(numbers[n])
		if end > n {
			item += "-" + strconv.Itoa(numbers[end])
		}
		out = append(out, item)
		n = end + 1
	}
	return strings.Join(out, ",")
}

var nameLabel = regexp.MustCompile(`^[A-Za-z0-9_]([A-Za-z0-9_-]{0,61}[A-Za-z0-9_])?$`)

// validHostname: the last label needs a letter, because 10.0.0.256 is a mistyped
// address and not a name.
func validHostname(name string) bool {
	labels := strings.Split(name, ".")
	for _, l := range labels {
		if !nameLabel.MatchString(l) {
			return false
		}
	}
	return len(name) <= 253 && strings.ContainsFunc(labels[len(labels)-1], unicode.IsLetter)
}

type lookup func(ctx context.Context, network, name string) ([]netip.Addr, error)

// resolve returns the names of every address. A name that does not resolve stops the
// run: silently leaving it out would look like a service that is gone.
func resolve(ctx context.Context, find lookup, hostnames []string) (map[netip.Addr][]string, error) {
	out := map[netip.Addr][]string{}
	for _, name := range hostnames {
		found, err := find(ctx, "ip", name)
		if err != nil {
			return nil, fmt.Errorf("cannot resolve %s: %w", name, err)
		}
		used := 0
		for _, a := range found {
			if a = a.Unmap(); a.Zone() == "" && a.IsValid() {
				used++
				if !slices.Contains(out[a], name) {
					out[a] = append(out[a], name)
				}
			}
		}
		if used == 0 {
			return nil, fmt.Errorf("cannot resolve %s: no usable address", name)
		}
	}
	return out, nil
}

// attachNames gives the scanned services their names. With several names for one
// address each may be another virtual host, so each gets a record of its own.
func attachNames(i Inventory, names map[netip.Addr][]string) {
	for _, s := range i.sorted() {
		addr, err := netip.ParseAddrPort(s.Target)
		if err != nil {
			continue
		}
		known := names[addr.Addr().Unmap()]
		if len(known) == 1 {
			s.Hostname = known[0]
			continue
		}
		for _, name := range known {
			e := i.record(net.JoinHostPort(name, portOf(s.Target)))
			if e.Address != "" {
				continue // the same name at another address
			}
			e.Hostname, e.Address, e.Candidate, e.Banner = name, s.Target, s.Candidate, s.Banner
		}
	}
}

var sharedSpace = netip.MustParsePrefix("100.64.0.0/10")

// internal reports whether an address belongs to private, loopback, link-local or
// shared (CGNAT, Tailscale) space. Anything else needs -allow-public.
func internal(a netip.Addr) bool {
	a = a.Unmap()
	return a.IsPrivate() || a.IsLoopback() || a.IsLinkLocalUnicast() || sharedSpace.Contains(a)
}

// internalPrefix is true when the whole prefix lies inside one internal range.
func internalPrefix(p netip.Prefix) bool {
	for _, r := range []string{"10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "127.0.0.0/8", "169.254.0.0/16",
		"100.64.0.0/10", "fc00::/7", "fe80::/10", "::1/128"} {
		allowed := netip.MustParsePrefix(r)
		if p.Bits() >= allowed.Bits() && allowed.Contains(p.Addr()) {
			return true
		}
	}
	return false
}
