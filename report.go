package main

import (
	"fmt"
	"io"
	"sort"
	"strings"
	"text/tabwriter"
)

// printReport writes the readable version of a report. All remote text goes through clean.
func printReport(w io.Writer, r *Report) {
	fmt.Fprintf(w, "AI inventory  %s  discovery: %s", r.Scan.StartedAt.Local().Format("2006-01-02 15:04"), r.Scan.Discovery)
	if len(r.Scan.Targets) > 0 {
		fmt.Fprintf(w, "  targets: %s", strings.Join(r.Scan.Targets, ", "))
	}
	fmt.Fprintf(w, "\n%d services, %d identified, %d readable without credentials, %d listings need credentials, %d incomplete\n",
		r.Summary.Services, r.Summary.Identified, r.Summary.Access[accessOpen], r.Summary.NotReadable, r.Summary.Incomplete)
	fmt.Fprintf(w, "exposures: %d high, %d medium, %d low\n",
		r.Summary.Exposures[severityHigh], r.Summary.Exposures[severityMedium], r.Summary.Exposures[severityLow])

	if r.Changes != nil {
		section(w, fmt.Sprintf("Changes since baseline: %d", len(*r.Changes)))
		rows := table(w)
		for _, c := range *r.Changes {
			detail := c.Name
			if c.Kind != "" {
				detail = c.Kind + ": " + c.Name
			}
			if c.Before != "" || c.After != "" {
				detail += fmt.Sprintf("  [%s -> %s]", dash(c.Before), dash(c.After))
			}
			row(rows, c.Type, c.Target, detail)
		}
		rows.Flush()
	}

	section(w, "Services")
	rows := table(w)
	row(rows, "TARGET", "PRODUCT", "VERSION", "CONFIDENCE", "ACCESS", "RESOURCES")
	for _, s := range r.Services {
		if s.Product == "" {
			continue
		}
		var counts []string
		for _, kind := range sortedKinds(s.Resources) {
			counts = append(counts, fmt.Sprintf("%s %d", kind, len(s.Resources[kind])))
		}
		row(rows, shown(s), s.Product, dash(s.Version), dash(s.Confidence), dash(s.Access), strings.Join(counts, ", "))
	}
	rows.Flush()

	printExposures(w, r)

	kinds := map[string]bool{}
	for _, s := range r.Services {
		for k, items := range s.Resources {
			if len(items) > 0 {
				kinds[k] = true
			}
		}
	}
	var order []string
	for k := range kinds {
		order = append(order, k)
	}
	sort.Strings(order)
	printKind(w, r, "models", "Embedding models", func(x Resource) bool { return x.Attributes["type"] == "embedding" })
	printKind(w, r, "models", "Models", func(x Resource) bool { return x.Attributes["type"] != "embedding" })
	printKind(w, r, "collections", "Vector collections", nil)
	for _, k := range order {
		// Modules and gRPC service names are long lists of little interest here; they stay in the JSON.
		if k == "models" || k == "collections" || k == "modules" || k == "grpc_services" {
			continue
		}
		heading := strings.ReplaceAll(k, "_", " ")
		printKind(w, r, k, strings.ToUpper(heading[:1])+heading[1:], nil)
	}

	gaps := false
	for _, s := range r.Services {
		for _, c := range s.Coverage {
			if c.Status == statusOK {
				continue
			}
			if !gaps {
				section(w, "Not read in full")
				rows = table(w)
				gaps = true
			}
			row(rows, s.Target, dash(s.Product), c.Kind, c.Status, c.Detail)
		}
	}
	if gaps {
		rows.Flush()
	}

	if len(r.Summary.Unidentified) > 0 {
		section(w, "Open ports without an identified AI service")
		rows = table(w)
		silent := 0
		for _, s := range r.Services {
			if silentPort(s) {
				silent++
				continue
			}
			if s.Product == "" {
				var about []string
				for _, part := range []string{s.Banner, s.Server, s.Title, strings.Join(s.Matches, ", "), s.Error} {
					if part != "" {
						about = append(about, part)
					}
				}
				row(rows, shown(s), dash(s.Access), strings.Join(about, "; "))
			}
		}
		rows.Flush()
		if silent > 0 {
			fmt.Fprintf(w, "  and %d other open ports that speak neither HTTP nor gRPC (see the JSON)\n", silent)
		}
	}
}

// shown is the target with its name, if it was given one.
func shown(s *Service) string {
	if s.Hostname == "" || s.Address != "" {
		return s.Target
	}
	return s.Target + " (" + s.Hostname + ")"
}

// silentPort: not a port of any known product, and it answered something that is not
// HTTP or gRPC. A port that did not answer at all is still listed.
func silentPort(s *Service) bool {
	return s.Product == "" && s.Candidate == "" && s.Error != "" && s.Access == "" && s.Banner == "" && len(s.Matches) == 0
}

func printExposures(w io.Writer, r *Report) {
	var rows *tabwriter.Writer
	for _, severity := range []string{severityHigh, severityMedium, severityLow} {
		for _, s := range r.Services {
			for _, e := range s.Exposures {
				if e.Severity != severity {
					continue
				}
				if rows == nil {
					section(w, "Exposures")
					rows = table(w)
				}
				row(rows, e.Severity, shown(s), dash(s.Product), e.Summary)
			}
		}
	}
	if rows != nil {
		rows.Flush()
	}
}

func section(w io.Writer, heading string) { fmt.Fprintf(w, "\n%s\n", heading) }

func table(w io.Writer) *tabwriter.Writer { return tabwriter.NewWriter(w, 0, 4, 2, ' ', 0) }

func row(w io.Writer, cells ...string) {
	for n := range cells {
		cells[n] = clean(strings.ReplaceAll(cells[n], "\t", " "), 160)
	}
	fmt.Fprintln(w, "  "+strings.Join(cells, "\t"))
}

func dash(s string) string {
	if s == "" {
		return "-"
	}
	return s
}

func sortedKinds(m map[string][]Resource) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

func printKind(w io.Writer, r *Report, kind, heading string, keep func(Resource) bool) {
	var rows *tabwriter.Writer
	for _, s := range r.Services {
		for _, x := range s.Resources[kind] {
			if keep != nil && !keep(x) {
				continue
			}
			if rows == nil {
				section(w, heading)
				rows = table(w)
			}
			row(rows, s.Target, x.Name, describe(kind, x))
		}
	}
	if rows != nil {
		rows.Flush()
	}
}

// describe is a one-line summary of the attributes people look for.
func describe(kind string, x Resource) string {
	var parts []string
	say := func(format, key string) {
		v := x.Attributes[key]
		if v == nil {
			v = x.Stats[key]
		}
		if v != nil {
			parts = append(parts, fmt.Sprintf(format, v))
		}
	}
	for _, v := range list(anyList(x.Attributes["vectors"])) {
		var vec []string
		for _, key := range []string{"name", "dimension", "distance", "vectorizer", "model"} {
			if val := dig(v, key); val != nil && val != "none" {
				text := fmt.Sprint(val)
				if key == "dimension" {
					text += "d"
				}
				vec = append(vec, text)
			}
		}
		parts = append(parts, "["+strings.Join(vec, " ")+"]")
	}
	say("%v", "type")
	if x.Attributes["type_source"] == "name" {
		parts[len(parts)-1] += " (by name)"
	}
	for _, f := range [][2]string{
		{"%v", "parameters"}, {"%v", "quantization"}, {"context %v", "context_length"}, {"dimension %v", "embedding_length"},
		{"%v", "platform"}, {"upstream %v", "upstream"}, {"stage %v", "stage"}, {"alias %v", "aliases"}, {"source %v", "source"}, {"owner %v", "owner"},
		{"format %v", "format"}, {"run %v", "run_id"}, {"runs %v", "runs"}, {"last run %v", "last_run"}, {"points %v", "points"}, {"objects %v", "objects"},
		{"records %v", "records"}, {"rows %v", "rows"}, {"gpus %v", "gpus"}, {"vram %v", "vram_bytes"}, {"%v", "status"}, {"%v", "state"}, {"%v", "kernel"}, {"%v", "language"},
		{"from %v", "artifact_location"}, {"route %v", "route"},
	} {
		if kind == "experiments" && f[1] == "stage" && x.Attributes["stage"] == "active" {
			continue
		}
		say(f[0], f[1])
	}
	if x.Stats["loaded"] == true {
		parts = append(parts, "loaded")
	}
	return strings.Join(parts, ", ")
}

func anyList(v any) any {
	if l, ok := v.([]any); ok {
		return l
	}
	return nil
}
