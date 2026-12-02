package main

import (
	"bytes"
	"context"
	"crypto/tls"
	"encoding/binary"
	"io"
	"net/http"
	"strings"
)

// gRPC identification without a gRPC library: calls are HTTP/2 POSTs with a
// five-byte frame header. Only reflection, health and version calls are made.

const statusUnimplemented = "12"

type grpcReply struct {
	spoken  bool // the peer answered as a gRPC server
	status  string
	message []byte
}

func (p *prober) grpcClient(secure bool, svc *Service) (*http.Client, string) {
	protocols := new(http.Protocols)
	scheme := "http"
	if secure {
		protocols.SetHTTP2(true)
		scheme = "https"
	} else {
		protocols.SetUnencryptedHTTP2(true)
	}
	return &http.Client{Timeout: p.timeout, Transport: &http.Transport{
		Protocols: protocols, DialContext: dialer(p.timeout, svc.pin(), p.guards(svc)),
		TLSClientConfig: &tls.Config{InsecureSkipVerify: true}, DisableKeepAlives: false,
	}}, scheme
}

func grpcCall(ctx context.Context, client *http.Client, base, method string, message []byte) (grpcReply, error) {
	frame := make([]byte, 5, 5+len(message))
	binary.BigEndian.PutUint32(frame[1:], uint32(len(message)))
	frame = append(frame, message...)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, base+method, bytes.NewReader(frame))
	if err != nil {
		return grpcReply{}, err
	}
	req.Header.Set("Content-Type", "application/grpc")
	req.Header.Set("Te", "trailers")
	req.Header.Set("Grpc-Accept-Encoding", "identity")
	req.Header.Set("User-Agent", userAgent)
	resp, err := client.Do(req)
	if err != nil {
		return grpcReply{}, err
	}
	defer resp.Body.Close()
	reply := grpcReply{spoken: strings.HasPrefix(resp.Header.Get("Content-Type"), "application/grpc")}
	data, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	reply.status = resp.Header.Get("Grpc-Status")
	if reply.status == "" {
		reply.status = resp.Trailer.Get("Grpc-Status")
	}
	if len(data) >= 5 && data[0] == 0 {
		if n := int(binary.BigEndian.Uint32(data[1:5])); n <= len(data)-5 {
			reply.message = data[5 : 5+n]
		}
	}
	return reply, nil
}

// protoFields calls visit for every length-delimited field of a protobuf message.
func protoFields(b []byte, visit func(field int, value []byte)) {
	for len(b) > 0 {
		tag, n := binary.Uvarint(b)
		if n <= 0 {
			return
		}
		b = b[n:]
		switch tag & 7 {
		case 0:
			if _, n = binary.Uvarint(b); n <= 0 {
				return
			}
			b = b[n:]
		case 1, 5:
			size := 8
			if tag&7 == 5 {
				size = 4
			}
			if len(b) < size {
				return
			}
			b = b[size:]
		case 2:
			size, n := binary.Uvarint(b)
			if n <= 0 || size > uint64(len(b)-n) {
				return
			}
			visit(int(tag>>3), b[n:n+int(size)])
			b = b[n+int(size):]
		default:
			return
		}
	}
}

func protoString(b []byte, field int) string {
	out := ""
	protoFields(b, func(f int, v []byte) {
		if f == field {
			out = string(v)
		}
	})
	return out
}

// reflected reads service names from a ServerReflectionResponse:
// list_services_response(6) > service(1) > name(1).
func reflected(message []byte) []string {
	var out []string
	protoFields(message, func(f int, response []byte) {
		if f != 6 {
			return
		}
		protoFields(response, func(f int, service []byte) {
			if name := protoString(service, 1); f == 1 && name != "" {
				out = append(out, name)
			}
		})
	})
	return out
}

var grpcPackages = []struct{ prefix, product, category string }{
	{"inference.GRPCInferenceService", "Triton gRPC", "model-serving"},
	{"tensorflow.serving.", "TensorFlow Serving gRPC", "model-serving"},
	{"qdrant.", "Qdrant gRPC", "vector-db"},
	{"milvus.proto.", "Milvus", "vector-db"},
	{"weaviate.", "Weaviate gRPC", "vector-db"},
	{"ray.serve.", "Ray Serve gRPC", "compute"},
}

// Used when reflection is off: an empty request to a method only that product has.
// Anything but UNIMPLEMENTED means the method exists.
var grpcMethods = []struct {
	method, product, category string
	version                   int // response field with the version, 0 if none
}{
	{"/qdrant.Qdrant/HealthCheck", "Qdrant gRPC", "vector-db", 2},
	{"/milvus.proto.milvus.MilvusService/GetVersion", "Milvus", "vector-db", 2},
	{"/inference.GRPCInferenceService/ServerLive", "Triton gRPC", "model-serving", 0},
	{"/tensorflow.serving.ModelService/GetModelStatus", "TensorFlow Serving gRPC", "model-serving", 0},
	{"/weaviate.v1.Weaviate/TenantsGet", "Weaviate gRPC", "vector-db", 0},
}

func grpcHint(svc *Service) bool {
	switch portOf(svc.Target) {
	case "6334", "8001", "8500", "19530", "50051":
		return svc.Product == ""
	}
	return false
}

func (p *prober) inspectGRPC(ctx context.Context, svc *Service) bool {
	target := svc.authority()
	for _, secure := range []bool{false, true} {
		client, scheme := p.grpcClient(secure, svc)
		base := scheme + "://" + target
		found, spoken := p.identifyGRPC(ctx, client, base, svc)
		client.CloseIdleConnections()
		if spoken {
			if svc.URL == "" {
				svc.URL = "grpc://" + target
				if secure {
					svc.URL = "grpcs://" + target
				}
			}
			return found
		}
	}
	return false
}

func (p *prober) identifyGRPC(ctx context.Context, client *http.Client, base string, svc *Service) (found, spoken bool) {
	listServices := []byte{0x3a, 1, '*'} // ServerReflectionRequest.list_services = 7
	for _, version := range []string{"v1", "v1alpha"} {
		method := "/grpc.reflection." + version + ".ServerReflection/ServerReflectionInfo"
		reply, err := grpcCall(ctx, client, base, method, listServices)
		if err != nil {
			return false, spoken
		}
		spoken = spoken || reply.spoken
		if reply.spoken && (reply.status == "16" || reply.status == "7") { // UNAUTHENTICATED, PERMISSION_DENIED
			svc.Access = accessAuth
		}
		services := reflected(reply.message)
		if len(services) == 0 {
			continue
		}
		var items []Resource
		for _, name := range services {
			items = append(items, Resource{Name: name})
			for _, known := range grpcPackages {
				if strings.HasPrefix(name, known.prefix) && svc.Product == "" {
					svc.Product, svc.Category = known.product, known.category
					svc.Confidence = confidence[levelHigh]
					svc.match(known.product + " (gRPC reflection)")
				}
			}
		}
		svc.add("grpc_services", items...)
		svc.Coverage = append(svc.Coverage, Coverage{Kind: "grpc_services", Path: method, Status: statusOK})
		break
	}
	if !spoken {
		return false, false
	}
	// A server that rejects unknown methods with something else cannot be told apart this way.
	control, err := grpcCall(ctx, client, base, "/ai.inf.scan.Unknown/Unknown", nil)
	distinct := err == nil && control.status == statusUnimplemented
	for _, probe := range grpcMethods {
		if svc.Product != "" && svc.Product != probe.product || !distinct {
			continue
		}
		reply, err := grpcCall(ctx, client, base, probe.method, nil)
		if err != nil || !reply.spoken || reply.status == "" || reply.status == statusUnimplemented {
			continue
		}
		if svc.Product == "" {
			svc.Product, svc.Category = probe.product, probe.category
			svc.Confidence = confidence[levelMedium]
			if reply.status == "0" {
				svc.Confidence = confidence[levelHigh]
			}
			svc.match(probe.product + " (gRPC method)")
		}
		if probe.version > 0 && reply.status == "0" && svc.Version == "" {
			svc.Version = clean(protoString(reply.message, probe.version), 40)
		}
		break
	}
	if svc.Product == "" {
		svc.match("gRPC server")
	}
	return svc.Product != "", true
}
