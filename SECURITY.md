# Security policy

## Reporting a vulnerability

Please report vulnerabilities privately, through **Security → Report a vulnerability** on the GitHub page of this repository. Do not open a public issue for them.

Include the version (`ai-inf-scan -version`), what you ran, and what happened compared with what you expected. Do not attach real inventory reports, host names, addresses or credentials: they describe somebody's infrastructure. A small fake server or a made-up response that reproduces the problem is ideal.

Only the latest version is supported.

## What counts

The services being scanned and the files being read are treated as untrusted. These are vulnerabilities:

- a credential from `-auth` reaches anything other than the target it is configured for;
- a request that is not read-only: anything but GET, the POST endpoints in `readOnlyPOST`, gRPC reflection and the empty gRPC calls in `grpc.go`;
- a connection to a public address without `-allow-public`, other than one typed in `-url`;
- a followed redirect;
- a secret, such as a password in a URI, a system prompt or an environment variable, ends up in the report;
- text from a service controls the terminal, or a service makes the tool use unbounded time, memory or requests;
- a change that hides something from `-baseline`, for example a failed listing reported as an empty one.

A wrong or missing identification is an ordinary bug: please open an issue.

## Scanning

Scan only what you own or are explicitly allowed to scan.
