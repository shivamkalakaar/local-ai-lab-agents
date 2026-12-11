# throttle

Token-bucket rate limiting for Go HTTP services. No dependencies beyond the standard library.

```go
store := throttle.NewStore(throttle.MustParseLimit("100/m burst=10"), 10*time.Minute, nil)
http.Handle("/api/", throttle.NewMiddleware(store).Wrap(apiHandler))
```

A limit such as `100/m` gives each client a bucket of 100 tokens (or `burst=N`) that refills at one token every 600 ms.
Responses carry `X-RateLimit-Limit` and `X-RateLimit-Remaining`; rejected requests get `429` with `Retry-After`.

- `limit.go`: parsing limits
- `bucket.go`: the token bucket
- `store.go`: one bucket per client, with idle buckets dropped after a TTL
- `middleware.go`: the HTTP middleware and client keys
- `clock.go`: real and fake clocks

Run the tests with `go test ./...` (Go 1.22 or later).
