package throttle

import (
	"net"
	"net/http"
	"strconv"
	"strings"
	"time"
)

// KeyFunc picks the client key a request is counted against.
type KeyFunc func(*http.Request) string

// ByRemoteIP counts requests per client IP address.
func ByRemoteIP(r *http.Request) string {
	host, _, err := net.SplitHostPort(r.RemoteAddr)
	if err != nil {
		return r.RemoteAddr
	}
	return host
}

// ByHeader counts requests per value of the named header, such as an API key
// header, and falls back to the client IP when the header is missing.
func ByHeader(name string) KeyFunc {
	return func(r *http.Request) string {
		if v := strings.TrimSpace(r.Header.Get(name)); v != "" {
			return name + ":" + v
		}
		return ByRemoteIP(r)
	}
}

// Middleware rejects requests over the limit with 429 Too Many Requests.
type Middleware struct {
	Store *Store
	Key   KeyFunc
}

// NewMiddleware limits requests per client IP.
func NewMiddleware(store *Store) *Middleware {
	return &Middleware{Store: store, Key: ByRemoteIP}
}

// Wrap returns next guarded by the limiter. Every response carries
// X-RateLimit-Limit and X-RateLimit-Remaining; a 429 also carries Retry-After,
// in whole seconds.
func (m *Middleware) Wrap(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		bucket := m.Store.Bucket(m.Key(r))
		now := m.Store.Now()
		h := w.Header()
		h.Set("X-RateLimit-Limit", m.Store.Limit().String())
		if !bucket.Allow(now) {
			h.Set("X-RateLimit-Remaining", "0")
			h.Set("Retry-After", strconv.Itoa(retryAfterSeconds(bucket.Delay(now, 1))))
			http.Error(w, "rate limit exceeded", http.StatusTooManyRequests)
			return
		}
		h.Set("X-RateLimit-Remaining", strconv.Itoa(bucket.Remaining(now)))
		next.ServeHTTP(w, r)
	})
}

func retryAfterSeconds(d time.Duration) int {
	if d <= 0 {
		return 1
	}
	return int((d + time.Second - 1) / time.Second)
}
