package throttle

import (
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

func newTestHandler(limit string) (*FakeClock, http.Handler) {
	clock := NewFakeClock(t0)
	store := NewStore(MustParseLimit(limit), 10*time.Minute, clock)
	ok := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, "ok")
	})
	return clock, NewMiddleware(store).Wrap(ok)
}

func get(h http.Handler, remoteAddr string, headers ...string) *httptest.ResponseRecorder {
	req := httptest.NewRequest(http.MethodGet, "/api/items", nil)
	req.RemoteAddr = remoteAddr
	for i := 0; i+1 < len(headers); i += 2 {
		req.Header.Set(headers[i], headers[i+1])
	}
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	return rec
}

const client = "203.0.113.7:51000"

func TestMiddlewareSetsLimitHeaders(t *testing.T) {
	_, h := newTestHandler("3/m")
	rec := get(h, client)
	if rec.Code != http.StatusOK || rec.Body.String() != "ok" {
		t.Fatalf("status %d body %q, want 200 ok", rec.Code, rec.Body.String())
	}
	if got := rec.Header().Get("X-RateLimit-Limit"); got != "3/m" {
		t.Errorf("X-RateLimit-Limit = %q, want 3/m", got)
	}
	if got := rec.Header().Get("X-RateLimit-Remaining"); got != "2" {
		t.Errorf("X-RateLimit-Remaining = %q, want 2", got)
	}
}

func TestMiddlewareRejectsWith429(t *testing.T) {
	_, h := newTestHandler("1/m")
	get(h, client)
	rec := get(h, client)
	if rec.Code != http.StatusTooManyRequests {
		t.Fatalf("status = %d, want 429", rec.Code)
	}
	if got := rec.Header().Get("Retry-After"); got != "60" {
		t.Errorf("Retry-After = %q, want 60", got)
	}
	if got := rec.Header().Get("X-RateLimit-Remaining"); got != "0" {
		t.Errorf("X-RateLimit-Remaining = %q, want 0", got)
	}
}

func TestMiddlewareCountsEachIPSeparately(t *testing.T) {
	_, h := newTestHandler("1/m")
	get(h, client)
	if rec := get(h, "198.51.100.4:40000"); rec.Code != http.StatusOK {
		t.Fatalf("second client got %d, want 200", rec.Code)
	}
	if rec := get(h, "203.0.113.7:61000"); rec.Code != http.StatusTooManyRequests {
		t.Fatalf("same IP from another port got %d, want 429", rec.Code)
	}
}

func TestClientThatHonoursRetryAfterGetsThrough(t *testing.T) {
	// One token every 3 seconds, bucket of one.
	clock, h := newTestHandler("20/m burst=1")
	if rec := get(h, client); rec.Code != http.StatusOK {
		t.Fatalf("first request got %d, want 200", rec.Code)
	}
	clock.Advance(1200 * time.Millisecond)
	rec := get(h, client)
	if rec.Code != http.StatusTooManyRequests {
		t.Fatalf("second request got %d, want 429", rec.Code)
	}
	if got := rec.Header().Get("Retry-After"); got != "2" {
		t.Fatalf("Retry-After = %q, want 2", got)
	}
	clock.Advance(2 * time.Second)
	if rec := get(h, client); rec.Code != http.StatusOK {
		t.Fatalf("request after waiting Retry-After got %d, want 200", rec.Code)
	}
}

func TestByHeader(t *testing.T) {
	key := ByHeader("X-Api-Key")
	req := httptest.NewRequest(http.MethodGet, "/", nil)
	req.RemoteAddr = client
	if got := key(req); got != "203.0.113.7" {
		t.Errorf("key without header = %q, want the client IP", got)
	}
	req.Header.Set("X-Api-Key", " team-42 ")
	if got := key(req); got != "X-Api-Key:team-42" {
		t.Errorf("key with header = %q", got)
	}
}

func TestMiddlewareWithAPIKeys(t *testing.T) {
	clock := NewFakeClock(t0)
	m := &Middleware{Store: NewStore(MustParseLimit("1/h"), time.Hour, clock), Key: ByHeader("X-Api-Key")}
	h := m.Wrap(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {}))
	if rec := get(h, client, "X-Api-Key", "a"); rec.Code != http.StatusOK {
		t.Fatalf("key a got %d", rec.Code)
	}
	if rec := get(h, client, "X-Api-Key", "b"); rec.Code != http.StatusOK {
		t.Fatalf("key b from the same IP got %d, want 200", rec.Code)
	}
	if rec := get(h, client, "X-Api-Key", "a"); rec.Code != http.StatusTooManyRequests {
		t.Fatalf("second request with key a got %d, want 429", rec.Code)
	}
}
