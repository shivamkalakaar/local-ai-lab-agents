package throttle

import (
	"testing"
	"time"
)

func TestStoreKeepsSeparateBucketsPerKey(t *testing.T) {
	clock := NewFakeClock(t0)
	s := NewStore(MustParseLimit("2/m"), time.Minute, clock)
	s.Allow("alice")
	s.Allow("alice")
	if s.Allow("alice") {
		t.Fatal("third request from alice was allowed")
	}
	if !s.Allow("bob") {
		t.Fatal("bob was limited by alice's requests")
	}
	if got := s.Len(); got != 2 {
		t.Fatalf("Len = %d, want 2", got)
	}
}

func TestStoreReturnsSameBucketForKey(t *testing.T) {
	s := NewStore(MustParseLimit("2/m"), time.Minute, NewFakeClock(t0))
	if s.Bucket("k") != s.Bucket("k") {
		t.Fatal("Bucket returned a new bucket for a known key")
	}
}

func TestStoreForgetsIdleClients(t *testing.T) {
	clock := NewFakeClock(t0)
	s := NewStore(MustParseLimit("2/h"), 10*time.Minute, clock)
	s.Allow("alice")
	s.Allow("alice")
	s.Allow("bob")
	clock.Advance(11 * time.Minute)
	s.Allow("carol")
	if got := s.Len(); got != 1 {
		t.Fatalf("Len after sweep = %d, want 1", got)
	}
	if !s.Allow("alice") {
		t.Fatal("alice came back after being idle and was still limited")
	}
}

func TestStoreKeepsBucketOfClientThatKeepsCalling(t *testing.T) {
	// A client that has spent its allowance and keeps retrying is not idle;
	// it must not be handed a fresh bucket.
	clock := NewFakeClock(t0)
	s := NewStore(MustParseLimit("5/h"), 10*time.Minute, clock)
	for i := 0; i < 5; i++ {
		s.Allow("k")
	}
	for minute := 1; minute <= 11; minute++ {
		clock.Advance(time.Minute)
		if s.Allow("k") {
			t.Fatalf("request %d minutes after the burst was allowed, want rejected", minute)
		}
	}
}

func TestNewStoreDefaults(t *testing.T) {
	s := NewStore(MustParseLimit("1/s"), 0, nil)
	if s.idleTTL != 10*time.Minute {
		t.Fatalf("default idle TTL = %s, want 10m", s.idleTTL)
	}
	if _, ok := s.clock.(SystemClock); !ok {
		t.Fatalf("default clock = %T, want SystemClock", s.clock)
	}
}
