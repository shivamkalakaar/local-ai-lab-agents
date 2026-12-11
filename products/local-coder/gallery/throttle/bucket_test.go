package throttle

import (
	"sync"
	"testing"
	"time"
)

var t0 = time.Date(2026, 3, 1, 12, 0, 0, 0, time.UTC)

func TestNewBucketStartsFull(t *testing.T) {
	b := NewBucket(MustParseLimit("10/s burst=3"), t0)
	if got := b.Remaining(t0); got != 3 {
		t.Fatalf("Remaining = %d, want 3", got)
	}
}

func TestBurstThenReject(t *testing.T) {
	b := NewBucket(MustParseLimit("5/m"), t0)
	for i := 0; i < 5; i++ {
		if !b.Allow(t0) {
			t.Fatalf("request %d was rejected", i+1)
		}
	}
	if b.Allow(t0) {
		t.Fatal("sixth request in the same instant was allowed")
	}
}

func TestTokensComeBackAfterIdle(t *testing.T) {
	b := NewBucket(MustParseLimit("5/m"), t0)
	b.AllowN(t0, 5)
	if got := b.Remaining(t0.Add(36 * time.Second)); got != 3 {
		t.Fatalf("Remaining after 36s = %d, want 3", got)
	}
	if got := b.Remaining(t0.Add(time.Hour)); got != 5 {
		t.Fatalf("Remaining after an hour = %d, want 5 (the capacity)", got)
	}
}

func TestAllowNIsAllOrNothing(t *testing.T) {
	b := NewBucket(MustParseLimit("10/s burst=4"), t0)
	if b.AllowN(t0, 5) {
		t.Fatal("AllowN(5) succeeded on a bucket of 4")
	}
	if got := b.Remaining(t0); got != 4 {
		t.Fatalf("a failed AllowN took tokens: Remaining = %d, want 4", got)
	}
	if !b.AllowN(t0, 4) {
		t.Fatal("AllowN(4) failed on a full bucket of 4")
	}
}

func TestClockGoingBackwardsDoesNotAddTokens(t *testing.T) {
	b := NewBucket(MustParseLimit("1/s burst=1"), t0)
	b.Allow(t0)
	if b.Allow(t0.Add(-time.Hour)) {
		t.Fatal("request with an earlier timestamp was allowed")
	}
}

func TestDelayWhenTokensAreAvailable(t *testing.T) {
	b := NewBucket(MustParseLimit("1/s burst=2"), t0)
	if d := b.Delay(t0, 2); d != 0 {
		t.Fatalf("Delay(2) on a full bucket = %s, want 0", d)
	}
	if d := b.Delay(t0, 3); d != -1 {
		t.Fatalf("Delay(3) over capacity = %s, want -1", d)
	}
}

func TestDelayRightAfterEmptying(t *testing.T) {
	b := NewBucket(MustParseLimit("2/s burst=1"), t0)
	b.Allow(t0)
	if d := b.Delay(t0, 1); d != 500*time.Millisecond {
		t.Fatalf("Delay = %s, want 500ms", d)
	}
}

func TestDelayCountsTimeAlreadyWaited(t *testing.T) {
	b := NewBucket(MustParseLimit("1/s burst=1"), t0)
	b.Allow(t0)
	if d := b.Delay(t0.Add(400*time.Millisecond), 1); d != 600*time.Millisecond {
		t.Fatalf("Delay 400ms after emptying = %s, want 600ms", d)
	}
}

func TestClientOverTheLimitIsHeldToTheRate(t *testing.T) {
	// 100/m is one token every 600ms. This client polls every 500ms for two
	// minutes: after the burst of 10 it should get one request per token.
	b := NewBucket(MustParseLimit("100/m burst=10"), t0)
	allowed := 0
	for i := 0; i < 240; i++ {
		if b.Allow(t0.Add(time.Duration(i) * 500 * time.Millisecond)) {
			allowed++
		}
	}
	if allowed < 205 || allowed > 212 {
		t.Fatalf("allowed %d of 240 requests in two minutes, want about 209", allowed)
	}
}

func TestConcurrentAllowNeverOverspends(t *testing.T) {
	b := NewBucket(MustParseLimit("50/h"), t0)
	var wg sync.WaitGroup
	var mu sync.Mutex
	allowed := 0
	for i := 0; i < 200; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if b.Allow(t0) {
				mu.Lock()
				allowed++
				mu.Unlock()
			}
		}()
	}
	wg.Wait()
	if allowed != 50 {
		t.Fatalf("allowed %d concurrent requests, want 50", allowed)
	}
}
