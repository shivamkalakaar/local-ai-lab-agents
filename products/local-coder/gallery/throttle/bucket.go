package throttle

import (
	"sync"
	"time"
)

// Bucket is a token bucket. Each request takes a token; tokens come back at a
// steady rate up to the bucket's capacity. A Bucket is safe for concurrent use.
type Bucket struct {
	mu       sync.Mutex
	capacity int
	interval time.Duration
	tokens   int
	last     time.Time
}

// NewBucket returns a full bucket for limit l, created at now.
func NewBucket(l Limit, now time.Time) *Bucket {
	return &Bucket{
		capacity: l.Burst,
		interval: l.Interval,
		tokens:   l.Burst,
		last:     now,
	}
}

func (b *Bucket) refill(now time.Time) {
	if now.Before(b.last) {
		return
	}
	earned := int(now.Sub(b.last) / b.interval)
	b.tokens = min(b.capacity, b.tokens+earned)
	b.last = now
}

// Allow takes one token if one is available at now.
func (b *Bucket) Allow(now time.Time) bool {
	return b.AllowN(now, 1)
}

// AllowN takes n tokens if n are available at now. It takes nothing otherwise.
func (b *Bucket) AllowN(now time.Time, n int) bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.refill(now)
	if n > b.tokens {
		return false
	}
	b.tokens -= n
	return true
}

// Remaining returns how many tokens are available at now.
func (b *Bucket) Remaining(now time.Time) int {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.refill(now)
	return b.tokens
}

// Delay returns how long a caller must wait from now until n tokens are
// available: zero if they already are, and -1 if n exceeds the capacity.
func (b *Bucket) Delay(now time.Time, n int) time.Duration {
	b.mu.Lock()
	defer b.mu.Unlock()
	if n > b.capacity {
		return -1
	}
	b.refill(now)
	if n <= b.tokens {
		return 0
	}
	missing := n - b.tokens
	return b.last.Add(time.Duration(missing) * b.interval).Sub(now)
}

// LastActive returns the last time the bucket was used.
func (b *Bucket) LastActive() time.Time {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.last
}
