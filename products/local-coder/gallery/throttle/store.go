package throttle

import (
	"sync"
	"time"
)

// Store keeps one Bucket per client key. Buckets that sit unused for longer
// than the idle TTL are dropped, so a returning client starts with a full
// bucket and memory stays bounded.
type Store struct {
	mu        sync.Mutex
	limit     Limit
	idleTTL   time.Duration
	clock     Clock
	buckets   map[string]*Bucket
	lastSweep time.Time
}

// NewStore returns an empty store. A nil clock means the system clock.
func NewStore(limit Limit, idleTTL time.Duration, clock Clock) *Store {
	if clock == nil {
		clock = SystemClock{}
	}
	if idleTTL <= 0 {
		idleTTL = 10 * time.Minute
	}
	return &Store{
		limit:     limit,
		idleTTL:   idleTTL,
		clock:     clock,
		buckets:   make(map[string]*Bucket),
		lastSweep: clock.Now(),
	}
}

// Limit returns the limit every bucket in the store uses.
func (s *Store) Limit() Limit { return s.limit }

// Now returns the store's current time.
func (s *Store) Now() time.Time { return s.clock.Now() }

// Bucket returns the bucket for key, creating a full one if the key is new or
// its bucket has been idle for longer than the TTL.
func (s *Store) Bucket(key string) *Bucket {
	s.mu.Lock()
	defer s.mu.Unlock()
	now := s.clock.Now()
	if now.Sub(s.lastSweep) >= s.idleTTL {
		s.sweep(now)
	}
	b, ok := s.buckets[key]
	if !ok || s.expired(b, now) {
		b = NewBucket(s.limit, now)
		s.buckets[key] = b
	}
	return b
}

// Allow is a shortcut for s.Bucket(key).Allow(s.Now()).
func (s *Store) Allow(key string) bool {
	return s.Bucket(key).Allow(s.clock.Now())
}

// Len returns the number of buckets currently held.
func (s *Store) Len() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.buckets)
}

func (s *Store) expired(b *Bucket, now time.Time) bool {
	return now.Sub(b.LastActive()) > s.idleTTL
}

func (s *Store) sweep(now time.Time) {
	for key, b := range s.buckets {
		if s.expired(b, now) {
			delete(s.buckets, key)
		}
	}
	s.lastSweep = now
}
