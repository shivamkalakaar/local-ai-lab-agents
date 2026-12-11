package throttle

import (
	"testing"
	"time"
)

func TestParseLimit(t *testing.T) {
	cases := []struct {
		in       string
		count    int
		per      time.Duration
		burst    int
		interval time.Duration
	}{
		{"100/m", 100, time.Minute, 100, 600 * time.Millisecond},
		{"10/s burst=20", 10, time.Second, 20, 100 * time.Millisecond},
		{"5000/h", 5000, time.Hour, 5000, 720 * time.Millisecond},
		{" 2/d ", 2, 24 * time.Hour, 2, 12 * time.Hour},
	}
	for _, c := range cases {
		l, err := ParseLimit(c.in)
		if err != nil {
			t.Fatalf("ParseLimit(%q): %v", c.in, err)
		}
		if l.Count != c.count || l.Per != c.per || l.Burst != c.burst || l.Interval != c.interval {
			t.Errorf("ParseLimit(%q) = %+v", c.in, l)
		}
	}
}

func TestParseLimitErrors(t *testing.T) {
	for _, in := range []string{
		"", "100", "0/m", "-1/s", "10/w", "a/s",
		"10/s burst=0", "10/s burst=x", "10/s 20", "10/s burst=1 extra",
	} {
		if _, err := ParseLimit(in); err == nil {
			t.Errorf("ParseLimit(%q) succeeded, want an error", in)
		}
	}
}

func TestLimitStringRoundTrips(t *testing.T) {
	for _, in := range []string{"100/m", "10/s burst=20", "3/h", "1/d burst=5"} {
		if got := MustParseLimit(in).String(); got != in {
			t.Errorf("String() = %q, want %q", got, in)
		}
	}
}

func TestMustParseLimitPanics(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Fatal("MustParseLimit did not panic on a bad limit")
		}
	}()
	MustParseLimit("lots")
}
