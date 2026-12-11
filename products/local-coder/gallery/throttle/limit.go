package throttle

import (
	"fmt"
	"strconv"
	"strings"
	"time"
)

// Limit describes a token bucket: it holds at most Burst tokens and gains one
// token every Interval.
type Limit struct {
	Count    int           // requests allowed per Per
	Per      time.Duration // the window Count applies to
	Burst    int           // bucket size
	Interval time.Duration // time to earn one token
}

var units = map[string]time.Duration{
	"s": time.Second,
	"m": time.Minute,
	"h": time.Hour,
	"d": 24 * time.Hour,
}

// NewLimit returns a limit of count requests per window, with the given burst.
// A burst of 0 means the bucket holds count tokens.
func NewLimit(count int, per time.Duration, burst int) (Limit, error) {
	if count <= 0 {
		return Limit{}, fmt.Errorf("throttle: count must be positive, got %d", count)
	}
	if per <= 0 {
		return Limit{}, fmt.Errorf("throttle: window must be positive, got %s", per)
	}
	if burst < 0 {
		return Limit{}, fmt.Errorf("throttle: burst cannot be negative, got %d", burst)
	}
	if burst == 0 {
		burst = count
	}
	interval := per / time.Duration(count)
	if interval <= 0 {
		return Limit{}, fmt.Errorf("throttle: %d per %s is too fast", count, per)
	}
	return Limit{Count: count, Per: per, Burst: burst, Interval: interval}, nil
}

// ParseLimit reads limits such as "100/m", "10/s burst=20" or "5000/h".
func ParseLimit(s string) (Limit, error) {
	fields := strings.Fields(s)
	if len(fields) == 0 || len(fields) > 2 {
		return Limit{}, fmt.Errorf("throttle: cannot parse limit %q", s)
	}
	countText, unitText, ok := strings.Cut(fields[0], "/")
	if !ok {
		return Limit{}, fmt.Errorf("throttle: limit %q needs the form N/unit", s)
	}
	count, err := strconv.Atoi(countText)
	if err != nil {
		return Limit{}, fmt.Errorf("throttle: bad count in %q", s)
	}
	per, ok := units[unitText]
	if !ok {
		return Limit{}, fmt.Errorf("throttle: unknown unit %q in %q (use s, m, h or d)", unitText, s)
	}
	burst := 0
	if len(fields) == 2 {
		value, found := strings.CutPrefix(fields[1], "burst=")
		if !found {
			return Limit{}, fmt.Errorf("throttle: unexpected %q in %q", fields[1], s)
		}
		if burst, err = strconv.Atoi(value); err != nil || burst <= 0 {
			return Limit{}, fmt.Errorf("throttle: bad burst in %q", s)
		}
	}
	return NewLimit(count, per, burst)
}

// MustParseLimit is ParseLimit for limits written in code; it panics on error.
func MustParseLimit(s string) Limit {
	l, err := ParseLimit(s)
	if err != nil {
		panic(err)
	}
	return l
}

func (l Limit) String() string {
	unit := l.Per.String()
	for name, d := range units {
		if d == l.Per {
			unit = name
		}
	}
	if l.Burst == l.Count {
		return fmt.Sprintf("%d/%s", l.Count, unit)
	}
	return fmt.Sprintf("%d/%s burst=%d", l.Count, unit, l.Burst)
}
