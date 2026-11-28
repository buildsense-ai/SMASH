package knowledge

import (
	"strings"
	"time"
)

// Interval returns the half-open event-day interval [start, end) for the
// day key, computed in the configured timezone. DST transitions are handled
// by time.Date arithmetic: start is midnight local on Date, end is midnight
// local on Date+1 (23/25h days produce proportionally long/short days).
func (dk DayKey) Interval() (time.Time, time.Time, error) {
	if err := ValidateDayKey(dk); err != nil {
		return time.Time{}, time.Time{}, err
	}
	loc, _ := time.LoadLocation(dk.Timezone) // validated above
	t, _ := time.ParseInLocation("2006-01-02", dk.Date, loc)
	y, m, d := t.Date()
	start := time.Date(y, m, d, 0, 0, 0, 0, loc)
	return start, start.AddDate(0, 0, 1), nil
}

// DayKeyForTime maps a canonical timestamp to its event day under the given
// IANA timezone. "Local" and the empty name are rejected: event-day
// identity must never depend on host-local configuration.
func DayKeyForTime(scope Scope, timezone string, t time.Time) (DayKey, error) {
	if timezone == "" || timezone == "Local" {
		return DayKey{}, Invalidf("timezone %q must be an explicit IANA name", timezone)
	}
	loc, err := time.LoadLocation(timezone)
	if err != nil {
		return DayKey{}, Invalidf("unknown IANA timezone %q", timezone)
	}
	dk := DayKey{Scope: scope, Date: t.In(loc).Format("2006-01-02"), Timezone: timezone}
	if err := ValidateDayKey(dk); err != nil {
		return DayKey{}, err
	}
	return dk, nil
}

// ValidateDate enforces strict YYYY-MM-DD (rejects "2026-1-5" and stray
// whitespace) without accepting any other layout.
func ValidateDate(s string) error {
	if len(s) != 10 || strings.Count(s, "-") != 2 {
		return Invalidf("date %q must be YYYY-MM-DD", s)
	}
	t, err := time.Parse("2006-01-02", s)
	if err != nil {
		return Invalidf("date %q must be a valid YYYY-MM-DD civil date", s)
	}
	if t.Format("2006-01-02") != s {
		return Invalidf("date %q is not in canonical YYYY-MM-DD form", s)
	}
	return nil
}
