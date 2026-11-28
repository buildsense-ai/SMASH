package knowledge

import (
	"errors"
	"fmt"
)

// Sentinel errors. Store implementations and services must wrap these
// (fmt.Errorf("...: %w", ErrStale)) so errors.Is works across layers.
var (
	// ErrInvalid: input failed shape/domain validation (bad scope, anchor,
	// alias, bounds, cursor payload). Never a transient condition.
	ErrInvalid = errors.New("knowledge: invalid input")
	// ErrConflict: create attempted for a day document that already has a
	// head revision.
	ErrConflict = errors.New("knowledge: conflicting create")
	// ErrNotFound: document, revision, or entry does not exist within scope.
	ErrNotFound = errors.New("knowledge: not found")
	// ErrStale: CAS mismatch; the caller built on a revision that is no
	// longer the head. Replay with the fresh head.
	ErrStale = errors.New("knowledge: stale revision")
	// ErrUnavailable: transient backend condition; safe to retry with
	// backoff. Not an input problem.
	ErrUnavailable = errors.New("knowledge: unavailable")
	// ErrInvalidCursor: opaque cursor failed authentication, binding, or
	// decoding. Continuations must restart from the original first page.
	ErrInvalidCursor = fmt.Errorf("knowledge: %w: cursor", ErrInvalid)
)

// Invalidf returns an error wrapping ErrInvalid with a formatted detail.
func Invalidf(format string, args ...any) error {
	return fmt.Errorf("%w: %s", ErrInvalid, fmt.Sprintf(format, args...))
}

// Error classification helpers for the three client paths.
func IsInvalid(err error) bool     { return errors.Is(err, ErrInvalid) }
func IsConflict(err error) bool    { return errors.Is(err, ErrConflict) }
func IsNotFound(err error) bool    { return errors.Is(err, ErrNotFound) }
func IsStale(err error) bool       { return errors.Is(err, ErrStale) }
func IsUnavailable(err error) bool { return errors.Is(err, ErrUnavailable) }
