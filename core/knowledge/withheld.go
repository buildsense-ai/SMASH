package knowledge

import (
	"errors"
	"sort"
)

// WithheldContract names the structured explanation that accompanies a
// fail-closed read. It never carries content: only a closed reason code, the
// evidence the caller would need, and identifiers the caller can re-request.
const WithheldContract = "withheld-reasons/1"

// Withheld payloads are bounded so an explanation can never become a bulk
// enumeration surface.
const (
	MaxWithheldGraphReasons  = 16
	MaxWithheldSearchReasons = 8
)

type WithheldReasonCode string

const (
	// The pinned source row no longer exists.
	WithheldSourceMissing WithheldReasonCode = "source_missing"
	// Authorization for the source was withdrawn (tombstone, withheld
	// disposition, or the row left every readable scope).
	WithheldSourceWithdrawn WithheldReasonCode = "source_withdrawn"
	// The source exists but its bytes no longer match the recorded pin.
	WithheldRevisionDrift WithheldReasonCode = "revision_drift"
	// A proof clause failed that the classifier cannot attribute to one row.
	WithheldSourceUnverifiable WithheldReasonCode = "source_unverifiable"
	// The entry's stable identity was removed from its document head.
	WithheldEntryRemoved WithheldReasonCode = "entry_removed"
)

// Needs is the evidence that would let the withheld material be served again.
func (c WithheldReasonCode) Needs() string {
	switch c {
	case WithheldSourceMissing:
		return "original_evidence"
	case WithheldSourceWithdrawn:
		return "authorization"
	case WithheldRevisionDrift:
		return "fresh_authorized_pin"
	case WithheldEntryRemoved:
		return "current_entry"
	default:
		return "source_proof"
	}
}

// WithheldSource is the recorded source pin. For drift it is the pin the
// knowledge was written against, never the current bytes' digest: handing
// out the current pin would invite silent rebinding.
type WithheldSource struct {
	Anchor string `json:"anchor"`
	Pin    string `json:"pin,omitempty"`
}

type WithheldReason struct {
	Reason     WithheldReasonCode `json:"reason"`
	Needs      string             `json:"needs"`
	DocumentID string             `json:"document_id"`
	Revision   string             `json:"revision"`
	Day        string             `json:"day,omitempty"`
	Entries    []string           `json:"entries,omitempty"`
	Source     *WithheldSource    `json:"source,omitempty"`
}

type Withheld struct {
	Contract  string           `json:"contract"`
	Reasons   []WithheldReason `json:"reasons"`
	Truncated bool             `json:"truncated,omitempty"`
}

// NewWithheld canonicalizes reasons: deduplicated, sorted by document,
// revision, reason and source, then capped. Equal inputs encode to equal bytes.
func NewWithheld(reasons []WithheldReason, limit int) Withheld {
	seen := map[string]bool{}
	out := make([]WithheldReason, 0, len(reasons))
	for _, r := range reasons {
		r.Needs = r.Reason.Needs()
		entries := append([]string(nil), r.Entries...)
		sort.Strings(entries)
		r.Entries = entries[:0]
		for i, e := range entries {
			if i == 0 || e != entries[i-1] {
				r.Entries = append(r.Entries, e)
			}
		}
		if len(r.Entries) == 0 {
			r.Entries = nil
		}
		key := r.DocumentID + "\x00" + r.Revision + "\x00" + string(r.Reason)
		if r.Source != nil {
			key += "\x00" + r.Source.Anchor + "\x00" + r.Source.Pin
		}
		if seen[key] {
			continue
		}
		seen[key] = true
		out = append(out, r)
	}
	sort.SliceStable(out, func(i, j int) bool {
		a, b := out[i], out[j]
		if a.DocumentID != b.DocumentID {
			return a.DocumentID < b.DocumentID
		}
		if a.Revision != b.Revision {
			return a.Revision < b.Revision
		}
		if a.Reason != b.Reason {
			return a.Reason < b.Reason
		}
		return withheldSourceKey(a.Source) < withheldSourceKey(b.Source)
	})
	w := Withheld{Contract: WithheldContract, Reasons: out}
	if limit > 0 && len(out) > limit {
		w.Reasons, w.Truncated = out[:limit], true
	}
	return w
}

func withheldSourceKey(s *WithheldSource) string {
	if s == nil {
		return ""
	}
	return s.Anchor + "\x00" + s.Pin
}

// WithheldError is a stale read that knows why. It unwraps to ErrStale, so
// every existing caller keeps failing closed exactly as before.
type WithheldError struct {
	Withheld Withheld
}

func (e *WithheldError) Error() string { return ErrStale.Error() + ": withheld" }
func (e *WithheldError) Unwrap() error { return ErrStale }

// AsWithheld extracts the structured explanation from a fail-closed read.
func AsWithheld(err error) (Withheld, bool) {
	var w *WithheldError
	if errors.As(err, &w) && w != nil {
		return w.Withheld, true
	}
	return Withheld{}, false
}
