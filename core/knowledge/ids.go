package knowledge

import (
	"bytes"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"sort"
)

const (
	hashPrefix = "sha256:"
	// ak* labels: document/entry IDs truncate sha256 to 24 hex (96 bits;
	// ~1e-10 birthday collision at 4B items). Content revisions and link IDs
	// carry the FULL 64-hex digest. The store must compare ID bytes: a
	// document-ID collision with different day-key material fails with
	// ErrConflict — it is never overwritten or no-op'd.
	idHexLen         = 24
	revHexLen        = 64
	documentIDPrefix = "akd-"
	revisionPrefix   = "akr-"
	entryIDPrefix    = "ake-"
	linkIDPrefix     = "akl-"
)

// canonicalJSONBytes encodes v deterministically (map keys sorted by
// encoding/json, structs in field order, no HTML escaping).
func canonicalJSONBytes(v any) ([]byte, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

// HashCanonical returns "sha256:<64hex>" over the canonical JSON encoding
// of v. This is the full-strength integrity hash; ak* identifiers are
// shorter labels derived from the same family.
func HashCanonical(v any) (string, error) {
	b, err := canonicalJSONBytes(v)
	if err != nil {
		return "", err
	}
	return HashText(string(b)), nil
}

// HashText returns "sha256:<64hex>" over the raw bytes of s.
func HashText(s string) string {
	sum := sha256.Sum256([]byte(s))
	return hashPrefix + hex.EncodeToString(sum[:])
}

func truncatedID(prefix string, material []byte) string {
	sum := sha256.Sum256(material)
	return prefix + hex.EncodeToString(sum[:])[:idHexLen]
}

func fullID(prefix string, material []byte) string {
	sum := sha256.Sum256(material)
	return prefix + hex.EncodeToString(sum[:])
}

// DeriveDocumentID deterministically maps a day key to the day document ID.
// Date and timezone participate in the identity; entry IDs never do.
func DeriveDocumentID(dk DayKey) (string, error) {
	if err := ValidateDayKey(dk); err != nil {
		return "", err
	}
	b, err := canonicalJSONBytes(struct {
		PrincipalID    string
		AgentSubjectID string
		MemoryScopeID  string
		Date           string
		Timezone       string
	}{dk.Scope.PrincipalID, dk.Scope.AgentSubjectID, dk.Scope.MemoryScopeID, dk.Date, dk.Timezone})
	if err != nil {
		return "", err
	}
	return truncatedID(documentIDPrefix, b), nil
}

// revisionSubstance is exactly what a revision hashes: content plus chain
// position. Wall-clock fields (Evidence.ServedAt, SourceMarker,
// GeneratedAt/By) are projected out so identical-input replay derives the
// same revision and the store can no-op it.
type revisionSubstance struct {
	ContractVersion  string
	DayKey           DayKey
	PreviousRevision string
	Entries          []Entry
	Links            []Link
	Manifest         revisionManifest
	Coverage         DayCoverage
}

// revisionEvidence is the hashed projection of a manifest item: everything
// identity-bearing, nothing wall-clock.
type revisionEvidence struct {
	Alias       string
	Anchor      Anchor
	Role        SourceRole
	ContentHash string
	Coverage    DisclosureCoverage
	ByteOffset  int64
	ByteLength  int64
}

type revisionManifest struct {
	ContractVersion string
	Items           []revisionEvidence
}

// DeriveRevision derives the immutable document revision for d. It must be
// set on Document.Revision before validation and persistence. Semantically
// nil slices are canonicalized to empty BEFORE hashing so nil and [] derive
// the identical revision (canonical-nil rule; callers that computed a
// revision pre-normalization and stores that normalize post-hoc agree).
func DeriveRevision(d Document) (string, error) {
	d = canonicalDocumentSlices(d)
	rm := revisionManifest{ContractVersion: d.Manifest.ContractVersion}
	for _, ev := range d.Manifest.Items {
		rm.Items = append(rm.Items, revisionEvidence{
			Alias:       ev.Alias,
			Anchor:      ev.Anchor,
			Role:        ev.Role,
			ContentHash: ev.ContentHash,
			Coverage:    ev.Coverage,
			ByteOffset:  ev.ByteOffset,
			ByteLength:  ev.ByteLength,
		})
	}
	sub := revisionSubstance{
		ContractVersion:  d.ContractVersion,
		DayKey:           d.DayKey,
		PreviousRevision: d.PreviousRevision,
		Entries:          d.Entries,
		Links:            d.Links,
		Manifest:         rm,
		Coverage:         d.Coverage,
	}
	b, err := canonicalJSONBytes(sub)
	if err != nil {
		return "", err
	}
	return fullID(revisionPrefix, b), nil
}

// DeriveLinkID derives the content-based link ID from the relation's kind
// and endpoint (and supporting) anchors. Supporting order is normalized so
// the same relation always derives the same ID and replays collapse.
func DeriveLinkID(l Link) (string, error) {
	if err := ValidateAnchor(l.Source); err != nil {
		return "", err
	}
	if err := ValidateAnchor(l.Target); err != nil {
		return "", err
	}
	supporting := make([]string, 0, len(l.Supporting))
	for _, a := range l.Supporting {
		if err := ValidateAnchor(a); err != nil {
			return "", err
		}
		b, err := canonicalJSONBytes(a)
		if err != nil {
			return "", err
		}
		supporting = append(supporting, string(b))
	}
	sort.Strings(supporting)
	b, err := canonicalJSONBytes(struct {
		Kind       LinkKind
		Source     Anchor
		Target     Anchor
		Supporting []string
	}{l.Kind, l.Source, l.Target, supporting})
	if err != nil {
		return "", err
	}
	return fullID(linkIDPrefix, b), nil
}

// NewEntryID mints a fresh stable entry identity (crypto-random).
func NewEntryID() (string, error) {
	buf := make([]byte, 12)
	if _, err := rand.Read(buf); err != nil {
		return "", fmt.Errorf("knowledge: mint entry id: %w", err)
	}
	return entryIDPrefix + hex.EncodeToString(buf), nil
}

// DeriveEntryID deterministically derives an entry ID for writers that need
// replay-stable identities (e.g. merge pipelines). documentID anchors it to
// the first document that minted the entry; ordinal disambiguates entries
// minted together.
func DeriveEntryID(documentID string, ordinal int, contentHash string) (string, error) {
	if !documentIDPattern.MatchString(documentID) {
		return "", Invalidf("derive entry id: document id %q is not a knowledge document id", documentID)
	}
	if ordinal < 0 {
		return "", Invalidf("derive entry id: negative ordinal %d", ordinal)
	}
	b, err := canonicalJSONBytes(struct {
		DocumentID  string
		Ordinal     int
		ContentHash string
	}{documentID, ordinal, contentHash})
	if err != nil {
		return "", err
	}
	return truncatedID(entryIDPrefix, b), nil
}
