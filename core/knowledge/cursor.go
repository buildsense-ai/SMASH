package knowledge

import (
	"bytes"
	"crypto/hmac"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
)

// Cursor domains prevent a search cursor from being replayed into expand or
// read. The MAC covers the domain, so cross-domain replay is rejected even
// before the payload is inspected.
const (
	CursorDomainSearch = "knowledge/search"
	CursorDomainRead   = "knowledge/read"
	CursorDomainExpand = "knowledge/expand"
)

const (
	cursorVersion   = 1
	cursorKeyMinLen = 16
)

// CursorCodec produces and verifies opaque, self-authenticating page
// cursors. A cursor is an HMAC-SHA256-signed token binding the page payload
// to one domain and one exact query (and whatever the service includes in
// the binding struct — typically the scope): digest-only bindings are
// forgeable and were rejected. Scope authorization is additionally
// re-applied at read time on every page; the cursor never carries
// authorization by itself.
type CursorCodec struct {
	key []byte
}

// NewCursorCodec requires a server-held secret of at least 16 bytes.
func NewCursorCodec(key []byte) (*CursorCodec, error) {
	if len(key) < cursorKeyMinLen {
		return nil, Invalidf("cursor codec key must be at least %d bytes, got %d", cursorKeyMinLen, len(key))
	}
	return &CursorCodec{key: append([]byte(nil), key...)}, nil
}

// CursorPayload is the server-side paging state carried inside the token.
type CursorPayload struct {
	Offset  int    `json:"offset"`   // offset into the bound, deterministic result order
	LastKey string `json:"last_key"` // opaque sort key of the last emitted row
}

type cursorEnvelope struct {
	Version int           `json:"v"`
	Domain  string        `json:"d"`
	Binding string        `json:"b"` // hex HMAC of the bound query (and scope)
	Payload CursorPayload `json:"p"`
	MAC     string        `json:"m"` // hex HMAC over v|d|b|p
}

func (c *CursorCodec) mac(parts ...[]byte) string {
	h := hmac.New(sha256.New, c.key)
	for _, p := range parts {
		h.Write(p)
		h.Write([]byte{0})
	}
	return hex.EncodeToString(h.Sum(nil))
}

// Encode issues a cursor for one page continuation. binding is the exact
// query object (plus scope) the continuation must match.
func (c *CursorCodec) Encode(domain string, binding any, p CursorPayload) (string, error) {
	if domain == "" {
		return "", Invalidf("cursor encode requires a domain")
	}
	bb, err := canonicalJSONBytes(binding)
	if err != nil {
		return "", err
	}
	env := cursorEnvelope{
		Version: cursorVersion,
		Domain:  domain,
		Binding: c.mac([]byte(domain), bb),
		Payload: p,
	}
	pb, err := canonicalJSONBytes(p)
	if err != nil {
		return "", err
	}
	env.MAC = c.mac([]byte{byte(cursorVersion)}, []byte(domain), []byte(env.Binding), pb)
	raw, err := canonicalJSONBytes(env)
	if err != nil {
		return "", err
	}
	return base64.RawURLEncoding.EncodeToString(raw), nil
}

// Decode verifies and opens a cursor. Any tamper, version drift, domain or
// query/scope mismatch, or malformed token returns an error wrapping
// ErrInvalidCursor; callers must treat it as a bad request, not a replay hint.
func (c *CursorCodec) Decode(domain string, binding any, token string) (CursorPayload, error) {
	raw, err := base64.RawURLEncoding.DecodeString(token)
	if err != nil {
		return CursorPayload{}, ErrInvalidCursor
	}
	var env cursorEnvelope
	dec := json.NewDecoder(bytes.NewReader(raw))
	if err := dec.Decode(&env); err != nil {
		return CursorPayload{}, ErrInvalidCursor
	}
	if env.Version != cursorVersion || env.Domain != domain {
		return CursorPayload{}, ErrInvalidCursor
	}
	bb, err := canonicalJSONBytes(binding)
	if err != nil {
		return CursorPayload{}, ErrInvalidCursor
	}
	wantBinding := c.mac([]byte(domain), bb)
	if !hmac.Equal([]byte(env.Binding), []byte(wantBinding)) {
		return CursorPayload{}, ErrInvalidCursor
	}
	pb, err := canonicalJSONBytes(env.Payload)
	if err != nil {
		return CursorPayload{}, ErrInvalidCursor
	}
	wantMAC := c.mac([]byte{byte(cursorVersion)}, []byte(domain), []byte(env.Binding), pb)
	if !hmac.Equal([]byte(env.MAC), []byte(wantMAC)) {
		return CursorPayload{}, ErrInvalidCursor
	}
	if env.Payload.Offset < 0 || env.Payload.LastKey == "" {
		return CursorPayload{}, ErrInvalidCursor
	}
	return env.Payload, nil
}
