package knowledge

import "context"

// Skill discovery exposes immutable published version candidates. It does not
// certify activation, source readability, execution success or review authority.
type SkillSourceHit struct {
	Anchor      Anchor `json:"anchor"`
	Handle      string `json:"handle"`
	Description string `json:"description"`
	Version     int    `json:"version"`
	PublishedAt int64  `json:"published_at_ms"`
}
type SkillSourcePage struct {
	Hits       []SkillSourceHit `json:"hits"`
	NextCursor string           `json:"next_cursor,omitempty"`
	Exhausted  bool             `json:"exhausted"`
}
type SkillSourceSearcher interface {
	SearchSkillSources(context.Context, Scope, SearchQuery) (SkillSourcePage, error)
}
