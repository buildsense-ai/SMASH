package knowledge

// P1-05 phase 2: authorized static link views in OKF exports.
//
// RenderOKFWithLinks renders one committed document revision (byte-identical
// to RenderOKF for the same revision) and APPENDS a separate, explicit
// "authorized link view" section built exclusively from the caller-supplied,
// already-authorized and already-filtered in/out LinkPage view. The renderer
// performs no authorization, no queries, no model calls, and no truncation
// of its own: partialness is rendered exactly as the view reports it.
//
// Invariants:
//   - body/revision stability: the output PREFIX equals RenderOKF(d) byte for
//     byte; a B→A relation visible at A never changes A's document revision
//     or body;
//   - view binding: every outbound edge must source from an entry of THIS
//     document and every inbound edge must target one; Remote must be the
//     exact opposite endpoint, and a cross-document knowledge_entry remote
//     must pin its revision — otherwise the view is a forged display and is
//     rejected;
//   - separation: the view carries its own generation time and a digest over
//     the CANONICAL EDGES + PARTIAL FLAGS only — time is excluded (a pure
//     re-export does not imply links changed) and opaque MAC cursors are
//     excluded (they change across restarts and are never exported);
//   - limited metadata: typed anchors, revisions, statuses, view flags — no
//     scope identifiers exist on these types and none are invented;
//   - explicit pagination: exhausted empty pages render "(none …)"; a
//     non-exhausted page is coverage-incomplete with a generic continuation
//     statement (an unvisited budget page may simply be unsearched — the
//     renderer never claims more edges exist);
//   - duplicate link IDs within one page are rejected, not deduped silently.

import (
	"fmt"
	"strings"
	"time"
)

// OKFLinksViewSectionTitle is the deterministic heading of the appended
// view section (stable for consumers diffing exports).
const OKFLinksViewSectionTitle = "## Authorized link view (export-time)"

// OKFLinksView is one authorized, pre-filtered projection of the relations
// around a document's entries, as returned by the authorized Expand path.
// Outbound and Inbound are independent pages with independent partialness.
type OKFLinksView struct {
	// GeneratedAt is the view generation instant (UTC on render). Required
	// for an auditable authorization snapshot; excluded from the digest.
	GeneratedAt time.Time
	// Outbound / Inbound are the authorized, already permission-filtered
	// pages. Exhausted=false means coverage is incomplete and is rendered
	// as such; the continuation cursor is never exported.
	Outbound LinkPage
	Inbound  LinkPage
}

// RenderOKFWithLinks renders d exactly like RenderOKF and appends the
// authorized link view section. Output is deterministic for identical
// (document, view) inputs.
func RenderOKFWithLinks(d Document, view OKFLinksView) (string, error) {
	if err := ValidateDocument(d); err != nil {
		return "", err
	}
	if view.GeneratedAt.IsZero() {
		return "", Invalidf("okf links view requires generated_at")
	}
	bound, err := validateOKFViewBinding(d, view)
	if err != nil {
		return "", err
	}
	base, err := RenderOKF(d)
	if err != nil {
		return "", err
	}
	digest, err := HashCanonical(struct {
		DocumentRevision string          `json:"document_revision"`
		Outbound         okfViewPageView `json:"outbound"`
		Inbound          okfViewPageView `json:"inbound"`
	}{d.Revision, bound.Outbound, bound.Inbound})
	if err != nil {
		return "", err
	}
	var b strings.Builder
	b.WriteString(base)
	b.WriteString("---\n\n")
	b.WriteString(OKFLinksViewSectionTitle + "\n\n")
	fmt.Fprintf(&b, "_view digest: %s · generated at: %s · limited metadata: typed anchors, revisions, statuses only_\n\n",
		digest, view.GeneratedAt.UTC().Format(time.RFC3339))
	b.WriteString(okfLinksViewPage(d, "Outbound", true, view.Outbound))
	b.WriteString("\n")
	b.WriteString(okfLinksViewPage(d, "Inbound (backlinks)", false, view.Inbound))
	b.WriteString("\n_Partial pages: view coverage is incomplete; continue authorized expansion via the API._\n")
	return b.String(), nil
}

// okfViewPageView is the digestable view of one page: canonical edges and
// the partial flag, with the opaque MAC cursor deliberately excluded.
type okfViewPageView struct {
	Exhausted bool       `json:"exhausted"`
	Edges     []LinkEdge `json:"edges"`
}

// validateOKFViewBinding enforces per-edge binding to this document and
// returns the cursor-free digest views.
func validateOKFViewBinding(d Document, view OKFLinksView) (struct {
	Outbound okfViewPageView
	Inbound  okfViewPageView
}, error) {
	var bound struct {
		Outbound okfViewPageView
		Inbound  okfViewPageView
	}
	byID := make(map[string]Entry, len(d.Entries))
	for _, e := range d.Entries {
		byID[e.ID] = e
	}
	pages := []struct {
		name  string
		page  LinkPage
		out   bool
		bound *okfViewPageView
	}{
		{"outbound", view.Outbound, true, &bound.Outbound},
		{"inbound", view.Inbound, false, &bound.Inbound},
	}
	for _, p := range pages {
		if len(p.page.Edges) > MaxLinksPerDocument {
			return bound, Invalidf("okf links view %s page exceeds the document link bound", p.name)
		}
		seen := make(map[string]struct{}, len(p.page.Edges))
		for _, edge := range p.page.Edges {
			if err := ValidateLink(edge.Link); err != nil {
				return bound, Invalidf("okf links view %s page: %v", p.name, err)
			}
			if _, dup := seen[edge.Link.ID]; dup {
				return bound, Invalidf("okf links view %s page repeats link %s; duplicates are rejected, not deduped", p.name, edge.Link.ID)
			}
			seen[edge.Link.ID] = struct{}{}
			local, remote := edge.Link.Source, edge.Link.Target
			if !p.out {
				local, remote = edge.Link.Target, edge.Link.Source
			}
			// The local endpoint must be an entry of THIS document.
			if local.Kind != AnchorKindKnowledgeEntry || local.DocumentID != d.ID {
				return bound, Invalidf("okf links view %s page: link %s local endpoint is not an entry of document %s", p.name, edge.Link.ID, d.ID)
			}
			if _, ok := byID[local.ID]; !ok {
				return bound, Invalidf("okf links view %s page: link %s local endpoint %s does not resolve in document %s", p.name, edge.Link.ID, local.ID, d.ID)
			}
			if edge.OriginRevision != "" && !revisionPattern.MatchString(edge.OriginRevision) {
				return bound, Invalidf("okf links view %s page: invalid origin revision", p.name)
			}
			// The store may pin a blank local entry to its authored revision
			// in the read projection. The content-derived Link stays unchanged.
			projectedRemote := remote
			if remote.Kind == AnchorKindKnowledgeEntry && remote.Revision == "" &&
				remote.DocumentID == edge.Link.Source.DocumentID && edge.OriginRevision != "" {
				projectedRemote.Revision = edge.OriginRevision
			}
			if !AnchorEqual(edge.Remote, projectedRemote) {
				return bound, Invalidf("okf links view %s page: link %s remote does not match the opposite endpoint (forged view)", p.name, edge.Link.ID)
			}
			// Cross-document entry remotes must pin their revision so the
			// display resolves to exactly the cited version.
			if projectedRemote.Kind == AnchorKindKnowledgeEntry && projectedRemote.DocumentID != d.ID && projectedRemote.Revision == "" {
				return bound, Invalidf("okf links view %s page: link %s remote entry %s in document %s lacks its revision pin", p.name, edge.Link.ID, remote.ID, remote.DocumentID)
			}
			if !edge.RemoteStatus.IsValid() {
				return bound, Invalidf("okf links view %s page: unknown remote status %q", p.name, string(edge.RemoteStatus))
			}
		}
		*p.bound = okfViewPageView{Exhausted: p.page.Exhausted, Edges: p.page.Edges}
	}
	return bound, nil
}

// okfLinksViewPage renders one authorized page. Empty+exhausted renders an
// explicit none; a non-exhausted page is coverage-incomplete with a generic
// continuation statement (an unvisited page may simply be unsearched).
func okfLinksViewPage(d Document, title string, outbound bool, page LinkPage) string {
	var b strings.Builder
	fmt.Fprintf(&b, "### %s (authorized page)\n\n", title)
	state := "complete"
	if !page.Exhausted {
		state = "partial — coverage incomplete; continue authorized expansion"
	}
	fmt.Fprintf(&b, "_page state: %s_\n\n", state)
	if len(page.Edges) == 0 {
		if page.Exhausted {
			b.WriteString("- (none on this authorized page)\n")
		} else {
			b.WriteString("- (no edges emitted on this partial page)\n")
		}
		return b.String()
	}
	for _, edge := range page.Edges {
		b.WriteString(okfLinksViewEdge(d, outbound, edge))
	}
	return b.String()
}

func okfLinksViewEdge(d Document, outbound bool, edge LinkEdge) string {
	local, remote := edge.Link.Source, edge.Link.Target
	arrow := "→"
	verb := string(edge.Link.Kind)
	if !outbound {
		local, remote = edge.Link.Target, edge.Link.Source
		arrow = "←"
		verb = fromVerb(edge.Link.Kind)
	}
	remote = edge.Remote
	localLabel := local.ID
	if entry, ok := okfEntryByID(d, local.ID); ok {
		// Bind to the body's stable heading anchor: [title](#ake-…).
		localLabel = fmt.Sprintf("[%s](#%s)", entry.Title, entry.ID)
	} else {
		localLabel = fmt.Sprintf("`%s`", localLabel)
	}
	line := fmt.Sprintf("- %s %s %s", arrow, verb, localLabel)
	if remote.Kind == AnchorKindKnowledgeEntry && remote.DocumentID == d.ID {
		if entry, ok := okfEntryByID(d, remote.ID); ok {
			line += fmt.Sprintf(" ↔ [%s](#%s)", entry.Title, entry.ID)
		}
	} else {
		// Remote IDs are charset-restricted by validation, but the label is
		// still a code span so no markdown structure can be injected.
		line += fmt.Sprintf(" `%s` <%s>", okfEndpointLabel(remote), AnchorURI(remote))
		if pins := okfRemotePins(remote); pins != "" {
			line += " " + pins
		}
	}
	if edge.RemoteStatus != EdgeResolved {
		line += fmt.Sprintf(" (**status: %s**)", edge.RemoteStatus)
	}
	return line + "\n"
}

// fromVerb renders the inbound reading of a relation kind at the target end
// (B supplements A, seen at A: "← supplemented by B").
func fromVerb(kind LinkKind) string {
	switch kind {
	case LinkKindRequires:
		return "requires"
	case LinkKindSupplements:
		return "supplemented by"
	case LinkKindCorrects:
		return "corrected by"
	case LinkKindContinues:
		return "continued by"
	case LinkKindDerivedFrom:
		return "derived from"
	case LinkKindUsed:
		return "used by"
	default:
		return string(kind)
	}
}

func okfEntryByID(d Document, entryID string) (Entry, bool) {
	for _, e := range d.Entries {
		if e.ID == entryID {
			return e, true
		}
	}
	return Entry{}, false
}

// okfRemotePins renders the exact remote holding document and revision when
// the remote is a pinned cross-document knowledge entry (multi-entry
// exactness), and nothing for domains that pin identity in the URI itself.
func okfRemotePins(remote Anchor) string {
	if remote.Kind != AnchorKindKnowledgeEntry {
		return ""
	}
	return fmt.Sprintf("(doc %s rev %s)", remote.DocumentID, remote.Revision)
}
