package knowledge

import (
	"fmt"
	"strings"
	"testing"
	"time"
)

func TestOKFLinkViewCanonicalBacklinkAtTargetWithoutRevisionChange(t *testing.T) {
	// Canonical B→A: rendering the authorized inbound page AT A (day-1 doc)
	// must show B's supplement edge with B's exact remote document+revision
	// pins, while A's document bytes (prefix) stay unchanged.
	doc := buildTestDocument(t, "")
	entry := doc.Entries[0]
	localA := Anchor{Kind: AnchorKindKnowledgeEntry, ID: entry.ID, DocumentID: doc.ID}
	remoteB := Anchor{Kind: AnchorKindKnowledgeEntry, ID: "ake-" + strings.Repeat("f", 24), DocumentID: "akd-" + strings.Repeat("e", 24), Revision: "akr-" + strings.Repeat("d", 64)}
	view := OKFLinksView{
		GeneratedAt: time.Date(2026, 10, 9, 9, 0, 0, 0, time.UTC),
		Inbound: LinkPage{Edges: []LinkEdge{{
			Link: func() Link {
				l := Link{Kind: LinkKindSupplements, Source: remoteB, Target: localA}
				l.ID, _ = DeriveLinkID(l)
				return l
			}(),
			Remote:       remoteB,
			RemoteStatus: EdgeResolved,
		}}, Exhausted: true},
	}
	out, err := RenderOKFWithLinks(doc, view)
	if err != nil {
		t.Fatalf("render: %v", err)
	}
	if !strings.HasPrefix(out, mustRenderOKF(t, doc)) {
		t.Fatal("inbound view changed the target document bytes")
	}
	for _, want := range []string{
		"- ← supplemented by [" + entry.Title + "](#" + entry.ID + ")",
		fmt.Sprintf("`entry %s` <pledgemem-knowledge:/knowledge_entry/%s@%s?doc=%s> (doc %s rev %s)",
			remoteB.ID, remoteB.ID, remoteB.Revision, remoteB.DocumentID, remoteB.DocumentID, remoteB.Revision),
	} {
		if !strings.Contains(out, want) {
			t.Fatalf("missing exact remote pin line:\nwant %q\nin:\n%s", want, out)
		}
	}
}

func TestOKFLinkViewPartialAndStatusesExplicit(t *testing.T) {
	doc := buildTestDocument(t, "")
	view := OKFLinksView{
		GeneratedAt: time.Date(2026, 10, 9, 10, 0, 0, 0, time.UTC),
		Outbound: LinkPage{Edges: []LinkEdge{
			{Link: doc.Links[2], Remote: doc.Links[2].Target, RemoteStatus: EdgeResolved},
			{Link: doc.Links[1], Remote: doc.Links[1].Target, RemoteStatus: EdgeTargetMissing},
		}, Exhausted: false}, // more edges exist server-side
	}
	out, err := RenderOKFWithLinks(doc, view)
	if err != nil {
		t.Fatalf("render: %v", err)
	}
	if !strings.Contains(out, "_page state: partial — coverage incomplete; continue authorized expansion_") {
		t.Fatalf("partial page must be explicit:\n%s", out)
	}
	if !strings.Contains(out, "(**status: target_missing**)") {
		t.Fatalf("missing/revoked endpoints must carry explicit status:\n%s", out)
	}
	if !strings.Contains(out, "coverage is incomplete; continue authorized expansion") {
		t.Fatal("partial page must disclaim completeness")
	}
	// Revoked status renders distinctly.
	view.Outbound.Edges[1].RemoteStatus = EdgeSourceRevoked
	out2, err := RenderOKFWithLinks(doc, view)
	if err != nil {
		t.Fatalf("render revoked: %v", err)
	}
	if !strings.Contains(out2, "(**status: source_revoked**)") {
		t.Fatalf("revoked status missing:\n%s", out2)
	}
}

func TestOKFLinkViewRejectsForgedRemoteAndDuplicateLinks(t *testing.T) {
	doc := buildTestDocument(t, "")
	// Forged remote: Remote rewritten to an anchor that is not the opposite
	// endpoint of the link.
	forged := OKFLinksView{
		GeneratedAt: time.Date(2026, 10, 9, 12, 0, 0, 0, time.UTC),
		Outbound: LinkPage{Edges: []LinkEdge{{
			Link:         doc.Links[2],
			Remote:       Anchor{Kind: AnchorKindGraphNode, ID: "forged_node", SessionID: "sessX"},
			RemoteStatus: EdgeResolved,
		}}, Exhausted: true},
	}
	if _, err := RenderOKFWithLinks(doc, forged); err == nil || !IsInvalid(err) {
		t.Fatalf("forged remote must be rejected, got %v", err)
	}
	// Cross-document entry remote without a revision pin is a forged display.
	unpinned := OKFLinksView{
		GeneratedAt: time.Date(2026, 10, 9, 12, 0, 0, 0, time.UTC),
		Inbound: LinkPage{Edges: []LinkEdge{{
			Link: Link{
				Kind:   LinkKindSupplements,
				Source: Anchor{Kind: AnchorKindKnowledgeEntry, ID: "ake-" + strings.Repeat("f", 24), DocumentID: "akd-" + strings.Repeat("e", 24)},
				Target: Anchor{Kind: AnchorKindKnowledgeEntry, ID: doc.Entries[0].ID, DocumentID: doc.ID},
			},
			Remote:       Anchor{Kind: AnchorKindKnowledgeEntry, ID: "ake-" + strings.Repeat("f", 24), DocumentID: "akd-" + strings.Repeat("e", 24)},
			RemoteStatus: EdgeResolved,
		}}, Exhausted: true},
	}
	if _, err := RenderOKFWithLinks(doc, unpinned); err == nil || !IsInvalid(err) {
		t.Fatalf("unpinned cross-document remote must be rejected, got %v", err)
	}
	// Duplicate link IDs within one page are rejected, not silently deduped.
	dupEdge := LinkEdge{Link: doc.Links[2], Remote: doc.Links[2].Target, RemoteStatus: EdgeResolved}
	duplicated := OKFLinksView{
		GeneratedAt: time.Date(2026, 10, 9, 12, 0, 0, 0, time.UTC),
		Outbound:    LinkPage{Edges: []LinkEdge{dupEdge, dupEdge}, Exhausted: true},
	}
	if _, err := RenderOKFWithLinks(doc, duplicated); err == nil || !IsInvalid(err) {
		t.Fatalf("duplicate link ids must be rejected, got %v", err)
	}
}

func mustRenderOKF(t *testing.T, d Document) string {
	t.Helper()
	out, err := RenderOKF(d)
	if err != nil {
		t.Fatalf("RenderOKF: %v", err)
	}
	return out
}
