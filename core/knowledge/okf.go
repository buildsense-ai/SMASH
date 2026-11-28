package knowledge

import (
	"fmt"
	"strings"
	"time"
)

// OKF renderer contract. Output conforms to Open Knowledge Format v0.2:
// YAML frontmatter (escaped scalars), stable in-body entry anchors,
// per-claim attribution through footnotes keyed to sources[].id, a
// generated mapping, and status draft — machine-generated knowledge is
// never marked verified, and the renderer makes no model calls and
// certifies no semantic truth.
const (
	OKFVersion                 = "0.2"
	OKFTypeAgentDailyKnowledge = "Agent Daily Knowledge"
	// OKFRendererContractVersion identifies this renderer's deterministic
	// output contract; it changes only when output shape changes.
	OKFRendererContractVersion = "pledgemem-okf-0.2/1"
	okfReservedBacklinkNote    = "Inbound links are derived at export time from the stored relation graph; they are not part of this document revision's content."
)

// AnchorURI renders the stable, non-clickable internal reference for an
// anchor. It is deliberately not an HTTP URL: resolving it requires the
// authorized source-resolution read API (blog §25), and no resolvability is
// claimed by emitting it.
func AnchorURI(a Anchor) string {
	var b strings.Builder
	b.WriteString("pledgemem-knowledge:/")
	b.WriteString(string(a.Kind))
	b.WriteString("/")
	b.WriteString(a.ID)
	suffix := ""
	if a.Revision != "" {
		suffix += "@" + a.Revision
	}
	if a.DocumentID != "" {
		suffix += "?doc=" + a.DocumentID
	}
	if a.StreamID != "" {
		suffix += fmt.Sprintf("&stream=%s&offset=%d&length=%d", a.StreamID, a.ByteOffset, a.ByteLength)
	} else if a.Kind == AnchorKindSourceMemoryProjectionNode {
		suffix += "?projection=" + a.SourceProjectionRef
		suffix += "&node_revision=" + a.Revision
	} else if a.SessionID != "" {
		suffix += "?session=" + a.SessionID
	}
	b.WriteString(suffix)
	return b.String()
}

// yamlString emits a correctly escaped YAML double-quoted scalar. YAML
// double-quoted style accepts the JSON escape set, which covers control
// characters, quotes, and backslashes; anything that could be misread as a
// bool/number/null or carries YAML-special leading characters is quoted too.
func yamlString(s string) string {
	var b strings.Builder
	b.WriteByte('"')
	for _, r := range s {
		switch r {
		case '"':
			b.WriteString(`\"`)
		case '\\':
			b.WriteString(`\\`)
		case '\n':
			b.WriteString(`\n`)
		case '\r':
			b.WriteString(`\r`)
		case '\t':
			b.WriteString(`\t`)
		default:
			if r < 0x20 {
				b.WriteString(fmt.Sprintf(`\u%04x`, r))
			} else {
				b.WriteRune(r)
			}
		}
	}
	b.WriteByte('"')
	return b.String()
}

// RenderOKF renders one committed document revision to OKF v0.2. It is
// deterministic: the same revision renders byte-identical output.
func RenderOKF(d Document) (string, error) {
	if err := ValidateDocument(d); err != nil {
		return "", err
	}
	var b strings.Builder
	b.WriteString("---\n")
	fmt.Fprintf(&b, "okf_version: %s\n", OKFVersion)
	fmt.Fprintf(&b, "type: %s\n", yamlString(OKFTypeAgentDailyKnowledge))
	fmt.Fprintf(&b, "title: %s\n", yamlString(fmt.Sprintf("Agent daily knowledge — %s (%s)", d.DayKey.Date, d.DayKey.Timezone)))
	fmt.Fprintf(&b, "description: %s\n", yamlString(fmt.Sprintf("Per-day knowledge record for subject %s on %s; revision %s.", d.DayKey.Scope.AgentSubjectID, d.DayKey.Date, d.Revision)))
	fmt.Fprintf(&b, "resource: %s\n", yamlString("pledgemem-knowledge:/document/"+d.ID+"@"+d.Revision))
	fmt.Fprintf(&b, "status: %s\n", okfStatus(d))
	fmt.Fprintf(&b, "tags: [%s]\n", strings.Join(yamlStringList(okfTags(d)), ", "))
	fmt.Fprintf(&b, "generated: { by: %s, at: %s }\n", yamlString(d.GeneratedBy), d.GeneratedAt.UTC().Format("2006-01-02T15:04:05Z"))
	// sources + usage attribution: one sources entry per disclosed item,
	// id = call-local alias (the footnote join key). resource is the
	// internal anchor URI; resolution requires the authorized read API.
	b.WriteString("sources:\n")
	for _, ev := range d.Manifest.Items {
		fmt.Fprintf(&b, "  - id: %s\n", yamlString(ev.Alias))
		fmt.Fprintf(&b, "    resource: %s\n", yamlString(AnchorURI(ev.Anchor)))
		fmt.Fprintf(&b, "    title: %s\n", yamlString(okfSourceTitle(ev)))
		fmt.Fprintf(&b, "    author: %s\n", yamlString(string(ev.Role)))
		fmt.Fprintf(&b, "    last_modified: %s\n", ev.ServedAt.UTC().Format("2006-01-02T15:04:05Z"))
	}
	// producer-defined keys (OKF allows extensions): identity and coverage
	// stay inspectable without claiming OKF semantics for them.
	fmt.Fprintf(&b, "x-pledgemem-contract: %s\n", yamlString(d.ContractVersion))
	fmt.Fprintf(&b, "x-pledgemem-document-id: %s\n", yamlString(d.ID))
	fmt.Fprintf(&b, "x-pledgemem-previous-revision: %s\n", yamlString(d.PreviousRevision))
	fmt.Fprintf(&b, "x-pledgemem-manifest-contract: %s\n", yamlString(d.Manifest.ContractVersion))
	b.WriteString("---\n\n")

	fmt.Fprintf(&b, "# Agent daily knowledge — %s (%s)\n\n", d.DayKey.Date, d.DayKey.Timezone)
	if len(d.Entries) == 0 {
		b.WriteString("_No entries in this revision._\n\n")
	}
	for _, e := range d.Entries {
		// Stable entry anchor: the entry ID is the persistent join key for
		// links and cross-day references (pandoc-style heading id).
		fmt.Fprintf(&b, "## %s {#%s}\n\n", e.Title, e.ID)
		if e.Status != EntryStatusActive {
			fmt.Fprintf(&b, "_status: %s_", string(e.Status))
			if e.MergedInto != "" {
				fmt.Fprintf(&b, " into `%s`", e.MergedInto)
			}
			b.WriteString("_\n\n")
		}
		if len(e.Tags) > 0 {
			fmt.Fprintf(&b, "_tags: %s_\n\n", strings.Join(e.Tags, ", "))
		}
		b.WriteString(strings.TrimRight(e.Text, "\n"))
		b.WriteString("\n\n")
		cited := okfCitedAliases(d, e)
		for _, alias := range cited {
			fmt.Fprintf(&b, "[^%s]\n", alias)
		}
		if len(cited) > 0 {
			b.WriteString("\n")
		}
	}

	b.WriteString("## Links\n\n")
	fmt.Fprintf(&b, "_%s_\n\n", okfReservedBacklinkNote)
	wrote := false
	for _, l := range d.Links {
		if okfIsInbound(d, l) {
			continue // inbound edges rendered in a separate backlinks block
		}
		fmt.Fprintf(&b, "- %s → [%s](%s)\n", l.Kind, okfEndpointLabel(l.Target), AnchorURI(l.Target))
		wrote = true
	}
	if !wrote {
		b.WriteString("- _none_\n")
	}
	b.WriteString("\n### Inbound (backlinks, export-time view)\n\n")
	wrote = false
	for _, l := range d.Links {
		if !okfIsInbound(d, l) {
			continue
		}
		fmt.Fprintf(&b, "- ← %s [%s](%s) (%s)\n", l.Kind, okfEndpointLabel(l.Source), AnchorURI(l.Source), l.ID)
		wrote = true
	}
	if !wrote {
		b.WriteString("- _none_\n")
	}
	b.WriteString("\n")

	b.WriteString("## Coverage\n\n")
	if !d.Coverage.ReceivedWatermark.IsZero() {
		fmt.Fprintf(&b, "- received watermark: %s\n", d.Coverage.ReceivedWatermark.UTC().Format(time.RFC3339))
	}
	if !d.Coverage.IndexedWatermark.IsZero() {
		fmt.Fprintf(&b, "- indexed watermark: %s\n", d.Coverage.IndexedWatermark.UTC().Format(time.RFC3339))
	}
	for _, gap := range d.Coverage.Gaps {
		line := fmt.Sprintf("- gap: %s", gap.Kind)
		if gap.Anchor != nil {
			line += fmt.Sprintf(" [%s](%s)", okfEndpointLabel(*gap.Anchor), AnchorURI(*gap.Anchor))
		}
		if gap.Detail != "" {
			line += " — " + gap.Detail
		}
		b.WriteString(line + "\n")
	}
	b.WriteString("\n")

	b.WriteString("## Footnotes\n\n")
	for _, ev := range d.Manifest.Items {
		fmt.Fprintf(&b, "[^%s]: %s %s (%s coverage, served %s)\n",
			ev.Alias, okfSourceTitle(ev), AnchorURI(ev.Anchor), ev.Coverage, ev.ServedAt.UTC().Format(time.RFC3339))
	}
	return b.String(), nil
}

func okfStatus(d Document) string {
	for _, e := range d.Entries {
		if e.Status != EntryStatusDraft {
			continue
		}
		return string(EntryStatusDraft) // machine-generated, unreviewed content present
	}
	return "stable"
}

func okfTags(d Document) []string {
	seen := make(map[string]struct{})
	var tags []string
	for _, e := range d.Entries {
		for _, t := range e.Tags {
			if _, ok := seen[t]; ok {
				continue
			}
			seen[t] = struct{}{}
			tags = append(tags, t)
		}
	}
	return tags
}

func okfSourceTitle(ev Evidence) string {
	label := fmt.Sprintf("%s source %s", ev.Role, ev.Anchor.ID)
	if ev.Anchor.Kind == AnchorKindSessionQuery || ev.Anchor.Kind == AnchorKindSessionResult {
		label = fmt.Sprintf("%s %s@%d", ev.Role, ev.Anchor.StreamID, ev.Anchor.ByteOffset)
	}
	if ev.Coverage == DisclosureStructuralOnly {
		label += " (content not readable)"
	}
	return label
}

func okfCitedAliases(d Document, e Entry) []string {
	var out []string
	for _, a := range e.SourceAnchors {
		if alias, ok := d.Manifest.AliasFor(a); ok {
			out = append(out, alias)
		}
	}
	return out
}

// okfIsInbound reports whether link l points at an entry inside this
// document (so it reads as an inbound/backlink edge from this export).
func okfIsInbound(d Document, l Link) bool {
	return l.Target.Kind == AnchorKindKnowledgeEntry &&
		l.Target.DocumentID == d.ID &&
		d.ManifestHasEntry(l.Target.ID)
}

func (d Document) ManifestHasEntry(entryID string) bool {
	for _, e := range d.Entries {
		if e.ID == entryID {
			return true
		}
	}
	return false
}

func okfEndpointLabel(a Anchor) string {
	label := a.ID
	if a.Kind == AnchorKindKnowledgeEntry {
		label = fmt.Sprintf("entry %s", a.ID)
	}
	return label
}

func yamlStringList(in []string) []string {
	out := make([]string, len(in))
	for i, s := range in {
		out[i] = yamlString(s)
	}
	return out
}
