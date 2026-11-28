package knowledge

import (
	"context"
	"errors"
	"fmt"
)

// GraphContractVersion is independent of the immutable daily document format.
// Daily entries are memory nodes; a Skill is an optional source/artifact, never
// a prerequisite for admitting or retrieving a memory.
const GraphContractVersion = "memory-graph/1"

const (
	MaxGraphSeeds = (16 << 20) / 128
	// Default ceilings are resource policy defaults. Deployments can install
	// different ceilings on AgentKnowledgeStore via SetGraphLimits.
	MaxGraphNodes          = (16 << 20) / 128
	MaxGraphEdges          = (16 << 20) / 128
	MaxGraphBytes          = 16 << 20
	MaxGraphDocumentBytes  = 64 << 20
	DefaultGraphNodeBudget = 256
	DefaultGraphEdgeBudget = 2048
	DefaultGraphByteBudget = 2 << 20
)

type GraphLimits struct {
	MaxSeeds             int
	MaxNodes             int
	MaxEdges             int
	MaxEncodedBytes      int
	MaxDocumentBytes     int
	DefaultNodes         int
	DefaultEdges         int
	DefaultEncodedBytes  int
	DefaultDocumentBytes int
}

func DefaultGraphLimits() GraphLimits {
	limits, _ := GraphLimitsForMaxEncodedBytes(MaxGraphBytes)
	return limits
}

// GraphLimitsForMaxEncodedBytes derives count guards from a single encoded
// resource ceiling. The 128-byte divisor is conservative: every graph node,
// edge, and seed includes at least two pinned 64-character revisions or IDs.
// Counts therefore cannot become a smaller independent business-volume cap.
func GraphLimitsForMaxEncodedBytes(maxEncodedBytes int) (GraphLimits, error) {
	maxInt := int(^uint(0) >> 1)
	if maxEncodedBytes < 256 || maxEncodedBytes > maxInt/4 {
		return GraphLimits{}, Invalidf("graph encoded-byte ceiling out of range")
	}
	maxCount := maxEncodedBytes / 128
	if maxCount < 1 {
		maxCount = 1
	}
	defaultBytes := DefaultGraphByteBudget
	if defaultBytes > maxEncodedBytes {
		defaultBytes = maxEncodedBytes
	}
	defaultCount := defaultBytes / 128
	if defaultCount < 1 {
		defaultCount = 1
	}
	limits := GraphLimits{
		MaxSeeds: maxCount, MaxNodes: maxCount, MaxEdges: maxCount,
		MaxEncodedBytes: maxEncodedBytes, MaxDocumentBytes: 4 * maxEncodedBytes,
		DefaultNodes: defaultCount, DefaultEdges: defaultCount,
		DefaultEncodedBytes: defaultBytes, DefaultDocumentBytes: 4 * maxEncodedBytes,
	}
	return limits, limits.Validate()
}

func (l GraphLimits) Validate() error {
	minMaxCount := l.MaxEncodedBytes / 128
	minDefaultCount := l.DefaultEncodedBytes / 128
	if l.MaxSeeds < minMaxCount || l.MaxNodes < minMaxCount || l.MaxEdges < minMaxCount ||
		l.MaxEncodedBytes < 256 || l.MaxDocumentBytes < 1 ||
		l.DefaultNodes < minDefaultCount || l.DefaultNodes > l.MaxNodes || l.DefaultEdges < minDefaultCount || l.DefaultEdges > l.MaxEdges ||
		l.DefaultEncodedBytes < 256 || l.DefaultEncodedBytes > l.MaxEncodedBytes ||
		l.DefaultDocumentBytes < 1 || l.DefaultDocumentBytes > l.MaxDocumentBytes {
		return Invalidf("invalid graph resource limits")
	}
	return nil
}

// ErrGraphBudget means the entire required closure could not be returned.
// Callers must not fall back to delivering the seed alone as a complete graph.
var ErrGraphBudget = errors.New("knowledge graph closure exceeds budget")

// These wrapped errors carry only the exhausted request dimension.
var (
	ErrGraphNodes         = fmt.Errorf("%w: nodes", ErrGraphBudget)
	ErrGraphEdges         = fmt.Errorf("%w: edges", ErrGraphBudget)
	ErrGraphEncodedBytes  = fmt.Errorf("%w: encoded bytes", ErrGraphBudget)
	ErrGraphDocumentBytes = fmt.Errorf("%w: document bytes", ErrGraphBudget)
)

// GraphQuery accepts exact entry versions obtained from search/read. ByteBudget
// covers the complete serialized Graph, including relation and provenance data.
// DocumentByteBudget bounds immutable revision data fetched to establish closure.
type GraphQuery struct {
	Seeds              []Anchor `json:"seeds"`
	NodeBudget         int      `json:"node_budget,omitempty"`
	EdgeBudget         int      `json:"edge_budget,omitempty"`
	ByteBudget         int      `json:"byte_budget,omitempty"`
	DocumentByteBudget int      `json:"document_byte_budget,omitempty"`
}

func NormalizeGraphQuery(q GraphQuery) (GraphQuery, error) {
	return NormalizeGraphQueryWithLimits(q, DefaultGraphLimits())
}

func NormalizeGraphQueryWithLimits(q GraphQuery, limits GraphLimits) (GraphQuery, error) {
	if err := limits.Validate(); err != nil {
		return q, err
	}
	if len(q.Seeds) == 0 || len(q.Seeds) > limits.MaxSeeds {
		return q, Invalidf("graph requires 1..%d seeds", limits.MaxSeeds)
	}
	for _, a := range q.Seeds {
		if a.Kind != AnchorKindKnowledgeEntry || a.Revision == "" {
			return q, Invalidf("graph seeds must be pinned knowledge entries")
		}
		if err := ValidateAnchor(a); err != nil {
			return q, err
		}
	}
	if q.NodeBudget == 0 {
		q.NodeBudget = limits.DefaultNodes
	}
	if q.EdgeBudget == 0 {
		q.EdgeBudget = limits.DefaultEdges
	}
	if q.ByteBudget == 0 {
		q.ByteBudget = limits.DefaultEncodedBytes
	}
	if q.DocumentByteBudget == 0 {
		q.DocumentByteBudget = limits.DefaultDocumentBytes
	}
	if q.NodeBudget < 1 || q.NodeBudget > limits.MaxNodes || q.EdgeBudget < 1 || q.EdgeBudget > limits.MaxEdges ||
		q.ByteBudget < 256 || q.ByteBudget > limits.MaxEncodedBytes || q.DocumentByteBudget < 1 || q.DocumentByteBudget > limits.MaxDocumentBytes {
		return q, Invalidf("graph budget out of range")
	}
	return q, nil
}

type GraphNode struct {
	HeadRevision  string      `json:"head_revision"`
	CurrentStatus EntryStatus `json:"current_status"`
	Anchor        Anchor      `json:"anchor"`
	Day           string      `json:"day"`
	Entry         Entry       `json:"entry"`
}

// Link is the original canonical relation. Source and Target resolve its local
// blank revisions using DocumentRevision, without changing Link.ID or bytes.
// Multiple revisions of a stable entry may appear together; no equivalence or
// applicability to another version is inferred from sharing an entry ID.
type GraphEdge struct {
	Link             Link   `json:"link"`
	Source           Anchor `json:"source"`
	Target           Anchor `json:"target"`
	DocumentRevision string `json:"document_revision"`
}

// Graph is a required-context closure, read in one database snapshot. Requires
// follows source -> target; corrections/supplements include both endpoints.
// Related/continues and raw/Skill evidence remain available through expand and
// source/read, rather than being promoted to required dependencies or use proof.
type Graph struct {
	Contract        string      `json:"contract"`
	Seeds           []Anchor    `json:"seeds"`
	Nodes           []GraphNode `json:"nodes"`
	Edges           []GraphEdge `json:"edges"`
	ClosureComplete bool        `json:"closure_complete"`
}

type GraphQueryPolicy interface {
	NormalizeGraphQuery(GraphQuery) (GraphQuery, error)
}

type GraphReader interface {
	ReadGraph(context.Context, Scope, GraphQuery) (Graph, error)
}
