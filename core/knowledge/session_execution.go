package knowledge

// SessionExecution is a model-free, source-bound execution view. Edges encode
// recorded action/turn transitions only, never causal use or full context visibility.
// IDs are local to this view, not invented canonical result/call identities.
type SessionExecution struct {
	Contract          string                 `json:"contract"`
	Coverage          string                 `json:"coverage"`
	StepGrouping      string                 `json:"step_grouping"`
	ContextVisibility string                 `json:"context_visibility"`
	Nodes             []SessionExecutionNode `json:"nodes"`
	Edges             []SessionExecutionEdge `json:"edges"`
}
type SessionExecutionNode struct {
	ID          string  `json:"id"`
	Kind        string  `json:"kind"`
	Ordinal     int     `json:"ordinal"`
	Source      *Anchor `json:"source,omitempty"`
	Observation string  `json:"observation,omitempty"`
}
type SessionExecutionEdge struct {
	From    string `json:"from"`
	To      string `json:"to"`
	Kind    string `json:"kind"`
	Tool    string `json:"tool,omitempty"`
	Ordinal int    `json:"ordinal,omitempty"`
}
