// Package vocab holds the pure value types that more than one layer needs to
// name. It is a leaf: it imports nothing internal, holds no I/O, no validation
// and no policy. That is the whole point — a package that only needs to *talk
// about* a scope must not take a dependency on the knowledge document engine
// (reading, hashing, publication) just to name one.
//
// Types are re-exported from their historical homes with aliases
// (e.g. `type Scope = vocab.Scope` in internal/knowledge), so existing call
// sites keep compiling and the migration can proceed one type at a time.
package vocab

// Scope is the validated, server-derived ownership triple. Callers never
// supply it from request fields: the service layer resolves it from the
// authenticated device/principal and the bound AgentSubject, and the store
// revalidates the subject->private-scope binding inside its transaction.
type Scope struct {
	PrincipalID    string `json:"principal_id"`
	AgentSubjectID string `json:"agent_subject_id"`
	MemoryScopeID  string `json:"memory_scope_id"`
}
