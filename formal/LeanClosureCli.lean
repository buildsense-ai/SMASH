/-
  LeanClosureCli
  ==============
  JSONL CLI wrapper around:
    - `SmashFormal.Closure.readClosure` & `SmashFormal.Closure.readDelivery`
    - `SmashFormal.Gate.closureHealthy` ($W^\uparrow_T$) & `SmashFormal.Gate.gateEval` (`.rowLevel`, `.closureAware`)
    - `SmashFormal.Guard.recordClosure` & `SmashFormal.Guard.withheldSet` ($W^*_T$)

  Used by `formal/verify_closure_parity.py` for 3-way set-exact differential parity against
  Python (`experiments/beam-unified/unified_pull.py` `closure_bfs_py`) and Go (`core/cmd/pledge-guard`).
-/

import Lean.Data.Json
import SmashFormal.Closure
import SmashFormal.Gate
import SmashFormal.Guard

open Lean
open SmashFormal.Closure
open SmashFormal.Gate
open SmashFormal.Guard

private def trimLineEnd (s : String) : String :=
  let cs := s.toList.dropWhile (fun c => c == '\n' || c == '\r')
  String.ofList (cs.reverse.dropWhile (fun c => c == '\n' || c == '\r')).reverse

private def anchorId (a : Anchor) : String :=
  s!"{a.doc}@{a.rev}:{a.eid}"

private def linkKindToStr : LinkKind → String
  | .requires    => "requires"
  | .corrects    => "corrects"
  | .supplements => "supplements"
  | .related     => "related"
  | .continues   => "continues"
  | .derivedFrom => "derived_from"
  | .used        => "used"

private def parseLinkKind : String → LinkKind
  | "requires"     => .requires
  | "corrects"     => .corrects
  | "supplements"  => .supplements
  | "continues"    => .continues
  | "derived_from" => .derivedFrom
  | "used"         => .used
  | _              => .related

private def parseEntryStatus : String → EntryStatus
  | "withdrawn" => .withdrawn
  | _           => .active

private def withheldReasonToStr : WithheldReason → String
  | .missingEntry      => "missing_entry"
  | .entryRemoved      => "entry_removed"
  | .entryRetired      => "entry_retired"
  | .missingRevision   => "missing_revision"
  | .missingProjection => "missing_projection"
  | .missingSource     => "missing_source"
  | .withdrawnSource   => "withdrawn_source"
  | .contentDrift      => "content_drift"
  | .depthExceeded     => "depth_exceeded"

private def budgetDimToStr : BudgetDim → String
  | .nodes        => "nodes"
  | .edges        => "edges"
  | .docBytes     => "doc_bytes"
  | .encodedBytes => "encoded_bytes"

private def getOptObj (j : Json) (field : String) : Json :=
  match j.getObjVal? field with
  | .ok sub => sub
  | .error _ => .null

private def getOptArr (j : Json) (field : String) : Array Json :=
  match j.getObjVal? field with
  | .ok (.arr a) => a
  | _            => #[]

private def getOptStr (j : Json) (field : String) : String :=
  match j.getObjVal? field >>= Json.getStr? with
  | .ok s => s
  | _     => ""

private def getOptNullableStr (j : Json) (field : String) : Option String :=
  match j.getObjVal? field with
  | .ok (.str s) => some s
  | _            => none

private def getOptBool (j : Json) (field : String) : Bool :=
  match j.getObjVal? field >>= Json.getBool? with
  | .ok b => b
  | _     => false

private def getOptNat (j : Json) (field : String) (defaultVal : Nat := 0) : Nat :=
  match j.getObjVal? field >>= Json.getNat? with
  | .ok n => n
  | _     => defaultVal

private def parseAnchor (j : Json) : Anchor :=
  { doc := getOptStr j "doc"
  , rev := getOptNat j "rev" 1
  , eid := getOptStr j "eid"
  }

private def parseSource (j : Json) : SourceRecord :=
  { sourceId  := getOptStr j "source_id"
  , content   := getOptStr j "content"
  , withdrawn := getOptBool j "withdrawn"
  }

private def parseProjection (j : Json) : ProjectionRecord :=
  { projectionId := getOptStr j "projection_id"
  , sourceId     := getOptStr j "source_id"
  , parentId     := getOptNullableStr j "parent_id"
  , sliceText    := getOptStr j "slice_text"
  , digest       := getOptStr j "digest"
  }

private def parseManifest (j : Json) : ManifestItem :=
  { doc          := getOptStr j "doc"
  , rev          := getOptNat j "rev" 1
  , projectionId := getOptStr j "projection_id"
  }

private def parseHead (j : Json) : DocHead :=
  { doc     := getOptStr j "doc"
  , headRev := getOptNat j "head_rev" 1
  }

private def parseEntry (j : Json) : StoredEntry :=
  { anchor    := parseAnchor j
  , bodyBytes := getOptNat j "body_bytes" 0
  , status    := parseEntryStatus (getOptStr j "status")
  }

private def parseStoredLink (j : Json) : StoredLink :=
  { kind := parseLinkKind (getOptStr j "kind")
  , src  := parseAnchor (getOptObj j "src")
  , dst  := parseAnchor (getOptObj j "dst")
  }

private def parseSnapshot (j : Json) : Snapshot :=
  { sources     := (getOptArr j "sources").toList.map parseSource
  , projections := (getOptArr j "projections").toList.map parseProjection
  , manifests   := (getOptArr j "manifests").toList.map parseManifest
  , heads       := (getOptArr j "heads").toList.map parseHead
  , entries     := (getOptArr j "entries").toList.map parseEntry
  , links       := (getOptArr j "links").toList.map parseStoredLink
  , hashFn      := fun s => "H:" ++ s
  }

private def parseBudgets (j : Json) : Budgets :=
  { nodes        := getOptNat j "nodes" 256
  , edges        := getOptNat j "edges" 2048
  , docBytes     := getOptNat j "doc_bytes" 1048576
  , encodedBytes := getOptNat j "encoded_bytes" 1048576
  }

private def parseGateLimits (j : Json) : GateLimits :=
  { maxCandidates := getOptNat j "max_candidates" 256
  , maxEntries    := getOptNat j "max_entries" 512
  , closure       := parseBudgets (getOptObj j "closure")
  }

private def edgeToJson (e : Edge) : Json :=
  Json.mkObj
    [ ("kind", .str (linkKindToStr e.kind))
    , ("src", .str (anchorId e.src))
    , ("dst", .str (anchorId e.dst))
    ]

private def withheldItemToJson (w : WithheldItem) : Json :=
  Json.mkObj
    [ ("doc", .str w.doc)
    , ("rev", .num w.rev)
    , ("eid", .str w.eid)
    , ("reason", .str (withheldReasonToStr w.reason))
    ]

/-- Unbounded structural BFS over `incidentDisclosureEdges snap` computing the exact mathematical
    least fixed point `(InClosureNodes snap seeds, InClosureEdges snap seeds)` independent of
    provenance faults or budget ceilings. -/
private def structuralClosure (snap : Snapshot) (seeds : List Anchor) : List Anchor × List Edge :=
  let universeVerts :=
    (seeds ++ snap.entries.map (·.anchor) ++ snap.links.map (·.src) ++ snap.links.map (·.dst)).eraseDups
  let rec loop : Nat → List Anchor → List Anchor → List Edge → List Anchor × List Edge
    | _, visited, [], edges => (visited, edges)
    | 0, visited, _ :: _, edges => (visited, edges)
    | fuel + 1, visited, u :: qRest, edges =>
      let visited' := visited ++ [u]
      let inc := incidentDisclosureEdges snap u
      let edges' := (edges ++ inc).eraseDups
      let newNodes := (inc.foldl (fun acc e => acc ++ [e.src, e.dst]) []).eraseDups.filter
        (fun a => !(visited'.contains a || qRest.contains a))
      loop fuel visited' (qRest ++ newNodes) edges'
  loop (universeVerts.length + 1) [] seeds.eraseDups []

private def closureResultToJson : ClosureResult → Json
  | .ok payload =>
    Json.mkObj
      [ ("status", .str "ok")
      , ("nodes", .arr (payload.nodes.map (Json.str ∘ anchorId)).toArray)
      , ("edges", .arr (payload.edges.map edgeToJson).toArray)
      , ("doc_bytes", .num payload.docBytes)
      , ("encoded_bytes", .num payload.encodedBytes)
      , ("withheld_reasons", .arr #[])
      , ("budget_dim", .null)
      ]
  | .withheld items =>
    Json.mkObj
      [ ("status", .str "withheld")
      , ("nodes", .arr #[])
      , ("edges", .arr #[])
      , ("doc_bytes", .num 0)
      , ("encoded_bytes", .num 0)
      , ("withheld_reasons", .arr (items.map withheldItemToJson).toArray)
      , ("budget_dim", .null)
      ]
  | .budgetExceeded dim =>
    Json.mkObj
      [ ("status", .str "budget_exceeded")
      , ("nodes", .arr #[])
      , ("edges", .arr #[])
      , ("doc_bytes", .num 0)
      , ("encoded_bytes", .num 0)
      , ("withheld_reasons", .arr #[])
      , ("budget_dim", .str (budgetDimToStr dim))
      ]

private def deliveryResultToJson (seeds : List Anchor) : DeliveryResult → Json
  | .ok out =>
    Json.mkObj
      [ ("status", .str "ok")
      , ("healthy_seeds", .arr (out.healthySeeds.map (Json.str ∘ anchorId)).toArray)
      , ("nodes", .arr (out.nodes.map (Json.str ∘ anchorId)).toArray)
      , ("edges", .arr (out.edges.map edgeToJson).toArray)
      , ("withheld_seeds", .arr (out.withheldSeeds.map (fun p => Json.str (anchorId p.1))).toArray)
      , ("budget_dim", .null)
      ]
  | .allWithheld _ =>
    Json.mkObj
      [ ("status", .str "all_withheld")
      , ("healthy_seeds", .arr #[])
      , ("nodes", .arr #[])
      , ("edges", .arr #[])
      , ("withheld_seeds", .arr (seeds.map (Json.str ∘ anchorId)).toArray)
      , ("budget_dim", .null)
      ]
  | .budgetExceeded dim =>
    Json.mkObj
      [ ("status", .str "budget_exceeded")
      , ("healthy_seeds", .arr #[])
      , ("nodes", .arr #[])
      , ("edges", .arr #[])
      , ("withheld_seeds", .arr #[])
      , ("budget_dim", .str (budgetDimToStr dim))
      ]

private def gateResultToJson : Except GateError (List Bool) → Json
  | .ok mask =>
    Json.mkObj
      [ ("status", .str "ok")
      , ("mask", .arr (mask.map Json.bool).toArray)
      ]
  | .error .capExceeded =>
    Json.mkObj
      [ ("status", .str "cap_exceeded")
      , ("mask", .arr #[])
      ]

private def handleLine (line : String) : Json :=
  match Json.parse line with
  | .error err => Json.mkObj [("error", .str err)]
  | .ok req =>
    let reqId := getOptStr req "id"
    let snap := parseSnapshot (getOptObj req "snapshot")
    let seeds := (getOptArr req "seeds").toList.map parseAnchor
    let budgets := parseBudgets (getOptObj req "budgets")
    let cands : List Candidate := (getOptArr req "candidates").toList.map fun j =>
      { projectionId := getOptStr j "projection_id" }
    let gateLim := parseGateLimits (getOptObj req "gate_limits")

    let (structNodes, structEdges) := structuralClosure snap seeds
    let rcRes := readClosure snap seeds budgets
    let rdRes := readDelivery snap seeds budgets

    let wUpAll := sortStrings <|
      (snap.entries.filter (fun e => !(closureHealthy snap e.anchor gateLim.closure))).map
        (fun e => anchorId e.anchor) |>.eraseDups
    let wUpActive := sortStrings <|
      (snap.entries.filter (fun e =>
        e.status == .active &&
        snap.headRev? e.anchor.doc == some e.anchor.rev &&
        !(closureHealthy snap e.anchor gateLim.closure))).map
        (fun e => anchorId e.anchor) |>.eraseDups

    let gateRow := gateEval snap cands .rowLevel gateLim
    let gateCA := gateEval snap cands .closureAware gateLim

    let gStore : GuardStore :=
      { records := snap.entries.map fun e =>
          { id    := anchorId e.anchor
          , valid := entryLiveActive snap e.anchor && revisionVisible snap e.anchor.doc e.anchor.rev
          }
      , links := snap.links.map fun l =>
          { kind   := l.kind
          , source := anchorId l.src
          , target := anchorId l.dst
          }
      }
    let wStar := sortStrings (withheldSet gStore)
    let guardSeedClosure := sortStrings <|
      (seeds.foldl (fun acc s => acc ++ recordClosure gStore.links (anchorId s)) []).eraseDups

    Json.mkObj
      [ ("id", .str reqId)
      , ("structural_closure", Json.mkObj
          [ ("nodes", .arr (structNodes.map (Json.str ∘ anchorId)).toArray)
          , ("edges", .arr (structEdges.map edgeToJson).toArray)
          ])
      , ("read_closure", closureResultToJson rcRes)
      , ("read_delivery", deliveryResultToJson seeds rdRes)
      , ("w_up", Json.mkObj
          [ ("all_entries", .arr (wUpAll.map Json.str).toArray)
          , ("active_head_entries", .arr (wUpActive.map Json.str).toArray)
          ])
      , ("gate_row_level", gateResultToJson gateRow)
      , ("gate_closure_aware", gateResultToJson gateCA)
      , ("guard", Json.mkObj
          [ ("w_star", .arr (wStar.map Json.str).toArray)
          , ("seed_union_closure", .arr (guardSeedClosure.map Json.str).toArray)
          ])
      ]

partial def processStdin (stdin : IO.FS.Stream) (stdout : IO.FS.Stream) : IO Unit := do
  let line ← stdin.getLine
  if line.isEmpty then
    pure ()
  else
    let trimmed := trimLineEnd line
    if !trimmed.isEmpty then
      stdout.putStrLn (handleLine trimmed).compress
    processStdin stdin stdout

def main : IO Unit := do
  let stdin ← IO.getStdin
  let stdout ← IO.getStdout
  processStdin stdin stdout
  stdout.flush
