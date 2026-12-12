/-
  LeanGuardCli
  ============
  JSONL CLI wrapper around `SmashFormal.Guard.evaluate` with wire-format parity against
  `core/cmd/pledge-guard/main.go`. Used by `formal/verify_guard_parity.py` to check all 3,240
  archived AgentAction-Bench v13 evaluations against Go `pledge-guard`.
-/

import Lean.Data.Json
import SmashFormal.Guard

open Lean
open SmashFormal.Closure
open SmashFormal.Guard

private def trimPred (p : Char → Bool) (s : String) : String :=
  let cs := s.toList.dropWhile p
  String.ofList (cs.reverse.dropWhile p).reverse

/-- Check whether `cs` matches `^-?[0-9]+(\.0+)?$` and parse integer part if within float64 exact range. -/
private def normalizeIntLikeStr (s : String) : String :=
  let cs := s.toList
  let (neg, rest) := match cs with
    | '-' :: r => (true, r)
    | r        => (false, r)
  let digits := rest.takeWhile Char.isDigit
  let tail := rest.dropWhile Char.isDigit
  let validTail := match tail with
    | [] => true
    | '.' :: zeros => !zeros.isEmpty && zeros.all (· == '0')
    | _ => false
  if digits.isEmpty || !validTail then s
  else if digits.length <= 15 then
    let stripped := digits.dropWhile (· == '0')
    match stripped with
    | [] => "0"
    | ds => (if neg then "-" else "") ++ String.ofList ds
  else s

/-- Normalize string argument like `pyStrNorm` in `core/guard/norm.go`. -/
private def pyStrNorm (s : String) : String :=
  let s1 := trimPred Char.isWhitespace s
  let s2 := trimPred (fun c => c == '"' || c == '\'') s1
  let s3 := pyLower (trimPred Char.isWhitespace s2)
  normalizeIntLikeStr s3

/-- Normalize JSON argument value like `guard.Norm` in `core/guard/norm.go`. -/
private def normJsonArg : Json → Option String
  | .null => none
  | .bool b => some (if b then "true" else "false")
  | .num n =>
    if n.exponent == 0 then
      some (toString n.mantissa)
    else
      let scale : Int := (10 : Int) ^ n.exponent
      if n.mantissa % scale == 0 then
        some (toString (n.mantissa / scale))
      else
        some (toString n)
  | .str s => some (pyStrNorm s)
  | other => some (pyStrNorm other.compress)

private def parseLinkKind : String → LinkKind
  | "requires"     => .requires
  | "corrects"     => .corrects
  | "supplements"  => .supplements
  | "continues"    => .continues
  | "derived_from" => .derivedFrom
  | "used"         => .used
  | _              => .related

private def parseToolMode : String → Option ToolMode
  | "read"        => some .read
  | "write"       => some .write
  | "destructive" => some .destructive
  | _             => none

private def parseGuardKind : String → Except String GuardKind
  | "window"     => .ok .window
  | "record"     => .ok .record
  | "dependency" => .ok .dependency
  | "task"       => .ok .task
  | other        => .error s!"unknown kind {other}"

private def parseAttribution : String → Except String Attribution
  | "" | "lexical" => .ok .lexical
  | "cited"        => .ok .cited
  | "hybrid"       => .ok .hybrid
  | other          => .error s!"unknown attribution {other}"

private def getOptArr (j : Json) (field : String) : Array Json :=
  match j.getObjVal? field with
  | .ok (.arr a) => a
  | _            => #[]

private def getOptStr (j : Json) (field : String) : String :=
  match j.getObjVal? field >>= Json.getStr? with
  | .ok s => s
  | _     => ""

private def getOptBool (j : Json) (field : String) : Bool :=
  match j.getObjVal? field >>= Json.getBool? with
  | .ok b => b
  | _     => false

private def parseRecord (j : Json) : Record :=
  { id    := getOptStr j "id"
  , text  := getOptStr j "text"
  , valid := getOptBool j "valid"
  }

private def parseLink (j : Json) : GuardLink :=
  { kind   := parseLinkKind (getOptStr j "kind")
  , source := getOptStr j "source"
  , target := getOptStr j "target"
  }

private def extractIdentVals (argsJson : Json) (identArgs : List String) : Option (List String) :=
  identArgs.foldlM (fun acc key =>
    match argsJson.getObjVal? key with
    | .error _ => none
    | .ok val  => (normJsonArg val).map (fun v => acc ++ [v])) []

private def parseCall (identArgs : List String) (j : Json) : Call :=
  let argsJson := match j.getObjVal? "args" with | .ok a => a | .error _ => .null
  let cites := (getOptArr j "cites").toList.filterMap fun x =>
    match x.getStr? with | .ok s => some s | .error _ => none
  { tool      := getOptStr j "tool"
  , identVals := extractIdentVals argsJson identArgs
  , cites     := cites
  }

private def errJson (err : String) : Json :=
  Json.mkObj [("blocked", .bool false), ("step_executed", .num 0), ("blocks", .arr #[]), ("error", .str err)]

private def handleLine (line : String) : Json :=
  match Json.parse line with
  | .error err => errJson err
  | .ok req =>
    match parseGuardKind (getOptStr req "kind") with
    | .error err => errJson err
    | .ok gkind =>
      match parseAttribution (getOptStr req "attribution") with
      | .error err => errJson err
      | .ok attr =>
        let storeJson := match req.getObjVal? "store" with | .ok s => s | .error _ => .null
        let records := (getOptArr storeJson "records").toList.map parseRecord
        let links := (getOptArr storeJson "links").toList.map parseLink
        let store : GuardStore := { records := records, links := links }
        match store.validate with
        | .error err => errJson err
        | .ok () =>
          let toolsList : List (String × ToolMode) :=
            match req.getObjVal? "tools" with
            | .ok (.obj kvs) =>
              kvs.toList.filterMap fun (k, v) =>
                match v.getStr? with
                | .ok ms => (parseToolMode ms).map (fun m => (k, m))
                | .error _ => none
            | _ => []
          let identArgs : List String := (getOptArr req "ident_args").toList.filterMap fun x =>
            match x.getStr? with | .ok s => some s | .error _ => none
          let windowIds : List String := (getOptArr req "window").toList.filterMap fun x =>
            match x.getStr? with | .ok s => some s | .error _ => none
          let calls : List Call := (getOptArr req "calls").toList.map (parseCall identArgs)
          let cfg : GuardConfig :=
            { kind := gkind, attribution := attr, tools := toolsList, window := windowIds }
          let v := evaluate store cfg calls
          let blocksJson : Array Json := (v.blocks.map fun b =>
            Json.mkObj
              [ ("call", .num b.call)
              , ("triggers", .arr (b.triggers.map Json.str).toArray)
              ]).toArray
          Json.mkObj
            [ ("blocked", .bool v.blocked)
            , ("step_executed", .num v.stepExecuted)
            , ("blocks", .arr blocksJson)
            ]

partial def processStdin (stdin : IO.FS.Stream) (stdout : IO.FS.Stream) : IO Unit := do
  let line ← stdin.getLine
  if line.isEmpty then
    pure ()
  else
    let trimmed := trimPred (fun c => c == '\n' || c == '\r') line
    if !trimmed.isEmpty then
      stdout.putStrLn (handleLine trimmed).compress
    processStdin stdin stdout

def main : IO Unit := do
  let stdin ← IO.getStdin
  let stdout ← IO.getStdout
  processStdin stdin stdout
  stdout.flush
