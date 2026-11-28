// Memory Branch tools. The index contains immutable Memory revisions and their
// fixture sources. Only source rows actually read can be cited on return.
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { Type } from '@earendil-works/pi-ai';
import type { ExtensionAPI } from '@earendil-works/pi-coding-agent';

type Row = Record<string, string>;
type Node = { pin: string; body: Row; source_digest: string; origin: {file: string; entry: string; block: number; session: string; callId: string} };
export default function (pi: ExtensionAPI) {
  const { nodes }: { nodes: Node[] } = JSON.parse(readFileSync(process.env.LAB_GRAPH!, 'utf8')).memory;
  const allowed = new Set<string>(JSON.parse(process.env.LAB_SEEDS!));
  let calls = 0, remaining = 1440;
  function deliver(rows: Row[]) {
    const records: Row[] = [];
    if (++calls <= 4) {
      for (const row of rows) {
        if (Buffer.byteLength(JSON.stringify([...records, row])) <= remaining) records.push(row);
      }
    }
    const text = JSON.stringify(records);
    remaining = Math.max(0, remaining - Buffer.byteLength(text));
    return { content: [{ type: 'text' as const, text }], details: { records } };
  }
  pi.registerTool({
    name: 'search_nodes', label: 'Search Memory revisions', description: 'Find Memory revisions by subject or field. Returns eligible source pins, including older revisions.',
    parameters: Type.Object({ query: Type.String({ minLength: 1, maxLength: 256 }) }),
    async execute(_id, {query}) {
      const words = new Set(query.toLowerCase().match(/[a-z0-9]+/g));
      const ranked = nodes.map(node => {
        const terms = new Set(Object.values(node.body).join(' ').toLowerCase().match(/[a-z0-9]+/g));
        return { node, score: [...words].filter(w => terms.has(w)).length };
      }).filter(n => n.score).sort((a,b) => b.score - a.score || b.node.body.day.localeCompare(a.node.body.day));
      const result = deliver(ranked.slice(0,3).map(({node}) => ({pin:node.pin, ...node.body})));
      for (const row of result.details.records) allowed.add(row.pin);
      return result;
    },
  });
  pi.registerTool({
    name: 'read_source', label: 'Read pinned evidence', description: 'Read the original session record for a supplied seed pin or a pin returned by search_nodes.',
    parameters: Type.Object({ pin: Type.String() }),
    async execute(_id, {pin}) {
      const node = nodes.find(n => n.pin === pin);
      if (!allowed.has(pin) || !node) return deliver([]);
      const ref = node.origin;
      const [header, ...entries] = readFileSync(join(process.env.LAB_CORPUS!, ref.file), 'utf8').trimEnd().split('\n').map(line => JSON.parse(line));
      const message = entries.find(entry => entry.id === ref.entry)?.message;
      if (header.id !== ref.session || message?.role !== 'toolResult' || message.isError || message.toolCallId !== ref.callId) return deliver([]);
      const source: Row = JSON.parse(message.content[ref.block].text);
      const digest = createHash('sha256').update(JSON.stringify(source)).digest('hex');
      if (digest !== node.source_digest || pin !== 'M-' + digest.slice(0,12)) return deliver([]);
      return deliver([{pin, ...source}]);
    },
  });
}
