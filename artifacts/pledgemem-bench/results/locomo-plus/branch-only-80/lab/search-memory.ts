// Both memory arms expose the same tool and budget. Pi chooses the query.
import { writeFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { Type } from '@earendil-works/pi-ai';
import type { ExtensionAPI } from '@earendil-works/pi-coding-agent';

export default function (pi: ExtensionAPI) {
  let remaining = Number(process.env.LAB_BYTES);
  const pins = new Set<string>();
  let launched = false;
  const branch = process.env.LAB_BRANCH;
  const bounded = !!branch && process.env.LAB_LME === '1' && process.env.LAB_BRANCH_MODE === 'bounded';
  const contextual = bounded && process.env.LAB_CONTEXTUAL_RECALL === '1';
  let followups = 0;
  // Branch-only ablation: no Diary closure read and no Diary tool; only Branch-verified quotes reach the model.
  const branchOnly = contextual && process.env.LAB_BRANCH_ONLY === '1';
  if (bounded) pi.on('session_start', () => pi.setActiveTools(branchOnly ? [] : ['search_memory']));
  let handoff: {sessionId: string; toolCalls: string[]} | undefined;
  let boundedText: string | undefined;
  let contextualText: string | undefined;
  if (branch) pi.on('context', (event, ctx) => {
    if (contextual) {
      const user = event.messages.findLast(msg => msg.role === 'user');
      if (!user) return;
      if (contextualText === undefined) {
        const query = process.env.LAB_QUESTION!;
        const diary = branchOnly ? [] : JSON.parse(execFileSync(process.env.LAB_PYTHON!, [process.env.LAB_READER!, process.env.LAB_DB!,
          String(remaining), query, 'diary'], {encoding:'utf8',timeout:5000})).records;
        const budget = Math.max(0, remaining - Buffer.byteLength(JSON.stringify(diary)));
        const seeds = [...new Set(diary.map((row:{anchor:string}) => row.anchor))];
        // Keep room for a second Diary query after the model sees this evidence.
        const sourceBudget = Math.max(0, budget - 2048);
        let details;
        try {
          details = JSON.parse(execFileSync(process.env.LAB_PYTHON!, [branch, JSON.stringify(seeds), String(sourceBudget)],
            {encoding:'utf8', timeout:Number(process.env.LAB_HOOK_MS ?? 50000)}));
        } catch (error) {
          const status = (error as NodeJS.ErrnoException).code === 'ETIMEDOUT' ? 'timeout' : 'runtime error';
          details = {records:[],branch:{status,calls:[],tokens:null}};
        }
        if (details.branch.status !== 'answered') details.records = [];
        remaining = Math.max(0, budget - Buffer.byteLength(JSON.stringify(details.records)));
        details.handoff = {sessionId:ctx.sessionManager.getSessionId(), event:'context', seeds};
        writeFileSync(process.env.LAB_HANDOFF_TRACE!, JSON.stringify(branchOnly ? {...details, query} : {...details, query, diary}), {flag:'wx'});
        contextualText = JSON.stringify(branchOnly ? {sources:details.records, branchStatus:details.branch.status}
          : {diary, sources:details.records, branchStatus:details.branch.status});
      }
      const blocks = typeof user.content === 'string' ? [{type:'text' as const,text:user.content}] : user.content;
      return {messages:event.messages.map(msg => msg === user ? {...user, content:[...blocks,
        {type:'text' as const,text:'Retrieved historical records: '+contextualText}]} : msg)};
    }
    // Recompute on each model request from retained public tool results. This
    // also drops pins removed by compaction or navigating to a different leaf.
    pins.clear();
    handoff = { sessionId: ctx.sessionManager.getSessionId(), toolCalls: [] };
    for (const msg of event.messages) {
      if (msg.role !== 'toolResult' || msg.toolName !== 'search_memory' || msg.isError) continue;
      for (const block of msg.content) {
        if (block.type !== 'text') continue;
        let rows;
        try { rows = JSON.parse(block.text); } catch { continue; }
        if (!Array.isArray(rows)) continue;
        for (const row of rows) if (typeof row?.anchor === 'string') pins.add(row.anchor);
        if (rows.length || bounded) handoff.toolCalls.push(msg.toolCallId);
      }
    }
    if (bounded && handoff.toolCalls.length) {
      if (!launched) {
        launched = true;
        pi.setActiveTools([]);
        const details = JSON.parse(execFileSync(process.env.LAB_PYTHON!, [branch, JSON.stringify([...pins]), String(remaining)],
          {encoding:'utf8', timeout:90000}));
        details.handoff = {...handoff,event:'context',seeds:[...pins]};
        boundedText = JSON.stringify(details.records);
        writeFileSync(process.env.LAB_HANDOFF_TRACE!, JSON.stringify(details), {flag:'wx'});
      }
      const last = handoff.toolCalls[handoff.toolCalls.length - 1];
      if (boundedText) return {messages:event.messages.map(msg => msg.role === 'toolResult' && msg.toolCallId === last
        ? {...msg, content:[...msg.content,{type:'text' as const,text:'Verified Branch sources: '+boundedText}]} : msg)};
    }
  });
  if (branch && !bounded) pi.registerTool({
    name: 'ask_branch', label: 'Delegate evidence retrieval',
    description: 'After checking Diary, delegate unresolved details to a separate Memory Branch. It can inspect original source records, seeded by anchors from your Diary reads. Once per question.',
    parameters: Type.Object({}),
    async execute() {
      if (launched) return { content: [{type: 'text', text: 'Branch already used.'}], details: {records: []} };
      launched = true;
      const details = JSON.parse(execFileSync(process.env.LAB_PYTHON!, [branch, JSON.stringify([...pins]), String(remaining)],
        {encoding: 'utf8', timeout: 90000}));
      details.handoff = { ...handoff, event: 'context', seeds: [...pins] };
      const text = JSON.stringify(details.records);
      remaining = Math.max(0, remaining - Buffer.byteLength(text));
      return {content: [{type: 'text', text}], details};
    },
  });
  pi.registerTool({
    name: 'search_memory',
    label: 'Search memory',
    description: contextual ? 'Search Diary again using new keywords when the initial records leave an evidence gap.' : branch ? 'Search current Diary documents first. Each entry includes a pinned Memory anchor. Delegate unresolved details with ask_branch.' : 'Search records from earlier sessions. Use short keywords about the subject and field. Results include evidence IDs.',
    parameters: Type.Object({ query: Type.String({ minLength: 1, maxLength: 256 }) }),
    async execute(_id, { query }) {
      if (branchOnly) return {content:[{type:'text',text:'Diary unavailable.'}],details:{records:[]}};
      if (contextual && (++followups > 3 || remaining < 2)) return {content:[{type:'text',text:'Diary budget exhausted.'}],details:{records:[]}};
      if (bounded && (!contextual || followups >= 3)) pi.setActiveTools([]);
      const result = JSON.parse(execFileSync(process.env.LAB_PYTHON!, [
        process.env.LAB_READER!, process.env.LAB_DB!, String(remaining), query,
      ], { encoding: 'utf8', timeout: 5000 }));
      const details = Array.isArray(result) ? { records: result } : result;
      const text = JSON.stringify(details.records);
      remaining = Math.max(0, remaining - Buffer.byteLength(text));
      return { content: [{ type: 'text', text }], details };
    },
  });
}
