// The Branch searches projected turns and opens pinned original Pi messages.
import { execFileSync } from 'node:child_process';
import { Type } from '@earendil-works/pi-ai';
import type { ExtensionAPI } from '@earendil-works/pi-coding-agent';

export default function (pi: ExtensionAPI) {
  const allowed = new Set<string>(JSON.parse(process.env.LAB_SEEDS!));
  if (process.env.LAB_BRANCH_MODE === 'bounded') {
    let opened = false;
    pi.registerTool({name:'collect_evidence', label:'Read original evidence across sessions',
      description:'Open original messages found by up to six keyword searches, one per hypothesis. Available once.',
      parameters:Type.Object({queries:Type.Array(Type.String({minLength:1,maxLength:192}),{minItems:1,maxItems:6})}),
      async execute(_id,{queries}) {
        pi.setActiveTools([]);
        if (opened) return {content:[{type:'text',text:'Evidence already delivered.'}],details:{records:[]}};
        opened = true;
        const details = JSON.parse(execFileSync(process.env.LAB_PYTHON!, [process.env.LAB_READER!, process.env.LAB_DB!,
          process.env.LAB_WINDOW_BYTES ?? '4096', JSON.stringify(queries), 'window'], {encoding:'utf8',timeout:5000}));
        const text = JSON.stringify(details.records.map((r, index) => ({index,day:r.day,role:r.role,text:r.text})));
        return {content:[{type:'text',text}],details};
      }});
    return;
  }
  let remaining = 12288, calls = 0;
  function read(mode: string, query: string) {
    const details = ++calls > 6 || (mode === 'source' && !allowed.has(query)) ? {records: []} :
      JSON.parse(execFileSync(process.env.LAB_PYTHON!, [process.env.LAB_READER!, process.env.LAB_DB!,
        String(remaining), query, mode], {encoding:'utf8', timeout:5000}));
    for (const row of details.records) allowed.add(row.pin);
    const text = JSON.stringify(details.records);
    remaining = Math.max(0, remaining - Buffer.byteLength(text));
    return {content:[{type:'text' as const,text}], details};
  }
  if (process.env.LAB_BATCH_BRANCH === '1') pi.registerTool({
    name:'read_sources', label:'Open pinned conversation turns', description:'Open up to 12 discovered pins in one request.',
    parameters:Type.Object({pins:Type.Array(Type.String(),{minItems:1,maxItems:12})}),
    async execute(_id,{pins}) {
      return read('sources',JSON.stringify([...new Set(pins)].filter(pin => allowed.has(pin))));
    }
  });
  pi.registerTool({name:'search_nodes', label:'Find conversation turns', description:'Find relevant Memory revisions with keywords.',
    parameters:Type.Object({query:Type.String({maxLength:256})}), async execute(_id,{query}) {return read('nodes',query);} });
  pi.registerTool({name:'read_source', label:'Read original conversation turn', description:'Read the text field of a pinned conversation turn.',
    parameters:Type.Object({pin:Type.String()}), async execute(_id,{pin}) {return read('source',pin);} });
}
