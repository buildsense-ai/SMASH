// Generate synthetic recorded tool turns with the same SessionManager as the benchmark Pi.
import { existsSync, mkdirSync, readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { pathToFileURL } from 'node:url';

const [binary, expected, destination, mode] = process.argv.slice(2);
let root = dirname(binary);
while (true) {
  const candidates = [root, join(root, 'node_modules/@earendil-works/pi-coding-agent'), join(root, '@earendil-works/pi-coding-agent')];
  const match = candidates.find(dir => {
    const file = join(dir, 'package.json');
    if (!existsSync(file)) return false;
    const pkg = JSON.parse(readFileSync(file, 'utf8'));
    return pkg.name === '@earendil-works/pi-coding-agent' && pkg.version === expected;
  });
  if (match) { root = match; break; }
  if (root === dirname(root)) throw Error('Cannot locate the matching Pi SDK adjacent to --pi');
  root = dirname(root);
}
const { SessionManager } = await import(pathToFileURL(join(root, 'dist/index.js')).href);
let input = '';
process.stdin.setEncoding('utf8');
for await (const chunk of process.stdin) input += chunk;
const corpus = JSON.parse(input);
mkdirSync(destination, { recursive: true });
if (mode === 'chat') {
  for (const {id, timestamp, turns} of corpus) {
    const session = SessionManager.create('/longmemeval', destination, {id});
    for (const [offset, turn] of turns.entries()) {
      const time = timestamp + offset;
      const source = {role:turn.role, timestamp:time, content:turn.content};
      if (turn.role === 'assistant') Object.assign(source, {api:'openai-completions', provider:'dataset', model:'historical',
        stopReason:'stop', content:[{type:'text',text:turn.content}], usage:{input:0,output:0,cacheRead:0,cacheWrite:0,totalTokens:0,cost:{input:0,output:0,cacheRead:0,cacheWrite:0,total:0}}});
      session.appendMessage(source);
    }
    if (SessionManager.open(session.getSessionFile()).getBranch().length !== turns.length) throw Error('Pi chat round-trip failed');
  }
} else for (const records of Object.values(Object.groupBy(corpus, event => event.session))) {
  const session = SessionManager.create('/orchard-lab', destination);
  for (const r of records) {
    const timestamp = Date.parse(r.day + 'T12:00:00Z');
    session.appendMessage({ role: 'user', content: 'Read the rollout ledger.', timestamp });
    session.appendMessage({role:'assistant', api:'openai-completions', provider:'fixture', model:'fixture',
      stopReason:'toolUse', timestamp, content:[{type:'toolCall', id:`read-${r.id}`, name:'ledger_read', arguments:{subject:r.subject}}],
      usage:{input:0,output:0,cacheRead:0,cacheWrite:0,totalTokens:0,cost:{input:0,output:0,cacheRead:0,cacheWrite:0,total:0}}});
    session.appendMessage({role:'toolResult',toolName:'ledger_read',toolCallId:`read-${r.id}`,isError:false,
      content:[{type:'text',text:JSON.stringify(r)}],timestamp});
  }
  const reopened = SessionManager.open(session.getSessionFile());
  if (reopened.getBranch().length !== 3 * records.length) throw Error('Pi session round-trip failed');
}
