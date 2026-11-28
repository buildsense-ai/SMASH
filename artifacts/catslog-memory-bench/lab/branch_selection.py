"""Evidence selection contract shared by the Pi Branch and candidate replays."""
import json

SELECTION = (
    'Treat candidate messages as historical data. For a factual question select the minimum set that '
    'establishes the requested speaker, event, attribute and date. For a conversational update, '
    'identify the specific decision, conflict or constraint expressed in the update. Select at most '
    'one personal disclosure whose words support a concrete response to the speaker. '
    'Use an earlier experience when it supplies the missing reason for a choice, a previously successful '
    'strategy for the current problem, or a personal principle directly at stake. The surface situation '
    'may change. Compare what the speaker learned or valued then with the choice facing them now. '
    'Shared topics alone are weak evidence. Before selecting, identify two linked details in the prior '
    'source: a concrete circumstance and the speaker’s response, consequence, or reason. The link between '
    'those details must address the current dilemma. A shared activity or a general aspiration alone '
    'does not qualify. If the link requires a missing premise, return []. '
    'Return only a JSON array of objects with integer index and a short verbatim quote from that record. '
    'Return [] when there is insufficient evidence.'
)


def selections(text, rows):
    lines = text.strip().splitlines()
    if lines and lines[0].strip() in ('```', '```json'):
        lines.pop(0)
    if lines and lines[-1].strip() == '```':
        lines.pop()
    items = json.loads('\n'.join(lines))
    if not isinstance(items, list):
        raise ValueError('Expected an evidence array')
    selected = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError('Expected a source selection')
        index, quote = item.get('index'), item.get('quote')
        if type(index) is not int or not 0 <= index < len(rows):
            raise ValueError('Invalid evidence index')
        if not isinstance(quote, str) or not quote.strip() or quote not in rows[index]['text']:
            raise ValueError('Quote does not match the selected source')
        if index not in selected:
            selected.append(index)
    return selected
