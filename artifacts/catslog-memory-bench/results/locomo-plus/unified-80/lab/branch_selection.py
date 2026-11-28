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


QUOTES = str.maketrans({'\u2018':"'", '\u2019':"'", '\u201c':'"', '\u201d':'"'})


def plain(text):
    return ' '.join(text.translate(QUOTES).split())


def selections(text, rows):
    # A leaked tool-call markup means the model asked for more evidence instead of selecting.
    if not text.strip() or 'DSML' in text:
        return []
    # Read the outermost array so fences or a short preface do not void a valid selection.
    start, end = text.find('['), text.rfind(']')
    if start < 0 or end < start:
        raise ValueError('Expected an evidence array')
    items = json.loads(text[start:end+1])
    if not isinstance(items, list):
        raise ValueError('Expected an evidence array')
    selected = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError('Expected a source selection')
        index, quote = item.get('index'), item.get('quote')
        if type(index) is not int or not 0 <= index < len(rows):
            raise ValueError('Invalid evidence index')
        if not isinstance(quote, str) or not quote.strip() or plain(quote) not in plain(rows[index]['text']):
            raise ValueError('Quote does not match the selected source')
        if index not in selected:
            selected.append(index)
    return selected
