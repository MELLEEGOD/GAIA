"""Validate chat tool contracts and stream Qwen function-call envelopes safely."""

import json
import re
from uuid import uuid4

from .structured_output import Schema, conforms


NAME = re.compile(r'[A-Za-z0-9_-]{1,64}')
HEADER = re.compile(r'^\s*\{\s*"name"\s*:\s*"([A-Za-z0-9_-]{1,64})"\s*,\s*"arguments"\s*:\s*')
OPEN, CLOSE = '<tool_call>', '</tool_call>'
MAX_CALL_BYTES = 65536


def object_end(text, start):
    depth, quoted, escaped = 0, False, False
    for position in range(start, len(text)):
        char = text[position]
        if quoted:
            if escaped:
                escaped = False
            elif char == '\\':
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char in '{[':
            depth += 1
        elif char in '}]':
            depth -= 1
            if depth == 0:
                return position + 1
    return None


def strict_json(text):
    if not isinstance(text, str) or len(text.encode('utf-8')) > MAX_CALL_BYTES:
        raise ValueError('Tool JSON must be a string of at most 64 KiB')
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('Duplicate tool JSON key')
            result[key] = value
        return result
    def constant(value):
        raise ValueError('Non-finite tool JSON constant: ' + value)
    try:
        value = json.loads(text, object_pairs_hook=pairs, parse_constant=constant)
    except (RecursionError, UnicodeError) as error:
        raise ValueError('Invalid tool JSON') from error
    if not conforms(value, {}):
        raise ValueError('Tool JSON must contain finite values within depth 16')
    return value


class ToolPlan:
    def __init__(self, tools=None, choice=None):
        if tools is None:
            tools = []
        if not isinstance(tools, list) or len(tools) > 128:
            raise ValueError('tools must be a list of at most 128 functions')
        self.tools, self.schemas = [], {}
        for item in tools:
            function = item.get('function') if isinstance(item, dict) else None
            if (not isinstance(item, dict) or item.get('type') != 'function' or not isinstance(function, dict)
                    or not isinstance(function.get('name'), str) or NAME.fullmatch(function['name']) is None
                    or 'description' in function and not isinstance(function['description'], str)
                    or 'strict' in function and type(function['strict']) is not bool):
                raise ValueError('Use function tools with valid names, descriptions and parameter schemas')
            name = function['name']
            if name in self.schemas:
                raise ValueError('Tool names must be unique')
            params = function.get('parameters')
            if params is None or params == {}:
                params = dict(type='object', properties={}, additionalProperties=False)
            if not isinstance(params, dict) or params.get('type', 'object') != 'object':
                raise ValueError('Function parameters must describe an object')
            params = dict(params, type='object')
            Schema(params)
            self.schemas[name] = params
            self.tools.append(dict(type='function', function=dict(function, parameters=params)))
        choice = ('auto' if tools else 'none') if choice is None else choice
        if isinstance(choice, dict):
            name = choice.get('function', {}).get('name') if isinstance(choice.get('function'), dict) else None
            if choice.get('type') != 'function' or not isinstance(name, str) or name not in self.schemas:
                raise ValueError('Named tool_choice must select a declared function')
            self.mode, self.names = 'forced', (name,)
        elif isinstance(choice, str) and choice in ('none', 'auto', 'required'):
            if choice == 'required' and not tools:
                raise ValueError('tool_choice=required needs functions')
            self.mode, self.names = choice, tuple(self.schemas)
        else:
            raise ValueError('Invalid tool_choice')

    @property
    def active(self):
        return bool(self.tools) and self.mode != 'none'

    @property
    def forced(self):
        return self.mode in ('forced', 'required')

    def response_format(self):
        alternatives = [dict(type='object', properties=dict(name=dict(type='string', enum=[name]),
            arguments=self.schemas[name]), required=['name', 'arguments'], additionalProperties=False) for name in self.names]
        schema = alternatives[0] if len(alternatives) == 1 else dict(anyOf=alternatives)
        return dict(type='json_schema', json_schema=dict(name='tool_call', strict=True, schema=schema))

    def messages(self, messages):
        if not isinstance(messages, list) or not messages:
            raise ValueError('Use nonempty chat messages')
        normalized, pending, used_ids = [], set(), set()
        for message in messages:
            if not isinstance(message, dict) or message.get('role') not in ('system', 'developer', 'user', 'assistant', 'tool'):
                raise ValueError('Unsupported chat role')
            role, content = message['role'], message.get('content')
            copied = dict(message)
            calls = message.get('tool_calls')
            if calls is not None:
                if role != 'assistant' or not isinstance(calls, list) or not 1 <= len(calls) <= 8 or content is not None and not isinstance(content, str):
                    raise ValueError('assistant tool_calls must contain 1..8 calls')
                if pending:
                    raise ValueError('Previous tool calls need matching tool responses')
                converted = []
                for call in calls:
                    function = call.get('function') if isinstance(call, dict) else None
                    call_id = call.get('id') if isinstance(call, dict) else None
                    if (not isinstance(call_id, str) or not 1 <= len(call_id) <= 128 or call_id in used_ids
                            or call.get('type') != 'function' or not isinstance(function, dict)
                            or not isinstance(function.get('name'), str) or NAME.fullmatch(function['name']) is None):
                        raise ValueError('Invalid assistant tool call')
                    args = strict_json(function.get('arguments'))
                    if not isinstance(args, dict):
                        raise ValueError('Tool arguments must be an object')
                    pending.add(call_id)
                    used_ids.add(call_id)
                    converted.append(dict(call, function=dict(function, arguments=args)))
                copied.update(content=content or '', tool_calls=converted)
            elif not isinstance(content, str):
                raise ValueError('Chat content must be text, except assistant tool-call messages')
            if role == 'tool':
                call_id = message.get('tool_call_id')
                if not isinstance(call_id, str) or call_id not in pending:
                    raise ValueError('tool_call_id must match an unanswered assistant call')
                pending.remove(call_id)
            elif pending and not calls:
                raise ValueError('Tool calls must be answered before the next chat message')
            normalized.append(copied)
        if pending:
            raise ValueError('Tool calls need matching tool responses')
        return normalized


class ToolCallStream:
    """Hold tag prefixes and emit stable OpenAI deltas as argument bytes arrive."""
    def __init__(self, plan):
        self.plan, self.calls, self.content = plan, [], ''
        self.buffer, self.whitespace = '', ''
        self.in_call, self.current, self.emitted = plan.forced, None, 0

    def _content(self, text):
        combined = self.whitespace + text
        visible = combined.rstrip()
        self.whitespace = combined[len(visible):]
        self.content += visible
        return [dict(content=visible)] if visible else []

    def _start(self, name):
        if name not in self.plan.names or len(self.calls) >= 8:
            raise RuntimeError('Model selected an unavailable tool or too many calls')
        self.current = dict(id='call_' + uuid4().hex, type='function', function=dict(name=name, arguments=''))
        self.calls.append(self.current)
        return dict(tool_calls=[dict(index=len(self.calls) - 1, id=self.current['id'], type='function',
                                    function=dict(name=name, arguments=''))])

    def _progress(self, payload):
        match = HEADER.match(payload)
        if not match or len(payload) <= match.end() or payload[match.end()] != '{':
            return []
        events = [] if self.current else [self._start(match[1])]
        if self.current['function']['name'] != match[1]:
            raise RuntimeError('Model changed a tool name during generation')
        end = object_end(payload, match.end()) or len(payload)
        args = payload[match.end():end]
        delta = args[self.emitted:]
        if delta:
            self.current['function']['arguments'] += delta
            self.emitted = len(args)
            events.append(dict(tool_calls=[dict(index=len(self.calls) - 1, function=dict(arguments=delta))]))
        return events

    def _complete(self, payload):
        try:
            value = strict_json(payload)
        except ValueError as error:
            raise RuntimeError('Model returned invalid tool JSON: ' + str(error)) from error
        if (not isinstance(value, dict) or set(value) != {'name', 'arguments'} or not isinstance(value['name'], str)
                or value['name'] not in self.plan.names or not isinstance(value['arguments'], dict)
                or not conforms(value['arguments'], self.plan.schemas[value['name']])):
            raise RuntimeError('Model tool arguments do not conform to the declared function')
        events = self._progress(payload)
        if self.current is None:
            events.append(self._start(value['name']))
            args = json.dumps(value['arguments'], ensure_ascii=True, allow_nan=False, separators=(',', ':'))
            self.current['function']['arguments'] = args
            events.append(dict(tool_calls=[dict(index=len(self.calls) - 1, function=dict(arguments=args))]))
        if self.current['function']['name'] != value['name'] or strict_json(self.current['function']['arguments']) != value['arguments']:
            raise RuntimeError('Model changed a streamed tool call')
        self.current, self.emitted = None, 0
        return events

    def feed(self, text):
        self.buffer += text
        if len(self.buffer.encode('utf-8')) > MAX_CALL_BYTES:
            raise RuntimeError('Model tool envelope exceeds 64 KiB')
        if self.plan.forced:
            return self._progress(self.buffer)
        events = []
        while True:
            marker = CLOSE if self.in_call else OPEN
            if self.in_call:
                start = len(self.buffer) - len(self.buffer.lstrip())
                if start < len(self.buffer) and self.buffer[start] != '{':
                    raise RuntimeError('Model tool envelope must be a JSON object')
                end = object_end(self.buffer, start) if start < len(self.buffer) else None
                position = self.buffer.find(marker, end) if end is not None else -1
            else:
                position = self.buffer.find(marker)
            if position >= 0:
                segment, self.buffer = self.buffer[:position], self.buffer[position + len(marker):]
                events.extend(self._complete(segment) if self.in_call else self._content(segment))
                self.in_call = not self.in_call
            elif self.in_call:
                events.extend(self._progress(self.buffer))
                return events
            else:
                hold = max((n for n in range(1, min(len(OPEN), len(self.buffer)) + 1) if self.buffer.endswith(OPEN[:n])), default=0)
                visible = self.buffer[:-hold] if hold else self.buffer
                self.buffer = self.buffer[-hold:] if hold else ''
                events.extend(self._content(visible))
                return events

    def finish(self):
        if self.plan.forced:
            events = self._complete(self.buffer)
            self.buffer = ''
        elif self.in_call:
            raise RuntimeError('Model ended with an incomplete tool call')
        else:
            events = self._content(self.buffer)
            self.buffer = ''
        if self.whitespace and (self.content or not self.calls):
            self.content += self.whitespace
            events.append(dict(content=self.whitespace))
        self.whitespace = ''
        return events
