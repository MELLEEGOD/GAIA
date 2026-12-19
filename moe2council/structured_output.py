"""Incremental JSON/schema constraints over token bytes, outside captured forwards."""

from collections import OrderedDict
import json
import math
import re


TYPES = ('object', 'array', 'string', 'integer', 'number', 'boolean', 'null')
SPACE = b' \t\r\n'
MAX_DEPTH = 16


def literal(value):
    return json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(',', ':')).encode('ascii')


def spellings(value):
    encoded = literal(value)
    try:
        raw = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')
    except UnicodeEncodeError:
        raw = encoded
    return (encoded,) if raw == encoded else (encoded, raw)


def same_json(left, right):
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(same_json(a, b) for a, b in zip(left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(same_json(left[k], right[k]) for k in left)
    return left == right


def conforms(value, schema, _depth=0):
    """Validate the supported schema vocabulary, including nested enum values."""
    if _depth > MAX_DEPTH or not (value is None or type(value) in (bool, int, float, str, list, dict)):
        return False
    if isinstance(value, dict) and any(not isinstance(key, str) for key in value):
        return False
    kinds = schema.get('type', TYPES)
    if 'anyOf' in schema and not any(conforms(value, child, _depth) for child in schema['anyOf']):
        return False
    kinds = (kinds,) if isinstance(kinds, str) else kinds
    kind = ('null' if value is None else 'boolean' if type(value) is bool else
            'object' if isinstance(value, dict) else 'array' if isinstance(value, list) else
            'string' if isinstance(value, str) else 'integer' if type(value) is int else
            'integer' if type(value) is float and math.isfinite(value) and value.is_integer() else 'number')
    if kind not in kinds and not (kind == 'integer' and 'number' in kinds):
        return False
    if type(value) is float and not math.isfinite(value):
        return False
    if 'enum' in schema and not any(same_json(value, item) for item in schema['enum']):
        return False
    if kind == 'object':
        props = schema.get('properties', {})
        return (all(key in value for key in schema.get('required', ()))
                and all((key in props or schema.get('additionalProperties', True))
                        and conforms(item, props.get(key, {}), _depth + 1) for key, item in value.items()))
    if kind == 'array':
        return all(conforms(item, schema.get('items', {}), _depth + 1) for item in value)
    return True


def response_schema(response_format):
    if response_format is None:
        return None
    if not isinstance(response_format, dict):
        raise ValueError('response_format must be an object')
    kind = response_format.get('type')
    if kind == 'text':
        return None
    if kind == 'json_object':
        return dict(type='object')
    if kind != 'json_schema':
        raise ValueError('response_format type must be text, json_object or json_schema')
    spec = response_format.get('json_schema')
    if (not isinstance(spec, dict) or not isinstance(spec.get('name'), str)
            or re.fullmatch(r'[A-Za-z0-9_-]{1,64}', spec['name']) is None
            or spec.get('strict', True) is not True or not isinstance(spec.get('schema'), dict)):
        raise ValueError('json_schema requires a name, schema object and strict=true')
    return spec['schema']


class Schema:
    def __init__(self, value):
        self.nodes = []
        self.add({})  # Generic JSON values use node zero.
        self.root = self.add(value)

    def add(self, schema, depth=0):
        if not isinstance(schema, dict) or depth >= MAX_DEPTH or len(self.nodes) >= 256:
            raise ValueError('Use schema objects with depth <16 and at most 256 nodes')
        allowed = {'type', 'properties', 'required', 'additionalProperties', 'items', 'enum', 'description', 'title', 'anyOf'}
        if set(schema) - allowed:
            raise ValueError('Unsupported JSON Schema keywords: ' + ', '.join(sorted(set(schema) - allowed)))
        if 'anyOf' in schema:
            choices = schema['anyOf']
            if (set(schema) - {'anyOf', 'description', 'title'} or not isinstance(choices, list)
                    or not 1 <= len(choices) <= 128):
                raise ValueError('anyOf must be a standalone union of 1..128 schema objects')
            index = len(self.nodes)
            node = dict(anyOf=())
            self.nodes.append(node)
            node['anyOf'] = tuple(self.add(child, depth + 1) for child in choices)
            return index
        kinds = schema.get('type', TYPES)
        kinds = (kinds,) if isinstance(kinds, str) else kinds
        if not isinstance(kinds, (list, tuple)) or not 1 <= len(kinds) <= len(TYPES) or any(kind not in TYPES for kind in kinds):
            raise ValueError('Unsupported JSON Schema type')
        props, required = schema.get('properties', {}), schema.get('required', [])
        if (not isinstance(props, dict) or len(props) > 64 or any(not isinstance(k, str) or len(k) > 256 for k in props)
                or not isinstance(required, list) or len(required) > 64 or any(not isinstance(k, str) or len(k) > 256 for k in required)
                or len(set(required)) != len(required) or type(schema.get('additionalProperties', True)) is not bool):
            raise ValueError('Invalid properties, required or additionalProperties')
        if not schema.get('additionalProperties', True) and any(k not in props for k in required):
            raise ValueError('Required properties cannot be excluded by additionalProperties=false')
        enum = schema.get('enum')
        if 'enum' in schema:
            if not isinstance(enum, list) or not 1 <= len(enum) <= 128:
                raise ValueError('enum must contain 1..128 JSON values')
            try:
                if len(literal(enum)) > 65536:
                    raise ValueError('enum is too large')
            except (TypeError, OverflowError, RecursionError) as error:
                raise ValueError('enum must contain finite JSON values') from error
        index = len(self.nodes)
        node = dict(kinds=tuple(kinds), properties=(), required=frozenset(required), enum=None, items=0,
                    generic=not props and not required and schema.get('additionalProperties', True))
        self.nodes.append(node)
        node['properties'] = tuple((key, self.add(child, depth + 1)) for key, child in
                                   dict(props, **{k: {} for k in required if k not in props}).items())
        if 'items' in schema:
            node['items'] = self.add(schema['items'], depth + 1)
        if 'enum' in schema:
            valid = [word for item in enum if conforms(item, {}) and conforms(item, schema) for word in spellings(item)]
            if not valid:
                raise ValueError('enum has no values conforming to its schema')
            node['enum'] = tuple(valid)
        return index

    def witness(self, sid):
        node = self.nodes[sid]
        if 'anyOf' in node:
            return min((self.witness(child) for child in node['anyOf']), key=len)
        if node['enum']:
            return min(node['enum'], key=len)
        choices = []
        for kind in node['kinds']:
            if kind == 'object':
                choices.append(b'{' + b','.join(literal(k) + b':' + self.witness(child)
                    for k, child in node['properties'] if k in node['required']) + b'}')
            else:
                choices.append(dict(array=b'[]', string=b'""', integer=b'0', number=b'0', boolean=b'true', null=b'null')[kind])
        return min(choices, key=len)


class TokenVocabulary:
    """One CPU byte trie per engine; no model weights or GPU tensors."""
    def __init__(self, tokenizer, size):
        self.size, self.trie, self.pieces = size, {}, [None] * size
        self.tokenizer = tokenizer
        special = set(getattr(tokenizer, 'all_special_ids', ()))
        byte_level = False
        backend = getattr(tokenizer, 'backend_tokenizer', None)
        if backend is not None:
            def has_byte_level(item):
                return isinstance(item, dict) and (item.get('type') == 'ByteLevel' or
                    any(has_byte_level(v) for v in item.values() if isinstance(v, dict)) or
                    any(has_byte_level(v) for values in item.values() if isinstance(values, list) for v in values))
            byte_level = has_byte_level(json.loads(backend.to_str()).get('decoder', {}))
        self.exact_bytes = byte_level or callable(getattr(tokenizer, 'token_bytes', None))
        visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
        missing = [value for value in range(256) if value not in visible]
        decoder = {chr(value): value for value in visible}
        decoder.update({chr(256 + i): value for i, value in enumerate(missing)})
        for token in range(size):
            if token in special:
                continue
            if callable(getattr(tokenizer, 'token_bytes', None)):
                piece = tokenizer.token_bytes(token)
            elif byte_level:
                word = tokenizer.convert_ids_to_tokens(token)
                piece = bytes(decoder[c] for c in word) if word and all(c in decoder for c in word) else None
            else:
                piece = tokenizer.decode([token], skip_special_tokens=False, clean_up_tokenization_spaces=False).encode('utf-8')
            if not piece:
                continue
            self.pieces[token] = piece
            node = self.trie
            for byte in piece:
                node = node.setdefault(byte, {})
            node.setdefault(-1, []).append(token)

    def encode_bytes(self, value):
        costs, choices = [len(value) + 1] * (len(value) + 1), [None] * len(value)
        costs[-1] = 0
        for start in range(len(value) - 1, -1, -1):
            node = self.trie
            for end in range(start, len(value)):
                node = node.get(value[end])
                if node is None:
                    break
                if -1 in node and 1 + costs[end + 1] < costs[start]:
                    costs[start], choices[start] = 1 + costs[end + 1], (node[-1][0], end + 1)
        result, position = [], 0
        while position < len(value):
            if choices[position] is None:
                raise ValueError('Tokenizer vocabulary cannot complete the JSON constraint')
            token, position = choices[position]
            result.append(token)
        return tuple(result)

    def token_info(self, token):
        piece = self.pieces[token]
        return dict(token=self.tokenizer.decode([token], skip_special_tokens=False, clean_up_tokenization_spaces=False),
                    bytes=list(piece) if piece is not None else None)


class JSONConstraint:
    """A bounded pushdown grammar; every allowed token leaves a completable prefix.

    Object properties follow schema order. Optional properties may be omitted;
    declared schemas need not generate every valid key order or extra property.
    """
    def __init__(self, schema, vocabulary, budget):
        if not vocabulary.exact_bytes:
            raise ValueError('Structured outputs require a byte-level tokenizer or token_bytes adapter')
        self.schema = schema if isinstance(schema, Schema) else Schema(schema)
        self.vocabulary = vocabulary
        self.transitions, self.token_states, self.plans = {}, OrderedDict(), {}
        self.state = self.closure(((('v', self.schema.root, 0),),))
        self.forced = ()
        if len(self.plan(self.state)) > budget:
            raise ValueError('max_completion_tokens is too small for this schema completion plan')

    def closure(self, stacks):
        queue, seen, result = list(stacks), set(), set()
        while queue:
            stack = queue.pop()
            if stack in seen:
                continue
            seen.add(stack)
            if not stack:
                result.add(stack)
                continue
            task, rest = stack[0], stack[1:]
            kind = task[0]
            branches = []
            if kind == 'v':
                sid, depth = task[1:]
                node = self.schema.nodes[sid]
                if 'anyOf' in node:
                    branches = [(('v', child, depth),) for child in node['anyOf']]
                elif node['enum']:
                    branches = [(('lit', word),) for word in node['enum']]
                else:
                    for value_type in node['kinds']:
                        if value_type in ('object', 'array') and depth >= MAX_DEPTH:
                            continue
                        if value_type == 'object':
                            tail = ('go', depth, True) if node['generic'] else ('o', sid, 0, True, depth)
                            branches.append((('lit', b'{'), tail))
                        elif value_type == 'array':
                            branches.append((('lit', b'['), ('a', node['items'], depth, True)))
                        elif value_type == 'string':
                            branches.append((('s', node.get('string_start', 'start')),))
                        elif value_type in ('integer', 'number'):
                            branches.append((('n', 'start', value_type == 'integer', 0, 0, False),))
                        else:
                            branches.extend((('lit', word),) for word in
                                            ((b'true', b'false') if value_type == 'boolean' else (b'null',)))
                branches = [(('ws',),) + branch + (('ws',),) for branch in branches]
            elif kind == 'o':
                sid, index, first, depth = task[1:]
                node = self.schema.nodes[sid]
                if index == len(node['properties']):
                    branches = [(('lit', b'}'),)]
                else:
                    key, child = node['properties'][index]
                    if key not in node['required']:
                        branches.append((('o', sid, index + 1, first, depth),))
                    separator = () if first else (('lit', b','),)
                    branches.append(separator + (('ws',), ('key', key), ('ws',), ('lit', b':'),
                        ('v', child, depth + 1), ('o', sid, index + 1, False, depth)))
            elif kind == 'key':
                branches = [(('lit', word),) for word in spellings(task[1])]
            elif kind == 'go':
                depth, first = task[1:]
                separator = () if first else (('lit', b','),)
                branches = [(('ws',), ('lit', b'}')),
                    separator + (('ws',), ('s', 'start'), ('ws',), ('lit', b':'),
                                 ('v', 0, depth + 1), ('go', depth, False))]
            elif kind == 'a':
                sid, depth, first = task[1:]
                separator = () if first else (('lit', b','),)
                branches = [(('ws',), ('lit', b']')),
                            separator + (('v', sid, depth + 1), ('a', sid, depth, False))]
            elif kind == 'ws':
                result.add(stack)
                queue.append(rest)
            elif kind == 'n':
                result.add(stack)
                if task[1] in ('zero', 'int', 'frac', 'expdigits'):
                    queue.append(rest)
            else:
                result.add(stack)
            queue.extend(branch + rest for branch in branches)
        return frozenset(result)

    @staticmethod
    def string_step(task, byte):
        phase = task[1]
        if phase == 'start':
            return ('s', 'body') if byte == 34 else None
        if phase == 'escape':
            return ('s', 'body') if byte in b'"\\/bfnrt' else ('s', 'unicode', 4) if byte == 117 else None
        if phase == 'unicode':
            return (('s', 'unicode', task[2] - 1) if task[2] > 1 else ('s', 'body')) if byte in b'0123456789abcdefABCDEF' else None
        if phase == 'utf':
            count, low, high = task[2:]
            if not low <= byte <= high:
                return None
            return ('s', 'utf', count - 1, 128, 191) if count > 1 else ('s', 'body')
        if byte == 34:
            return ()
        if byte == 92:
            return ('s', 'escape')
        if 32 <= byte < 128:
            return task
        if 194 <= byte <= 223:
            return ('s', 'utf', 1, 128, 191)
        if 224 <= byte <= 239:
            return ('s', 'utf', 2, 160 if byte == 224 else 128, 159 if byte == 237 else 191)
        if 240 <= byte <= 244:
            return ('s', 'utf', 3, 144 if byte == 240 else 128, 143 if byte == 244 else 191)
        return None

    @staticmethod
    def number_step(task, byte):
        phase, integer, digits, exponent, negative = task[1:]
        if phase == 'start' and byte == 45:
            return ('n', 'sign', integer, 0, 0, False)
        if phase in ('start', 'sign'):
            phase = 'zero' if byte == 48 else 'int' if 49 <= byte <= 57 else None
            digits = 1
        elif phase == 'int' and 48 <= byte <= 57:
            phase = 'int'
            digits += 1
        elif phase in ('int', 'zero') and byte == 46 and not integer and digits <= 308:
            phase = 'dot'
        elif phase in ('int', 'zero', 'frac') and byte in (69, 101) and not integer and digits <= 308:
            phase = 'exp'
        elif phase in ('dot', 'frac') and 48 <= byte <= 57:
            phase = 'frac'
        elif phase == 'exp' and byte in (43, 45):
            phase = 'expsign'
            negative = byte == 45
        elif phase in ('exp', 'expsign', 'expdigits') and 48 <= byte <= 57:
            phase = 'expdigits'
            exponent = exponent * 10 + byte - 48
            # Keep generated floats finite in ordinary JSON client parsers.
            if exponent > (308 if negative else 308 - digits):
                return None
        else:
            phase = None
        return ('n', phase, integer, digits, exponent, negative) if phase else None

    def step(self, state, byte):
        key = (state, byte)
        if key in self.transitions:
            return self.transitions[key]
        advanced = []
        for stack in state:
            if not stack:
                continue
            task, rest = stack[0], stack[1:]
            kind = task[0]
            if kind == 'lit':
                next_task = ('lit', task[1][1:]) if len(task[1]) > 1 else ()
                valid = byte == task[1][0]
            elif kind == 'ws':
                next_task, valid = task, byte in SPACE
            else:
                next_task = self.string_step(task, byte) if kind == 's' else self.number_step(task, byte)
                valid = next_task is not None
            if valid:
                advanced.append(((next_task,) if next_task else ()) + rest)
        result = self.closure(advanced)
        if len(self.transitions) >= 4096:
            self.transitions.clear()
        self.transitions[key] = result
        return result

    def task_witness(self, task):
        kind = task[0]
        if kind == 'lit':
            return task[1]
        if kind == 'key':
            return literal(task[1])
        if kind == 'ws':
            return b''
        if kind == 'v':
            return self.schema.witness(task[1])
        if kind == 's':
            phase = task[1]
            if phase == 'unicode':
                return b'0' * task[2] + b'"'
            if phase == 'utf':
                return bytes([task[3]] + [128] * (task[2] - 1)) + b'"'
            return b'""' if phase in ('start', 'escape') else b'"'
        if kind == 'n':
            return b'' if task[1] in ('zero', 'int', 'frac', 'expdigits') else b'0'
        if kind == 'o':
            sid, index, first, _ = task[1:]
            node = self.schema.nodes[sid]
            members = [literal(k) + b':' + self.schema.witness(child)
                       for k, child in node['properties'][index:] if k in node['required']]
            return (b',' if members and not first else b'') + b','.join(members) + b'}'
        return b'}' if kind == 'go' else b']'

    def plan(self, state):
        if state not in self.plans:
            plans = []
            for stack in state:
                value = b''.join(self.task_witness(task) for task in stack)
                try:
                    plans.append(self.vocabulary.encode_bytes(value))
                except ValueError:
                    continue
            if not plans:
                raise ValueError('Tokenizer vocabulary cannot complete the JSON constraint')
            if len(self.plans) >= 4096:
                self.plans.clear()
            self.plans[state] = min(plans, key=lambda plan: (len(plan), plan))
        return self.plans[state]

    @property
    def complete(self):
        return () in self.state

    def allowed(self, remaining):
        if self.complete:
            return ()
        plan = self.plan(self.state)
        if self.forced or remaining <= len(plan):
            self.forced = self.forced or plan
            return (self.forced[0],)
        groups = self.token_states.pop(self.state, None)
        if groups is None:
            groups, pending = {}, [(self.vocabulary.trie, self.state)]
            while pending:
                node, state = pending.pop()
                for byte, child in node.items():
                    if byte == -1:
                        groups.setdefault(state, []).extend(child)
                    else:
                        next_state = self.step(state, byte)
                        if next_state:
                            pending.append((child, next_state))
        self.token_states[self.state] = groups
        if len(self.token_states) > 4:
            self.token_states.popitem(last=False)
        result = []
        for state, tokens in groups.items():
            try:
                if len(self.plan(state)) < remaining:
                    result.extend(tokens)
            except ValueError:
                pass
        if not result:
            raise ValueError('No token can finish the JSON constraint within this budget')
        return result

    def advance(self, token):
        for byte in self.vocabulary.pieces[token] or ():
            self.state = self.step(self.state, byte)
        if not self.state:
            raise RuntimeError('Sampler selected a token excluded by its JSON constraint')
        if self.forced:
            if self.forced[0] != token:
                raise RuntimeError('JSON completion budget plan was violated')
            self.forced = self.forced[1:]
