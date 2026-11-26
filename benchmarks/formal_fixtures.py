"""Offline synthetic mini-fixtures; these are not full GSM8K/HumanEval/IFEval datasets."""


STATUS_SCHEMA = dict(type='object', properties=dict(status=dict(type='string', enum=['ok']),
    count=dict(type='integer')), required=['status', 'count'], additionalProperties=False)
WEATHER_SCHEMA = dict(type='object', properties=dict(city=dict(type='string')),
                      required=['city'], additionalProperties=False)
WEATHER_TOOL = dict(type='function', function=dict(name='weather', description='Get weather for a city.',
                                                 parameters=WEATHER_SCHEMA, strict=True))

CASES = {
    'gsm8k': [
        dict(id='builtin/arithmetic-1', prompt='Solve this arithmetic problem. Ada has 3 apples and buys 4 more. How many apples does she have? End with #### and the number.', answer='7', mock_response='3 + 4 = 7.\n#### 7', ring=1),
        dict(id='builtin/arithmetic-2', prompt='Solve this math problem. Five boxes each hold 6 pencils. How many pencils are there? End with #### and the number.', answer='30', mock_response='5 * 6 = 30.\n#### 30', ring=1),
    ],
    'humaneval': [
        dict(id='builtin/add', prompt='Implement the Python function add(a, b) that returns their sum. Output only Python code.',
             code_prompt='def add(a, b):\n', entry_point='add', test='def check(candidate):\n    assert candidate(2, 3) == 5\n    assert candidate(-1, 1) == 0\n',
             mock_response='def add(a, b):\n    return a + b\n', ring=2),
        dict(id='builtin/reverse', prompt='Implement the Python function reverse(items) returning a reversed list without changing items. Output only Python code.',
             code_prompt='def reverse(items):\n', entry_point='reverse', test='def check(candidate):\n    x = [1, 2, 3]\n    assert candidate(x) == [3, 2, 1]\n    assert x == [1, 2, 3]\n    assert candidate([]) == []\n',
             mock_response='def reverse(items):\n    return items[::-1]\n', ring=2),
    ],
    'ifeval': [
        dict(id='builtin/json', prompt='Return only a JSON object with status equal to ok and count equal to 3. Include exactly those fields.',
             constraints=[dict(type='schema', schema=STATUS_SCHEMA), dict(type='json_equals', value=dict(status='ok', count=3))], schema=STATUS_SCHEMA,
             mock_response='{"status":"ok","count":3}', ring=3),
        dict(id='builtin/words', prompt='Write exactly five words about nature. Include the word trees. Do not use the word city.',
             constraints=[dict(type='words', exact=5), dict(type='keywords', values=['trees']), dict(type='forbidden', values=['city'])],
             mock_response='Green trees shelter small birds', ring=0),
        dict(id='builtin/bullets', prompt='Give exactly two bullet points about cooking. Start each with a hyphen. Include soup and bread.',
             constraints=[dict(type='bullets', exact=2), dict(type='keywords', values=['soup', 'bread'])],
             mock_response='- Serve soup\n- Bake bread', ring=0),
        dict(id='builtin/sections', prompt='Write two sentences about music, under headings Intro and End. Include the word melody.',
             constraints=[dict(type='sentences', exact=2), dict(type='sections', values=['Intro', 'End']), dict(type='keywords', values=['melody'])],
             mock_response='## Intro\nA melody can be gentle.\n## End\nMusic brings joy.', ring=0),
    ],
    'tools': [
        dict(id='builtin/weather-paris', prompt='Call the weather function for Paris. Output only the JSON object with name and arguments.',
             tools=[WEATHER_TOOL], expected=dict(name='weather', arguments=dict(city='Paris')),
             mock_response='{"name":"weather","arguments":{"city":"Paris"}}', ring=3),
        dict(id='builtin/weather-tokyo', prompt='Call the weather function for Tokyo. Output only the JSON object with name and arguments.',
             tools=[WEATHER_TOOL], expected=dict(name='weather', arguments=dict(city='Tokyo')),
             mock_response='{"name":"weather","arguments":{"city":"Tokyo"}}', ring=3),
    ],
}

DOMAIN_SEEDS = {
    1: ['math arithmetic addition subtraction multiplication division numbers', 'algebra solve equation variable', 'geometry area triangle radius', 'probability statistics fraction percentage average'],
    2: ['Python code function return list implementation', 'JavaScript program loop array', 'debug software exception stack trace', 'SQL database SELECT query index'],
    3: ['JSON object schema required keys fields values', 'tool call weather city arguments function API invocation', 'structured JSON array string boolean', 'tool calling parameters search calculator'],
    0: ['nature wildlife animals garden trees story', 'cooking recipe food dinner ingredients', 'music melody instruments song art history', 'travel holiday culture everyday life'],
}
