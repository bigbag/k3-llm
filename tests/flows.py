"""Run on K3 after build and model installation. Do not bind a socket."""
import base64
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.server import ChatAPI, Worker

CHAT = '/v1/chat/completions'
DECIDE = '/v1/systemone'
INPUTS = Path('benchmarks/inputs')


class Flows(unittest.TestCase):
    def load(self, model):
        worker = Worker(['./k3.sh', 'worker', model, '2048'])
        self.addCleanup(worker.close)
        worker.start()
        self.api = ChatAPI(model, 2048, worker)

    def post(self, route, body, *, valid=True):
        status, reply = self.api.handle('POST', route, json.dumps(body).encode())
        if valid:
            self.assertEqual(status, 200, reply)
        else:
            self.assertIn(status, (400, 404), reply)
            self.assertIn('error', reply)
        return reply

    def chat(self, content, **options):
        body = {'messages': [{'role': 'user', 'content': content}], 'max_tokens': 32}
        return self.post(CHAT, body | options)['choices'][0]

    def test_chat(self):
        self.load('qwen2')
        question = 'What is 6 times 7? Give only the number.'
        self.assertEqual(self.chat(question)['message']['content'].strip(), '42')
        self.assertEqual(self.chat('Count from one to ten.', max_tokens=1)['finish_reason'], 'length')
        self.post(CHAT, {'messages': [{'role': 'user', 'content': ' a' * 3000}]}, valid=False)
        self.assertEqual(self.chat(question)['message']['content'].strip(), '42')

    def test_prefix(self):
        self.load('qwen2')
        doc = 'The access code is blue. ' + 'The pump is operating normally. ' * 44
        ask = 'What is the access code? Reply only with the color.'
        initial = [{'role': 'user', 'content': doc + ask}]

        def request(messages, cache):
            result = self.post(CHAT, {'messages': messages, 'cache_prompt': cache, 'max_tokens': 8})
            return result['choices'], result['usage']

        reply, usage = request(initial, True)
        self.assertGreater(usage['prompt_tokens'], 256)
        follow = initial + [reply[0]['message'], {'role': 'user', 'content': 'Repeat the color.'}]
        warm = request(follow, True)
        self.assertEqual(warm, request(follow, False))
        self.assertEqual(request(initial, True), (reply, usage))
        edited = [{'role': 'user', 'content': doc.replace('blue', 'red') + ask}]
        changed = request(edited, True)
        self.assertEqual(changed, request(edited, False))
        self.assertNotEqual(changed[0], reply)

    def test_vision(self):
        self.load('mini')
        data = base64.b64encode((INPUTS / 'clk1902.png').read_bytes()).decode()
        image = {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + data}}
        prompt = {'type': 'text', 'text': 'Read the clock. Reply only with the displayed time in HH:MM format.'}
        single = self.chat([image, prompt], cache_prompt=True)
        self.assertEqual(single['message']['content'].strip(), '19:02')
        pair = self.chat([image, image, prompt], cache_prompt=True)
        self.assertIn('19:02', pair['message']['content'])
        self.assertEqual(pair, self.chat([image, image, prompt], cache_prompt=False))
        schema = {'type': 'object', 'properties': {'object': {'type': 'string', 'maxLength': 40}},
                  'required': ['object'], 'additionalProperties': False}
        fmt = {'type': 'json_schema', 'json_schema': {'name': 'inventory', 'strict': True, 'schema': schema}}
        result = self.chat([image, {'type': 'text', 'text': 'Name the object. JSON only.'}], response_format=fmt)
        self.assertEqual(result['finish_reason'], 'stop')
        obj = json.loads(result['message']['content'])
        self.assertEqual(list(obj), ['object'])
        self.assertIsInstance(obj['object'], str)
        self.assertTrue(0 < len(obj['object']) <= 40)

    def test_decision(self):
        self.load('omni')
        yes, no = map(json.loads, (INPUTS / 'inputs.jsonl').read_text().splitlines())
        self.post(CHAT, {'messages': [{'role': 'user', 'content': 'Hi'}]}, valid=False)
        self.post(DECIDE, {'state': 'x', 'questions': {}}, valid=False)
        positive = self.post(DECIDE, yes)['answers']['refund']['noul']
        no['questions']['urgency'] = {'type': 'score', 'instructions': 'How urgent is this?',
                                      'criteria': ['can wait', 'today', 'immediately']}
        result = self.post(DECIDE, no)
        self.assertGreater(result['usage']['input_tokens'], 0)
        self.assertEqual(result['usage']['output_tokens'], 0)
        answers = result['answers']
        self.assertGreater(positive, answers['refund']['noul'])
        self.assertEqual(answers['team']['choice'], 'technical')
        self.assertTrue(0 <= answers['urgency']['score'] <= 2)
        for key in ('urgency', 'team'):
            self.assertAlmostEqual(sum(answers[key]['probabilities'].values()), 1, places=4)


if __name__ == '__main__':
    unittest.main(verbosity=2)
