"""(Lapilli) Half of an emoji alone, in what a client sends and in what a model writes: U+FFFD, never a refusal nor a lost reply."""
import http.client
import json
import unittest
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.models.mistral5 import Mistral5Parser, Mistral5Template
from serve.service import Service
from serve.util.text import ByteTokenizer, read_json

ROOT = Path(__file__).resolve().parents[2]
ESCAPE = "\\ud83d"                          # as JSON writes it: six characters
HALF, LOST = "\ud83d", "�"
SCHEMA = {"type": "object", "properties": {"a": {"type": "string"}}}


class ReadJson(unittest.TestCase):
    def test_half_a_pair_alone_is_the_replacement_character(self):
        for text, want in (('"a \\ud83d b"', "a � b"), ('"\\uDE00"', LOST), ('"\\ud83d\\ud83d\\ude00"', LOST + "\U0001F600"),
                           ('"\\ud83d\\ude00"', "\U0001F600"), ('{"\\ud83d": ["\\ud83d", 1.50, null, true]}', {LOST: [LOST, 1.5, None, True]}),
                           ('"\\\\ud83d"', ESCAPE), ('"\\u00e9"', "é"), ("[1, 2]", [1, 2])):
            self.assertEqual(read_json(text), want, text)
            self.assertEqual(read_json(text.encode()), want, text)
        self.assertEqual(read_json('"a\nb\\ud83d"', strict=False), "a\nb" + LOST)
        with self.assertRaises(ValueError):
            read_json('"\\ud83d')


class Mistral5(unittest.TestCase):
    """A call whose JSON stops in the middle of an emoji's two escapes, from the model and back in the prompt."""

    def test_a_call_can_be_sent_and_sent_back(self):
        text = '[TOOL_CALLS]f[ARGS]{"a": "x ' + ESCAPE + '"}'
        parser = Mistral5Parser(tools=[{"name": "f", "parameters": SCHEMA}])
        events = [e for c in text for e in parser.feed(c)] + parser.finish()
        self.assertEqual([e.call.arguments for e in events if e.kind == "tool_call"], [{"a": "x " + LOST}])
        "".join(e.text for e in events if e.kind == "tool_args").encode()          # no surrogate: it can be sent
        prompt = Mistral5Template().render([{"role": "user", "content": "q"}, {"role": "assistant", "content": None, "tool_calls": [
            {"function": {"name": "f", "arguments": '{"a": "x ' + ESCAPE + '"}'}}]}])
        self.assertIn('[TOOL_CALLS]f[ARGS]{"a": "x ' + LOST + '"}', prompt)
        prompt.encode()


class FromTheClient(unittest.TestCase):
    """What a JavaScript client sends when it cuts a text in the middle of an emoji, in the text and in a past call."""

    def test_the_conversation_goes_on_in_every_api(self):
        args = '{"a": "x ' + ESCAPE + '"}'
        for path, body, n in (
                ("/v1/chat/completions", {"messages": [
                    {"role": "user", "content": "cut " + HALF}, {"role": "assistant", "content": None, "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "f", "arguments": args}}]},
                    {"role": "tool", "tool_call_id": "c1", "content": "done " + HALF}]}, 3),
                ("/v1/messages", {"max_tokens": 50, "messages": [
                    {"role": "user", "content": "cut " + HALF}, {"role": "assistant", "content": [
                        {"type": "tool_use", "id": "c1", "name": "f", "input": {"a": "x " + HALF}}]},
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "done " + HALF}]}]}, 3),
                ("/v1/responses", {"input": [
                    {"role": "user", "content": "cut " + HALF}, {"type": "function_call", "call_id": "c1", "name": "f", "arguments": args},
                    {"type": "function_call_output", "call_id": "c1", "output": "done " + HALF}]}, 3),
                ("/v1/completions", {"prompt": "cut " + HALF, "max_tokens": 5}, 1)):
            with self.subTest(path=path):
                status, data, prompt = ask("ok", path, body)
                self.assertEqual(status, 200, data[:300])
                self.assertEqual(prompt.count(LOST), n, prompt[-400:])


def ask(script, path, body):
    """(status, the answer's text, the prompt the engine read) of one request to a server whose model writes `script`."""
    tok = ByteTokenizer()
    engine = MockEngine(tok, script, max_context=9000)
    server = serve(Service(engine, tok, ChatTemplate.from_file(ROOT / "serve" / "chat_template.jinja")), port=0)
    c = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=30)
    try:
        c.request("POST", path, json.dumps({"model": "m", **body}), {"Content-Type": "application/json"})
        r = c.getresponse()
        return r.status, r.read().decode(), tok.decode(engine.last_prompt)
    finally:
        c.close()
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    unittest.main()
