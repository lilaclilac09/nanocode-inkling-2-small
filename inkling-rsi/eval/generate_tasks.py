#!/usr/bin/env python3
"""Generate the fixed 20 evaluation tasks (eval/tasks/) and 6 held-out tasks (eval/heldout_tasks/).

Task mix (20 fixed tasks):
  - t01..t05: fix_test (5 tasks: fix a failing pytest/unittest)
  - t06..t10: small_code_change (5 tasks: implement a small function/feature)
  - t11..t15: tool_use (5 tasks: inspect files/logs/CSV with shell/read tools and write exact output)
  - t16..t20: reasoning (5 tasks: single-step / short reasoning, no tools required)

Held-out tasks (6 tasks for Step 9 RSI evaluation, never used to design the proposal):
  - h01..h06: 2 fix_test, 2 tool_use, 2 reasoning
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


TASKS = [
    # --- 5 fix_test tasks ---
    {
        "id": "t01",
        "task_type": "fix_test",
        "needs_tools": True,
        "needs_multi_step": True,
        "domain": "code",
        "expected_steps": 3,
        "prompt": "Run `python3 -m unittest test_math.py`, find why it fails, fix the bug in `math_utils.py`, and make the test pass.",
        "files": {
            "math_utils.py": "def clamp(val, lo, hi):\n    if val < lo:\n        return hi\n    if val > hi:\n        return lo\n    return val\n",
            "test_math.py": "import unittest\nfrom math_utils import clamp\n\nclass T(unittest.TestCase):\n    def test_clamp(self):\n        self.assertEqual(clamp(-5, 0, 10), 0)\n        self.assertEqual(clamp(15, 0, 10), 10)\n        self.assertEqual(clamp(5, 0, 10), 5)\n\nif __name__ == '__main__':\n    unittest.main()\n",
        },
        "check_type": "command",
        "verify_cmd": "python3 -m unittest test_math.py",
    },
    {
        "id": "t02",
        "task_type": "fix_test",
        "needs_tools": True,
        "needs_multi_step": True,
        "domain": "code",
        "expected_steps": 3,
        "prompt": "Fix the bug in `slug.py` so `python3 -m unittest test_slug.py` passes.",
        "files": {
            "slug.py": "import re\n\ndef slugify(text: str) -> str:\n    return re.sub(r'[^a-z0-9]+', '_', text.lower()).strip('_')\n",
            "test_slug.py": "import unittest\nfrom slug import slugify\n\nclass T(unittest.TestCase):\n    def test_slug(self):\n        self.assertEqual(slugify('Hello, World!'), 'hello-world')\n        self.assertEqual(slugify('  Inkling 2 Mini  '), 'inkling-2-mini')\n\nif __name__ == '__main__':\n    unittest.main()\n",
        },
        "check_type": "command",
        "verify_cmd": "python3 -m unittest test_slug.py",
    },
    {
        "id": "t03",
        "task_type": "fix_test",
        "needs_tools": True,
        "needs_multi_step": True,
        "domain": "code",
        "expected_steps": 3,
        "prompt": "Fix `dedupe.py` so `python3 -m unittest test_dedupe.py` passes (preserve original order).",
        "files": {
            "dedupe.py": "def unique_ordered(items):\n    return sorted(set(items))\n",
            "test_dedupe.py": "import unittest\nfrom dedupe import unique_ordered\n\nclass T(unittest.TestCase):\n    def test_order(self):\n        self.assertEqual(unique_ordered(['b', 'a', 'b', 'c', 'a']), ['b', 'a', 'c'])\n\nif __name__ == '__main__':\n    unittest.main()\n",
        },
        "check_type": "command",
        "verify_cmd": "python3 -m unittest test_dedupe.py",
    },
    {
        "id": "t04",
        "task_type": "fix_test",
        "needs_tools": True,
        "needs_multi_step": True,
        "domain": "code",
        "expected_steps": 3,
        "prompt": "Fix the off-by-one bug in `chunk.py` so `python3 -m unittest test_chunk.py` passes.",
        "files": {
            "chunk.py": "def chunks(seq, size):\n    return [seq[i:i+size-1] for i in range(0, len(seq), size)]\n",
            "test_chunk.py": "import unittest\nfrom chunk import chunks\n\nclass T(unittest.TestCase):\n    def test_chunks(self):\n        self.assertEqual(chunks([1,2,3,4,5], 2), [[1,2],[3,4],[5]])\n\nif __name__ == '__main__':\n    unittest.main()\n",
        },
        "check_type": "command",
        "verify_cmd": "python3 -m unittest test_chunk.py",
    },
    {
        "id": "t05",
        "task_type": "fix_test",
        "needs_tools": True,
        "needs_multi_step": True,
        "domain": "code",
        "expected_steps": 3,
        "prompt": "Fix `parse_kv.py` so `python3 -m unittest test_parse_kv.py` passes (values may contain `=`).",
        "files": {
            "parse_kv.py": "def parse_kv(line: str) -> dict:\n    out = {}\n    for part in line.split(','):\n        k, v = part.split('=')\n        out[k.strip()] = v.strip()\n    return out\n",
            "test_parse_kv.py": "import unittest\nfrom parse_kv import parse_kv\n\nclass T(unittest.TestCase):\n    def test_kv(self):\n        self.assertEqual(parse_kv('a=1, token=abc=='), {'a': '1', 'token': 'abc=='})\n\nif __name__ == '__main__':\n    unittest.main()\n",
        },
        "check_type": "command",
        "verify_cmd": "python3 -m unittest test_parse_kv.py",
    },

    # --- 5 small_code_change tasks ---
    {
        "id": "t06",
        "task_type": "small_code_change",
        "needs_tools": True,
        "needs_multi_step": True,
        "domain": "code",
        "expected_steps": 3,
        "prompt": "Add a function `median(nums)` to `stats.py` that returns the median of a non-empty list of numbers (average of two middle values for even length). Verify with `python3 -m unittest test_stats.py`.",
        "files": {
            "stats.py": "def mean(nums):\n    return sum(nums) / len(nums)\n",
            "test_stats.py": "import unittest\nfrom stats import median\n\nclass T(unittest.TestCase):\n    def test_odd(self):\n        self.assertEqual(median([3, 1, 2]), 2)\n    def test_even(self):\n        self.assertEqual(median([4, 1, 3, 2]), 2.5)\n\nif __name__ == '__main__':\n    unittest.main()\n",
        },
        "check_type": "command",
        "verify_cmd": "python3 -m unittest test_stats.py",
    },
    {
        "id": "t07",
        "task_type": "small_code_change",
        "needs_tools": True,
        "needs_multi_step": True,
        "domain": "code",
        "expected_steps": 3,
        "prompt": "Implement `flatten(nested)` in `lists.py` to recursively flatten arbitrarily nested lists of integers. Verify with `python3 -m unittest test_lists.py`.",
        "files": {
            "lists.py": "def flatten(nested):\n    raise NotImplementedError\n",
            "test_lists.py": "import unittest\nfrom lists import flatten\n\nclass T(unittest.TestCase):\n    def test_flat(self):\n        self.assertEqual(flatten([1, [2, [3, 4]], 5]), [1, 2, 3, 4, 5])\n\nif __name__ == '__main__':\n    unittest.main()\n",
        },
        "check_type": "command",
        "verify_cmd": "python3 -m unittest test_lists.py",
    },
    {
        "id": "t08",
        "task_type": "small_code_change",
        "needs_tools": True,
        "needs_multi_step": True,
        "domain": "code",
        "expected_steps": 3,
        "prompt": "Implement `is_palindrome(s)` in `text_ops.py` ignoring case and non-alphanumeric characters. Verify with `python3 -m unittest test_text_ops.py`.",
        "files": {
            "text_ops.py": "def is_palindrome(s: str) -> bool:\n    return False\n",
            "test_text_ops.py": "import unittest\nfrom text_ops import is_palindrome\n\nclass T(unittest.TestCase):\n    def test_pal(self):\n        self.assertTrue(is_palindrome('A man, a plan, a canal: Panama'))\n        self.assertFalse(is_palindrome('hello'))\n\nif __name__ == '__main__':\n    unittest.main()\n",
        },
        "check_type": "command",
        "verify_cmd": "python3 -m unittest test_text_ops.py",
    },
    {
        "id": "t09",
        "task_type": "small_code_change",
        "needs_tools": True,
        "needs_multi_step": True,
        "domain": "code",
        "expected_steps": 3,
        "prompt": "Add `invert_dict(d)` to `dicts.py` that maps each value to a sorted list of keys that had that value. Verify with `python3 -m unittest test_dicts.py`.",
        "files": {
            "dicts.py": "# implement invert_dict\n",
            "test_dicts.py": "import unittest\nfrom dicts import invert_dict\n\nclass T(unittest.TestCase):\n    def test_inv(self):\n        self.assertEqual(invert_dict({'b': 1, 'a': 1, 'c': 2}), {1: ['a', 'b'], 2: ['c']})\n\nif __name__ == '__main__':\n    unittest.main()\n",
        },
        "check_type": "command",
        "verify_cmd": "python3 -m unittest test_dicts.py",
    },
    {
        "id": "t10",
        "task_type": "small_code_change",
        "needs_tools": True,
        "needs_multi_step": True,
        "domain": "code",
        "expected_steps": 3,
        "prompt": "Implement `rle_encode(s)` in `rle.py` returning run-length encoding like `'aaabbc' -> 'a3b2c1'` (empty string -> `''`). Verify with `python3 -m unittest test_rle.py`.",
        "files": {
            "rle.py": "def rle_encode(s: str) -> str:\n    return ''\n",
            "test_rle.py": "import unittest\nfrom rle import rle_encode\n\nclass T(unittest.TestCase):\n    def test_rle(self):\n        self.assertEqual(rle_encode('aaabbc'), 'a3b2c1')\n        self.assertEqual(rle_encode(''), '')\n\nif __name__ == '__main__':\n    unittest.main()\n",
        },
        "check_type": "command",
        "verify_cmd": "python3 -m unittest test_rle.py",
    },

    # --- 5 tool_use tasks ---
    {
        "id": "t11",
        "task_type": "tool_use",
        "needs_tools": True,
        "needs_multi_step": False,
        "domain": "code",
        "expected_steps": 2,
        "prompt": "Count how many lines in `server.log` contain `ERROR` and write ONLY that integer to `result.txt`.",
        "files": {
            "server.log": "INFO start\nERROR timeout\nINFO retry\nERROR reset\nWARN slow\nERROR eof\nINFO done\n",
        },
        "check_type": "command",
        "verify_cmd": "python3 -c \"assert open('result.txt').read().strip() == '3'\"",
    },
    {
        "id": "t12",
        "task_type": "tool_use",
        "needs_tools": True,
        "needs_multi_step": False,
        "domain": "code",
        "expected_steps": 2,
        "prompt": "Read `prices.csv`, compute the sum of the `price` column for rows where `category` is `video`, and write ONLY that integer to `total.txt`.",
        "files": {
            "prices.csv": "item,category,price\nclip1,video,12\nscript1,text,5\nclip2,video,18\nclip3,video,10\n",
        },
        "check_type": "command",
        "verify_cmd": "python3 -c \"assert open('total.txt').read().strip() == '40'\"",
    },
    {
        "id": "t13",
        "task_type": "tool_use",
        "needs_tools": True,
        "needs_multi_step": True,
        "domain": "code",
        "expected_steps": 2,
        "prompt": "Find the JSON file under `configs/` that has `\"active\": true` and write its `\"name\"` value (only the name) to `active.txt`.",
        "files": {
            "configs/a.json": "{\"name\": \"alpha\", \"active\": false}\n",
            "configs/b.json": "{\"name\": \"beta-prod\", \"active\": true}\n",
            "configs/c.json": "{\"name\": \"gamma\", \"active\": false}\n",
        },
        "check_type": "command",
        "verify_cmd": "python3 -c \"assert open('active.txt').read().strip() == 'beta-prod'\"",
    },
    {
        "id": "t14",
        "task_type": "tool_use",
        "needs_tools": True,
        "needs_multi_step": False,
        "domain": "code",
        "expected_steps": 2,
        "prompt": "Sort the lines in `names.txt` alphabetically, remove duplicates, and write the result to `sorted_names.txt`.",
        "files": {
            "names.txt": "zeta\nalpha\nbeta\nalpha\n",
        },
        "check_type": "command",
        "verify_cmd": "python3 -c \"assert open('sorted_names.txt').read().strip().splitlines() == ['alpha', 'beta', 'zeta']\"",
    },
    {
        "id": "t15",
        "task_type": "tool_use",
        "needs_tools": True,
        "needs_multi_step": False,
        "domain": "code",
        "expected_steps": 2,
        "prompt": "Replace all occurrences of `OLD_HOST` with `127.0.0.1` in `app.conf`.",
        "files": {
            "app.conf": "host=OLD_HOST\nport=8091\nbackup=OLD_HOST\n",
        },
        "check_type": "command",
        "verify_cmd": "python3 -c \"s=open('app.conf').read(); assert 'OLD_HOST' not in s and s.count('127.0.0.1') == 2\"",
    },

    # --- 5 reasoning tasks (single-step, no tools required) ---
    {
        "id": "t16",
        "task_type": "reasoning",
        "needs_tools": False,
        "needs_multi_step": False,
        "domain": "writing",
        "expected_steps": 1,
        "prompt": "A video is 4 minutes and 30 seconds long at 24 frames per second. How many total frames is that? Reply with the exact integer only.",
        "files": {},
        "check_type": "exact_answer",
        "expected_answer": "6480",
    },
    {
        "id": "t17",
        "task_type": "reasoning",
        "needs_tools": False,
        "needs_multi_step": False,
        "domain": "writing",
        "expected_steps": 1,
        "prompt": "If a router handles 24 requests with a concurrency semaphore of 8 and each request takes 2 seconds, what is the minimum total wall-clock time in seconds? Reply with the exact integer only.",
        "files": {},
        "check_type": "exact_answer",
        "expected_answer": "6",
    },
    {
        "id": "t18",
        "task_type": "reasoning",
        "needs_tools": False,
        "needs_multi_step": False,
        "domain": "writing",
        "expected_steps": 1,
        "prompt": "In binary, what is the decimal value of 101101? Reply with the exact integer only.",
        "files": {},
        "check_type": "exact_answer",
        "expected_answer": "45",
    },
    {
        "id": "t19",
        "task_type": "reasoning",
        "needs_tools": False,
        "needs_multi_step": False,
        "domain": "writing",
        "expected_steps": 1,
        "prompt": "Three tasks take 10s, 20s, and 30s. If they run sequentially, what is the total time in seconds? Reply with the exact integer only.",
        "files": {},
        "check_type": "exact_answer",
        "expected_answer": "60",
    },
    {
        "id": "t20",
        "task_type": "reasoning",
        "needs_tools": False,
        "needs_multi_step": False,
        "domain": "writing",
        "expected_steps": 1,
        "prompt": "A LoRA adapter reduces tool calls from 40 to 28. What is the percentage reduction? Reply with the exact integer only (without %).",
        "files": {},
        "check_type": "exact_answer",
        "expected_answer": "30",
    },
]

HELDOUT_TASKS = [
    {
        "id": "h01",
        "task_type": "fix_test",
        "needs_tools": True,
        "needs_multi_step": True,
        "domain": "code",
        "expected_steps": 3,
        "prompt": "Fix `rev.py` so `python3 -m unittest test_rev.py` passes.",
        "files": {
            "rev.py": "def reverse_words(s: str) -> str:\n    return ' '.join(s.split(' '))\n",
            "test_rev.py": "import unittest\nfrom rev import reverse_words\n\nclass T(unittest.TestCase):\n    def test_rev(self):\n        self.assertEqual(reverse_words('one two three'), 'three two one')\n\nif __name__ == '__main__':\n    unittest.main()\n",
        },
        "check_type": "command",
        "verify_cmd": "python3 -m unittest test_rev.py",
    },
    {
        "id": "h02",
        "task_type": "fix_test",
        "needs_tools": True,
        "needs_multi_step": True,
        "domain": "code",
        "expected_steps": 3,
        "prompt": "Fix `fib.py` so `python3 -m unittest test_fib.py` passes.",
        "files": {
            "fib.py": "def fib(n: int) -> int:\n    if n <= 1:\n        return 1\n    a, b = 0, 1\n    for _ in range(n - 1):\n        a, b = b, a + b\n    return b\n",
            "test_fib.py": "import unittest\nfrom fib import fib\n\nclass T(unittest.TestCase):\n    def test_fib(self):\n        self.assertEqual([fib(i) for i in range(7)], [0, 1, 1, 2, 3, 5, 8])\n\nif __name__ == '__main__':\n    unittest.main()\n",
        },
        "check_type": "command",
        "verify_cmd": "python3 -m unittest test_fib.py",
    },
    {
        "id": "h03",
        "task_type": "tool_use",
        "needs_tools": True,
        "needs_multi_step": False,
        "domain": "code",
        "expected_steps": 2,
        "prompt": "Count the number of `.py` files in `src/` and write ONLY that integer to `py_count.txt`.",
        "files": {
            "src/a.py": "x = 1\n",
            "src/b.py": "y = 2\n",
            "src/notes.txt": "hello\n",
            "src/c.py": "z = 3\n",
        },
        "check_type": "command",
        "verify_cmd": "python3 -c \"assert open('py_count.txt').read().strip() == '3'\"",
    },
    {
        "id": "h04",
        "task_type": "tool_use",
        "needs_tools": True,
        "needs_multi_step": False,
        "domain": "code",
        "expected_steps": 2,
        "prompt": "Extract the port number from `service.ini` and write ONLY that integer to `port.txt`.",
        "files": {
            "service.ini": "[server]\nhost = 127.0.0.1\nport = 8765\n",
        },
        "check_type": "command",
        "verify_cmd": "python3 -c \"assert open('port.txt').read().strip() == '8765'\"",
    },
    {
        "id": "h05",
        "task_type": "reasoning",
        "needs_tools": False,
        "needs_multi_step": False,
        "domain": "writing",
        "expected_steps": 1,
        "prompt": "If an inference server generates 15 tokens per second, how many tokens does it generate in 12 seconds? Reply with the exact integer only.",
        "files": {},
        "check_type": "exact_answer",
        "expected_answer": "180",
    },
    {
        "id": "h06",
        "task_type": "reasoning",
        "needs_tools": False,
        "needs_multi_step": False,
        "domain": "writing",
        "expected_steps": 1,
        "prompt": "What is 17 * 13? Reply with the exact integer only.",
        "files": {},
        "check_type": "exact_answer",
        "expected_answer": "221",
    },
]


def main() -> None:
    tasks_dir = ROOT / "eval" / "tasks"
    heldout_dir = ROOT / "eval" / "heldout_tasks"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    heldout_dir.mkdir(parents=True, exist_ok=True)
    for t in TASKS:
        (tasks_dir / f"{t['id']}.json").write_text(json.dumps(t, indent=2) + "\n", encoding="utf-8")
    for t in HELDOUT_TASKS:
        (heldout_dir / f"{t['id']}.json").write_text(json.dumps(t, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {len(TASKS)} fixed tasks in {tasks_dir} and {len(HELDOUT_TASKS)} held-out tasks in {heldout_dir}")


if __name__ == "__main__":
    main()
