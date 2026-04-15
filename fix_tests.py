import re

with open("tests/test_engine.py", "r") as f:
    code = f.read()

# Add pytest.mark.asyncio decorator to test methods in TestCache and TestFullPipelineFallback
# Also replace self.cache.set -> await self.cache.set etc

import ast

class Rewrite(ast.NodeTransformer):
    pass
# Actually regex is easier for targeted changes

# 1. Update TestCache
code = re.sub(r'def test_(.*?)\(self\):', r'@pytest.mark.asyncio\n    async def test_\1(self):', code)

# 2. Update self.cache calls
code = re.sub(r'self\.cache\.set\(', r'await self.cache.set(', code)
code = re.sub(r'self\.cache\.get\(', r'await self.cache.get(', code)
code = re.sub(r'self\.cache\.clear\(', r'await self.cache.clear(', code)

# 3. Update run_safety_check
code = re.sub(r'result = run_safety_check\(req\)', r'result = await run_safety_check(req)', code)

# 4. update client.query
code = re.sub(r'result = client\.query\(req\)', r'result = await client.query(req)', code)

with open("tests/test_engine.py", "w") as f:
    f.write(code)
