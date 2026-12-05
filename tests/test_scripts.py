"""Benchmarks and checks must never write to the live database named in .env."""
import re
from pathlib import Path


def test_scripts_pin_their_throwaway_stores_to_local_sqlite():
    for script in Path('scripts').glob('*.py'):
        for call in re.findall(r'\bStore\((.*)',script.read_text(encoding='utf-8')):
            assert 'url=' in call, f'{script}: Store({call}) would use DATABASE_URL (the live database)'
