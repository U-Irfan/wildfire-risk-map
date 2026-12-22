"""Run pull_extra.py with the fake Earth Engine module (for tests)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fake_ee  # noqa: E402
sys.modules['ee'] = fake_ee
sys.path.insert(0, os.path.dirname(HERE))
import pull_extra  # noqa: E402

if __name__ == '__main__':
    sys.exit(pull_extra.main(sys.argv[1:]))
