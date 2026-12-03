from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.explainability_module import build_explainability_report

if __name__ == '__main__':
    report = build_explainability_report(
        'Urgent verification',
        'Your account will be suspended. Verify your password immediately before it is locked.',
        ['http://tinyurl.com/secure-login']
    )
    print(report)
