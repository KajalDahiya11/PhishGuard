import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / 'data' / 'detection_history.db'
DB_PATH.parent.mkdir(parents=True, exist_ok=True)


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_connection()
    conn.execute(
        '''
        CREATE TABLE IF NOT EXISTS detection_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            subject TEXT,
            body TEXT,
            urls TEXT,
            predicted_class TEXT,
            probabilities TEXT,
            risk_level TEXT,
            explanation TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        '''
    )
    conn.commit()
    conn.close()


def save_prediction(record: dict):
    conn = get_connection()
    conn.execute(
        '''
        INSERT INTO detection_history (subject, body, urls, predicted_class, probabilities, risk_level, explanation)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (
            record.get('subject'),
            record.get('body'),
            ', '.join(record.get('urls', [])),
            record.get('predicted_class'),
            record.get('probabilities'),
            record.get('risk_level'),
            record.get('explanation'),
        )
    )
    conn.commit()
    conn.close()


def fetch_history(limit: int = 20):
    conn = get_connection()
    rows = conn.execute(
        'SELECT * FROM detection_history ORDER BY id DESC LIMIT ?',
        (limit,),
    ).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def fetch_summary():
    conn = get_connection()
    summary = conn.execute(
        '''
        SELECT
            COUNT(*) AS total,
            SUM(CASE WHEN predicted_class = 'Phishing' THEN 1 ELSE 0 END) AS phishing,
            SUM(CASE WHEN predicted_class = 'Spam' THEN 1 ELSE 0 END) AS spam,
            SUM(CASE WHEN predicted_class = 'Legitimate' THEN 1 ELSE 0 END) AS legitimate
        FROM detection_history
        '''
    ).fetchone()
    conn.close()
    return dict(summary)
