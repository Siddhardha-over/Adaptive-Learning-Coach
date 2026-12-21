import os
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from google import genai

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = Path(os.getenv("DATABASE_PATH", BASE_DIR / "learning_coach.db"))

app = Flask(__name__)
CORS(app)

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise RuntimeError("Gemini API key is missing. Set GEMINI_API_KEY before starting the app.")

client = genai.Client(api_key=API_KEY)
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db():
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS students (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS attempts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL,
                syllabus TEXT NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                score INTEGER NOT NULL,
                understanding TEXT NOT NULL,
                weak_topics TEXT NOT NULL,
                strong_topics TEXT NOT NULL,
                study_plan TEXT NOT NULL,
                practice_questions TEXT NOT NULL,
                feedback TEXT NOT NULL,
                difficulty TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(student_id) REFERENCES students(id) ON DELETE CASCADE
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS practice_attempts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL,
                syllabus TEXT NOT NULL,
                lesson_topic TEXT NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                score INTEGER NOT NULL,
                is_correct INTEGER NOT NULL,
                feedback TEXT NOT NULL,
                misconception TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(student_id) REFERENCES students(id)
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS student_memory (
                student_id INTEGER PRIMARY KEY,
                learning_preferences TEXT DEFAULT '{}',
                mastered_topics TEXT DEFAULT '[]',
                recurring_misconceptions TEXT DEFAULT '[]',
                preferred_difficulty TEXT DEFAULT 'beginner',
                updated_at TEXT DEFAULT '',
                FOREIGN KEY(student_id) REFERENCES students(id)
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_attempts_student_created
            ON attempts(student_id, created_at DESC)
        """)


def now_utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def difficulty_from_history(attempts):
    """Choose difficulty using consistent performance across recent assessments."""
    if not attempts:
        return "beginner"

    recent_scores = [
        int(row["score"])
        for row in attempts[:5]
        if row["score"] is not None
    ]

    if not recent_scores:
        return "beginner"

    # Avoid increasing difficulty based on a single assessment.
    if len(recent_scores) < 2:
        return "beginner"

    average = sum(recent_scores) / len(recent_scores)

    if average < 45:
        return "beginner"

    # Advanced requires consistently strong recent performance.
    last_three_strong = (
        len(recent_scores) >= 3
        and all(score >= 75 for score in recent_scores[:3])
    )

    if average >= 80 and last_three_strong:
        return "advanced"

    return "intermediate"


def safe_json_list(value):
    try:
        parsed = json.loads(value or "[]")
        return parsed if isinstance(parsed, list) else []
    except (TypeError, json.JSONDecodeError):
        return []


@app.route("/", methods=["GET"])
def home():
    return send_from_directory(str(BASE_DIR), "index.html")


@app.route("/api/students", methods=["GET"])
def list_students():
    with get_db() as conn:
        rows = conn.execute(
            "SELECT id, name, created_at FROM students ORDER BY name COLLATE NOCASE"
        ).fetchall()
    return jsonify([dict(row) for row in rows])


@app.route("/api/students", methods=["POST"])
def create_student():
    data = request.get_json(silent=True) or {}
    name = str(data.get("name", "")).strip()

    if not name:
        return jsonify({"error": "Please enter a student name."}), 400
    if len(name) > 60:
        return jsonify({"error": "Student name must be 60 characters or fewer."}), 400

    with get_db() as conn:
        cursor = conn.execute(
            "INSERT INTO students (name, created_at) VALUES (?, ?)",
            (name, now_utc())
        )
        student_id = cursor.lastrowid
        row = conn.execute(
            "SELECT id, name, created_at FROM students WHERE id = ?",
            (student_id,)
        ).fetchone()

    return jsonify(dict(row)), 201


@app.route("/api/dashboard/<int:student_id>", methods=["GET"])

def student_dashboard(student_id):
    with get_db() as conn:
        student = conn.execute(
            "SELECT id, name, created_at FROM students WHERE id = ?",
            (student_id,)
        ).fetchone()

        if student is None:
            return jsonify({"error": "Student profile not found."}), 404

        attempts = conn.execute("""
            SELECT id, syllabus, question, score, weak_topics, strong_topics,
                   difficulty, created_at
            FROM attempts
            WHERE student_id = ?
            ORDER BY created_at DESC, id DESC
            LIMIT 20
        """, (student_id,)).fetchall()

        practice_summary = conn.execute("""
            SELECT
                COUNT(*) AS total,
                ROUND(AVG(score), 1) AS average_score,
                SUM(CASE WHEN is_correct = 1 THEN 1 ELSE 0 END) AS correct
            FROM practice_attempts
            WHERE student_id = ?
        """, (student_id,)).fetchone()

        topic_rows = conn.execute("""
            SELECT
                lesson_topic,
                COUNT(*) AS attempts,
                ROUND(AVG(score), 1) AS average_score,
                SUM(CASE WHEN is_correct = 1 THEN 1 ELSE 0 END) AS correct
            FROM practice_attempts
            WHERE student_id = ?
            GROUP BY lesson_topic
            ORDER BY attempts DESC
        """, (student_id,)).fetchall()

        practice_history = conn.execute("""
            SELECT lesson_topic, question, score, is_correct,
                   feedback, misconception, created_at
            FROM practice_attempts
            WHERE student_id = ?
            ORDER BY created_at DESC, id DESC
            LIMIT 10
        """, (student_id,)).fetchall()

        memory = conn.execute("""
            SELECT preferred_difficulty
            FROM student_memory
            WHERE student_id = ?
        """, (student_id,)).fetchone()

    attempt_list = [dict(row) for row in attempts]
    scores = [int(row["score"]) for row in attempt_list]

    if len(attempt_list) >= 2:
        next_difficulty = difficulty_from_history(attempt_list)
    else:
        next_difficulty = (
            memory["preferred_difficulty"] or "beginner"
            if memory else "beginner"
        )
    weak_counts, strong_counts = {}, {}

    for row in attempt_list:
        for topic in safe_json_list(row["weak_topics"]):
            weak_counts[topic] = weak_counts.get(topic, 0) + 1
        for topic in safe_json_list(row["strong_topics"]):
            strong_counts[topic] = strong_counts.get(topic, 0) + 1

    weak_sorted = sorted(weak_counts, key=weak_counts.get, reverse=True)[:5]
    strong_sorted = sorted(strong_counts, key=strong_counts.get, reverse=True)[:5]

    total_practice = practice_summary["total"] or 0
    correct_answers = practice_summary["correct"] or 0

    return jsonify({
        "student": dict(student),
        "total_attempts": len(attempt_list),
        "average_score": round(sum(scores) / len(scores), 1) if scores else None,
        "latest_score": scores[0] if scores else None,
        "next_difficulty": next_difficulty,
        "weak_topics": weak_sorted,
        "strong_topics": strong_sorted,
        "history": attempt_list,

        "total_practice_attempts": total_practice,
        "average_practice_score": practice_summary["average_score"],
        "correct_answers": correct_answers,
        "incorrect_answers": total_practice - correct_answers,
        "topic_performance": [dict(row) for row in topic_rows],
        "practice_history": [dict(row) for row in practice_history]
    })


@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json(silent=True) or {}
    question = str(data.get("question", "")).strip()
    answer = str(data.get("answer", "")).strip()
    syllabus = str(data.get("syllabus", "General Studies")).strip() or "General Studies"
    student_id = data.get("student_id")

    if not question or not answer:
        return jsonify({"error": "Question and answer are required."}), 400

    try:
        with get_db() as conn:
            # Backward compatibility: old clients without a profile use a Guest profile.
            if student_id is None:
                guest = conn.execute(
                    "SELECT id FROM students WHERE name = ? ORDER BY id LIMIT 1",
                    ("Guest Student",)
                ).fetchone()
                if guest is None:
                    cursor = conn.execute(
                        "INSERT INTO students (name, created_at) VALUES (?, ?)",
                        ("Guest Student", now_utc())
                    )
                    student_id = cursor.lastrowid
                else:
                    student_id = guest["id"]

            try:
                student_id = int(student_id)
            except (TypeError, ValueError):
                return jsonify({"error": "Please select a valid student profile."}), 400

            student = conn.execute(
                "SELECT id, name FROM students WHERE id = ?", (student_id,)
            ).fetchone()
            if student is None:
                return jsonify({"error": "Student profile not found. Create or select a profile first."}), 404

            previous = conn.execute("""
                SELECT score, weak_topics, strong_topics, syllabus, question, created_at
                FROM attempts
                WHERE student_id = ?
                ORDER BY created_at DESC, id DESC
                LIMIT 5
            """, (student_id,)).fetchall()

        difficulty = difficulty_from_history(previous)
        history_lines = []
        for item in previous:
            history_lines.append(
                f"- Subject: {item['syllabus']}; score: {item['score']}/100; "
                f"weak topics: {', '.join(safe_json_list(item['weak_topics'])) or 'not recorded'}; "
                f"strong topics: {', '.join(safe_json_list(item['strong_topics'])) or 'not recorded'}"
            )
        history_context = "\n".join(history_lines) if history_lines else "No previous assessments. This is the student's first attempt."

        prompt = f"""
You are an adaptive learning coach. Evaluate this student's answer accurately and help them learn.

Student profile: {student['name']}
Subject / syllabus: {syllabus}
Question: {question}
Student answer: {answer}

Next-assessment difficulty selected by the application: {difficulty}
Recent learning history for this student:
{history_context}

Use the history to personalise the feedback. Do not claim improvement unless the scores support it.
Identify specific concepts, not vague labels. Keep the explanation appropriate to the selected difficulty.
Return valid JSON with exactly these fields:
{{
  "score": 0,
  "understanding": "Explain what the student understood and what is missing.",
  "weak_topics": ["Specific concept needing work"],
  "strong_topics": ["Specific concept demonstrated correctly"],
  "study_plan": ["Actionable next step"],
  "practice_questions": ["A relevant practice question"],
  "feedback": "Supportive, specific feedback"
}}
Score must be an integer from 0 to 100. Arrays must be JSON arrays.
"""

        response = client.models.generate_content(
            model=MODEL,
            contents=prompt,
            config={"response_mime_type": "application/json"}
        )
        result = json.loads(response.text)

        score = max(0, min(100, int(result.get("score", 0))))
        weak_topics = result.get("weak_topics", [])
        strong_topics = result.get("strong_topics", [])
        study_plan = result.get("study_plan", [])
        practice_questions = result.get("practice_questions", [])

        if not all(isinstance(x, list) for x in
                   [weak_topics, strong_topics, study_plan, practice_questions]):
            raise ValueError("AI response contained an invalid list field.")

        result["score"] = score
        result["difficulty_used"] = difficulty
        result["student_name"] = student["name"]

        with get_db() as conn:
            conn.execute("""
                INSERT INTO attempts (
                    student_id, syllabus, question, answer, score, understanding,
                    weak_topics, strong_topics, study_plan, practice_questions,
                    feedback, difficulty, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                student_id, syllabus, question, answer, score,
                str(result.get("understanding", "")),
                json.dumps(weak_topics), json.dumps(strong_topics),
                json.dumps(study_plan), json.dumps(practice_questions),
                str(result.get("feedback", "")), difficulty, now_utc()
            ))

        result["student_id"] = student_id
        return jsonify(result)

    except json.JSONDecodeError:
        app.logger.exception("Gemini returned invalid JSON")
        return jsonify({"error": "AI returned an unreadable response. Please try again."}), 502
    except Exception:
        app.logger.exception("Analysis failed")
        return jsonify({"error": "The assessment could not be completed. Check the server log and try again."}), 500


@app.route("/api/lesson", methods=["POST"])
def generate_lesson():
    data = request.get_json(silent=True) or {}
    requested_syllabus = str(data.get("syllabus", "")).strip()

    try:
        student_id = int(data.get("student_id"))
    except (TypeError, ValueError):
        return jsonify({"error": "A valid student ID is required."}), 400

    try:
        with get_db() as conn:
            student = conn.execute(
                "SELECT id, name FROM students WHERE id = ?",
                (student_id,)
            ).fetchone()

            if student is None:
                return jsonify({"error": "Student profile not found."}), 404

            previous = conn.execute("""
                SELECT score, weak_topics, strong_topics, syllabus,
                       question, created_at
                FROM attempts
                WHERE student_id = ?
                ORDER BY created_at DESC, id DESC
                LIMIT 5
            """, (student_id,)).fetchall()

            practice_history = conn.execute("""
                SELECT lesson_topic, question, answer, score,
                       is_correct, feedback, misconception, created_at
                FROM practice_attempts
                WHERE student_id = ?
                ORDER BY created_at DESC, id DESC
                LIMIT 10
            """, (student_id,)).fetchall()

            # Load this student's persistent learning memory.
            conn.execute("""
                INSERT OR IGNORE INTO student_memory (student_id)
                VALUES (?)
            """, (student_id,))

            memory = conn.execute("""
                SELECT learning_preferences, mastered_topics,
                       recurring_misconceptions, preferred_difficulty
                FROM student_memory
                WHERE student_id = ?
            """, (student_id,)).fetchone()

        weak_counts = {}

        for item in previous:
            for topic in safe_json_list(item["weak_topics"]):
                weak_counts[topic] = weak_counts.get(topic, 0) + 1

        recurring_weak_topics = sorted(
            weak_counts,
            key=weak_counts.get,
            reverse=True
        )[:5]

        # Analyse recent practice performance using a two-answer mastery rule.
        practice_weak_counts = {}
        practice_topic_attempts = {}
        practice_lines = []

        for item in practice_history:
            topic = item["lesson_topic"] or "Unspecified topic"
            is_correct = bool(item["is_correct"])
            score = int(item["score"] or 0)
            misconception = (item["misconception"] or "").strip()

            if misconception.lower() in ("none", "not recorded"):
                misconception = ""

            # History is newest first. Keep the latest two attempts per topic.
            if topic not in practice_topic_attempts:
                practice_topic_attempts[topic] = []

            if len(practice_topic_attempts[topic]) < 2:
                practice_topic_attempts[topic].append({
                    "correct": is_correct,
                    "score": score
                })

            practice_lines.append(
                f"Topic: {topic}; "
                f"Score: {score}/100; "
                f"Result: {'Correct' if is_correct else 'Incorrect'}; "
                f"Misconception: {misconception or 'Not recorded'}; "
                f"Feedback: {item['feedback'] or 'None'}"
            )

        # Require two consecutive correct answers scoring at least 80%.
        for topic, attempts in practice_topic_attempts.items():
            demonstrated_mastery = (
                len(attempts) == 2
                and all(
                    attempt["correct"] and attempt["score"] >= 80
                    for attempt in attempts
                )
            )

            if not demonstrated_mastery:
                practice_weak_counts[topic] = 1

        practice_weak_topics = list(practice_weak_counts.keys())[:5]

        practice_context = "\\n".join(practice_lines)

        history_lines = []

        for item in previous:
            history_lines.append(
                f"Subject: {item['syllabus']}; "
                f"Score: {item['score']}/100; "
                f"Weak topics: {', '.join(safe_json_list(item['weak_topics']))}"
            )

        history_context = "\\n".join(history_lines)

        # Convert saved memory into readable context for the AI tutor.
        learning_preferences = memory["learning_preferences"] or "{}"
        mastered_topics = memory["mastered_topics"] or "[]"
        recurring_misconceptions = memory["recurring_misconceptions"] or "[]"
        saved_difficulty = memory["preferred_difficulty"] or "beginner"

        # Use recent assessment performance when enough history exists.
        if len(previous) >= 2:
            preferred_difficulty = difficulty_from_history(previous)
        else:
            preferred_difficulty = saved_difficulty

        # Keep persistent memory aligned with the current learning level.
        with get_db() as conn:
            conn.execute("""
                UPDATE student_memory
                SET preferred_difficulty = ?, updated_at = ?
                WHERE student_id = ?
            """, (preferred_difficulty, now_utc(), student_id))

        prompt = f"""
You are an adaptive AI tutor.

Persistent student learning memory:
Learning preferences: {learning_preferences}
Previously mastered topics: {mastered_topics}
Recurring misconceptions: {recurring_misconceptions}
Preferred explanation difficulty: {preferred_difficulty}

Use this saved memory when teaching:
- Respect the student's learning preferences.
- Do not teach mastered topics as if they are completely new.
- Watch for recurring misconceptions and address them clearly.
- Match explanation complexity to the preferred difficulty.
- Continue progressing from the student's previous learning.


Student: {student['name']}

Requested subject or syllabus:
{requested_syllabus or "Use the student's previous assessment subjects if available."}

Keep the lesson relevant to the requested subject. Use previous assessment
history to identify knowledge gaps within that subject where possible.

Recurring weak topics:
{recurring_weak_topics}

Recent learning history:
{history_context or "No previous assessments available."}

Recent practice history:
{practice_context or "No previous practice attempts available."}

Topics with incorrect practice attempts:
{practice_weak_topics or "No incorrect practice topics recorded."}

When generating the lesson, follow these selection rules:

1. Consider both assessment history and practice history.
2. Use the current active weakness lists as the primary signals:
   - Recurring assessment weaknesses: {recurring_weak_topics}
   - Active practice weaknesses: {practice_weak_topics}
3. If either active weakness list contains topics, prioritise the most important unresolved concept.
4. A historical incorrect answer must not override a newer correct practice result for the same topic.
5. If a topic's latest practice result is correct, do not select it as the main remedial lesson topic solely because an older attempt was incorrect.
6. One correct answer is evidence of progress, not proof of permanent mastery. The topic may be revisited later for reinforcement.
7. IMPORTANT: If both active weakness lists are empty, switch to progression mode:
   - Select the next logical, not-yet-covered concept within the requested subject or syllabus.
   - Build on the student's demonstrated understanding and relevant prerequisites.
   - Do not repeat the previous practice topic as the main lesson merely because it appears in historical records.
   - Clearly advance the student's learning rather than generating another remedial lesson.
8. Stay within the requested subject or syllabus.

Create a personalised lesson based on the rules above.
If there is no learning history, create a beginner-friendly introductory lesson.

Return valid JSON with exactly these fields:
{{
  "lesson_title": "Title",
  "target_topic": "Topic",
  "learning_objective": "What the student will learn",
  "explanation": "Clear teaching explanation",
  "worked_example": "A step-by-step example",
  "practice_questions": ["Question 1", "Question 2", "Question 3"],
  "key_takeaways": ["Takeaway 1", "Takeaway 2"]
}}

Make the explanation clear, technically accurate and appropriate
for the student's demonstrated level.
"""

        import time

        response = None
        errors = []

        for lesson_model in [MODEL, "gemini-3.5-flash"]:
            for attempt in range(2):
                try:
                    app.logger.info(
                        "Trying lesson model: %s, attempt: %s",
                        lesson_model, attempt + 1
                    )

                    response = client.models.generate_content(
                        model=lesson_model,
                        contents=prompt,
                        config={"response_mime_type": "application/json"}
                    )
                    break

                except Exception as error:
                    errors.append(f"{lesson_model}: {error}")
                    time.sleep(2)

            if response is not None:
                break

        if response is None:
            raise RuntimeError(
                "All lesson models failed: " + " | ".join(errors)
            )

        try:
            lesson = json.loads(response.text)
        except json.JSONDecodeError:
            app.logger.warning("Malformed lesson JSON. Retrying.")
            retry_prompt = prompt + """
Return only valid JSON. No Markdown fences, no trailing commas.
Escape special characters and ensure every string is properly quoted.
"""
            retry_response = client.models.generate_content(
                model=lesson_model,
                contents=retry_prompt,
                config={"response_mime_type": "application/json"}
            )
            lesson = json.loads(retry_response.text)

        required_fields = [
            "lesson_title", "target_topic", "learning_objective",
            "explanation", "worked_example", "practice_questions",
            "key_takeaways"
        ]

        for field in required_fields:
            if field not in lesson:
                raise ValueError(f"Missing lesson field: {field}")

        if not isinstance(lesson["practice_questions"], list):
            raise ValueError("Practice questions must be a list.")

        if not isinstance(lesson["key_takeaways"], list):
            raise ValueError("Key takeaways must be a list.")

        lesson["student_id"] = student_id
        lesson["student_name"] = student["name"]
        combined_weak_topics = list(dict.fromkeys(
            recurring_weak_topics + practice_weak_topics
        ))

        lesson["identified_weak_topics"] = combined_weak_topics
        lesson["identified_practice_weak_topics"] = practice_weak_topics

        return jsonify(lesson)

    except json.JSONDecodeError:
        app.logger.exception("Lesson response contained invalid JSON")
        return jsonify({"error": "AI returned an unreadable lesson."}), 502

    except Exception:
        app.logger.exception("Lesson generation failed")
        return jsonify({
            "error": "Lesson generation failed. Check the server log and try again."
        }), 500



init_db()



@app.route("/api/practice", methods=["POST"])
def evaluate_practice():
    data = request.get_json(silent=True) or {}

    try:
        student_id = int(data.get("student_id"))
    except (TypeError, ValueError):
        return jsonify({"error": "A valid student ID is required."}), 400

    syllabus = str(data.get("syllabus", "")).strip()
    lesson_topic = str(data.get("lesson_topic", "")).strip()
    question = str(data.get("question", "")).strip()
    answer = str(data.get("answer", "")).strip()

    if not all([syllabus, lesson_topic, question, answer]):
        return jsonify({
            "error": "Student, subject, topic, question and answer are required."
        }), 400

    try:
        with get_db() as conn:
            student = conn.execute(
                "SELECT id, name FROM students WHERE id = ?",
                (student_id,)
            ).fetchone()

        if student is None:
            return jsonify({"error": "Student profile not found."}), 404

        prompt = f"""
You are an expert adaptive learning evaluator.

Evaluate the student's practice answer.

Student: {student['name']}
Subject: {syllabus}
Topic: {lesson_topic}
Question: {question}
Student answer: {answer}

Evaluate conceptual understanding, not just exact wording.
Be fair and identify genuine misconceptions.

Return only valid JSON with exactly these fields:
{{
    "score": 0,
    "is_correct": true,
    "feedback": "Specific feedback explaining the answer.",
    "misconception": "The misconception identified, or None."
}}

Rules:
- Score must be an integer from 0 to 100.
- is_correct must be true or false.
- Mark correct only if the answer demonstrates sufficient understanding.
- Do not invent misconceptions.
"""

        response = client.models.generate_content(
            model=MODEL,
            contents=prompt,
            config={"response_mime_type": "application/json"}
        )

        result = json.loads(response.text)

        score = int(result["score"])
        if not 0 <= score <= 100:
            raise ValueError("Invalid practice score.")

        is_correct = result["is_correct"]
        if not isinstance(is_correct, bool):
            raise ValueError("Invalid correctness value.")

        feedback = str(result.get("feedback", ""))
        misconception = str(result.get("misconception", "None"))

        with get_db() as conn:
            cursor = conn.execute("""
                INSERT INTO practice_attempts (
                    student_id, syllabus, lesson_topic, question,
                    answer, score, is_correct, feedback,
                    misconception, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                student_id, syllabus, lesson_topic, question,
                answer, score, int(is_correct), feedback,
                misconception, now_utc()
            ))

            practice_id = cursor.lastrowid

            # Ensure persistent learning memory exists.
            conn.execute("""
                INSERT OR IGNORE INTO student_memory (student_id)
                VALUES (?)
            """, (student_id,))

            memory = conn.execute("""
                SELECT mastered_topics, recurring_misconceptions
                FROM student_memory
                WHERE student_id = ?
            """, (student_id,)).fetchone()

            mastered_topics = json.loads(
                memory["mastered_topics"] or "[]"
            )
            recurring_misconceptions = json.loads(
                memory["recurring_misconceptions"] or "[]"
            )

            # Check the two most recent attempts for this topic.
            recent_topic_attempts = conn.execute("""
                SELECT score, is_correct
                FROM practice_attempts
                WHERE student_id = ? AND lesson_topic = ?
                ORDER BY created_at DESC, id DESC
                LIMIT 2
            """, (student_id, lesson_topic)).fetchall()

            demonstrated_mastery = (
                len(recent_topic_attempts) == 2
                and all(
                    bool(item["is_correct"])
                    and int(item["score"] or 0) >= 80
                    for item in recent_topic_attempts
                )
            )

            if demonstrated_mastery:
                if lesson_topic not in mastered_topics:
                    mastered_topics.append(lesson_topic)
            else:
                mastered_topics = [
                    topic for topic in mastered_topics
                    if topic != lesson_topic
                ]

            # Record a misconception only after it appears twice.
            clean_misconception = misconception.strip()

            if clean_misconception.lower() not in (
                "", "none", "not recorded"
            ):
                misconception_count = conn.execute("""
                    SELECT COUNT(*)
                    FROM practice_attempts
                    WHERE student_id = ? AND misconception = ?
                """, (student_id, clean_misconception)).fetchone()[0]

                if (
                    misconception_count >= 2
                    and clean_misconception not in recurring_misconceptions
                ):
                    recurring_misconceptions.append(clean_misconception)

            # Keep memory lists bounded.
            mastered_topics = mastered_topics[-50:]
            recurring_misconceptions = recurring_misconceptions[-30:]

            # Adapt difficulty using the student's latest five practice scores.
            recent_practice_scores = conn.execute("""
                SELECT score
                FROM practice_attempts
                WHERE student_id = ?
                ORDER BY created_at DESC, id DESC
                LIMIT 5
            """, (student_id,)).fetchall()

            practice_scores = [
                int(item["score"])
                for item in recent_practice_scores
                if item["score"] is not None
            ]

            current_memory = conn.execute("""
                SELECT preferred_difficulty
                FROM student_memory
                WHERE student_id = ?
            """, (student_id,)).fetchone()

            updated_difficulty = (
                current_memory["preferred_difficulty"] or "beginner"
            )

            if len(practice_scores) >= 2:
                practice_average = sum(practice_scores) / len(practice_scores)

                if practice_average < 45:
                    updated_difficulty = "beginner"
                elif (
                    practice_average >= 80
                    and len(practice_scores) >= 3
                    and all(score >= 75 for score in practice_scores[:3])
                ):
                    updated_difficulty = "advanced"
                else:
                    updated_difficulty = "intermediate"

            conn.execute("""
                UPDATE student_memory
                SET mastered_topics = ?,
                    recurring_misconceptions = ?,
                    preferred_difficulty = ?,
                    updated_at = ?
                WHERE student_id = ?
            """, (
                json.dumps(mastered_topics),
                json.dumps(recurring_misconceptions),
                updated_difficulty,
                now_utc(),
                student_id
            ))

        return jsonify({
            "practice_id": practice_id,
            "student_id": student_id,
            "score": score,
            "is_correct": is_correct,
            "feedback": feedback,
            "misconception": misconception
        }), 200

    except json.JSONDecodeError:
        app.logger.exception("Practice evaluation returned invalid JSON")
        return jsonify({"error": "AI returned an unreadable response. Please retry."}), 502

    except Exception:
        app.logger.exception("Practice evaluation failed")
        return jsonify({"error": "Practice evaluation failed. Check the server log."}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 5000)))

