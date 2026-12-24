"""pip install flask pandas numpy scikit-learn  |  python model.py  |  python app.py"""
import json, math, pickle, secrets, sqlite3
from contextlib import closing
from functools import wraps
from pathlib import Path

import pandas as pd
from flask import (Flask, abort, flash, g, jsonify, redirect, render_template,
                   request, session, url_for)
from werkzeug.security import check_password_hash, generate_password_hash

import config
from model import COLUMNS, PATH, train

BASE = Path(__file__).parent
app = Flask(__name__)
key_file = BASE / "secret.key"
if not key_file.exists():
    key_file.write_text(secrets.token_hex(32))
app.secret_key = key_file.read_text()

try:
    with open(PATH, "rb") as f:
        bundle = pickle.load(f)
except Exception:  # missing or built by another scikit-learn version
    bundle = train()


def query(sql, args=()):
    with closing(sqlite3.connect(BASE / "db.sqlite")) as con, con:
        con.row_factory = sqlite3.Row
        cur = con.execute(sql, args)
        return cur.fetchall()


query("CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, username TEXT UNIQUE, password TEXT)")
query("CREATE TABLE IF NOT EXISTS records(id INTEGER PRIMARY KEY, user_id INTEGER, "
      "name TEXT, data TEXT, result TEXT)")


def predict(values):
    row = pd.DataFrame([values], columns=COLUMNS)
    return bundle["names"][bundle["model"].predict(row)[0]]


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login"))
        return view(*args, **kwargs)
    return wrapped


@app.before_request
def csrf_protect():
    g.token = session.setdefault("token", secrets.token_hex(16))
    if request.method == "POST":
        sent = request.form.get("token") or request.headers.get("X-Token")
        if sent != g.token:
            abort(400, "Session expired. Reload the page.")


@app.context_processor
def shared():
    return {"cfg": config, "categories": sorted(bundle["names"].values())}


@app.route("/register", methods=["GET", "POST"], endpoint="register")
@app.route("/login", methods=["GET", "POST"], endpoint="login")
def auth():
    registering = request.endpoint == "register"
    if request.method == "POST":
        user = request.form["username"].strip().lower()
        password = request.form["password"]
        if registering:
            if not user or len(password) < 6:
                flash("Enter a username and a password of 6 or more characters.")
            else:
                try:
                    query("INSERT INTO users(username,password) VALUES(?,?)",
                          (user, generate_password_hash(password)))
                    flash("Account created. Log in.")
                    return redirect(url_for("login"))
                except sqlite3.IntegrityError:
                    flash("That username is taken.")
        else:
            rows = query("SELECT * FROM users WHERE username=?", (user,))
            if rows and check_password_hash(rows[0]["password"], password):
                session.clear()
                session["user_id"] = rows[0]["id"]
                return redirect(url_for("index"))
            flash("Wrong username or password.")
    return render_template("auth.html", registering=registering)


@app.post("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


def my_records():
    rows = query("SELECT * FROM records WHERE user_id=? ORDER BY id DESC", (session["user_id"],))
    return [dict(r, data=json.loads(r["data"])) for r in rows]


@app.route("/")
@login_required
def index():
    q = request.args.get("q", "").lower()
    chosen = request.args.get("result", "")
    records = [r for r in my_records() if q in r["name"].lower()
               and (not chosen or r["result"] == chosen)]
    return render_template("index.html", records=records, q=q, chosen=chosen)


@app.route("/add", methods=["GET", "POST"])
@app.route("/edit/<int:rid>", methods=["GET", "POST"])
@login_required
def save(rid=None):
    values = {}
    if rid:
        record = next((r for r in my_records() if r["id"] == rid), None) or abort(404)
        values = dict(record["data"], name=record["name"])
    if request.method == "POST":
        values = request.form.to_dict()
        try:
            name = values["name"].strip()
            data = {c: float(values[c]) for c in COLUMNS}
            valid = all(low <= data[c] <= high for c, _, low, high, *_ in config.FIELDS)
            if not name or not valid:
                raise ValueError
        except (KeyError, ValueError):
            flash("Fill in every field with a value in the allowed range.")
        else:
            result = predict(data)
            if rid:
                query("UPDATE records SET name=?,data=?,result=? WHERE id=? AND user_id=?",
                      (name, json.dumps(data), result, rid, session["user_id"]))
            else:
                query("INSERT INTO records(user_id,name,data,result) VALUES(?,?,?,?)",
                      (session["user_id"], name, json.dumps(data), result))
            flash(f"{name}: {result}")
            return redirect(url_for("index"))
    return render_template("form.html", values=values, rid=rid)


@app.post("/delete/<int:rid>")
@login_required
def delete(rid):
    query("DELETE FROM records WHERE id=? AND user_id=?", (rid, session["user_id"]))
    return redirect(url_for("index"))


def profiles():
    """Average input values of the training data in each category."""
    return bundle["profiles"]


@app.route("/dashboard")
@login_required
def dashboard():
    records = my_records()
    counts = {c: sum(r["result"] == c for r in records) for c in sorted(bundle["names"].values())}
    return render_template("dashboard.html", counts=counts, profiles=profiles())


def answer(message):
    text = message.lower()
    for r in my_records():
        if r["name"].lower() in text:
            typical = profiles()[r["result"]]
            lines = [f"{r['name']}: {r['result']}. Compared with the typical {r['result']} record:"]
            lines += [f"{label}: {r['data'][c]:g} (typical {typical[c]:g})"
                      for c, label, *_ in config.FIELDS]
            return "\n".join(lines)
    for c, label, _, _, tip in config.FIELDS:
        if c.replace("_", " ") in text:
            return tip
    if "how many" in text or "count" in text:
        records = my_records()
        return f"You have {len(records)} records. See the dashboard for each category."
    return "Ask about a record by name, an input such as '" + config.FIELDS[0][0].replace("_", " ") + "', or how many records you have."


@app.route("/chat", methods=["GET", "POST"])
@login_required
def chat():
    if request.method == "POST":
        return jsonify(reply=answer(str((request.get_json(silent=True) or {}).get("message", ""))))
    return render_template("chat.html")


if __name__ == "__main__":
    app.run(debug=True)