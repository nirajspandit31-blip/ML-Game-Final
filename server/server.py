# server.py
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import io
import os
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from datetime import datetime

app = Flask(__name__)
CORS(app)

# Simple helper to compute trend using linear regression
def compute_trend(values):
    if len(values) < 2:
        return {"slope": 0.0, "trend": "stable"}
    X = np.arange(len(values)).reshape(-1, 1)
    y = np.array(values)
    model = LinearRegression().fit(X, y)
    slope = float(model.coef_[0])
    # Interpret slope magnitude for small dataset
    if abs(slope) < 1e-6:
        trend = "stable"
    elif slope > 0:
        trend = "improving"
    else:
        trend = "declining"
    return {"slope": slope, "trend": trend}

# Basic clustering to identify performance groups (if applicable)
def cluster_performance(values, n_clusters=2):
    if len(values) < n_clusters:
        return {"clusters": [], "centers": []}
    arr = np.array(values).reshape(-1, 1)
    k = KMeans(n_clusters=n_clusters, random_state=0).fit(arr)
    return {"clusters": k.labels_.tolist(), "centers": k.cluster_centers_.flatten().tolist()}

# Generate a PDF report: charts + textual analysis
def generate_pdf_report(username, analysis, data_payload):
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    width, height = A4
    margin = 40
    y = height - margin

    # Header
    c.setFont("Helvetica-Bold", 18)
    c.drawString(margin, y, f"Cognitive Report — {username}")
    y -= 28
    c.setFont("Helvetica", 10)
    c.drawString(margin, y, f"Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}")
    y -= 24

    # Add summary analysis text
    c.setFont("Helvetica-Bold", 12)
    c.drawString(margin, y, "Executive Summary")
    y -= 16
    c.setFont("Helvetica", 10)
    text_lines = analysis.get("summary_lines", [])
    for line in text_lines:
        # If near bottom, new page
        if y < 150:
            c.showPage(); y = height - margin
        c.drawString(margin, y, "- " + line)
        y -= 14

    # Generate and embed charts for each game
    for game_key in ["game1", "game2", "game3"]:
        sessions = data_payload.get(game_key + "Sessions", [])
        if not sessions:
            continue

        # Create a matplotlib chart image in memory
        plt.figure(figsize=(6, 2.5), dpi=120)
        # depend on keys for each game:
        if game_key in ["game1", "game2"]:
            labels = [s.get("timestamp", str(i+1)) for i, s in enumerate(sessions)]
            scores = [s.get("score", 0) for s in sessions]
            plt.plot(labels, scores, marker='o')
            plt.title(f"{game_key.upper()} - Score Trend")
            plt.xlabel("Session")
            plt.ylabel("Score")
            plt.tight_layout()
        else:  # game3 (reaction metrics)
            labels = [s.get("timestamp", str(i+1)) for i, s in enumerate(sessions)]
            colorAvg = [s.get("colorAvg", 0) for s in sessions]
            soundAvg = [s.get("soundAvg", 0) for s in sessions]
            catchAvg = [s.get("catchAvg", 0) for s in sessions]
            plt.plot(labels, colorAvg, label="Color Avg")
            plt.plot(labels, soundAvg, label="Sound Avg")
            plt.plot(labels, catchAvg, label="Catch Avg")
            plt.legend()
            plt.title("GAME3 - Reaction Times (ms)")
            plt.xlabel("Session")
            plt.tight_layout()

        img_buf = io.BytesIO()
        plt.savefig(img_buf, format='png')
        plt.close()
        img_buf.seek(0)
        img = ImageReader(img_buf)

        # If near bottom, new page
        if y < 280:
            c.showPage()
            y = height - margin
        c.drawImage(img, margin, y-200, width=width-margin*2, height=180, preserveAspectRatio=True)
        y -= 200

    # Add detailed analysis section
    c.showPage()
    y = height - margin
    c.setFont("Helvetica-Bold", 12)
    c.drawString(margin, y, "Detailed Analysis")
    y -= 18
    c.setFont("Helvetica", 10)

    # Put each game's bullet points
    for game_key, game_analysis in analysis.get("games", {}).items():
        c.setFont("Helvetica-Bold", 11)
        c.drawString(margin, y, game_key.upper())
        y -= 14
        c.setFont("Helvetica", 10)
        for line in game_analysis:
            if y < 60:
                c.showPage()
                y = height - margin
            c.drawString(margin+8, y, "• " + line)
            y -= 12
        y -= 6

    c.save()
    buf.seek(0)
    return buf

# Endpoint: receive data, compute ML remarks & error analysis
@app.route("/analyze", methods=["POST"])
def analyze():
    """
    Expected JSON payload:
    {
      "username": "Niraj",
      "game1Sessions": [...],
      "game2Sessions": [...],
      "game3Sessions": [...]
    }
    """
    payload = request.get_json(force=True)
    username = payload.get("username", "Anonymous")

    # Prepare analysis container
    analysis = {"summary_lines": [], "games": {}}

    # Game 1 & 2 analysis (score trends)
    for gkey in ["game1", "game2"]:
        sessions = payload.get(gkey + "Sessions", [])
        scores = [s.get("score", 0) for s in sessions]
        trend = compute_trend(scores)
        cluster = cluster_performance(scores, n_clusters=2) if len(scores) >= 4 else {}
        last = scores[-1] if scores else None
        best = max(scores) if scores else None
        avg = int(np.mean(scores)) if scores else None

        lines = []
        if last is not None:
            lines.append(f"Latest score: {last}. Best score: {best}. Average: {avg}.")
        lines.append(f"Trend detected: {trend['trend']} (slope {trend['slope']:.3f}).")
        if cluster.get("centers"):
            centers = ", ".join(f"{c:.1f}" for c in cluster["centers"])
            lines.append(f"Performance clusters centers: {centers}.")
        # Recommendation heuristics
        if trend["trend"] == "improving":
            lines.append("Recommendation: Increase challenge difficulty slightly to maintain learning growth.")
            summary_line = f"{gkey.upper()}: steady improvement observed."
        elif trend["trend"] == "declining":
            lines.append("Recommendation: Review recent errors and practice short sessions focusing on weak areas.")
            summary_line = f"{gkey.upper()}: performance shows a slight decline — focus practice on fundamentals."
        else:
            lines.append("Recommendation: Maintain current routine; try mixing difficulty levels.")
            summary_line = f"{gkey.upper()}: performance stable."

        analysis["games"][gkey] = lines
        analysis["summary_lines"].append(summary_line)

    # Game 3 analysis (reaction times)
    sessions = payload.get("game3Sessions", [])
    colorAvg = [s.get("colorAvg", 0) for s in sessions]
    soundAvg = [s.get("soundAvg", 0) for s in sessions]
    catchAvg = [s.get("catchAvg", 0) for s in sessions]

    # Trends
    color_trend = compute_trend(colorAvg)
    sound_trend = compute_trend(soundAvg)
    catch_trend = compute_trend(catchAvg)

    g3_lines = []
    g3_lines.append(f"Color Avg trend: {color_trend['trend']} (slope {color_trend['slope']:.3f}).")
    g3_lines.append(f"Sound Avg trend: {sound_trend['trend']} (slope {sound_trend['slope']:.3f}).")
    g3_lines.append(f"Catch Avg trend: {catch_trend['trend']} (slope {catch_trend['slope']:.3f}).")

    # Interpretations + recommendations
    if color_trend['trend'] == "improving" or sound_trend['trend'] == "improving" or catch_trend['trend'] == "improving":
        g3_lines.append("Recommendation: Reaction times are improving — increase speed-based drills for continued gains.")
    elif color_trend['trend'] == "declining" and sound_trend['trend'] == "declining":
        g3_lines.append("Recommendation: Perform focused reaction training; minimize distractions and practice short bursts.")
    else:
        g3_lines.append("Recommendation: Balanced performance — mix accuracy and speed training.")

    analysis["games"]["game3"] = g3_lines
    analysis["summary_lines"].append("GAME3: reaction metrics analyzed; see details for per-channel trends.")

    # Add a composite summary line
    analysis["summary_lines"].append("Overall: Keep sessions regular; short daily practice shows best cognitive retention.")

    # Return analysis and (optionally) some computed numbers
    return jsonify({"status": "ok", "username": username, "analysis": analysis})

# Endpoint: generate and return PDF report
@app.route("/report", methods=["POST"])
def report():
    payload = request.get_json(force=True)
    username = payload.get("username", "Anonymous")
    # We reuse analyze() logic to create the analysis
    from flask import Response
    # compute analysis
    # Note: reuse code instead of calling analyze() to avoid nested requests
    analysis_resp = analyze_internal(payload)
    # Generate PDF
    pdf_buf = generate_pdf_report(username, analysis_resp, payload)
    now = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    filename = f"cognitive_report_{username}_{now}.pdf"
    return send_file(pdf_buf, mimetype='application/pdf', as_attachment=True, download_name=filename)

# internal function to compute analysis (to use in /report)
def analyze_internal(payload):
    username = payload.get("username", "Anonymous")
    analysis = {"summary_lines": [], "games": {}}

    for gkey in ["game1", "game2"]:
        sessions = payload.get(gkey + "Sessions", [])
        scores = [s.get("score", 0) for s in sessions]
        trend = compute_trend(scores)
        cluster = cluster_performance(scores, n_clusters=2) if len(scores) >= 4 else {}
        last = scores[-1] if scores else None
        best = max(scores) if scores else None
        avg = int(np.mean(scores)) if scores else None

        lines = []
        if last is not None:
            lines.append(f"Latest score: {last}. Best score: {best}. Average: {avg}.")
        lines.append(f"Trend detected: {trend['trend']} (slope {trend['slope']:.3f}).")
        if cluster.get("centers"):
            centers = ", ".join(f"{c:.1f}" for c in cluster["centers"])
            lines.append(f"Performance clusters centers: {centers}.")
        if trend["trend"] == "improving":
            lines.append("Recommendation: Increase challenge difficulty slightly to maintain learning growth.")
            summary_line = f"{gkey.upper()}: steady improvement observed."
        elif trend["trend"] == "declining":
            lines.append("Recommendation: Review recent errors and practice short sessions focusing on weak areas.")
            summary_line = f"{gkey.upper()}: performance shows a slight decline — focus practice on fundamentals."
        else:
            lines.append("Recommendation: Maintain current routine; try mixing difficulty levels.")
            summary_line = f"{gkey.upper()}: performance stable."

        analysis["games"][gkey] = lines
        analysis["summary_lines"].append(summary_line)

    sessions = payload.get("game3Sessions", [])
    colorAvg = [s.get("colorAvg", 0) for s in sessions]
    soundAvg = [s.get("soundAvg", 0) for s in sessions]
    catchAvg = [s.get("catchAvg", 0) for s in sessions]

    color_trend = compute_trend(colorAvg)
    sound_trend = compute_trend(soundAvg)
    catch_trend = compute_trend(catchAvg)

    g3_lines = []
    g3_lines.append(f"Color Avg trend: {color_trend['trend']} (slope {color_trend['slope']:.3f}).")
    g3_lines.append(f"Sound Avg trend: {sound_trend['trend']} (slope {sound_trend['slope']:.3f}).")
    g3_lines.append(f"Catch Avg trend: {catch_trend['trend']} (slope {catch_trend['slope']:.3f}).")

    if color_trend['trend'] == "improving" or sound_trend['trend'] == "improving" or catch_trend['trend'] == "improving":
        g3_lines.append("Recommendation: Reaction times are improving — increase speed-based drills for continued gains.")
    elif color_trend['trend'] == "declining" and sound_trend['trend'] == "declining":
        g3_lines.append("Recommendation: Perform focused reaction training; minimize distractions and practice short bursts.")
    else:
        g3_lines.append("Recommendation: Balanced performance — mix accuracy and speed training.")

    analysis["games"]["game3"] = g3_lines
    analysis["summary_lines"].append("GAME3: reaction metrics analyzed; see details for per-channel trends.")
    analysis["summary_lines"].append("Overall: Keep sessions regular; short daily practice shows best cognitive retention.")
    return analysis

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
