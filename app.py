
from flask import Flask, render_template, Response, jsonify
from src.focus_tracker import FocusTracker

app = Flask(__name__)

focus_tracker = FocusTracker()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(focus_tracker.track(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/info')
def info():
    return jsonify(focus_status=focus_tracker.focus_status, focus_score=focus_tracker.focus_score)

if __name__ == '__main__':
    app.run(debug=True)
